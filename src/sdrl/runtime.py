"""Model runtimes: an autoregressive model (students and the AR generator) and the Dream diffusion generator.

Both load in bf16 on CUDA (float32 on CPU), add the LoRA adapter of opdgrid's lora.py (B = 0 at the start, so a fresh
adapter leaves the model unchanged) on the configured Linear layers, and use gradient checkpointing on CUDA. A
2-GPU task (config gpus = 2) places the model over both visible GPUs (device_map "balanced"); every default task
uses one GPU.

AR sampling copies opdgrid.runtime.Runtime.sample: left-padded batches with a KV cache, one torch.Generator per
sequence seeded from stable_seed, token drawn by the Gumbel-max rule on that generator's noise (a sequence's sample
does not depend on its batch), with temperature and nucleus (top-p) filtering added. Responses stop at any stop id
(EOS, and <|im_end|> for chat prompts).

Dream sampling calls the model's diffusion_generate (dream_compat) with the configured length, steps, temperature,
top-p and remasking order; the global torch seed is set from stable_seed before each batch, so a batch is
reproducible given its members (recorded; batches are fixed by the shard order). Token draws are float64
(dream_compat.float64_sample_tokens). Answer-conditioned infilling (`suffixes`): the last positions of the generation
region are set to the suffix tokens before the first denoising step (Dream's generation_tokens_hook_func), so only
the body is masked and denoised; the body ends at its first end token (Dream pads with EOS; text after a mid-body
EOS / <|im_end|> is discarded, not joined) and the suffix is appended (infill_body).

Design v0.2.0 additions to the AR runtime: generator prompts with earlier samples ("different method" prompting),
the mean next-token entropy (temperature 1) along sampled responses (`last_entropy`), the GEM token loss for
condition E (`token_gem_losses`, train.gem_token_loss), and next-token scores for the LLM judge (`choice_logits`).
A runtime loaded with lora_cfg None (the judge) has no adapter.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import lora


def _inference_batch(model, operation, size):
    """Recompute independent scores only. Never replay a backward pass or split a Dream draw."""
    while True:
        try:
            return operation(size)
        except torch.cuda.OutOfMemoryError:
            if size <= 1 or torch.is_grad_enabled() or model.training:
                raise
        # Release the traceback and any tensors it references before allocating another batch.
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        size = max(1, size // 2)
        print(f"CUDA out of memory scoring independent sequences, retry with micro_batch={size}", flush=True)


def _dtype(name):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


class Base:
    def _common(self, settings, gpus):
        device = settings.get("device", "auto")
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                   ("cpu" if device == "auto" else device))
        self.dtype = _dtype(settings["dtype"] if self.device.type == "cuda" else settings.get("cpu_dtype", "float32"))
        self.local = settings.get("local_files_only", True)
        self.two = gpus >= 2 and self.device.type == "cuda" and torch.cuda.device_count() >= 2
        if gpus >= 2 and self.device.type == "cuda" and not self.two:
            raise RuntimeError("this task needs 2 GPUs; set CUDA_VISIBLE_DEVICES to two devices for its worker")
        self.chunk = int(settings.get("vocab_chunk", 1024))
        self.on_batch = None

    def _load_kwargs(self):
        kw = {"local_files_only": self.local, "dtype": self.dtype}
        if self.two:
            kw["device_map"] = "balanced"
        return kw

    def _place(self, model):
        if not self.two:
            model.to(self.device)
        model.eval()
        self.device = next(model.parameters()).device
        return model

    def _adapter(self, model, lora_cfg, seed, gradient_checkpointing):
        if lora_cfg is None:   # the judge: no adapter, no training
            self.initial_adapter = {}
            return
        lora.inject(model, targets=tuple(lora_cfg["targets"]), rank=lora_cfg["rank"], alpha=lora_cfg["alpha"], seed=seed)
        self.initial_adapter = lora.adapter_state(model)
        if gradient_checkpointing and self.device.type == "cuda":
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _stops(self, tokenizer, chat):
        ids = {tokenizer.eos_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tokenizer.get_vocab() else None
        if chat and im_end is not None:
            ids.add(im_end)
        self.stop_ids = sorted(i for i in ids if i is not None)
        self.end_id = im_end if chat and im_end is not None else tokenizer.eos_token_id
        self.fill_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # ------------------------------------------------------------ adapters and prompts
    def parameters(self):
        return lora.adapter_parameters(self.model)

    def optimizer(self, lr):
        return torch.optim.AdamW(list(self.parameters().values()), lr=lr, weight_decay=0., betas=(.9, .999), eps=1e-8)

    def policy_hash(self):
        return lora.policy_hash(self.model)

    def reset_adapter(self, seed=None):
        if seed is None:
            lora.load_adapter_state(self.model, self.initial_adapter)
        else:
            lora.reinitialise(self.model, seed)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        """Text of ids without end/pad tokens. Dream's tokenizer does not treat <|im_end|> as special, so
        skip_special_tokens alone left it in Dream texts (real-weight smoke) and from there in the SFT targets."""
        drop = set(self.stop_ids) | {self.fill_id, self.pad_id}
        # 12-15 cluster: Dream's output rows (padded vocabulary) outnumber the tokenizer's ids; sampling at T 1.2
        # drew such an id and decode failed ('sequence item N: expected str instance, NoneType found'). Those ids
        # have no text; they are left out.
        size = len(self.tokenizer) if hasattr(self.tokenizer, "__len__") else None
        return self.tokenizer.decode([t for t in ids if t not in drop and (size is None or 0 <= t < size)],
                                     skip_special_tokens=True)

    def prompt_ids(self, problem, earlier=None, strategy=None):
        if strategy is not None:   # sft-diffusion-v0.4 strategy prompting (prompts.STRATEGIES)
            return self.render(problem, earlier, strategy=strategy)
        return self.render(problem, earlier) if earlier else self.render(problem)

    def target_ids(self, text):
        """Training target of a solution text: its tokens + the end token."""
        return self.encode(text) + [self.end_id]

    def cut(self, ids):
        """(response ids up to and including the first stop id, finished?)"""
        for k, t in enumerate(ids):
            if t in self.stop_ids:
                return list(ids[:k + 1]), True
        return list(ids), False


class ARRuntime(Base):
    """A causal LM with a LoRA adapter. render(problem) -> prompt ids (student: plain text; generator: chat)."""

    def __init__(self, name, settings, *, lora_cfg, adapter_seed, revision=None, gpus=1, chat=False, task=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._common(settings, gpus)
        self.name, self.chat, self.task = name, chat, task
        self.tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=self.local, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, **self._load_kwargs())
        self._place(self.model)
        self._adapter(self.model, lora_cfg, adapter_seed, settings.get("gradient_checkpointing", True))
        self._stops(self.tokenizer, chat)
        self.max_context = int(settings.get("max_context", 4096))
        self.track_entropy = False
        self.last_entropy = None

    def render(self, problem, earlier=None, strategy=None):
        from .prompts import generator_messages, student_text
        if self.chat:
            return self.chat_ids(generator_messages(problem, self.task, earlier, strategy))
        return self.encode(student_text(problem))

    def chat_ids(self, messages):
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False)
        except TypeError:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.encode(text)

    # ------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, prompts, seeds, *, max_new, temperature=1.0, top_p=1.0, batch_seqs=32, early_tokens=0,
               early_temperature=None):
        """One response per (prompt, seed): [{"response_ids", "finished"}] in input order. early_tokens > 0
        (sft-diffusion-v0.4): the first early_tokens tokens of every response are drawn at early_temperature, the
        rest at temperature (top-p unchanged)."""
        early_tokens = int(early_tokens or 0)
        if early_tokens and early_temperature is None:
            raise ValueError("early_tokens needs early_temperature")
        from transformers import DynamicCache
        if len(prompts) != len(seeds):
            raise ValueError("one seed per prompt")
        if prompts and max(map(len, prompts)) + max_new > self.max_context:
            raise ValueError("prompt + max_new exceeds max_context; no silent truncation")
        network = self.model
        network.eval()
        device = self.device
        stops = set(self.stop_ids)
        out = [None] * len(prompts)
        entropy_sum, entropy_tokens = 0., 0
        row_entropy = [0.] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        if prompts:
            batch_seqs = kv_batch_cap(network, device, max(map(len, prompts)) + max_new, batch_seqs)
        start = 0
        while start < len(order):
            chunk = order[start:start + batch_seqs]
            # 12-15 cluster: gen/ar shard181 stopped on CUDA out of memory. Each row draws with its own generator, so
            # a smaller batch gives the same responses: on OOM the batch is halved and the same rows run again.
            kept = (entropy_sum, entropy_tokens, [row_entropy[i] for i in chunk])
            try:
                rows = [prompts[i] for i in chunk]
                width = max(map(len, rows))
                ids = torch.tensor([[self.pad_id] * (width - len(p)) + list(p) for p in rows], device=device)
                mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in rows], device=device)
                position = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)
                generators = []
                for i in chunk:
                    g = torch.Generator(device=device)
                    g.manual_seed(int(seeds[i]) % (2 ** 63))
                    generators.append(g)
                cache = DynamicCache()
                logits = network(input_ids=ids, attention_mask=mask, position_ids=position, past_key_values=cache,
                                 use_cache=True, logits_to_keep=1).logits[:, -1].float()
                alive = list(range(len(chunk)))
                responses = [[] for _ in chunk]
                finished = [False] * len(chunk)
                following = position[:, -1] + 1
                for position_k in range(max_new):
                    if not torch.isfinite(logits).all():
                        raise RuntimeError("nonfinite logits during sampling")
                    if self.track_entropy:
                        logp = logits.log_softmax(-1)
                        entropy_sum += float(-(logp.exp() * logp).sum())
                        entropy_tokens += logits.shape[0]
                        for r, h in zip(alive, (-(logp.exp() * logp)).sum(-1).tolist()):
                            row_entropy[chunk[r]] += h
                    token = draw_tokens(logits, [generators[r] for r in alive],
                                        early_temperature if position_k < early_tokens else temperature, top_p)
                    keep = []
                    for k, (r, t) in enumerate(zip(alive, token.tolist())):
                        responses[r].append(t)
                        if t in stops:
                            finished[r] = True
                            continue
                        if len(responses[r]) >= max_new:
                            continue
                        keep.append(k)
                    if not keep:
                        break
                    if len(keep) < len(alive):
                        index = torch.tensor(keep, device=device)
                        cache.batch_select_indices(index)
                        mask, token, following = mask[index], token[index], following[index]
                        alive = [alive[k] for k in keep]
                    mask = torch.cat([mask, torch.ones(len(alive), 1, dtype=mask.dtype, device=device)], 1)
                    logits = network(input_ids=token[:, None], attention_mask=mask, position_ids=following[:, None],
                                     past_key_values=cache, use_cache=True).logits[:, -1].float()
                    following = following + 1
                del cache, logits
                for k, i in enumerate(chunk):
                    out[i] = {"response_ids": responses[k], "finished": finished[k]}
                    if self.track_entropy:   # summed over the response's tokens (pooled again by the track reuse)
                        out[i]["entropy_sum"] = row_entropy[i]
            except torch.cuda.OutOfMemoryError:
                if batch_seqs == 1:
                    raise
                entropy_sum, entropy_tokens = kept[0], kept[1]
                for i, v in zip(chunk, kept[2]):
                    row_entropy[i] = v
                cache = logits = None
                torch.cuda.empty_cache()
                batch_seqs = max(1, batch_seqs // 2)
                print(f"AR sampling: CUDA out of memory, batch {len(chunk)} -> {batch_seqs}, same rows again", flush=True)
                continue
            if self.on_batch is not None:
                self.on_batch(start + len(chunk), len(order))
            start += len(chunk)
        self.last_entropy = entropy_sum / entropy_tokens if entropy_tokens else None
        return out

    # ------------------------------------------------------------ log-probabilities
    def token_logprobs(self, pairs, *, micro_batch=8):
        """Per-token log-probabilities of each response given its prompt: [tensor[len(response)]] (with gradients
        when grad is enabled). pairs = [(prompt_ids, response_ids)]; right-padded micro-batches."""
        return self._token_values(pairs, micro_batch, _logp_chunk)

    def token_gem_losses(self, pairs, *, beta, h="logsigmoid", micro_batch=8):
        """Per-token GEM losses (train.gem_token_loss) of each response given its prompt; same layout as
        token_logprobs."""
        from .train import gem_token_loss

        def chunk(hidden, weight, bias, targets):
            return gem_token_loss(F.linear(hidden, weight, bias).float(), targets, beta=beta, h=h)
        return self._token_values(pairs, micro_batch, chunk)

    @torch.no_grad()
    def choice_logits(self, prompts, token_ids, *, micro_batch=8):
        """Next-token logits restricted to `token_ids` after each prompt: tensor [len(prompts), len(token_ids)]
        (left-padded micro-batches; the judge)."""
        return _inference_batch(self.model, lambda n: self._choice_logits(prompts, token_ids, n), micro_batch)

    def _choice_logits(self, prompts, token_ids, micro_batch):
        base = getattr(self.model, self.model.base_model_prefix)
        head = self.model.get_output_embeddings()
        rows = []
        cols = torch.tensor(list(token_ids), device=self.device)
        for s in range(0, len(prompts), micro_batch):
            part = prompts[s:s + micro_batch]
            width = max(map(len, part))
            ids = torch.tensor([[self.pad_id] * (width - len(p)) + list(p) for p in part], device=self.device)
            mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in part], device=self.device)
            position = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)
            hidden = base(input_ids=ids, attention_mask=mask, position_ids=position, use_cache=False).last_hidden_state
            last = hidden[:, -1]
            weight = head.weight[cols.to(head.weight.device)]
            bias = head.bias[cols.to(head.weight.device)] if head.bias is not None else None
            # float32 for the few columns: in bf16 logits near 30 are quantized to 0.125, so "A" and "B" often tied
            # (real-weight smoke with Qwen3), and a tie counts as "same"
            rows.append(F.linear(last.float(), weight.float(), bias.float() if bias is not None else None).cpu())
        return torch.cat(rows) if rows else torch.zeros(0, len(token_ids))

    def _token_values(self, pairs, micro_batch, fn):
        """Values per pair in input order; micro-batches are formed in length order (each is right-padded to its
        longest sequence, so mixed lengths waste most of the compute) and the results put back."""
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        ordered = [pairs[i] for i in order]
        values = _inference_batch(self.model, lambda n: self._token_values_ordered(ordered, n, fn), micro_batch)
        out = [None] * len(pairs)
        for i, v in zip(order, values):
            out[i] = v
        return out

    def _token_values_ordered(self, pairs, micro_batch, fn):
        out = []
        base = getattr(self.model, self.model.base_model_prefix)
        head = self.model.get_output_embeddings()
        for s in range(0, len(pairs), micro_batch):
            part = pairs[s:s + micro_batch]
            seqs = [list(p) + list(r) for p, r in part]
            width = max(map(len, seqs))
            ids = torch.tensor([q + [self.pad_id] * (width - len(q)) for q in seqs], device=self.device)
            mask = torch.tensor([[1] * len(q) + [0] * (width - len(q)) for q in seqs], device=self.device)
            hidden = base(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            rows, cols, targets = [], [], []
            for b, (p, r) in enumerate(part):
                rows += [b] * len(r)
                cols += list(range(len(p) - 1, len(p) - 1 + len(r)))
                targets += list(r)
            rows = torch.tensor(rows, device=hidden.device)
            cols = torch.tensor(cols, device=hidden.device)
            targets = torch.tensor(targets, device=hidden.device)
            h = hidden[rows, cols]
            parts = []
            for c in range(0, h.shape[0], self.chunk):
                if torch.is_grad_enabled():
                    parts.append(checkpoint(fn, h[c:c + self.chunk], head.weight, head.bias,
                                            targets[c:c + self.chunk], use_reentrant=False))
                else:
                    parts.append(fn(h[c:c + self.chunk], head.weight, head.bias, targets[c:c + self.chunk]))
            logp = torch.cat(parts) if parts else h.new_zeros(0)
            out += list(torch.split(logp, [len(r) for _, r in part]))
        return out


def _logp_chunk(h, weight, bias, tokens):
    logp = F.linear(h, weight, bias).float().log_softmax(-1)
    return logp.gather(1, tokens[:, None]).squeeze(1)


def draw_tokens(logits, generators, temperature, top_p):
    """Gumbel-max draw per row with its own generator; temperature 0 = greedy."""
    if temperature <= 0:
        return logits.argmax(-1)
    logp = (logits / temperature).log_softmax(-1)
    if top_p is not None and top_p < 1:
        sorted_logp, index = logp.sort(-1, descending=True)
        cum = sorted_logp.exp().cumsum(-1)
        drop = cum - sorted_logp.exp() > top_p        # keep the smallest prefix whose mass reaches top_p
        sorted_logp = sorted_logp.masked_fill(drop, -float("inf"))
        logp = torch.full_like(logp, -float("inf")).scatter(-1, index, sorted_logp)
    noise = torch.stack([torch.rand(logits.shape[-1], generator=g, device=logits.device) for g in generators])
    gumbel = -torch.log((-torch.log(noise.clamp_min(1e-20))).clamp_min(1e-20))   # -log(-log u); the inner minus
    # must be applied before the clamp (it was applied after, which made every Gumbel value NaN and every draw token 0)
    return (logp + gumbel).argmax(-1)


def kv_batch_cap(network, device, tokens, batch_seqs, *, share=0.6):
    """Largest batch <= batch_seqs whose KV cache for `tokens` positions fits in `share` of the free memory."""
    if device.type != "cuda":
        return batch_seqs
    c = network.config
    layers = getattr(c, "num_hidden_layers", 0)
    heads = getattr(c, "num_key_value_heads", None) or getattr(c, "num_attention_heads", 0)
    dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    per_seq = 2 * layers * heads * dim * 2 * tokens
    if per_seq <= 0:
        return batch_seqs
    free, _ = torch.cuda.mem_get_info(device)
    return max(1, min(batch_seqs, int(share * free / per_seq)))


def dream_rows_cap(config, total_bytes, weight_bytes, width, max_new, batch_seqs, *, elem=2, share=0.9,
                   fixed_bytes=8 * 2 ** 30):
    """Rows of one diffusion_generate call that fit: every denoising step Dream computes logits over the whole
    sequence ([B, width + max_new, vocab], model dtype) and copies them for the shift (torch.cat of the logits), so
    two full copies are alive at once, plus the masked-position copy ([B * max_new, vocab]), the [B, 1, L, L]
    attention mask and the activations. Batch 64 with a 1,100-token prompt needed more than 80 GB. `total_bytes` is
    the GPU's total memory, not its free memory, so the chunking (and with it the batch seeds) is the same on every
    run on that GPU type; `fixed_bytes` covers the float64 sampling chunks (dream_compat) and the allocator."""
    length = width + max_new
    vocab = int(getattr(config, "vocab_size", 0) or 0)
    hidden = int(getattr(config, "hidden_size", 0) or 0)
    per_row = (2 * length + max_new) * vocab * elem + 16 * length * hidden * elem + 4 * length * length
    budget = share * total_bytes - weight_bytes - fixed_bytes
    if per_row <= 0:
        return batch_seqs
    return max(1, min(batch_seqs, int(budget // per_row)))


class DreamRuntime(Base):
    """Dream (masked diffusion LM, trust_remote_code) with a LoRA adapter, for generator SFT and generation."""

    def __init__(self, name, settings, *, lora_cfg, adapter_seed, revision=None, gpus=1, task=None):
        from transformers import AutoTokenizer
        from . import dream_compat
        self._common(settings, gpus)
        self.name, self.task, self.chat = name, task, True
        cls, config = dream_compat.model_class(name, revision=revision, local_files_only=self.local)
        self.tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=self.local, revision=revision,
                                                       trust_remote_code=True)
        kw = self._load_kwargs()
        self.model = cls.from_pretrained(name, revision=revision, **kw)
        dream_compat.fix_rotary(self.model)   # transformers 5.x leaves the rotary buffer uninitialised (dream_compat)
        self.model.config.use_cache = False   # Dream builds a KV cache every denoising step otherwise (unused)
        self._place(self.model)
        self._adapter(self.model, lora_cfg, adapter_seed, settings.get("gradient_checkpointing", True))
        self._stops(self.tokenizer, True)
        self.mask_id = int(self.model.config.mask_token_id)
        self.chunk_sizes = []   # rows per diffusion_generate call, in order (negative: split after out of memory)

    def render(self, problem, earlier=None, strategy=None):
        from .prompts import generator_messages
        text = self.tokenizer.apply_chat_template(generator_messages(problem, self.task, earlier, strategy), tokenize=False,
                                                  add_generation_prompt=True)
        return self.encode(text)

    def hidden(self, x, attention, position_ids):
        return self.model.model(input_ids=x, attention_mask=attention, position_ids=position_ids,
                                use_cache=False).last_hidden_state

    def batch(self, items, gen_length):
        """items = [(prompt_ids, target_ids)] -> (input_ids, response_mask, attention, positions): prompts left-padded
        to one width, each target filled with EOS to gen_length."""
        width = max(len(p) for p, _ in items)
        rows, resp, att = [], [], []
        for p, r in items:
            if len(r) > gen_length:
                raise ValueError("target longer than the generation length")
            fill = list(r) + [self.fill_id] * (gen_length - len(r))
            rows.append([self.pad_id] * (width - len(p)) + list(p) + fill)
            resp.append([0] * width + [1] * gen_length)
            att.append([0] * (width - len(p)) + [1] * (len(p) + gen_length))
        ids = torch.tensor(rows, device=self.device)
        response = torch.tensor(resp, device=self.device).bool()
        from .diffusion import bidirectional_mask
        attention, positions = bidirectional_mask(torch.tensor(att, device=self.device))
        return ids, response, attention, positions

    @torch.no_grad()
    def sample(self, prompts, seeds, *, max_new, steps, temperature, top_p, alg, alg_temp, batch_seqs=32,
               suffixes=None, early_steps=0, early_temperature=None, early_order=None, early_start=0):
        """Responses of length max_new decoded in `steps` steps; [{"response_ids", "finished"}] in input order.
        seeds: one per prompt; the batch seed is the first member's seed. suffixes: per prompt the token ids fixed at
        the end of the generation region (answer-conditioned infilling), or None; such a response is
        {"response_ids": body up to its first end token + suffix, "body_ids", "finished": True}. Rows are taken in
        prompt-length order and a call holds at most batch_seqs rows, fewer when long prompts would not fit in GPU
        memory (dream_rows_cap); the rows per call are appended to self.chunk_sizes.
        Early phase (sft-diffusion-v0.4, docs/DESIGN-v0.4.md): in the first early_steps denoising steps the token
        draw uses early_temperature instead of temperature (the logits are scaled by temperature / early_temperature
        before Dream divides them by temperature, so top-p and the confidence see the early temperature), and with
        early_order "random" the positions committed in those steps are chosen at random (the confidence of every
        masked position is replaced by the log of a float64 uniform draw; dream_compat.STEP). Later steps are
        Dream's own. early_start > 0 (sft-diffusion-v0.7, docs/DESIGN-v0.7-noise-placement-2026-12-17.md): the changed
        steps are early_start .. early_start + early_steps - 1 instead of the first ones."""
        settings = {"max_new_tokens": int(max_new), "steps": int(steps), "temperature": float(temperature),
                    "top_p": top_p, "alg": alg, "alg_temp": alg_temp}
        early_steps = int(early_steps or 0)
        if early_order not in (None, "random"):
            raise ValueError(f"early_order must be None or 'random', not {early_order!r}")
        if early_steps and early_temperature is not None and float(temperature) <= 0:
            raise ValueError("an early temperature needs a base temperature > 0")
        self._early = {"steps": early_steps, "temperature": early_temperature, "order": early_order,
                       "base": float(temperature)} if early_steps else None
        if self._early and int(early_start or 0):   # the key exists only for a shifted window: every earlier
            self._early["start"] = int(early_start)   # setting keeps its record (and its saved batches, resume.py)
        out = [None] * len(prompts)
        self.model.eval()
        groups = [list(range(len(prompts)))]
        if suffixes is not None:
            if suffixes and max(map(len, suffixes)) >= max_new:
                raise ValueError("infill suffix does not fit in the generation length")
            # Dream's sampler unmasks mask_index.sum() / batch positions per step (a batch average). Rows with
            # different suffix lengths have different numbers of masks: the shorter rows would run out and re-mask
            # prompt / pad positions, the longer ones keep [MASK] (or NaN with alg_temp > 0). So every
            # diffusion_generate call holds rows of one suffix length.
            by = {}
            for i in range(len(prompts)):
                by.setdefault(len(suffixes[i]), []).append(i)
            groups = list(by.values())
        chunks = []
        for g in groups:
            # by prompt length (stable: a problem's samples stay together), so one long prompt does not widen a
            # whole chunk of short ones, then capped by the memory one call needs at that width (dream_rows_cap)
            g = sorted(g, key=lambda i: len(prompts[i]))
            s = 0
            while s < len(g):
                size = min(batch_seqs, len(g) - s)
                while size > 1:   # the widest row of the candidate chunk is its last (sorted)
                    cap = self.rows_cap(len(prompts[g[s + size - 1]]), max_new, size)
                    if cap >= size:
                        break
                    size = cap
                chunks.append(g[s:s + size])
                s += size
        finished_rows = 0
        while chunks:
            index = chunks.pop(0)
            try:
                self._sample_chunk(index, prompts, seeds, suffixes, settings, max_new, out)
            except torch.OutOfMemoryError:
                if len(index) == 1:
                    raise
                # a safety net past the cap: the same rows in two halves (each seeded from its first member)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                half = len(index) // 2
                chunks[:0] = [index[:half], index[half:]]
                self.chunk_sizes.append(-len(index))   # recorded: a chunk that ran out of memory and was split
                continue
            self.chunk_sizes.append(len(index))
            finished_rows += len(index)
            if self.on_batch is not None:
                self.on_batch(finished_rows, len(prompts))
        return out

    def rows_cap(self, width, max_new, batch_seqs):
        if self.device.type != "cuda":
            return batch_seqs
        total = torch.cuda.get_device_properties(self.device).total_memory
        weights = sum(p.numel() * p.element_size() for p in self.model.parameters() if p.device == self.device)
        return dream_rows_cap(self.model.config, total, weights, width, max_new, batch_seqs,
                              elem=torch.finfo(self.dtype).bits // 8)

    def _sample_chunk(self, index, prompts, seeds, suffixes, settings, max_new, out):
        from . import dream_compat
        rows = [prompts[i] for i in index]
        width = max(map(len, rows))
        ids = torch.tensor([[self.pad_id] * (width - len(p)) + list(p) for p in rows], device=self.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in rows], device=self.device)
        torch.manual_seed(int(seeds[index[0]]) % (2 ** 63))
        config = dream_compat.generation_config(self.model, **settings)
        hook = {}
        early = getattr(self, "_early", None)
        if early:
            from .dream_compat import STEP

            def early_logits(step, x, logits, early=early):
                first = early.get("start", 0)
                inside = step is not None and first <= step < first + early["steps"]
                STEP["random_order"] = bool(inside and early["order"] == "random")
                if inside and early["temperature"] is not None:
                    logits = logits * (early["base"] / float(early["temperature"]))
                return logits
            hook["generation_logits_hook_func"] = early_logits
        if suffixes is not None:
            tails = [list(suffixes[i]) for i in index]

            def place(step, x, logits, tails=tails, width=width):
                if step is None:
                    for k, tail in enumerate(tails):
                        if tail:
                            x[k, width + max_new - len(tail):width + max_new] = torch.tensor(tail, device=x.device)
                    left = (x[:, width:] == self.mask_id).sum(1)
                    if bool((left != left[0]).any()):
                        raise RuntimeError(f"infilling rows of one call hold different numbers of masks: "
                                           f"{left.tolist()}")
                return x
            hook["generation_tokens_hook_func"] = place
        try:
            result = self.model.diffusion_generate(ids, generation_config=config, attention_mask=mask, **hook)
        finally:
            if early:
                from .dream_compat import STEP
                STEP["random_order"] = False
        sequences = result.sequences if hasattr(result, "sequences") else result
        for k, i in enumerate(index):
            gen = sequences[k, width:].tolist()
            if suffixes is not None:
                tail = list(suffixes[i])
                body = infill_body(gen[:max_new - len(tail)], self.stop_ids, {self.fill_id, self.pad_id},
                                   mask_id=self.mask_id)
                out[i] = {"response_ids": body + tail, "body_ids": body, "finished": True}
                continue
            cut, finished = self.cut(gen)
            out[i] = {"response_ids": cut, "finished": finished}


def infill_body(span, stop_ids, drop_ids=(), *, mask_id=None):
    """Body tokens of an answer-conditioned infilling sample: the body region up to (not including) its first end
    token (EOS / <|im_end|>); `drop_ids` (pad) before it are dropped. Text after a mid-body end token is not
    joined to the text before it (fragments would merge into one solution). A `mask_id` left in the body means the
    sampler did not finish: an error, not a silently shortened body."""
    stops, drop = set(stop_ids), set(drop_ids) - set(stop_ids)
    body = []
    for t in span:
        if t in stops:
            break
        if mask_id is not None and t == mask_id:
            raise RuntimeError("[MASK] left in an infilling body (the sampler did not unmask every position)")
        if t not in drop:
            body.append(t)
    return body


@contextmanager
def no_adapter(runtime):
    lora.set_enabled(runtime.model, False)
    try:
        yield runtime.model
    finally:
        lora.set_enabled(runtime.model, True)


def load(kind, name, settings, *, lora_cfg, adapter_seed, revision=None, gpus=1, chat=False, task=None):
    """kind: "diffusion" (Dream) or "ar"; lora_cfg None = no adapter (the judge)."""
    if kind == "diffusion":
        return DreamRuntime(name, settings, lora_cfg=lora_cfg, adapter_seed=adapter_seed, revision=revision, gpus=gpus,
                            task=task)
    return ARRuntime(name, settings, lora_cfg=lora_cfg, adapter_seed=adapter_seed, revision=revision, gpus=gpus,
                     chat=chat, task=task)


def merged_copy(runtime, out_dir):
    """Save the model with the LoRA update merged into the weights (for vLLM), in float32: a bf16 merge would round
    away most of a small update (lora.FrozenLoRA). The runtime's model is moved to the CPU first (no second GPU
    copy). Returns the directory."""
    import copy
    out_dir = Path(out_dir)
    runtime.model.to("cpu")
    model = copy.deepcopy(runtime.model).float()
    for name, module in list(model.named_modules()):
        if isinstance(module, lora.LoRALinear):
            with torch.no_grad():
                delta = (module.lora_B.float() @ module.lora_A.float()) * module.scale
                module.base.weight.add_(delta)
            parent_name, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent_name), child, module.base)
    model.config.torch_dtype = torch.float32
    model.save_pretrained(out_dir)
    runtime.tokenizer.save_pretrained(out_dir)
    return out_dir
