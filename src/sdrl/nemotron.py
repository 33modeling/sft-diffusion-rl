"""nvidia/Nemotron-Labs-Diffusion-8B for sft-diffusion-v1.0: one set of weights sampled in AR mode (the model's
`ar_generate`) and in diffusion mode (the model's `generate`). Used only by src/sdrl/v10.py; nothing of v0.x loads it.

What the model's remote code does (read at revision 16c67f0560b912e93e0cabb6e0c4f5c3086d95fc on 2026-12-22; the facts
are also in docs/DESIGN-v1.0-same-weights-decoding-2026-12-22.md, section 3, E0):
  generate(prompt_ids, max_new_tokens, block_length, threshold=None, causal_context=True, temperature=0.0,
           eos_token_id=None, max_thinking_tokens=None, end_think_token_id=None) -> (ids with the prompt, nfe)
  ar_generate(prompt_ids, max_new_tokens=128, temperature=0.0, eos_token_id=None, max_thinking_tokens=None,
              end_think_token_id=None) -> (ids with the prompt, nfe)
  - both take a temperature; neither takes a seed (the global torch generator), an attention mask (every row of a
    call must have the same prompt length), top-p or top-k;
  - generate asserts max_new_tokens % block_length == 0 and stops denoising the current block for EVERY row of the
    call as soon as one row has its end token with no mask before it: with more than one row per call the other
    rows keep mask tokens inside that block. This module therefore calls generate with one row per call;
  - ar_generate stops early only when every row draws the end token at the same step, so rows go on after their end
    token; a response is cut at its first end token here;
  - the tokens are drawn with torch.multinomial on probabilities in the model's dtype (bfloat16 on GPU).
The thin wrapper of the design (E0 item 2) is therefore: a seed per call (torch.manual_seed), one prompt per call
(AR mode: `rows` copies of it, diffusion mode: one row), the draw in float32 (the probabilities the model computed,
cast before torch.multinomial), the cut at the first end token, and the check that no mask token is left before it.
The model's own functions are called as they are; nothing in them is replaced.

Loading follows the model card (AutoModel.from_pretrained(..., trust_remote_code=True), bfloat16 on GPU,
transformers >= 5.0.0; this repository pins 5.14.1, so no second environment is needed). A model without the two
functions or without their arguments raises Blocked with what is missing (v10.run_check records it).
"""
from __future__ import annotations

from contextlib import contextmanager
import inspect
import time

ADAPTER = "nemotron-adapter-v1"
NEEDS = {"generate": ("prompt_ids", "max_new_tokens", "block_length", "threshold", "temperature", "eos_token_id"),
         "ar_generate": ("prompt_ids", "max_new_tokens", "temperature", "eos_token_id")}
MIN_TRANSFORMERS = (5, 0, 0)


class Blocked(RuntimeError):
    """The generator cannot be used as registered (function or argument missing, library too old). Trying again
    does not help; the message says what is missing."""


def check_api(model):
    """Raise Blocked unless `model` has generate and ar_generate with the arguments this module passes."""
    missing = []
    for name, args in NEEDS.items():
        fn = getattr(model, name, None)
        if not callable(fn):
            missing.append(f"no {name}()")
            continue
        try:
            have = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            continue
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in have.values()):
            continue
        lack = [a for a in args if a not in have]
        if lack:
            missing.append(f"{name}() lacks {', '.join(lack)}")
    if missing:
        raise Blocked(f"{type(model).__name__} cannot be sampled as registered: {'; '.join(missing)}")


def check_library():
    import transformers
    parts = []
    for x in transformers.__version__.split(".")[:3]:
        digits = "".join(ch for ch in x if ch.isdigit())
        parts.append(int(digits or 0))
    if tuple(parts) < MIN_TRANSFORMERS:
        raise Blocked(f"transformers {transformers.__version__} is older than "
                      f"{'.'.join(map(str, MIN_TRANSFORMERS))}, which the model card asks for")
    return transformers.__version__


@contextmanager
def float_draw():
    """torch.multinomial on half or bfloat16 probabilities draws from their float32 copy while the model's own
    sampling runs (same values, a dtype every device supports). Other calls are passed through."""
    import torch
    original = torch.multinomial

    def draw(probs, *args, **kwargs):
        if probs.dtype in (torch.bfloat16, torch.float16):
            probs = probs.float()
        return original(probs, *args, **kwargs)
    torch.multinomial = draw
    try:
        yield
    finally:
        torch.multinomial = original


def call_seed(seeds):
    """One seed for a call from the sample seeds of its rows (the model draws every row from one generator)."""
    from .util import stable_seed
    return stable_seed("nemotron-call", *[int(s) for s in seeds])


class NemotronRuntime:
    """Prompts, the two sampling modes and decoding. model / tokenizer: given by tests (an object with the same
    two function signatures); otherwise loaded from `name` with trust_remote_code."""
    kind = "nemotron"

    def __init__(self, name, settings, *, revision=None, task=None, model=None, tokenizer=None):
        import torch
        self.name, self.task, self.chat = name, task, True
        self.settings = dict(settings)
        device = settings.get("device", "auto")
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                   ("cpu" if device == "auto" else device))
        local = settings.get("local_files_only", True)
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=local, revision=revision,
                                                      trust_remote_code=True)
        self.tokenizer = tokenizer
        if model is None:
            self.transformers = check_library()
            from transformers import AutoModel
            dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
                settings.get("dtype", "bfloat16") if self.device.type == "cuda" else settings.get("cpu_dtype", "float32")]
            model = AutoModel.from_pretrained(name, revision=revision, local_files_only=local, trust_remote_code=True,
                                              dtype=dtype)
            model.to(self.device)
            model.eval()
        check_api(model)
        self.model = model
        cfg = getattr(model, "config", None)
        self.end_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else getattr(cfg, "eos_token_id", None)
        if self.end_id is None:
            raise Blocked("the tokenizer and the model config name no end token")
        self.stop_ids = [int(self.end_id)]
        self.fill_id = self.pad_id = int(self.end_id)
        mask = getattr(model, "mask_token_id", None)
        mask = getattr(cfg, "mask_token_id", None) if mask is None else mask
        if mask is None:
            raise Blocked("the model config names no mask token")
        self.mask_id = int(mask)
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        self.think_end = vocab.get("</think>")
        self.on_batch = None
        self.calls = []          # one record per model call of this process (v10 writes them next to the samples)

    # ------------------------------------------------------------ prompts and text
    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def chat_ids(self, messages):
        """The model card's own steps: the chat template as text, then the tokenizer on that text."""
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False)
        except TypeError:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer(text)["input_ids"]
        return [int(i) for i in ids]

    def render(self, problem, earlier=None, strategy=None):
        from .prompts import generator_messages
        return self.chat_ids(generator_messages(problem, self.task, earlier, strategy))

    def prompt_ids(self, problem, earlier=None, strategy=None):
        return self.render(problem, earlier, strategy)

    def decode(self, ids):
        drop = set(self.stop_ids) | {self.mask_id}
        size = len(self.tokenizer) if hasattr(self.tokenizer, "__len__") else None
        return self.tokenizer.decode([t for t in ids if t not in drop and (size is None or 0 <= t < size)],
                                     skip_special_tokens=True)

    def cut(self, ids):
        """(ids up to and including the first end token, finished?)"""
        for k, t in enumerate(ids):
            if t in self.stop_ids:
                return list(ids[:k + 1]), True
        return list(ids), False

    def tidy(self, ids):
        """One response row -> ({"response_ids", "finished"}, repairs). Cut at the first end token. A mask token
        before it means the row was not fully denoised: kept as text for inspection, marked unfinished (never
        verified). A closed thinking block is removed (recorded); the source ids are not changed otherwise."""
        ids = [int(t) for t in ids]
        body, finished = self.cut(ids)
        repairs = []
        if self.think_end is not None and self.think_end in body:
            last = len(body) - 1 - body[::-1].index(self.think_end)
            body = body[last + 1:]
            repairs.append("thinking block removed")
        if self.mask_id in body:
            finished = False
            repairs.append("mask token left")
        if not finished and "mask token left" not in repairs:
            repairs.append("no end token")
        return {"response_ids": body, "finished": finished}, repairs

    # ------------------------------------------------------------ the two modes
    def _call(self, mode, prompt, seeds, max_new, **kwargs):
        import torch
        ids = torch.tensor([list(prompt)] * len(seeds), dtype=torch.long, device=self.device)
        seed = call_seed(seeds)
        torch.manual_seed(seed)
        started = time.monotonic()
        with torch.no_grad(), float_draw():
            if mode == "ar":
                out, nfe = self.model.ar_generate(ids, max_new_tokens=int(max_new),
                                                  temperature=float(kwargs["temperature"]), eos_token_id=self.end_id)
            else:
                out, nfe = self.model.generate(ids, max_new_tokens=int(max_new),
                                               block_length=int(kwargs["block_length"]),
                                               threshold=kwargs.get("threshold"),
                                               temperature=float(kwargs["temperature"]), eos_token_id=self.end_id)
        seconds = time.monotonic() - started
        rows = out[:, len(prompt):].tolist()
        if len(rows) != len(seeds):
            raise RuntimeError(f"{mode}: {len(rows)} rows returned for {len(seeds)} asked")
        outs, slips = [], {}
        for r in rows:
            o, repairs = self.tidy(r)
            outs.append(o)
            for x in repairs:
                slips[x] = slips.get(x, 0) + 1
        self.calls.append({"mode": mode, "rows": len(seeds), "seed": seed, "nfe": int(nfe), "seconds": seconds,
                           "tokens": sum(len(o["response_ids"]) for o in outs), "repairs": slips})
        return outs

    def ar(self, prompt, seeds, *, max_new, temperature):
        """len(seeds) responses to one prompt in one ar_generate call."""
        return self._call("ar", prompt, seeds, max_new, temperature=temperature)

    def diffusion(self, prompt, seed, *, max_new, temperature, block_length, threshold):
        """One response to one prompt in one generate call (one row per call: module docstring)."""
        if int(max_new) % int(block_length):
            raise ValueError(f"max_new {max_new} is not a multiple of block_length {block_length}")
        return self._call("diffusion", prompt, [seed], max_new, temperature=temperature, block_length=block_length,
                          threshold=threshold)[0]

    def engine(self, settings, max_new):
        """callable(prompts, seeds) -> outputs in input order, for measure.generate_shard(engine=...). settings:
        {"mode": "ar" | "diffusion", "temperature", "rows" (AR: rows per call), "block_length", "threshold"}.
        AR mode: consecutive rows with the same prompt go into one call of at most `rows` rows."""
        mode = settings["mode"]

        def run(prompts, seeds):
            outs, k, total = [], 0, len(prompts)
            while k < total:
                if mode == "diffusion":
                    outs.append(self.diffusion(prompts[k], seeds[k], max_new=max_new,
                                               temperature=settings["temperature"],
                                               block_length=settings["block_length"],
                                               threshold=settings.get("threshold")))
                    k += 1
                else:
                    end = k + 1
                    while end < total and end - k < int(settings.get("rows", 16)) and list(prompts[end]) == list(prompts[k]):
                        end += 1
                    outs += self.ar(prompts[k], seeds[k:end], max_new=max_new, temperature=settings["temperature"])
                    k = end
                if self.on_batch is not None:
                    self.on_batch(k, total)
            return outs
        return run
