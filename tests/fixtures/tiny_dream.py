"""A tiny masked-diffusion LM with the interface sdrl uses from Dream (loaded with trust_remote_code in the tests):
model.model(input_ids, attention_mask, position_ids, use_cache) -> .last_hidden_state (bidirectional attention,
bool [B, 1, L, L] mask or None), lm_head, the AR shift (hidden at i-1 predicts token i), generation_config with
mask_token_id, and diffusion_generate(inputs, generation_config=..., attention_mask=...) -> .sequences.
Written for the tests; not Dream's code (Dream's own files are checked separately, see sdrl/dream_compat.py)."""
import copy
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig, PreTrainedModel


class TinyDreamConfig(PretrainedConfig):
    model_type = "tinydream"

    def __init__(self, vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                 max_position_embeddings=256, mask_token_id=3, **kwargs):
        self.vocab_size, self.hidden_size = vocab_size, hidden_size
        self.num_hidden_layers, self.num_attention_heads = num_hidden_layers, num_attention_heads
        self.max_position_embeddings, self.mask_token_id = max_position_embeddings, mask_token_id
        super().__init__(**kwargs)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c.hidden_size
        self.heads = c.num_attention_heads
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(h, h) for _ in range(4))
        self.gate_proj, self.up_proj, self.down_proj = nn.Linear(h, 2 * h), nn.Linear(h, 2 * h), nn.Linear(2 * h, h)
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)

    def forward(self, x, mask):
        b, l, h = x.shape
        y = self.n1(x)
        q, k, v = (p(y).view(b, l, self.heads, -1).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask if isinstance(mask, torch.Tensor) else None)
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, l, h))
        y = self.n2(x)
        return x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))


class TinyDreamBase(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.embed_positions = nn.Embedding(c.max_position_embeddings, c.hidden_size)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, use_cache=None, **kwargs):
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None].expand_as(input_ids)
        x = self.embed_tokens(input_ids) + self.embed_positions(position_ids)
        for layer in self.layers:
            x = layer(x, attention_mask)
        return SimpleNamespace(last_hidden_state=x)


class TinyDreamModel(PreTrainedModel):
    config_class = TinyDreamConfig
    base_model_prefix = "model"
    _tied_weights_keys = {}

    def __init__(self, config):
        super().__init__(config)
        self.model = TinyDreamBase(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.generation_config = SimpleNamespace(mask_token_id=None)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))

    @torch.no_grad()
    def diffusion_generate(self, inputs, generation_config=None, attention_mask=None, **kwargs):
        g = generation_config
        mask_id = g.mask_token_id
        b, width = inputs.shape
        x = F.pad(inputs, (0, g.max_new_tokens), value=mask_id)
        hook = kwargs.get("generation_tokens_hook_func")
        if hook is not None:   # Dream calls it once before the first step (answer-conditioned infilling uses it)
            x = hook(None, x, None)
        full, pos = None, None
        if attention_mask is not None and bool((attention_mask == 0).any()):
            am = F.pad(attention_mask, (0, g.max_new_tokens), value=1)
            pos = (am.long().cumsum(-1) - 1).masked_fill(am == 0, 1)
            full = torch.logical_and(am.bool()[:, None, None, :], am.bool()[:, None, :, None])
        for i in range(g.steps):
            masked = x == mask_id
            left = int(masked.sum(1).max())
            if left == 0:
                break
            logits = self(x, full, pos).logits
            logits = torch.cat([logits[:, :1], logits[:, :-1]], 1).float()
            logits_hook = kwargs.get("generation_logits_hook_func")
            if logits_hook is not None:   # as Dream: per step, before the draw (the v0.4 early phase uses it)
                logits = logits_hook(i, x, logits)
            logits[..., mask_id] = -float("inf")
            probs = F.softmax(logits / max(g.temperature, 1e-5), -1)
            draw = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(b, -1)
            conf = probs.gather(-1, draw[..., None]).squeeze(-1).masked_fill(~masked, -1.)
            n = -(-left // (g.steps - i))
            top = conf.topk(n, -1).indices
            keep = masked.gather(1, top)
            x.scatter_(1, top, torch.where(keep, draw.gather(1, top), x.gather(1, top)))
            if hook is not None:   # as Dream: also after every step (left-to-right decoding of v0.5 uses it)
                x = hook(i, x, logits)
        return SimpleNamespace(sequences=x)
