"""Masked-diffusion SFT loss for the diffusion generator (implemented here; LLaDA / Dream training objective).

For one sequence  x = prompt + response, where response = solution + end token, filled with the EOS token up to
the generation length L (Dream decodes a fixed length and pads the rest with EOS, so the fill is trained as part of
the response, as in LLaDA SFT):
  t ~ U(eps, 1)                       one masking level per sequence (eps = 1e-3)
  m_i ~ Bernoulli(t)                  for every response position i (prompt positions are never masked); when no
                                      position is drawn, the position with the smallest draw is masked
  x_t = x with masked positions replaced by the mask token
  loss(x) = (1 / L) * sum_{i masked} -log p_theta(x_i | x_t) / t
The model is bidirectional. Dream keeps the AR shift of its initialization: the logits at position i-1 predict the
token at position i (generation_utils: logits = cat(logits[:, :1], logits[:, :-1])), so the hidden state at i-1 is
used for a masked position i. A batch averages loss(x) over its sequences. The draws come from a generator seeded
per (run seed, update, example), so a resumed run draws the same masks.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

EPS = 1e-3


def draw_masks(response_mask, generator, eps=EPS):
    """(t [B], masked [B, L] bool) for a batch; masked only inside response_mask, at least one per sequence."""
    b, length = response_mask.shape
    u = torch.rand(b, generator=generator)
    t = eps + (1 - eps) * u
    draws = torch.rand(b, length, generator=generator)
    draws = draws.masked_fill(~response_mask.cpu(), 2.)
    masked = draws < t[:, None]
    none = ~masked.any(1)
    if none.any():
        first = draws.argmin(1)
        masked[none, first[none]] = True
    return t.to(response_mask.device), masked.to(response_mask.device)


def _ce_chunk(h, weight, bias, targets):
    logits = F.linear(h, weight, bias).float()
    return F.cross_entropy(logits, targets, reduction="none")


def mdm_loss(hidden_fn, head, input_ids, response_mask, t, masked, mask_id, *, attention=None, position_ids=None,
             chunk=1024, shift=True):
    """Per-sequence loss [B] (carries gradients) and a record. hidden_fn(x, attention, position_ids) -> [B, L, H];
    head = the output Linear (weight, bias)."""
    if (masked & ~response_mask).any():
        raise ValueError("a prompt position is masked")
    x = input_ids.masked_fill(masked, mask_id)
    hidden = hidden_fn(x, attention, position_ids)
    rows, cols = masked.nonzero(as_tuple=True)
    source = cols - 1 if shift else cols
    if (source < 0).any():
        raise ValueError("a masked position has no preceding position (empty prompt)")
    h = hidden[rows, source]
    targets = input_ids[rows, cols]
    weight, bias = head.weight, head.bias
    parts = []
    for s in range(0, h.shape[0], chunk):
        if torch.is_grad_enabled():
            parts.append(checkpoint(_ce_chunk, h[s:s + chunk], weight, bias, targets[s:s + chunk], use_reentrant=False))
        else:
            parts.append(_ce_chunk(h[s:s + chunk], weight, bias, targets[s:s + chunk]))
    ce = torch.cat(parts) if parts else h.new_zeros(0)
    weighted = ce / t[rows].to(ce)
    lengths = response_mask.sum(1).to(ce)
    per_seq = torch.zeros(input_ids.shape[0], device=ce.device, dtype=ce.dtype).index_add(0, rows, weighted) / lengths
    record = {"masked": int(masked.sum()), "masked_share": float(masked.sum() / response_mask.sum()),
              "ce_mean": float(ce.detach().mean()) if ce.numel() else None, "t": [float(v) for v in t]}
    return per_seq, record


def bidirectional_mask(attention_mask):
    """[B, L] 0/1 padding mask -> Dream's [B, 1, L, L] bool mask and position ids (generation_utils._sample);
    (None, None) without padding (Dream then attends to everything)."""
    if attention_mask is None or bool(attention_mask.all()):
        return None, None
    positions = attention_mask.long().cumsum(-1) - 1
    positions.masked_fill_(attention_mask == 0, 1)
    full = torch.logical_and(attention_mask.bool().unsqueeze(1).unsqueeze(-2),
                             attention_mask.bool().unsqueeze(1).unsqueeze(-1))
    return full, positions
