"""Loading Dream (Dream-org/Dream-v0-Instruct-7B, remote code written for transformers 4.46) under transformers 5.x.

Checked on CPU with Dream's own modeling_dream.py / generation_utils.py (revision 05334cb9) on a tiny config under
transformers 5.14.1 (2026-12-02): without these four changes loading or generation fails; with them a tiny
DreamModel loads, its forward runs and diffusion_generate returns sequences. All four are no-ops on 4.x.
  1. ROPE_INIT_FUNCTIONS has no "default" in 5.x: the plain RoPE inverse frequencies are added under that name
     (1 / theta^(2i/d), attention scaling 1.0, the same formula 4.46 used).
  2. DreamModel._tied_weights_keys is a list; 5.x expects a dict. Dream does not tie (tie_word_embeddings false),
     so it is set to {} (only save/load bookkeeping reads it).
  3. DreamGenerationConfig.validate() does not take the keyword 5.x passes; it is replaced by a no-op (Dream's
     generation settings are set explicitly by sdrl, see generation_config()).
  4. generation_config.json has mask_token_id null and 5.x cannot build Dream's config from the model config, so
     diffusion_generate is always called with an explicit config whose mask_token_id comes from config.json.
Design v0.2.0 adds a fifth change (not a compatibility fix): Dream's module-level sample_tokens is replaced by
float64_sample_tokens, which draws every token in float64 (Zheng et al., ICLR 2025: low-precision categorical
sampling lowers the effective temperature) and processes the masked positions in chunks so the float64 copy of the
logits stays small. Semantics are Dream's: temperature, top-p, top-k, then a categorical draw; confidence = the
drawn token's probability, or the top-1 minus top-2 margin, or the negative entropy. The confidence is computed in
float64 and returned in the logits' dtype (Dream writes it into a tensor of that dtype; index assignment fails on a
dtype mismatch), so only the token draw and the confidence computation are float64.
A sixth change found with the real weights (2026-12-03): transformers 5.x builds the model on the meta device and
loads only the checkpoint's tensors, so the rotary inverse frequencies (a non-persistent buffer Dream computes in
__init__) are left uninitialised (zeros/garbage; the model then emits unrelated words). fix_rotary() recomputes them
after loading; DreamRuntime calls it. A no-op when the buffer is already right (4.x).
"""
from __future__ import annotations

import copy
import sys


_OLD_API = ("rope_config_validation", "RotaryEmbeddingConfigMixin", "standardize_rope_params", "use_return_dict")


def quiet_old_api():
    """Dream's remote code uses names transformers 5.x deprecated (rope_config_validation, use_return_dict, RoPE
    parameters not standardized). They still work; the messages (one per call, per worker) are dropped so the worker
    logs stay readable."""
    import logging
    import warnings
    for word in _OLD_API:
        warnings.filterwarnings("ignore", message=f".*{word}.*")

    class Drop(logging.Filter):
        def filter(self, record):
            try:
                text = record.getMessage()
            except Exception:
                return True
            return not any(word in text for word in _OLD_API)
    for name in ("transformers", "transformers.modeling_rope_utils", "transformers.configuration_utils",
                 "transformers.modeling_utils"):
        logger = logging.getLogger(name)
        if not any(type(f).__name__ == "Drop" for f in logger.filters):
            logger.addFilter(Drop())
        for handler in logger.handlers:
            if not any(type(f).__name__ == "Drop" for f in handler.filters):
                handler.addFilter(Drop())


def patch_rope():
    import torch
    quiet_old_api()
    from transformers import modeling_rope_utils as m
    # Dream's remote configuration code imports rope_config_validation, which transformers 5.x deprecated ("its
    # functionality has been moved to RotaryEmbeddingConfigMixin") and later versions remove; Dream's config is plain
    # default RoPE, so a no-op keeps the import working on every version and silences the message.
    m.rope_config_validation = lambda *args, **kwargs: None
    if "default" in m.ROPE_INIT_FUNCTIONS:
        return False

    def default(config, device=None, seq_len=None, **kwargs):
        base = getattr(config, "rope_theta", None)
        if base is None:
            base = (getattr(config, "rope_parameters", None) or {}).get("rope_theta", 10000.)
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
        return inv, 1.0
    m.ROPE_INIT_FUNCTIONS["default"] = default
    return True


def model_class(path, *, revision=None, local_files_only=True):
    """The remote model class with changes 2 and 3 applied."""
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    patch_rope()
    config = AutoConfig.from_pretrained(path, trust_remote_code=True, revision=revision,
                                        local_files_only=local_files_only)
    ref = config.auto_map["AutoModel"]
    cls = get_class_from_dynamic_module(ref, path, revision=revision, local_files_only=local_files_only)
    if isinstance(getattr(cls, "_tied_weights_keys", None), list):
        cls._tied_weights_keys = {}
    module = sys.modules.get(cls.__module__)
    gen = getattr(module, "DreamGenerationConfig", None)
    if gen is not None and not getattr(gen, "_sdrl_patched", False):
        gen.validate = lambda self, *a, **k: None
        gen._sdrl_patched = True
    for name, mod in list(sys.modules.items()):   # generation_utils is imported by the modeling module
        if mod is not None and name.startswith(cls.__module__.rsplit(".", 1)[0]) and hasattr(mod, "sample_tokens"):
            patch_sampling(mod)
    return cls, config


def _top_p_mask(logits, top_p):
    sorted_logits, index = torch_sort(logits)
    probs = sorted_logits.softmax(-1).cumsum(-1)
    drop = probs > top_p
    drop[..., 1:] = drop[..., :-1].clone()
    drop[..., 0] = False
    mask = drop.scatter(-1, index, drop)
    return logits.masked_fill(mask, float("-inf"))


def torch_sort(x):
    return x.sort(-1, descending=True)


# sft-diffusion-v0.4 early phase (runtime.DreamRuntime.sample): set per denoising step by the logits hook, which Dream
# calls right before sample_tokens in the same step. random_order: the returned confidence is log(u) of a float64
# uniform draw u per position, so the positions committed in this step are a random choice (the drawn tokens are
# unchanged). log keeps the order of u and, unlike u itself, stays distinct near the top after the cast to the
# logits' dtype (bfloat16 has about 256 values in [0.5, 1); ties there would let topk's tie order pick positions).
STEP = {"random_order": False}


def float64_sample_tokens(logits, temperature=0.0, top_p=None, top_k=None, margin_confidence=False, neg_entropy=False,
                          chunk=2048):
    """Dream's sample_tokens with the draw in float64, chunked over positions (see the module docstring)."""
    import torch
    confidences, tokens = [], []
    for s in range(0, logits.shape[0], chunk):
        x = logits[s:s + chunk].double()
        if temperature > 0:
            x = x / temperature
        if top_p is not None and top_p < 1:
            x = _top_p_mask(x, top_p)
        if top_k is not None:
            kth = x.topk(min(int(top_k), x.shape[-1]), -1).values[..., -1:]
            x = x.masked_fill(x < kth, float("-inf"))
        probs = torch.softmax(x, -1)
        if temperature > 0:
            x0 = torch.multinomial(probs, 1).squeeze(-1)
            confidence = probs.gather(-1, x0[:, None]).squeeze(-1)
        else:
            confidence, x0 = probs.max(-1)
        if margin_confidence:
            top2 = probs.topk(2, -1).values
            confidence = top2[:, 0] - top2[:, 1]
        if neg_entropy:
            confidence = (probs * torch.log(probs + 1e-10)).sum(-1)
        if STEP["random_order"]:
            confidence = torch.rand(confidence.shape, dtype=torch.float64, device=confidence.device).log()
        confidences.append(confidence.to(logits.dtype))   # Dream stores it in a tensor of the logits' dtype
        tokens.append(x0)
    if not tokens:
        return logits.new_zeros(0), logits.new_zeros(0, dtype=torch.long)
    return torch.cat(confidences), torch.cat(tokens)


def patch_sampling(module):
    """Replace module.sample_tokens (Dream's generation_utils) with float64_sample_tokens; idempotent."""
    if getattr(module, "_sdrl_float64", False):
        return False
    module._sdrl_original_sample_tokens = module.sample_tokens
    module.sample_tokens = float64_sample_tokens
    module._sdrl_float64 = True
    return True


def fix_rotary(model):
    """Recompute every rotary embedding's inv_freq (and original_inv_freq, attention_scaling) from its config; returns
    the number of modules changed."""
    import torch
    changed = 0
    for module in model.modules():
        init = getattr(module, "rope_init_fn", None)
        old = getattr(module, "inv_freq", None)
        if init is None or not isinstance(old, torch.Tensor):
            continue
        inv, scaling = init(module.config, old.device, **(getattr(module, "rope_kwargs", None) or {}))
        inv = inv.to(device=old.device, dtype=old.dtype)
        if old.shape != inv.shape or not torch.equal(old, inv):
            changed += 1
        module.register_buffer("inv_freq", inv, persistent=False)
        module.original_inv_freq = inv
        module.attention_scaling = scaling
    return changed


def generation_config(model, **settings):
    """A copy of the model's generation config with `settings` and the mask token from config.json."""
    g = copy.deepcopy(model.generation_config)
    for key, value in settings.items():
        setattr(g, key, value)
    g.mask_token_id = model.config.mask_token_id
    g.return_dict_in_generate = True
    g.output_history = False
    return g
