"""A stand-in for nvidia/Nemotron-Labs-Diffusion-8B in CPU tests: an object with the two sampling functions of the
model's remote code (the argument names, defaults and return shape read at revision 16c67f05, see
src/sdrl/nemotron.py) and its habits that the wrapper has to handle:
  - no seed argument: rows are drawn from the global torch generator;
  - ar_generate goes on after a row's end token (the rest of the row is other text);
  - generate asserts max_new_tokens % block_length == 0, leaves mask tokens after the end token, and can leave one
    before it;
  - a response can run to the length cap without an end token, or lack the answer marker.
The text it writes is scripted from the question of the tiny data set ("Tom has a apples and buys b more"), so that
the pilot rules have something to measure:
  world "adds"  the AR mode never solves the problems with index % 3 == 0 and writes two approaches; the diffusion
                mode solves those problems too and writes approaches the AR mode does not (two on even problems, one
                on odd ones; threshold 0.7: half its samples wrong)
  world "same"  the diffusion mode writes what the AR mode writes
A prompt that shows earlier solutions (AP) gets the two other approaches from the AR mode."""
from __future__ import annotations

import re
import types

import torch

FORMS = ("Start with {a}. Add {b}: {a} + {b} = {g}.\n#### {g}",
         "Take away {b} from {g}: {g} - {b} = {a}, so it is {g}.\n#### {g}",
         "Twice nothing: {b} * 1 + {a} = {g}\n#### {g}",
         "We need the sum {a} plus {b}, which is {g}.\n#### {g}")


OPENINGS = ("", "Again. ", "So. ")     # the same approach in other words: distinct texts, one group


def variant(a, b, k, gold=None, opening=0):
    return OPENINGS[opening % len(OPENINGS)] + FORMS[k % len(FORMS)].format(a=a, b=b, g=a + b if gold is None else gold)


class FakeNemotron:
    def __init__(self, tokenizer, world="adds", messy=True):
        self.tok = tokenizer
        self.world = world
        self.messy = messy
        self.mask_token_id = tokenizer.mask_token_id
        self.config = types.SimpleNamespace(eos_token_id=tokenizer.eos_token_id, mask_token_id=tokenizer.mask_token_id)
        self.seen = []           # (mode, rows, arguments) of every call

    # ---- the script
    def _text(self, mode, prompt, temperature, threshold=None):
        """(text, kind) with kind "ok" | "cap" (no end token) | "mask" (a mask before the end token)."""
        plain = prompt.replace(" ", "")
        m = re.search(r"has(\d+)applesandbuys(\d+)more", plain)
        if not m:
            return "I do not know.", "ok"
        a, b = int(m.group(1)), int(m.group(2))
        idx = a - 2
        r = int(torch.randint(0, 1 << 30, (1,)))
        hard = idx % 3 == 0
        shown = "Earliersolution" in plain
        if self.messy and r % 13 == 5:
            return "Let me think about " + "this " * 30, "cap"
        if self.messy and r % 17 == 3:
            return f"The answer is {a + b}.", "ok"                      # no answer marker
        diffusion = mode == "diffusion" and self.world == "adds"
        if not diffusion:
            if hard and not shown:
                return variant(a, b, r % 2, gold=a + b + 1), "ok"        # wrong answer, well-formed
            if shown:
                return variant(a, b, 2 + r % 2), "ok"
            return variant(a, b, (r % 2) if temperature >= 1.0 else 0), "ok"
        if threshold is not None and threshold < 0.8 and r % 2:
            return variant(a, b, 2, gold=a + b + 2), "ok"
        if self.messy and r % 19 == 7:
            return variant(a, b, 2), "mask"
        if hard:
            return variant(a, b, 2), "ok"
        # two approaches the AR mode does not write on even problems, one of them (and one shared) on odd ones
        return variant(a, b, (2, 0)[(r // 2) % 2] if idx % 2 else 2 + (r // 2) % 2), "ok"

    def _row(self, mode, prompt_ids, max_new, eos, temperature, threshold=None):
        text, kind = self._text(mode, self.tok.decode(prompt_ids), temperature, threshold)
        if kind == "ok" and "####" in text:
            text = OPENINGS[int(torch.randint(0, len(OPENINGS), (1,)))] + text
        ids = self.tok.encode(text, add_special_tokens=False)
        if kind == "mask" and len(ids) > 4:
            ids[3] = self.mask_token_id
        body = ids[:max_new] if kind == "cap" or len(ids) >= max_new else ids + [eos]
        fill = self.mask_token_id if mode == "diffusion" else self.tok.encode("z", add_special_tokens=False)[0]
        return body + [fill] * (max_new - len(body))

    # ---- the two functions (signatures of the remote code)
    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens, block_length, threshold=None, causal_context=True, temperature=0.0,
                 eos_token_id=None, max_thinking_tokens=None, end_think_token_id=None):
        assert max_new_tokens % block_length == 0
        eos = self.config.eos_token_id if eos_token_id is None else eos_token_id
        self.seen.append(("diffusion", prompt_ids.shape[0], {"block_length": block_length, "threshold": threshold,
                                                             "temperature": temperature}))
        rows = [self._row("diffusion", r, max_new_tokens, eos, temperature, threshold) for r in prompt_ids.tolist()]
        out = torch.cat([prompt_ids, torch.tensor(rows, dtype=prompt_ids.dtype)], dim=1)
        return out, max_new_tokens // block_length * 3

    @torch.no_grad()
    def ar_generate(self, prompt_ids, max_new_tokens=128, temperature=0.0, eos_token_id=None,
                    max_thinking_tokens=None, end_think_token_id=None):
        eos = self.config.eos_token_id if eos_token_id is None else eos_token_id
        self.seen.append(("ar", prompt_ids.shape[0], {"temperature": temperature}))
        rows = [self._row("ar", r, max_new_tokens, eos, temperature) for r in prompt_ids.tolist()]
        out = torch.cat([prompt_ids, torch.tensor(rows, dtype=prompt_ids.dtype)], dim=1)
        return out, max_new_tokens


def make_runtime(tokenizer, world="adds", task="gsm8k", messy=True):
    from sdrl.nemotron import NemotronRuntime
    return NemotronRuntime("fake-nemotron", {"device": "cpu"}, task=task,
                           model=FakeNemotron(tokenizer, world, messy), tokenizer=tokenizer)


def x_engine(runtime):
    """The other AR family in tests: a tiny random model never answers, so its sampling is replaced by scripted
    responses (callable(prompts, seeds) for measure.generate_shard): one approach of its own, one of the AR mode's,
    and one response in four without an end token."""
    def run(prompts, seeds):
        outs = []
        for ids, seed in zip(prompts, seeds):
            m = re.search(r"has(\d+)applesandbuys(\d+)more", runtime.decode(ids).replace(" ", ""))
            a, b = int(m.group(1)), int(m.group(2))
            if seed % 4 == 3:
                outs.append({"response_ids": runtime.encode("Let me think about " + "this " * 5), "finished": False})
            else:
                outs.append({"response_ids": runtime.encode(variant(a, b, (1, 3, 1)[seed % 4])) + [runtime.end_id],
                             "finished": True})
        return outs
    return run
