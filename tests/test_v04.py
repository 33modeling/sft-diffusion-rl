"""sft-diffusion-v0.4 (src/sdrl/v04.py, docs/DESIGN-v0.4.md) on the real configs and on Dream's own sampling loop
(tests/fixtures/dream_generation_utils.py, the pinned revision): the queue additions and their isolation, the
settings built on the first pilot decision, the early phase inside Dream's _sample (temperature and random commit
order only in the first steps), the AR early temperature and strategy prompts, the frontier rule with its split, and
the RL plan. The end-to-end run on tiny CPU models is tests/test_e2e_tiny.py::test_v04_frontier_and_rl."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
CPU = {"device": "cpu", "dtype": "float32", "gradient_checkpointing": False}


@pytest.fixture
def ctx(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


def plant(c, tid, value):
    from sdrl.util import write_json
    write_json(c.runs / "sdrl" / tid / "COMPLETE.json", value)


FIRST = {"decision": {"diffusion": {"chosen": "dream-entropy-at0-t1"}, "ar_prime": {"chosen": "ar-different-t1"},
                      "gate": {"passed": True}}}


def test_queue_v04_between_main_and_v03_and_counts(ctx):
    from sdrl.grid import Context, build_queue
    drop = lambda tasks: [t for t in tasks if not t["id"].startswith(("v05/", "v06/", "v07/", "v08/", "v10/", "v12/", "v13/", "v14/"))]   # noqa: E731  (test_v05.py, test_v06.py, test_v07.py)
    q = drop(build_queue(ctx))
    off = Context({**ctx.cfg, "v04": {**ctx.cfg["v04"], "enabled": False}}, root=ROOT)
    off.runs = ctx.runs
    base = drop(build_queue(off))
    v04 = [t for t in q if t["id"].startswith("v04/")]
    assert [t for t in q if not t["id"].startswith("v04/")] == base         # nothing else changes
    first = q.index(v04[0])
    assert q[first:first + len(v04)] == v04                                 # one block
    assert all(not t["id"].startswith("v03/") for t in q[:first]) and q[first + len(v04)].get("id").startswith("v03/")
    assert len(base) - sum(t["id"].startswith("v03/") for t in base) == 3150
    ids = {t["id"] for t in q}
    assert all(d in ids for t in v04 for d in t["deps"])
    gens = [t for t in v04 if t["kind"] == "v04_pilot_gen"]
    judges = [t for t in v04 if t["kind"] == "judge"]
    assert len(gens) == 13 * 8 and len(judges) == 13 and len(v04) == 13 * 8 + 13 + 1
    assert all("pilot/decide" in t["deps"] for t in gens)
    d = next(t for t in v04 if t["id"] == "v04/pilot/decide")
    assert "pilot/final" in d["deps"] and sum(x.startswith("pilot/judge/") for x in d["deps"]) == 25
    hours = sum(t["hours"] * t["gpus"] for t in v04)
    dream = sum(t["hours"] for t in gens if t["params"]["generator"] == "diffusion")
    assert abs(dream - 7 * 200 * 16 * 3.9 / 1000) < 0.01                       # 87.36 GPU-h
    # 87.36 Dream + 2.30 AR early (x3: AR' is the sequential prompt in the estimate) + 0.40 strategy + 13 x 0.25
    # judge + 0.1 decision (docs/DESIGN-v0.4.md table)
    assert abs(hours - 93.42) < 0.01, hours


def test_settings_built_on_the_first_decision(ctx):
    from sdrl.v04 import family_keys, resolve, settings
    keys = [s["key"] for s in settings(ctx.cfg)]
    assert keys == ["dream-early-f0.1-t1.5", "dream-early-f0.1-t2", "dream-early-f0.25-t1.5", "dream-early-f0.25-t2",
                    "dream-early-f0.1-random", "dream-early-f0.25-random", "dream-early-f0.25-t1.5-random",
                    "ar-early-f0.1-t1.5", "ar-early-f0.1-t2", "ar-early-f0.25-t1.5", "ar-early-f0.25-t2",
                    "ar-strategy-t0.6", "ar-strategy-t1"]
    fam = family_keys(ctx.cfg)
    assert len(fam["diffusion"]) == 21 + 7 and len(fam["ar"]) == 4 + 6
    d = resolve(ctx.cfg, "dream-early-f0.25-t1.5-random", FIRST["decision"])
    assert (d["alg"], d["alg_temp"], d["temperature"], d["top_p"]) == ("entropy", 0.0, 1.0, 0.95)
    assert (d["early_fraction"], d["early_temperature"], d["early_order"]) == (0.25, 1.5, "random")
    assert d["base_key"] == "dream-entropy-at0-t1" and "order_note" not in d
    o = resolve(ctx.cfg, "dream-early-f0.1-random", {**FIRST["decision"],
                                                     "diffusion": {"chosen": "dream-origin-at0-t1"}})
    assert o["early_order"] == "random" and "early_temperature" not in o
    assert "order_note" in o                       # origin is random order already: recorded, not hidden
    a = resolve(ctx.cfg, "ar-early-f0.1-t2", FIRST["decision"])
    assert (a["prompt"], a["temperature"], a["early_temperature"], a["window"]) == ("different", 1.0, 2.0, 3)
    s = resolve(ctx.cfg, "ar-strategy-t0.6", FIRST["decision"])
    assert s == {"key": "ar-strategy-t0.6", "generator": "ar", "temperature": 0.6, "top_p": 0.95, "prompt": "strategy"}


def dream_module():
    spec = importlib.util.spec_from_file_location("dream_generation_utils_v04",
                                                  ROOT / "tests" / "fixtures" / "dream_generation_utils.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from sdrl.dream_compat import patch_sampling
    patch_sampling(mod)
    return mod


class Toy(torch.nn.Module):
    """Logits that make position `sure` (of the generation region) far more confident than the others."""
    def __init__(self, vocab, width, length, sure):
        super().__init__()
        self.vocab, self.width, self.length, self.sure = vocab, width, length, sure
        self.device = torch.device("cpu")
        self.seen = []

    def forward(self, x, attention_mask=None, tok_idx=None):
        b, n = x.shape
        logits = torch.zeros(b, n, self.vocab)
        logits[..., 1] = 0.5                           # a mild preference everywhere
        logits[:, self.width + self.sure, 2] = 30.     # Dream shifts by one: this lands on position sure + 1
        return SimpleNamespace(logits=logits)


def run_dream(mod, *, early, steps=8, seed=0):
    """Dream's _sample through runtime.DreamRuntime._sample_chunk's hook (the same code path as the runtime)."""
    from sdrl.runtime import DreamRuntime
    vocab, width, length, mask = 6, 3, 8, 5
    toy = Toy(vocab, width, length, sure=2)
    seen = []

    def generate(ids, generation_config=None, attention_mask=None, **hooks):
        logits_hook = hooks.get("generation_logits_hook_func", lambda s, x, l: l)

        def spy(step, x, logits):
            out = logits_hook(step, x, logits)
            seen.append((step, float(out[0, width + 1, 1] / logits[0, width + 1, 1]), (x == mask).sum().item()))
            return out
        cfg = SimpleNamespace(output_history=False, return_dict_in_generate=True, max_length=width + length,
                              mask_token_id=mask, steps=steps, eps=1e-3, alg="entropy", alg_temp=0.0,
                              temperature=1.0, top_p=None, top_k=None)
        torch.manual_seed(seed)
        result = mod.DreamGenerationMixin._sample(_Bound(toy), ids, None, cfg,
                                                  lambda s, x, l: x, spy)
        rt.sequences = result.sequences.clone()        # the whole decoded row, before the cut at the end token
        return result
    rt = DreamRuntime.__new__(DreamRuntime)
    rt.pad_id, rt.mask_id, rt.device = 0, mask, torch.device("cpu")
    rt.model = SimpleNamespace(diffusion_generate=generate, generation_config=SimpleNamespace())
    rt.model.config = SimpleNamespace(mask_token_id=mask)
    rt._early = early
    rt.stop_ids, rt.fill_id = [4], 0
    out = {}
    import sdrl.dream_compat as dc
    orig = dc.generation_config
    dc.generation_config = lambda model, **s: SimpleNamespace(**s)
    try:
        rt._sample_chunk([0], [[1, 1, 1]], [seed], None, {}, length, out)
    finally:
        dc.generation_config = orig
    return seen, rt


class _Bound:
    """Dream's _sample calls self(x, attention_mask, tok_idx) and reads self.device."""
    def __init__(self, toy):
        self.toy, self.device = toy, toy.device

    def __call__(self, x, attention_mask, tok_idx):
        return self.toy(x, attention_mask, tok_idx)


def test_dream_early_phase_inside_dreams_own_loop():
    from sdrl.dream_compat import STEP
    mod = dream_module()
    seen, _ = run_dream(mod, early={"steps": 3, "temperature": 2.0, "order": None, "base": 1.0})
    assert [s for s, *_ in seen] == list(range(8))
    assert [round(r, 6) for _, r, _ in seen] == [0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]   # T 1 -> 2, steps 0-2
    assert STEP["random_order"] is False
    none, _ = run_dream(mod, early=None)
    assert all(round(r, 6) == 1.0 for _, r, _ in none)


def test_order_temperature_zero_commits_by_confidence_and_leaves_no_mask():
    """alg_temp 0 (the settings dream-<alg>-at0-*, 0% accuracy in the pilot of 2026-12-20) takes Dream's top-k branch:
    no division by the order temperature, one position per step when steps = length (none in the first step, the
    rest in the last), and no [MASK] left in the row."""
    mod = dream_module()
    plain = Toy.forward

    def no_mask_token(self, x, attention_mask=None, tok_idx=None):    # the toy's vocabulary holds the mask id: a real
        out = plain(self, x, attention_mask, tok_idx)                 # draw of it would look like a position left over
        out.logits[..., 5] = -1e9
        return out
    Toy.forward = no_mask_token
    try:
        for seed in range(3):
            seen, rt = run_dream(mod, early=None, seed=seed)          # alg entropy, alg_temp 0.0, 8 steps, length 8
            assert [masks for *_, masks in seen] == [8, 8, 7, 6, 5, 4, 3, 2]
            row = rt.sequences[0, 3:]
            assert (row != 5).all() and row.shape[0] == 8
            assert int(row[3]) == 2                                    # the confident position holds its token
    finally:
        Toy.forward = plain


def committed_first(mod, early, seed):
    """The generation position committed in Dream's first step."""
    import sdrl.dream_compat as dc
    first = {}
    real = dc.float64_sample_tokens

    def spy(logits, *a, **k):
        conf, x0 = real(logits, *a, **k)
        if "c" not in first:
            first["c"] = conf.clone()
            first["random"] = dc.STEP["random_order"]
        return conf, x0
    mod.sample_tokens = spy
    try:
        run_dream(mod, early=early, seed=seed)
    finally:
        mod.sample_tokens = real
    return int(first["c"].argmax()), first["random"]


def test_dream_early_random_order_only_in_the_early_steps():
    mod = dream_module()
    plain = {committed_first(mod, None, s) for s in range(6)}
    assert plain == {(3, False)}                     # entropy order: the confident position (sure + 1) first
    rand = [committed_first(mod, {"steps": 2, "temperature": None, "order": "random", "base": 1.0}, s)
            for s in range(12)]
    assert all(flag for _, flag in rand) and len({p for p, _ in rand}) > 2


def test_float64_sample_tokens_random_confidence_keeps_tokens():
    import sdrl.dream_compat as dc
    logits = torch.randn(5, 7)
    torch.manual_seed(3)
    c1, t1 = dc.float64_sample_tokens(logits, temperature=1.0)
    dc.STEP["random_order"] = True
    try:
        torch.manual_seed(3)
        c2, t2 = dc.float64_sample_tokens(logits, temperature=1.0)
    finally:
        dc.STEP["random_order"] = False
    assert torch.equal(t1, t2) and not torch.allclose(c1, c2)
    # returned in the logits' dtype like every confidence (Dream writes it into a tensor of that dtype)
    assert c2.dtype == logits.dtype and bool((c2 <= 0).all())     # log of a uniform draw
    dc.STEP["random_order"] = True
    try:
        c3, _ = dc.float64_sample_tokens(torch.randn(4000, 3).bfloat16(), temperature=1.0)
    finally:
        dc.STEP["random_order"] = False
    top = c3.float().topk(20).values
    assert len(set(top.tolist())) >= 18            # distinct at the top even in bfloat16


def test_ar_early_temperature_and_strategy_prompt(tiny):
    from sdrl.prompts import STRATEGIES, generator_messages
    from sdrl.runtime import load
    rt = load("ar", tiny["ar"], CPU, lora_cfg=None, adapter_seed=1, chat=True, task="gsm8k")
    calls = []
    import sdrl.runtime as R
    real = R.draw_tokens

    def spy(logits, generators, temperature, top_p):
        calls.append(temperature)
        return real(logits, generators, temperature, top_p)
    R.draw_tokens = spy
    try:
        rt.sample([rt.encode("Q: 1+1?")], [1], max_new=8, temperature=0.6, top_p=1.0, early_tokens=3,
                  early_temperature=2.0)
    finally:
        R.draw_tokens = real
    assert calls[:3] == [2.0, 2.0, 2.0] and set(calls[3:]) == {0.6}
    with pytest.raises(ValueError):
        rt.sample([rt.encode("Q")], [1], max_new=2, early_tokens=1)
    p = {"question": "Q?"}
    text = rt.decode(rt.prompt_ids(p, strategy=STRATEGIES[2]))
    assert STRATEGIES[2] in text.replace(" ", "") or STRATEGIES[2].replace(" ", "") in text.replace(" ", "")
    assert generator_messages(p, "math") == generator_messages(p, "math", None, None)   # main prompts unchanged
    assert len(STRATEGIES) == 8 and len(set(STRATEGIES)) == 8


def test_measure_passes_early_fields_and_strategy_rounds():
    from sdrl.measure import _sample, generate_shard
    from sdrl.prompts import STRATEGIES
    got = {}

    class RT:
        def sample(self, prompts, seeds, **k):
            got.update(k)
            return [{"response_ids": [1], "finished": True} for _ in prompts]
    _sample(RT(), [[1]], [1], {"kind": "diffusion", "steps": 40, "temperature": 1.0, "alg": "entropy",
                                "early_fraction": 0.25, "early_temperature": 1.5, "early_order": "random"}, 40)
    assert (got["early_steps"], got["early_temperature"], got["early_order"]) == (10, 1.5, "random")
    got.clear()
    _sample(RT(), [[1]], [1], {"kind": "ar", "temperature": 1.0, "early_fraction": 0.1, "early_temperature": 2.0}, 512)
    assert (got["early_tokens"], got["early_temperature"]) == (51, 2.0)
    got.clear()
    _sample(RT(), [[1]], [1], {"kind": "ar", "temperature": 1.0}, 512)
    assert "early_tokens" not in got                # main-study settings call the sampler exactly as before


def plant_pilot(c, counts, acc):
    """Rows and judge clusters for every frontier key: counts[key](pid) approaches, acc[key] share correct."""
    from sdrl.grid import pilot_ids, pilot_shards
    from sdrl.measure import write_rows
    from sdrl.util import write_json
    from sdrl.v04 import family_keys, prefix_of
    ids = pilot_ids(c)
    for key in family_keys(c.cfg)["diffusion"] + family_keys(c.cfg)["ar"]:
        pre = prefix_of(key)
        for kk, part in enumerate(pilot_shards(c)):
            rows = [{"pid": i, "j": j, "correct": int(j < 16 * acc[key]), "verified": int(j < 16 * acc[key]),
                     "finished": True, "text": "x"} for i in part for j in range(16)]
            write_rows(c.runs / "sdrl" / f"{pre}/gen/{key}/shard{kk:02d}" / "samples.jsonl.gz", rows)
        n = counts[key]
        clusters = {i: {"count": n(i), "groups": [[0, 1]] * n(i)} for i in ids}
        write_json(c.runs / "sdrl" / f"{pre}/judge/{key}" / "clusters.json", {"pilot": clusters})


def test_frontier_rule_split_h9_and_rl_plan(ctx):
    from sdrl.grid import build_queue, pilot_ids
    from sdrl.util import draw
    from sdrl.v04 import family_keys, run_decide
    fam = family_keys(ctx.cfg)
    ids = pilot_ids(ctx)
    sel = set(draw(ids, 100, ctx.cfg["v04"]["split_seed"], "v04-split"))
    h = lambda i: int(i.split(":")[-1]) if i.split(":")[-1].isdigit() else sum(map(ord, i))   # noqa: E731
    counts, acc = {}, {}
    for k in fam["diffusion"] + fam["ar"]:
        counts[k], acc[k] = (lambda i: 2), 0.5
    acc["ar-t1"] = 0.5
    counts["dream-early-f0.25-t1.5"] = lambda i: 4 + h(i) % 2          # the most approaches, above the floor
    acc["dream-early-f0.25-t1.5"] = 0.5
    counts["dream-early-f0.25-t2"] = lambda i: 6                       # more, but below the floor: not eligible
    acc["dream-early-f0.25-t2"] = 0.25
    counts["ar-strategy-t1"] = lambda i: 3
    acc["ar-strategy-t1"] = 0.5
    plant_pilot(ctx, counts, acc)
    plant(ctx, "pilot/decide", FIRST)
    plant(ctx, "pilot/final", {"final": {"diffusion": "dream-entropy-at0-t1", "diffusion_mode": "standard",
                                         "ar": "ar-t1", "ar_prime": "ar-different-t1", "outcome": "gate passed",
                                         "negative": False}})
    rec = run_decide(ctx, {"params": {}}, ctx.runs)
    f = rec["frontier"]
    assert f["split"]["selection"] == 100 and f["split"]["test"] == 100
    assert f["diffusion"]["chosen"] == "dream-early-f0.25-t1.5" and f["ar"]["chosen"] == "ar-strategy-t1"
    assert "dream-early-f0.25-t2" not in f["diffusion"]["eligible"]
    h9 = f["H9"]
    test_ids = sorted(set(ids) - sel)
    assert h9["problems"] == 100 and abs(h9["mean"] - sum(1 + h(i) % 2 for i in test_ids) / 100) < 1e-9
    assert h9["supported"] is True
    assert rec["rl"]["run"] and rec["rl"]["sources"] == {"path-dream": "dream-early-f0.25-t1.5",
                                                         "path-ar": "ar-strategy-t1"}
    assert rec["rl"]["conditions"] == ["B", "Cp", "D", "B_X", "S_X"] and rec["rl"]["match"] == "B_X"
    plant(ctx, "v04/pilot/decide", rec)
    q = build_queue(ctx)
    gen = [t for t in q if t["kind"] == "v04_generate"]
    dream_gen = [t for t in gen if t["params"]["source"] == "path-dream"]
    assert abs(sum(t["hours"] for t in dream_gen) - 7479 * 16 * 3.9 / 1000) < 1.0
    st = [t for t in q if t["id"].startswith("v04/grpo/") and t["kind"] == "grpo"]
    assert len(st) == 5 * 8 and all(t["params"]["track"] is True and t["params"]["match"] == "B_X" for t in st)
    assert {t["params"]["study"] for t in st} == {"primary-path"}
    sel_t = next(t for t in q if t["kind"] == "v04_select")
    assert all(d in {x["id"] for x in q} for d in sel_t["deps"])


def test_no_rl_when_h9_fails_or_choices_are_the_main_ones(ctx):
    from sdrl.grid import build_queue
    from sdrl.v04 import family_keys, run_decide
    fam = family_keys(ctx.cfg)
    counts = {k: (lambda i: 2) for k in fam["diffusion"] + fam["ar"]}
    acc = {k: 0.5 for k in counts}
    plant_pilot(ctx, counts, acc)
    plant(ctx, "pilot/decide", FIRST)
    plant(ctx, "pilot/final", {"final": {"diffusion": "dream-entropy-at0-t1", "diffusion_mode": "standard",
                                         "ar": "ar-t1", "ar_prime": "ar-different-t1"}})
    rec = run_decide(ctx, {"params": {}}, ctx.runs)
    assert rec["frontier"]["H9"]["supported"] is None and rec["rl"]["run"] is False   # all differences 0
    plant(ctx, "v04/pilot/decide", rec)
    assert not any(t["kind"] in ("v04_generate", "v04_select") for t in build_queue(ctx))


def test_prereg_v04_registered():
    from sdrl.util import read_json, sha256_file
    pre = read_json(ROOT / "configs" / "prereg.json")
    v = pre["v04"]
    assert v["registered_before_any_v04_run"] is True
    for path, digest in v["files_sha256"].items():
        assert sha256_file(ROOT / path) == digest, path
    assert set(v["hypotheses"]) == {"H9", "H10a", "H10b"}


def test_decode_leaves_out_ids_outside_the_tokenizer():
    """12-15 cluster: Dream's padded output rows gave an id the tokenizer has no token for; decode failed with
    'sequence item N: expected str instance, NoneType found'. Such ids are left out."""
    from types import SimpleNamespace
    from sdrl.runtime import Base

    class Tok:
        def __len__(self):
            return 10

        def decode(self, ids, skip_special_tokens=True):
            return "".join("ab"[i % 2] if i < 10 else None for i in ids)
    rt = SimpleNamespace(stop_ids=[9], fill_id=8, pad_id=7, tokenizer=Tok())
    assert Base.decode(rt, [0, 1, 12, 151700, 9, 0]) == "aba"


def test_ar_sampling_halves_the_batch_on_out_of_memory_with_the_same_responses(tiny):
    """12-15 cluster: gen/ar shard181 stopped on CUDA out of memory. A batch that does not fit is halved and the
    same rows run again; every row draws with its own generator, so the responses equal those of the full batch."""
    import torch
    from sdrl.runtime import load
    rt = load("ar", tiny["ar"], CPU, lora_cfg=None, adapter_seed=1, chat=True, task="gsm8k")
    prompts = [rt.encode(f"Q: {k}+{k}?") for k in range(6)]
    seeds = list(range(11, 17))
    want = rt.sample(prompts, seeds, max_new=6, temperature=1.0, batch_seqs=6)
    real, seen = rt.model.forward, []

    def forward(*a, **kw):
        b = kw["input_ids"].shape[0]
        seen.append(b)
        if b > 2 and kw["input_ids"].shape[1] > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
        return real(*a, **kw)
    rt.model.forward = forward
    try:
        got = rt.sample(prompts, seeds, max_new=6, temperature=1.0, batch_seqs=6)
    finally:
        rt.model.forward = real
    assert [g["response_ids"] for g in got] == [w["response_ids"] for w in want]
    assert seen[:2] == [6, 3] and 1 in seen and max(seen[1:]) <= 3
