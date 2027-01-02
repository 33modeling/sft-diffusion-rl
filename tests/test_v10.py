"""sft-diffusion-v1.0 (src/sdrl/v10.py, src/sdrl/nemotron.py): the wrapper around the generator's two sampling
functions on a stand-in with the same signatures (tests/fixtures/fake_nemotron.py), response shapes seen from
generators (no end token, text after the end token, a mask left, a thinking block, no answer marker), the early stop,
the queue additions and their isolation, both outcomes of the pilot gate end to end on tiny CPU models, a blocked
generator, the equation-set fallback, stop and resume of a generation shard and of the GRPO run, the exported
intermediate records, the report and status parts, and the registration."""
import json
from pathlib import Path
import sys

import pytest
import torch

from conftest import make_data, smoke_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from fake_nemotron import FakeNemotron, make_runtime, variant, x_engine  # noqa: E402


# ---------------------------------------------------------------- the wrapper
def test_wrapper_on_a_model_with_the_same_signatures(tiny):
    from sdrl.nemotron import Blocked, NemotronRuntime, check_api
    rt = make_runtime(tiny["tokenizer"], messy=False)
    fake = rt.model
    p = rt.prompt_ids({"question": "Tom has 3 apples and buys 4 more. How many?"})
    a = rt.ar(p, [11, 12, 13, 14], max_new=64, temperature=1.0)
    assert fake.seen[-1] == ("ar", 4, {"temperature": 1.0})                 # four rows of one prompt in one call
    assert a == rt.ar(p, [11, 12, 13, 14], max_new=64, temperature=1.0)     # the call seed fixes the draw
    assert a != rt.ar(p, [15, 12, 13, 14], max_new=64, temperature=1.0)
    texts = [rt.decode(o["response_ids"]) for o in a]
    assert all(o["finished"] and o["response_ids"][-1] == rt.end_id for o in a)
    assert all("z" not in t and t.endswith("#### 7") for t in texts)        # cut at the first end token
    d = rt.diffusion(p, 5, max_new=64, temperature=1.0, block_length=8, threshold=0.9)
    assert fake.seen[-1] == ("diffusion", 1, {"block_length": 8, "threshold": 0.9, "temperature": 1.0})
    assert d["finished"] and rt.mask_id not in d["response_ids"] and rt.decode(d["response_ids"]).endswith("#### 7")
    with pytest.raises(ValueError, match="multiple of block_length"):
        rt.diffusion(p, 5, max_new=60, temperature=1.0, block_length=8, threshold=0.9)
    assert [c["mode"] for c in rt.calls[-2:]] == ["ar", "diffusion"] and rt.calls[-1]["rows"] == 1
    assert rt.calls[-1]["seconds"] >= 0 and rt.calls[-1]["nfe"] == 24
    # the engine: AR rows of one prompt share a call (at most `rows`), every diffusion row has its own call
    fake.seen.clear()
    q = rt.prompt_ids({"question": "Tom has 5 apples and buys 4 more. How many?"})
    outs = rt.engine({"mode": "ar", "temperature": 1.0, "rows": 3}, 64)([p] * 4 + [q] * 2, list(range(6)))
    assert len(outs) == 6 and [n for _, n, _ in fake.seen] == [3, 1, 2]
    fake.seen.clear()
    outs = rt.engine({"mode": "diffusion", "temperature": 1.0, "block_length": 8, "threshold": 0.7}, 64)([p, p, q], [1, 2, 3])
    assert len(outs) == 3 and [n for _, n, _ in fake.seen] == [1, 1, 1]

    class NoAR:
        generate = FakeNemotron.generate
    with pytest.raises(Blocked, match="no ar_generate"):
        check_api(NoAR())

    class NoTemperature(FakeNemotron):
        def ar_generate(self, prompt_ids, max_new_tokens=128, eos_token_id=None):
            return prompt_ids, 0
    with pytest.raises(Blocked, match="ar_generate.. lacks temperature"):
        NemotronRuntime("x", {"device": "cpu"}, model=NoTemperature(tiny["tokenizer"]), tokenizer=tiny["tokenizer"])


def test_draw_in_float32_while_the_model_samples():
    from sdrl.nemotron import call_seed, float_draw
    original = torch.multinomial
    seen = []

    def spy(probs, *a, **k):
        seen.append(probs.dtype)
        return original(probs, *a, **k)
    torch.multinomial = spy
    try:
        with float_draw():
            probs = torch.softmax(torch.randn(2, 9), -1)
            torch.manual_seed(3)
            a = torch.multinomial(probs.to(torch.bfloat16), 1)
            torch.manual_seed(3)
            b = torch.multinomial(probs.to(torch.bfloat16).float(), 1)
            torch.multinomial(probs.double(), 1)
        assert torch.multinomial is spy
    finally:
        torch.multinomial = original
    assert torch.equal(a, b) and seen == [torch.float32, torch.float32, torch.float64]
    assert call_seed([1, 2]) == call_seed([1, 2]) != call_seed([2, 1])


def test_response_shapes_from_generators(tiny):
    """Rows as the model returns them: text after the end token, no end token, a mask before the end token, masks
    after it, a thinking block, an id outside the tokenizer, an empty row."""
    rt = make_runtime(tiny["tokenizer"])
    tok = tiny["tokenizer"]
    enc = lambda s: tok.encode(s, add_special_tokens=False)   # noqa: E731
    end, mask = rt.end_id, rt.mask_id
    o, rep = rt.tidy(enc("x = 2\n#### 2") + [end] + enc("User: next question") + [end])
    assert rt.decode(o["response_ids"]) == "x = 2\n#### 2" and o["finished"] and rep == []
    o, rep = rt.tidy(enc("Let me think about this this this"))
    assert not o["finished"] and rep == ["no end token"]
    o, rep = rt.tidy(enc("x =") + [mask] + enc("2\n#### 2") + [end] + [mask] * 5)
    assert not o["finished"] and rep == ["mask token left"] and "####" in rt.decode(o["response_ids"])
    o, rep = rt.tidy(enc("#### 2") + [end] + [mask] * 9)
    assert o["finished"] and rep == [] and rt.decode(o["response_ids"]) == "#### 2"
    o, rep = rt.tidy([end])
    assert o["finished"] and rt.decode(o["response_ids"]) == ""
    assert rt.decode(enc("ab") + [len(tok) + 2] + enc("c")) == "abc"            # an id the tokenizer does not have
    rt.think_end = enc("}")[0]                                                  # stands in for </think>
    o, rep = rt.tidy(enc("{first I try}") + enc("so 2\n#### 2") + [end])
    assert rt.decode(o["response_ids"]) == "so 2\n#### 2" and rep == ["thinking block removed"]


MESSY = [  # (text, finished): shapes of generator output; the last two are well-formed
    ("", True), ("   \n", True),
    ("Let me think about this this this this", False),
    ("We get x = 7. So the answer is 7.", True),
    ("<think>\nfirst compute 3 + 4", False),
    ("The answer is $7$", True),
    ("3 + 4 = 7\n#### 7 apples\nUser: and what about", False),
    ("3 + 4 = 8\n#### 8", True),
    ("3 + 4 = 7\n#### 7", True),
]


def test_early_stop_counts_the_format_not_the_answer():
    from sdrl.v10 import early_stop, shape
    rows = [{"text": t, "finished": f} for t, f in MESSY]
    assert [shape(r, "gsm8k") for r in rows] == ["empty", "empty", "no end token", "no answer marker", "no end token",
                                                 "no answer marker", "no end token", None, None]
    good, bad = rows[-1], rows[2]

    def sample(shares, n=16):          # one problem per entry: that many well-formed samples of n
        return [{**(good if j < k else bad), "pid": i} for i, k in enumerate(shares) for j in range(n)]
    stop = lambda r, **k: early_stop(r, "gsm8k", 0.3, 100, 16, **k)   # noqa: E731
    assert stop(sample([0] * 5)) is None and stop(sample([0] * 15)) is None    # too few rows, too few problems
    message = stop(sample([0] * 15 + [4]))
    assert "4 of the first 256 samples (16 problems)" in message and "no end token 252" in message
    assert "partial.jsonl" in message
    assert stop(sample([16] * 16)) is None
    assert stop(sample([0] * 12 + [16] * 4)) is None        # 25% of 16 problems: 256 rows are not 256 observations
    assert stop(sample([0] * 15 + [1]), broken_only=True) is None
    assert "output is broken" in stop(sample([0] * 16), broken_only=True)


def test_rules(tiny):
    from sdrl.v10 import cycled, equation_groups, extreme, mixed, new_groups, sign_test
    assert sign_test(0, 0)["p"] is None and sign_test(5, 0)["p"] == 1 / 32 and sign_test(1, 1)["p"] == 0.75
    assert abs(sign_test(4, 1)["p"] - 6 / 32) < 1e-12
    texts, sides = mixed([["a"], ["d1", "d2"], ["b1"], ["x1", "x2"]], first=1)
    assert texts == ["a", "b1", "x1", "d1", "x2", "d2"] and sides == [0, 2, 3, 1, 3, 1]
    assert mixed([["a"], ["d1"], ["b1", "b2"]])[0] == ["a", "d1", "b1", "b2"]
    groups = [[0, 1], [2, 3], [4], [5]]
    assert new_groups(groups, [0, 2, 1, 1, 1, 2], 1) == 2 and new_groups(groups, [0, 2, 1, 1, 1, 2], 2) == 1
    # two of each side: the most and the fewest groups, ties by sample order
    sides = [1, 1, 1, 2, 2, 2]
    g = [[0, 1, 3], [2], [4], [5]]
    assert extreme(g, sides, 2, True) == ([0, 2, 4, 5], 4) and extreme(g, sides, 2, False) == ([0, 1, 3, 4], 2)
    assert extreme([[0, 1, 2, 3, 4, 5]], sides, 2, True) == extreme([[0, 1, 2, 3, 4, 5]], sides, 2, False) == ([0, 1, 3, 4], 1)
    with pytest.raises(ValueError):
        extreme(g, [1, 2, 2, 2, 2, 2], 2, True)
    assert cycled(["a", "b", "c"], 4) == ["a", "b", "c", "a"]
    assert equation_groups([variant(3, 4, 0), variant(3, 4, 1), "Again. " + variant(3, 4, 0)]) == [[0, 2], [1]]


# ---------------------------------------------------------------- the queue on the registered configuration
@pytest.fixture
def main(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


def plant(c, tid, value):
    path = c.runs / "sdrl" / tid / "COMPLETE.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**value, "task": tid}))
    c.__dict__.pop("_complete", None)
    c.__dict__.pop("_done", None)


def test_queue_v10_last_and_nothing_else_changes(main):
    from sdrl import v10
    from sdrl.grid import Context, build_queue
    main.cfg["v12"]["enabled"] = main.cfg["v13"]["enabled"] = main.cfg["v14"]["enabled"] = False                                                      # v1.2 follows: test_v12.py
    q = build_queue(main)
    off = Context({**main.cfg, "v10": {**main.cfg["v10"], "enabled": False}}, root=ROOT)
    off.runs = main.runs
    mine = [t for t in q if t["id"].startswith("v10/")]
    assert q[:len(q) - len(mine)] == build_queue(off) and q[len(q) - len(mine):] == mine    # appended; nothing else changes
    ids = {t["id"] for t in q}
    assert len(ids) == len(q) and all(d in ids for t in mine for d in t["deps"])
    assert mine[0]["id"] == "v10/check/v1" and mine[0]["deps"] == ["data/math"]
    assert {t["block"] for t in mine} == {"v10-check", "v10-pilot"}                         # nothing after the gate yet
    gens = [t for t in mine if t["kind"] == "v10_pilot_gen"]
    keys = {t["params"]["key"] for t in gens}
    assert len(keys) == 6 + 1 + 12 + 1 and "d-t1.2-b32-th0.7" in keys and "a2-t0.6" in keys
    # AR streams and X on all 200 problems (8 shards), the 12 diffusion settings on the choosing half (4 shards)
    assert len(gens) == 7 * 8 + 12 * 4 + 4
    assert all(t["deps"] == ["v10/check/v1"] for t in gens if t["params"]["key"] != "d-test")
    assert all(t["deps"] == ["v10/pilot/choose"] for t in gens if t["params"]["key"] == "d-test")
    decide = mine[-1]
    assert decide["id"] == "v10/pilot/decide" and {"v10/pilot/judge/h2/j1", "v10/pilot/judge/h2/j2",
                                                   "v10/calibration/j1", "v10/calibration/j2"} <= set(decide["deps"])
    assert next(t for t in mine if t["id"] == "v10/calibration/j2")["params"]["models"] == ["microsoft/phi-4"]
    pilot = v10.pilot_ids(main)
    first, second = v10.split(main)
    from collections import Counter
    from sdrl.grid import pilot_ids
    assert len(pilot) == 200 and len(first) == len(second) == 100 and not set(pilot) & set(pilot_ids(main))
    assert set(Counter(main.dataset.problem(i)["level"] for i in pilot).values()) == {40}
    pins = main.cfg["model_revisions"]
    assert pins["nvidia/Nemotron-Labs-Diffusion-8B"].startswith("16c67f05") and pins["Qwen/Qwen3-8B"].startswith("b968826d")
    assert pins["Qwen/Qwen2.5-1.5B"].startswith("8faed761")                                 # earlier pins as registered


def test_queue_after_the_gate_and_when_blocked(main):
    from sdrl import v10
    from sdrl.grid import build_queue
    base = len(build_queue(main))
    gate = lambda passed, measure="judge": {"gate": {"passed": passed}, "measure": measure}   # noqa: E731
    plant(main, "v10/pilot/decide", gate(True))
    q = [t for t in build_queue(main) if not t["id"].startswith(("v11/", "v12/", "v13/", "v14/"))]          # test_v11.py, test_v12.py
    mine = [t for t in q if t["id"].startswith("v10/")]
    assert q[-len(mine):] == mine and {d for t in mine for d in t["deps"]} <= {t["id"] for t in q}
    gens = [t for t in mine if t["kind"] == "v10_generate"]
    count = lambda src: sum(t["params"]["source"] == src for t in gens)    # noqa: E731
    assert [count(s) for s in ("A1", "A2", "X", "AP", "D")] == [117, 117, 117, 117, 468]
    assert sum(t["params"]["problems"] for t in gens if t["params"]["source"] == "D") == 7479
    ap = next(t for t in gens if t["id"] == "v10/gen/AP/shard005")
    assert ap["deps"] == ["v10/pilot/decide", "v10/gen/A1/shard005"]
    judge = [t for t in mine if t["kind"] == "v10_judge"]
    assert len(judge) == 30 and judge[1]["deps"][:2] == ["v10/gen/A1/shard004", "v10/gen/A1/shard005"]
    assert "v10/gen/D/shard031" in judge[1]["deps"] and "v10/gen/D/shard032" not in judge[1]["deps"]
    runs = [t for t in mine if t["kind"] == "grpo"]
    per = {c: sum(t["params"]["condition"] == c and t["params"]["study"] == "v10-primary" for t in runs)
           for c in ("AA", "AD", "HI", "LO", "AX", "AP", "DD", "R")}
    assert per == {"AA": 16, "AD": 16, "HI": 16, "LO": 16, "AX": 8, "AP": 8, "DD": 8, "R": 8}
    assert sum(t["params"]["study"] == "v10-rep-qwen3" for t in runs) == 15 and len(runs) == 96 + 15
    assert all(t["params"]["updates"] == 600 and t["params"]["track"] is True and t["params"]["match"] == "AA" for t in runs)
    assert sum(t["kind"] == "track" for t in mine) == len(runs) and v10.steps(main.cfg)[:2] + v10.steps(main.cfg)[-1:] == [25, 50, 600]
    s = next(t for t in mine if t["id"] == "v10/sft/qwen2.5-1.5b/math/AX/s88")
    assert s["params"]["select"] == "v10/select" and "v10/select" in s["deps"] and s["params"]["k"] == 4
    assert not any(t["id"] == "v10/sft/qwen2.5-1.5b/math/AX/s99" for t in mine)             # 8 seeds for AX
    assert any(t["id"] == "v10/unsolved" for t in mine)
    hours = {b: round(sum(t["hours"] * t["gpus"] for t in mine if t["block"] == b), 1) for b in
             ("v10-check", "v10-pilot", "v10-generate", "v10-select", "v10-students", "v10-record")}
    print("planned GPU-hours", hours, round(sum(hours.values()), 1))
    assert abs(sum(hours.values()) - 1653.2) < 1.0 and abs(hours["v10-students"] - 915.5) < 0.5, hours
    # equation-set measure: no judge shards
    plant(main, "v10/pilot/decide", gate(True, "equations"))
    assert not any(t["kind"] == "v10_judge" for t in build_queue(main))
    # the gate did not pass: no diffusion generation, no AD, HI, LO, DD runs
    plant(main, "v10/pilot/decide", gate(False))
    mine = [t for t in build_queue(main) if t["id"].startswith("v10/")]
    assert {t["params"]["source"] for t in mine if t["kind"] == "v10_generate"} == {"A1", "A2", "X", "AP"}
    assert {t["params"]["condition"] for t in mine if t["kind"] == "grpo"} == {"AA", "AX", "AP", "R"}
    assert not any(t["kind"] == "v10_judge" for t in mine)
    # a blocked generator: only the check stays; the rest of the queue is as before
    plant(main, "v10/check/v1", {"blocked": True, "reason": "x"})
    q = build_queue(main)
    assert [t["id"] for t in q if t["id"].startswith("v10/")] == ["v10/check/v1"]
    assert base - len(q) == 117                                    # the 117 pilot tasks behind the check are gone
    assert all(main.done(t) for t in q if t["id"].startswith("v10/"))


def test_bad_settings_become_one_error_task(main):
    from sdrl.grid import Context, build_queue, execute
    C = main.cfg["v10"]
    for change, word in (({"generator": {**C["generator"], "max_new": 500}}, "multiple of block_length"),
                         ({"conditions": {**C["conditions"], "ZZ": 2}}, "unknown condition"),
                         ({"match": "B"}, "not a condition")):
        bad = Context({**main.cfg, "v10": {**C, **change}}, root=ROOT)
        bad.runs = main.runs
        mine = [t for t in build_queue(bad) if t["id"].startswith("v10/")]
        assert [t["id"] for t in mine] == ["v10/queue-error"] and word in mine[0]["params"]["error"]
    with pytest.raises(RuntimeError, match="could not be listed"):
        execute(bad, mine[0])


def test_prereg_v10_registered():
    from sdrl.util import read_json, sha256_file
    pre = read_json(ROOT / "configs" / "prereg.json")
    v = pre["v10"]
    assert v["registered_before_any_v10_run"] is True and set(v["hypotheses"]) == {"H1", "H2", "H3", "H4"}
    assert v["families"] == {"gate": ["H1", "H2"], "primary": ["H3", "H4"]}
    cfg = read_json(ROOT / "configs" / "v10.json")["v10"]
    assert v["endpoint"]["updates"] == cfg["updates"] == 600 and v["endpoint"]["also_recorded_at"] == cfg["record_at"] == 200
    assert v["seeds"]["v10-primary"] == cfg["study"]["seeds"] and v["conditions_seeds"] == cfg["conditions"]
    for path, digest in v["files_sha256"].items():
        assert sha256_file(ROOT / path) == digest, path
    for path, digest in {**pre["config_sha256"], **pre["v08"]["files_sha256"], **pre["v06"]["files_sha256"],
                         **pre["v04"]["files_sha256"]}.items():                 # earlier registrations
        assert sha256_file(ROOT / path) == digest, path
    assert any("sft-diffusion-v1.0" in x for x in pre["registration_history"])


# ---------------------------------------------------------------- end to end on tiny CPU models
TOKENIZER = []


def world_ctx(tiny, root, world, extra=None):
    TOKENIZER[:] = [tiny["tokenizer"]]
    from sdrl.grid import Context, deep_update
    from sdrl.judge import FakeJudge
    make_data(root, train=12)
    cfg = deep_update(smoke_config(tiny, root), {
        "tasks": {"gsm8k": {"pool_size": 12}},
        "v10": {"enabled": True, "x": {"model": tiny["ar"]}, "study": {"student": tiny["student"]},
                "replication": {"student": tiny["ar"]}, **(extra or {})}})
    ctx = Context(cfg, root=root)
    ctx.judge_factory = FakeJudge
    ctx.nemotron_factory = lambda: make_runtime(tiny["tokenizer"], world)
    return ctx


def run_v10(ctx, until=None, only=None):
    """Run the v1.0 tasks (and the data check) in queue order until none is ready; returns the ids run."""
    import sdrl.measure as measure
    from sdrl.grid import build_queue, execute
    real = measure.generate_shard

    def wrapped(runtime, problems, **kw):
        if kw["generator"] in ("v10:pilot:x", "v10:X"):      # the tiny random X model: scripted responses
            runtime.tokenizer = TOKENIZER[0]                  # the saved copy of the tiny tokenizer drops spaces
            kw["engine"] = x_engine(runtime)
        return real(runtime, problems, **kw)
    measure.generate_shard = wrapped
    ran = []
    try:
        while True:
            ctx.__dict__.pop("_complete", None)
            todo = [t for t in build_queue(ctx) if t["id"].startswith(("v10/", "data/")) and not ctx.done(t)
                    and all(ctx.complete(d) is not None for d in t["deps"]) and (only is None or only(t))]
            if not todo or (until is not None and until(todo[0])):
                return ran
            execute(ctx, todo[0])
            ran.append(todo[0]["id"])
    finally:
        measure.generate_shard = real


@pytest.fixture(scope="module")
def adds(tiny, tmp_path_factory):
    ctx = world_ctx(tiny, tmp_path_factory.mktemp("v10-adds"), "adds")
    return ctx, run_v10(ctx)


def test_gate_passes_and_the_whole_block_runs_in_order(adds):
    from sdrl import v10
    from sdrl.grid import build_queue
    ctx, ran = adds
    mine = [t for t in build_queue(ctx) if t["id"].startswith("v10/")]
    assert all(ctx.done(t) for t in mine), [t["id"] for t in mine if not ctx.done(t)][:5]
    at = {tid: k for k, tid in enumerate(ran)}
    assert all(at[d] < at[t["id"]] for t in mine for d in t["deps"] if d in at)      # every task after its inputs
    assert at["v10/check/v1"] < at["v10/pilot/choose"] < at["v10/pilot/gen/d-test/shard00"] < at["v10/pilot/decide"] \
        < at["v10/gen/D/shard000"] < at["v10/judge/shard00"] < at["v10/select"] < at["v10/unsolved"]
    chk = ctx.complete("v10/check/v1")
    assert chk["blocked"] is False and chk["ar"]["samples"] == 4 and chk["diffusion"]["calls"] == 4
    rows = json.loads((ctx.runs / "sdrl/v10/check/v1/check.json").read_text())["rows"]
    assert len(rows["ar"]) == 4 and all("text" in r for r in rows["diffusion"])       # the texts are kept
    ch = ctx.complete("v10/pilot/choose")
    assert ch["a"]["chosen"] == "a1-t1" and ch["a"]["by"] == "approaches"             # two approaches at T 1.0, one at 0.6
    assert ch["stats"]["a1-t1"]["approaches"] > 1 and ch["stats"]["a1-t1"]["samples"] == 16
    assert ch["d"]["chosen"] == "d-t1-b8-th0.9" and ch["d"]["only_d"] >= 1 and not ch["d"]["below_floor"]
    d = json.loads((ctx.runs / "sdrl/v10/decision.json").read_text())
    assert d["gate"]["passed"] is True and d["measure"] == "judge" and d["sources"] == ["A1", "A2", "X", "AP", "D"]
    assert d["h1"]["a1_unsolved"] >= 1 and d["tests"]["H1"]["b"] >= 1 and d["tests"]["H1"]["c"] == 0
    h2 = d["tests"]["H2"]
    assert h2["mean"] > 0 and h2["supported"] is True and h2["second_judge_agrees"] is True
    assert d["h2"]["equations"]["H2"]["mean"] > 0 and "X against A2" in d["h2"]["j2"]
    # pilot shards: the AR streams differ, the diffusion test half comes from the chosen setting
    a1 = ctx.complete("v10/pilot/gen/a1-t1/shard00")
    assert a1["decode"]["calls"] == 2 and a1["decode"]["rows"] == 8 and a1["settings"]["mode"] == "ar"
    assert ctx.complete("v10/pilot/gen/d-test/shard00")["setting"] == "d-t1-b8-th0.9"
    assert ctx.complete("v10/pilot/gen/d-test/shard00")["decode"]["calls"] == 8      # one call per diffusion sample
    assert a1["rows_sha256"] != ctx.complete("v10/pilot/gen/a2-t1/shard00")["rows_sha256"]
    sel = ctx.complete("v10/select")
    assert 0 < sel["problems"] < sel["pool"] == 12 and sel["groups_from"] == "judge"
    assert sel["groups_covered"]["HI"] > sel["groups_covered"]["LO"] and sel["hi_above_lo_problems"] > 0
    assert sel["solved_union"]["A1 or D"] > sel["solved_union"]["A1 or A2"]           # D solves the hard problems
    data = json.loads((ctx.runs / "sdrl/v10/select/selected.json").read_text())
    for pid in data["intersection"]:
        assert int(pid.split(":")[-1]) % 3 != 0                                       # A1 has nothing on the hard ones
        row = data["selected"][pid]
        assert set(row) == set(v10.SOURCES.values()) and {len(x) for x in row.values()} == {4}
        assert row["v10-aa"][:2] == row["v10-ad"][:2] == row["v10-ax"][:2] == row["v10-ap"][:2]   # the same two A1
    ap = ctx.complete("v10/gen/AP/shard000")
    assert ap["settings"]["prompt"].startswith("different") and ap["settings"]["window"] == 2


def test_students_records_report_and_status(adds):
    from sdrl import analysis as A
    from sdrl import v10
    from sdrl.grid import status, format_status
    from sdrl.lease import Leases
    ctx, _ = adds
    runs = v10.rl_runs(ctx.cfg, ctx)
    assert len(runs) == 2 * 4 + 4 + 3                              # AA, AD, HI, LO on two seeds; AX, AP, DD, R on one; E5
    tag = ctx.cfg["v10"]["study"]["student"].rstrip("/").split("/")[-1].lower()
    g = ctx.complete(f"v10/grpo/{tag}/gsm8k/AD/s1")
    assert g["updates"] == 4 and [s["step"] for s in g["snapshots"]] == [1, 2, 3] and len(g["train_rewards"]) == 4
    assert [s["step"] for s in ctx.complete(f"v10/grpo/{tag}/gsm8k/AD/s1/track")["snapshots"]] == [1, 2, 3, 4]
    sft = {c: ctx.complete(f"v10/sft/{tag}/gsm8k/{c}/s1") for c in ("AA", "AD", "HI", "LO", "AX", "AP", "DD", "R")}
    assert sft["AA"]["matched"] is None and {sft[c]["matched"]["to"] for c in sft if c != "AA"} == {"AA"}
    assert {sft[c]["updates"] for c in sft} == {sft["AA"]["updates"]}                 # matched update counts
    assert sft["R"]["examples_per_epoch"] == sft["AD"]["examples_per_epoch"]
    # the two series, kept apart, for every v1.0 run
    from sdrl.v13 import rl_runs as later
    later = {(c, s) for _, c, s, _ in later(ctx.cfg, ctx)}                            # test_v13.py
    records = [r for r in A.intermediate(ctx) if r["study"].startswith("v10-") and r["condition"] != "HA"     # HA: test_v11.py
               and (r["study"] != "v10-primary" or (r["condition"], r["seed"]) not in later)]
    assert len(records) == len(runs) and A.check_intermediate(records, ctx.cfg) == []
    r = next(x for x in records if x["condition"] == "AD" and x["seed"] == 1 and x["study"] == "v10-primary")
    assert [p["update"] for p in r[A.TRAIN_SERIES]["points"]] == [1, 2, 3, 4] and r[A.TRAIN_SERIES]["missing"] == []
    assert [p["update"] for p in r[A.HELDOUT_SERIES]["points"]] == [1, 2, 3, 4] and r["updates"] == 4
    result = A.analyze(ctx)
    v = result["v10"]
    assert "error" not in v and set(v["tests"]) == {"H3", "H4"} and v["tests"]["H3"]["n"] == 2
    assert v["tests"]["H3"]["comparison"] == "AD - AA" and v["tests"]["H4"]["comparison"] == "HI - LO"
    assert set(v["two_sided"]) == {"AD - AX", "AD - AP"} and v["two_sided"]["AD - AX"]["n"] == 1
    assert v["at_record_update"]["AD - AA"]["n"] == 2 and "AD - R" in v["at_record_update"]
    assert set(v["all_wrong_groups"]["v10-primary"]["AD"]) == {"1", "2", "3", "4"}
    assert 0 <= v["all_wrong_groups"]["v10-primary"]["AD"]["4"]["share"] <= 1
    u = v["unsolved"]
    assert u["problems"] == 12 and u["never_solved"] <= 12 and set(u["with_solution"]) >= {"A1 or A2", "A1 or D"}
    assert u["with_solution"]["A1 or D"] >= u["with_solution"]["A1 or A2"]
    assert "v10-rep" in v["replication"] and "pass@1 GRPO AD > AA" in v["replication"]["v10-rep"]["tests"]
    text = A.report_text(result)
    part = text[text.index("== sft-diffusion-v1.0"):]
    for words in ("E0 check", "judge calibration j1", "H1  D solves", "H2 ", "gate: passed", "H3 pass@1 GRPO AD-AA",
                  "H4 pass@1 GRPO HI-LO", "recorded AD - AX", "recorded at 2 updates", "E4 problems the student",
                  "share of training groups with no correct response", "E5 v10-rep"):
        assert words in part, words
    screen = format_status(status(ctx, Leases(ctx.runs)))
    assert "finished (2 stages)" in screen and "v1.0 gate not passed" not in screen and "v1.0 blocked" not in screen
    full = format_status(status(ctx, Leases(ctx.runs)), full=True)
    for words in ("v1.0 model check          1/1", "v1.0 pilot", "v1.0 generation", "v1.0 selection", "v1.0 students",
                  "v1.0 unsolved", "v10-primary s1", "v10-rep s1"):
        assert words in full, words


@pytest.fixture(scope="module")
def same(tiny, tmp_path_factory):
    ctx = world_ctx(tiny, tmp_path_factory.mktemp("v10-same"), "same",
                    {"replication": {"enabled": False}, "unsolved": {"enabled": False}})
    return ctx, run_v10(ctx)


def test_gate_fails_no_diffusion_generation_and_negative_record(same):
    from sdrl import analysis as A
    from sdrl.grid import build_queue, format_status, status
    from sdrl.lease import Leases
    ctx, ran = same
    mine = [t for t in build_queue(ctx) if t["id"].startswith("v10/")]
    assert all(ctx.done(t) for t in mine)
    d = ctx.complete("v10/pilot/decide")
    assert d["gate"] == {"passed": False, "rule": "H1 or H2 supported after Holm over the pair", "negative": True}
    assert d["tests"]["H1"]["supported"] is False and d["tests"]["H2"]["supported"] is False
    assert d["sources"] == ["A1", "A2", "X", "AP"] and d["conditions"] == ["AA", "AX", "AP", "R"]
    assert not any("/gen/D/" in x or "v10/judge/" in x for x in ran)
    assert {t["params"]["condition"] for t in mine if t["kind"] == "grpo"} == {"AA", "AX", "AP", "R"}
    sel = json.loads((ctx.runs / "sdrl/v10/select/selected.json").read_text())
    assert set(next(iter(sel["selected"].values()))) == {"v10-aa", "v10-ax", "v10-ap"}
    result = A.analyze(ctx)
    assert result["v10"]["tests"] is None and "AX > AA" in " ".join(result["v10"]["recorded"])
    text = A.report_text(result)
    assert "gate: NOT passed (negative result recorded)" in text and "H3, H4: not tested" in text
    assert "v1.0 gate not passed" in format_status(status(ctx, Leases(ctx.runs)))


def test_low_pair_agreement_uses_equation_sets(tiny, tmp_path):
    ctx = world_ctx(tiny, tmp_path, "adds", {"calibration": {"min_pair_agreement": 0.95}})
    ran = run_v10(ctx, until=lambda t: t["kind"] in ("sft", "v10_unsolved"))
    cal = ctx.complete("v10/calibration/j1")
    assert cal["pair_agreement"] < 0.95 and cal["different_pairs"] == 3 and cal["same_problems"] == 1
    assert ctx.complete("v10/pilot/choose")["a"]["by"] == "equation_sets"
    d = ctx.complete("v10/pilot/decide")
    assert d["measure"] == "equations" and d["tests"]["H2"]["measure"] == "equations" and d["gate"]["passed"] is True
    assert "second_judge_agrees" not in d["tests"]["H2"]
    assert not any(x.startswith("v10/judge/") for x in ran)                           # no judge shards
    sel = ctx.complete("v10/select")
    assert sel["groups_from"] == "equation sets" and sel["groups_covered"]["HI"] > sel["groups_covered"]["LO"]


def test_blocked_generator_leaves_the_queue_and_is_shown(tiny, tmp_path):
    from sdrl import analysis as A
    from sdrl.grid import build_queue, execute, format_status, status
    from sdrl.lease import Leases
    ctx = world_ctx(tiny, tmp_path, "adds")

    class Old:                                     # a model without the AR function
        def generate(self, prompt_ids, max_new_tokens, block_length, threshold=None, temperature=0.0, eos_token_id=None):
            return prompt_ids, 0

    def factory():
        from sdrl.nemotron import NemotronRuntime
        return NemotronRuntime("old", {"device": "cpu"}, model=Old(), tokenizer=tiny["tokenizer"])
    ctx.nemotron_factory = factory
    assert run_v10(ctx) == ["data/gsm8k", "v10/check/v1"]          # recorded, not raised; nothing else of v1.0 runs
    rec = ctx.complete("v10/check/v1")
    assert rec["blocked"] is True and "no ar_generate" in rec["reason"] and "FLARE-9B" in rec["next"]
    assert json.loads((ctx.runs / "sdrl/v10/blocked.json").read_text())["reason"] == rec["reason"]
    assert [t["id"] for t in build_queue(ctx) if t["id"].startswith("v10/")] == ["v10/check/v1"]
    assert "v1.0 blocked: tiny-nemotron cannot be used (Blocked: Old cannot be sampled" in format_status(status(ctx, Leases(ctx.runs)))
    assert "BLOCKED: tiny-nemotron cannot be used" in A.report_text(A.analyze(ctx))
    # an error that may pass (not a missing function): raised once (the queue retries), recorded the second time
    other = world_ctx(tiny, tmp_path / "second", "adds")

    def broken():
        raise RuntimeError("could not load the weights")
    other.nemotron_factory = broken
    run_v10(other, only=lambda t: t["id"].startswith("data/"))
    check = next(t for t in build_queue(other) if t["id"] == "v10/check/v1")
    with pytest.raises(RuntimeError, match="could not load"):
        execute(other, check)
    assert other.complete("v10/check/v1") is None
    assert execute(other, check)["blocked"] is True and "could not load the weights" in other.complete("v10/check/v1")["reason"]


class Killed(RuntimeError):
    pass


def test_killed_generation_shard_continues_with_the_same_rows(tiny, tmp_path, capsys):
    from sdrl.util import sha256_file
    from sdrl.grid import build_queue, execute
    from sdrl.measure import read_rows
    ready = lambda t: t["kind"] in ("data", "v10_check")   # noqa: E731
    one = {"generator": {"save_problems": {"ar": 1, "diffusion": 1}}}      # a save point after every problem
    whole = world_ctx(tiny, tmp_path / "whole", "adds", one)
    run_v10(whole, only=ready)
    cut = world_ctx(tiny, tmp_path / "cut", "adds", one)
    run_v10(cut, only=ready)
    for key in ("a1-t1", "d-t1-b8-th0.9"):
        tid = f"v10/pilot/gen/{key}/shard00"
        task = next(t for t in build_queue(whole) if t["id"] == tid)
        execute(whole, task)
        rt = make_runtime(tiny["tokenizer"], "adds")
        calls = {"n": 0}
        real = rt._call

        def dying(*a, real=real, **k):
            calls["n"] += 1
            if calls["n"] == (2 if key.startswith("a1") else 6):
                raise Killed()
            return real(*a, **k)
        rt._call = dying
        cut.nemotron_factory = lambda rt=rt: rt
        cut._runtime.clear()
        with pytest.raises(Killed):
            execute(cut, task)
        out = cut.runs / "sdrl" / tid
        saved = [json.loads(x) for x in (out / "partial.jsonl").read_text().splitlines()]
        assert 0 < len(saved) < 8 and not (out / "COMPLETE.json").exists()            # the finished blocks are kept
        (out / "partial.jsonl").write_text((out / "partial.jsonl").read_text() + '{"pid": "gsm8k:tr')   # a torn line
        fresh = make_runtime(tiny["tokenizer"], "adds")
        cut.nemotron_factory = lambda fresh=fresh: fresh
        cut._runtime.clear()
        capsys.readouterr()
        done = execute(cut, task)
        assert f"sampling continues: {len(saved)} of 8 responses were saved before the restart" in capsys.readouterr().out
        assert sum(n for _, n, _ in fresh.model.seen) == 8 - len(saved)               # only the missing blocks are drawn
        assert read_rows(out / "samples.jsonl.gz") == read_rows(whole.runs / "sdrl" / tid / "samples.jsonl.gz")
        # the gzip header holds the second of writing, so the two files may differ while their rows are equal
        assert done["rows_sha256"] == sha256_file(out / "samples.jsonl.gz") and not (out / "partial.jsonl").exists()


def test_unusable_pilot_setting_stops_early_and_reference_setting_fails(tiny, tmp_path):
    from sdrl import v10
    from sdrl.grid import build_queue, execute
    ctx = world_ctx(tiny, tmp_path, "adds", {"early_stop": {"min_wellformed": 0.9, "min_rows": 4, "min_problems": 1},
                                             "pilot": {"shard_problems": 4}})
    run_v10(ctx, only=lambda t: t["kind"] in ("data", "v10_check"))
    rt = make_runtime(tiny["tokenizer"], "adds")
    rt.model._text = lambda *a, **k: ("Let me think about " + "this " * 30, "cap")    # never an end token
    ctx.nemotron_factory = lambda: rt
    ctx._runtime.clear()
    q = build_queue(ctx)
    searched = next(t for t in q if t["id"] == "v10/pilot/gen/d-t1-b8-th0.7/shard00")
    done = execute(ctx, searched)                                                     # recorded as unusable
    assert "stopped early: 0 of the first 4" in done["stopped_early"] and "no end token 4" in done["stopped_early"]
    assert done["samples"] == 4 and done["verified"] == 0
    assert v10.pilot_rows(ctx, "d-t1-b8-th0.7")[1] == [done["stopped_early"]]
    reference = next(t for t in q if t["id"] == "v10/pilot/gen/a1-t1/shard00")
    with pytest.raises(v10.EarlyStop, match="output is broken"):
        execute(ctx, reference)                                                       # the task fails with the reasons
    assert (ctx.runs / "sdrl/v10/pilot/gen/a1-t1/shard00/partial.jsonl").exists()     # the texts are kept


def hard_first(tiny, world="adds"):
    """A generator that never finishes on the first problem it is asked and is normal on the others."""
    rt = make_runtime(tiny["tokenizer"], world)
    real, seen = rt._call, []

    def call(mode, prompt, seeds, max_new, **k):
        outs = real(mode, prompt, seeds, max_new, **k)
        if not seen:
            seen.append(list(prompt))
        return [{**o, "finished": False} for o in outs] if list(prompt) == seen[0] else outs
    rt._call = call
    return rt


def old_early_stop(rows, task, min_share, min_rows, min_problems, broken_only=False):
    """Rule 1 (until 2026-12-25)."""
    from sdrl.grid import wilson_upper
    from sdrl.v10 import shapes
    ok, _ = shapes(rows, task)
    return "stopped early: rule 1" if len(rows) >= min_rows and wilson_upper(ok, len(rows)) < min_share else None


def test_low_share_of_a_reference_or_pool_shard_stops_nothing(adds, tiny, tmp_path, monkeypatch):
    """2026-12-25: a shard whose first problems had no finished answer failed at the same rows on every try."""
    import shutil
    from sdrl import v10
    from sdrl.grid import Context, build_queue, execute
    from sdrl.judge import FakeJudge
    done_ctx, _ = adds
    stop = {"min_wellformed": 0.9, "min_rows": 4, "min_problems": 1}
    for tid in ("v10/pilot/gen/a1-t1/shard00", "v10/gen/A1/shard000", "v10/gen/D/shard000"):
        root = tmp_path / tid.replace("/", "-")
        shutil.copytree(done_ctx.runs / "sdrl", root / "sdrl")
        cfg = {**done_ctx.cfg, "paths": {**done_ctx.cfg["paths"], "runs": str(root)}}
        cfg["v10"] = {**cfg["v10"], "early_stop": stop,
                      "generator": {**cfg["v10"]["generator"], "save_problems": {"ar": 1, "diffusion": 1}}}
        ctx = Context(cfg, root=done_ctx.root)
        ctx.judge_factory = FakeJudge
        task = next(t for t in build_queue(ctx) if t["id"] == tid)
        shutil.rmtree(root / "sdrl" / tid)
        rt = hard_first(tiny)
        ctx.nemotron_factory = lambda rt=rt: rt
        if "pilot" in tid:                      # one well-formed answer is enough for "not broken"
            ctx.cfg["v10"]["early_stop"] = {**stop, "min_problems": 2}
        with monkeypatch.context() as m:        # the old rule: fails, and fails again from the saved rows
            m.setattr(v10, "early_stop", lambda *a, **k: old_early_stop(*a, **k))
            m.setitem(ctx.cfg["v10"], "early_stop", stop)
            real = v10.sample_shard
            m.setattr(v10, "sample_shard", lambda *a, **k: real(*a, **{**k, "strict": True}))
            for _ in range(2):
                with pytest.raises(v10.EarlyStop):
                    execute(ctx, task)
        res = execute(ctx, task)                # the new rule continues from the saved rows to the end
        assert "stopped_early" not in res and res["samples"] == task["params"]["problems"] * 4
        assert 0 < res["wellformed"] < res["samples"] and res["not_wellformed"]["no end token"] >= 4


def test_shards_cut_by_the_first_rule_are_continued(tiny, tmp_path, monkeypatch):
    from sdrl import v10
    from sdrl.grid import Context, build_queue, execute
    from sdrl.judge import FakeJudge
    from sdrl.measure import read_rows
    from sdrl.util import read_json, write_json
    ctx = world_ctx(tiny, tmp_path, "adds", {"early_stop": {"min_wellformed": 0.9, "min_rows": 4, "min_problems": 1},
                                             "generator": {"save_problems": {"ar": 1, "diffusion": 1}}})
    run_v10(ctx, only=lambda t: t["kind"] in ("data", "v10_check"))
    base = ctx.runs / "sdrl" / "v10" / "pilot"
    ids = [f"v10/pilot/gen/{k}/shard00" for k in ("a1-t0.6", "d-t1-b8-th0.7")]
    q = {t["id"]: t for t in build_queue(ctx)}
    with monkeypatch.context() as m:
        m.setattr(v10, "early_stop", lambda *a, **k: old_early_stop(*a, **k))
        for tid in ids:
            rt = hard_first(tiny)
            ctx.nemotron_factory = lambda rt=rt: rt
            ctx._runtime.clear()
            assert execute(ctx, q[tid])["stopped_early"]
    for tid in ids:                              # as the old code wrote it
        f = ctx.runs / "sdrl" / tid / "COMPLETE.json"
        write_json(f, {k: v for k, v in read_json(f).items() if k not in ("stop_rule", "wellformed", "not_wellformed")})
    old = {tid: read_rows(ctx.runs / "sdrl" / tid / "samples.jsonl.gz") for tid in ids}
    judge = base / "judge" / "a1-t0.6"
    judge.mkdir(parents=True)
    write_json(judge / "COMPLETE.json", {"key": "a1-t0.6", "approaches": 9.0})      # judged on the cut stream

    ctx.cfg["v10"]["early_stop"] = {"min_wellformed": 0.3, "min_rows": 8, "min_problems": 2}

    def fresh():
        c = Context(ctx.cfg, root=ctx.root)
        c.judge_factory = FakeJudge
        c.nemotron_factory = lambda: make_runtime(tiny["tokenizer"], "adds")
        return c
    new = fresh()
    assert not any(new.done(q[t]) for t in ids) and new.complete(ids[0]) is None
    assert not new.done(q["v10/pilot/judge/a1-t0.6"])
    ran = run_v10(new, until=lambda t: t["id"].startswith("v10/pilot/gen/d-test"))
    assert set(ids) <= set(ran) and "v10/pilot/judge/a1-t0.6" in ran and len(ran) == len(set(ran))
    for tid in ids:
        rec = new.complete(tid)
        rows = read_rows(ctx.runs / "sdrl" / tid / "samples.jsonl.gz")
        assert rec["samples"] == 8 and rec["continued_after_stop"] and "stopped_early" not in rec
        assert [r for r in rows if r["pid"] == old[tid][0]["pid"]] == old[tid]                 # the saved rows are kept
    assert new.complete("v10/pilot/judge/a1-t0.6")["stop_rule"] == v10.STOP_RULE
    assert new.complete("v10/pilot/choose")["stats"]["a1-t0.6"]["unusable"] is None
    f = ctx.runs / "sdrl" / ids[1] / "COMPLETE.json"                 # after the choice nothing is opened again
    write_json(f, {"stopped_early": "x"})
    assert fresh().done(q[ids[1]])


def test_killed_grpo_run_continues_from_its_checkpoint(adds, tiny, tmp_path):
    """The 600-update run of v1.0 on its tiny schedule (4 updates, a snapshot after every update): killed after the
    second update, started again, same final policy and the same recorded rewards as the uninterrupted run."""
    import shutil
    from sdrl.grid import Context, build_queue, execute
    from sdrl.judge import FakeJudge
    done_ctx, _ = adds
    tag = done_ctx.cfg["v10"]["study"]["student"].rstrip("/").split("/")[-1].lower()
    rid, sid = f"v10/grpo/{tag}/gsm8k/AD/s1", f"v10/sft/{tag}/gsm8k/AD/s1"
    shutil.copytree(done_ctx.runs / "sdrl", tmp_path / "runs" / "sdrl",
                    ignore=lambda d, names: [n for n in names if d.endswith("/AD/s1") and n not in ("COMPLETE.json", "run")
                                             and "grpo" in d] + (["eval", "track"] if "grpo" in d and d.endswith("/AD/s1") else []))
    shutil.rmtree(tmp_path / "runs" / "sdrl" / rid)
    ctx = Context({**done_ctx.cfg, "paths": {**done_ctx.cfg["paths"], "runs": str(tmp_path / "runs")}}, root=done_ctx.root)
    ctx.judge_factory = FakeJudge
    assert ctx.complete(sid) is not None and ctx.complete(rid) is None
    task = next(t for t in build_queue(ctx) if t["id"] == rid)
    assert task["params"]["updates"] == 4 and task["params"]["track"] is True
    seen = {"n": 0}

    def report(**info):
        if info.get("stage") == "training" or "update" in info or info.get("done") is not None:
            seen["n"] += 1
        if (ctx.runs / "sdrl" / rid / "run" / "snapshots" / "u2.pt").exists():
            raise Killed()
    real = ctx.report
    ctx.report = report
    with pytest.raises(Killed):
        execute(ctx, task)
    ctx.report = real
    run = ctx.runs / "sdrl" / rid / "run"
    state = json.loads((run / "latest.json").read_text())
    assert state["step"] >= 2 and not (ctx.runs / "sdrl" / rid / "COMPLETE.json").exists()
    again = Context(ctx.cfg, root=ctx.root)
    result = execute(again, task)
    first = done_ctx.complete(rid)
    assert result["updates"] == 4 and result["final_policy_hash"] == first["final_policy_hash"]
    assert result["train_rewards"] == first["train_rewards"] and [s["step"] for s in result["snapshots"]] == [1, 2, 3]
    assert [s["sha256"] for s in result["snapshots"]] == [s["sha256"] for s in first["snapshots"]]


def test_temperature_whose_a2_stream_stopped_early_is_not_chosen(tiny, tmp_path):
    """A2 is the baseline of H1 and H2 at the chosen temperature: with fewer A2 samples the comparison would lean
    to the diffusion mode, so such a temperature is unusable for A."""
    from sdrl.grid import build_queue, execute
    ctx = world_ctx(tiny, tmp_path, "adds", {"early_stop": {"min_wellformed": 0.9, "min_rows": 4, "min_problems": 1},
                                             "pilot": {"shard_problems": 4}})
    run_v10(ctx, only=lambda t: t["kind"] in ("data", "v10_check"))
    bad = make_runtime(tiny["tokenizer"], "adds")
    bad.model._text = lambda *a, **k: ("Let me think about " + "this " * 30, "cap")    # never an end token
    ctx.nemotron_factory = lambda: bad
    ctx._runtime.clear()
    for t in build_queue(ctx):
        if t["id"].startswith("v10/pilot/gen/a2-t0.6/"):
            assert "stopped early" in execute(ctx, t)["stopped_early"]
    ctx.nemotron_factory = lambda: make_runtime(tiny["tokenizer"], "adds")
    ctx._runtime.clear()
    ctx.cfg["v10"]["early_stop"] = {"min_wellformed": 0.3, "min_rows": 8, "min_problems": 2}   # the other streams: as registered
    run_v10(ctx, until=lambda t: t["id"].startswith("v10/pilot/gen/d-test"))
    c = ctx.complete("v10/pilot/choose")
    assert c["stats"]["a1-t0.6"]["unusable"].startswith("the A2 stream of this temperature stopped early")
    assert c["stats"]["a1-t1"]["a2_unusable"] is None and c["stats"]["a1-t1"]["unusable"] is None
    assert "a1-t0.6" not in c["a"]["eligible"] and c["a"]["chosen"] == "a1-t1"


# ---------------------------------------------------------------- records of the plan of 2026-12-27
def table(path):
    import csv
    with open(path) as handle:
        return list(csv.DictReader(handle))


def lines_of(path):
    import gzip
    with gzip.open(path, "rt") as handle:
        return [json.loads(x) for x in handle]


def test_records_files_and_denominators(adds):
    from sdrl import analysis as A
    from sdrl import v10
    ctx, _ = adds
    before = {p: p.read_bytes() for p in (ctx.runs / "sdrl/v10").rglob("COMPLETE.json")}
    (ctx.runs / "queue-logs").mkdir(exist_ok=True)
    log = ctx.runs / "queue-logs" / "t.jsonl"
    log.write_text(json.dumps({"task": "v10/pilot/gen/a1-t1/shard00", "hours": 0.5, "gpus": 1}) + "\n")
    try:
        path, result = A.write_analysis(ctx, ctx.runs / "analysis" / "analysis.json")
    finally:
        log.unlink()
    rec, base = result["v10_records"], path.parent / "v10"
    assert not [k for k, v in rec.items() if isinstance(v, dict) and "error" in v], rec
    assert before == {p: p.read_bytes() for p in (ctx.runs / "sdrl/v10").rglob("COMPLETE.json")}   # results untouched
    d = ctx.complete("v10/pilot/decide")
    # H1: the four counts add up to the denominator and repeat the registered b and c
    pilot, h1 = table(base / "pilot.csv"), rec["pilot"]["h1"]
    assert len(pilot) == len(v10.pilot_ids(ctx)) and sum(h1.values()) == d["h1"]["a1_unsolved"]
    assert (h1["D only"], h1["A2 only"]) == (d["tests"]["H1"]["b"], d["tests"]["H1"]["c"])
    assert {r["h1"] for r in pilot if r["half"] == "choosing"} == {"not tested (choosing half)"}
    tested = [r for r in pilot if r["h2"] == "tested"]
    assert len(tested) == rec["pilot"]["h2_problems"] == d["tests"]["H2"]["problems"]
    assert abs(sum(int(r["j1_d_new"]) - int(r["j1_a2_new"]) for r in tested) / len(tested) - d["tests"]["H2"]["mean"]) < 1e-9
    gate = json.loads((base / "gate.json").read_text())
    assert gate["passed"] and gate["left_out"] == {} and gate["h1_denominators"]["neither"] == h1["neither"]
    # selection: every pool problem, and the reason of every excluded one
    sel, rows = ctx.complete("v10/select"), table(base / "selection.csv")
    assert len(rows) == sel["pool"] and sum(r["eligible"] == "1" for r in rows) == sel["problems"]
    assert all(bool(r["lacks"]) != (r["eligible"] == "1") for r in rows)
    h = rec["selection"]["hi_lo"]
    assert h["problems"] - h["same_group_count"] == sel["hi_above_lo_problems"] and h["same_solutions"] <= h["same_group_count"]
    assert {c: round(v, 9) for c, v in h["groups"].items()} == {c: round(v, 9) for c, v in sel["groups_covered"].items()}
    # solutions: ids, groups of the pool judge and the conditions that train on them
    sols, pairs = lines_of(base / "solutions.jsonl.gz"), lines_of(base / "pairs.jsonl.gz")
    data = json.loads((ctx.runs / "sdrl/v10/select/selected.json").read_text())["selected"]
    pid = next(iter(data))
    from sdrl.v10_records import solution_id
    for cond, src in v10.SOURCES.items():
        for x in data[pid][src]:
            assert any(s["id"] == solution_id(pid, x) and cond in s["trained_in"] for s in sols)
    known = {(s["problem"], s["id"]) for s in sols}
    assert pairs and all((p["problem"], p["a"]) in known and (p["problem"], p["b"]) in known for p in pairs)
    assert all(p["same"] in (True, False) for p in pairs)
    assert {p["task"].split("/")[1] for p in pairs} == {"pilot", "judge"}
    # stored H2 group counts come out again from the rebuilt groups
    joint = v10.h2_inputs(ctx)
    per = json.loads((ctx.runs / "sdrl/v10/pilot/judge/h2/j1/h2.json").read_text())
    for q in joint:
        assert per[q]["groups"] == len({s["groups"]["v10/pilot/judge/h2/j1"] for s in sols
                                        if s["problem"] == q and "v10/pilot/judge/h2/j1" in s["groups"]})
    # students, differences, cost, manuscript files
    st = table(base / "student_metrics.csv")
    assert len(st) == len(v10.rl_runs(ctx.cfg, ctx)) and {r["state"] for r in st} == {"finished"}
    assert all(r["grpo_pass@1"] != "" and r["sft_updates"] != "" for r in st)
    diffs = rec["differences"]["v10-primary"]
    assert set(diffs) == {"AD - AA", "HI - LO", "AD - AX", "AD - AP", "DD - AA", "AD - R", "AA - R", "AX - AA", "AP - AA"}
    assert set(rec["differences"]["v10-rep"]) == {"AD - AA", "AD - R", "AA - R"}
    u, done = rec["unsolved"], ctx.complete("v10/unsolved")
    assert u["never_solved"] == done["never_solved"] and u["with_solution"]["A1 or D"] == done["with_solution"]["A1 or D"]
    assert u["with_solution"]["D"] <= u["with_solution"]["A1 or D"]
    cost = {r["stage"]: r for r in rec["costs"]["stages"]}
    assert cost["pilot"]["measured"] == 0.5 and cost["total"]["remaining_planned"] == 0
    assert rec["costs"]["speed"]["sampling, AR mode"]["tasks"] == 1
    for name in ("tab-pool", "tab-main", "tab-pilot-grid", "tab-cost", "fig-track"):
        assert "\\begin{t" in (base / f"{name}.txt").read_text()
    assert "pending" not in (base / "tab-pool.txt").read_text()
    assert (base / "tab-main.txt").read_text().count("pending") == 8         # pass@16 only: the tiny evaluation has fewer samples
    text = A.report_text(result)
    part = text[text.index("records (files in"):]
    for words in ("two different samplers", "H1 problems without a verified A1 sample", "eligible problems", "HI and LO on",
                  "without any equation", "AD - R", "GPU hours"):
        assert words in part, words
    # a second report does not write the solution files again
    stamp = (base / "solutions.jsonl.gz").stat().st_mtime_ns
    A.write_analysis(ctx, path)
    assert (base / "solutions.jsonl.gz").stat().st_mtime_ns == stamp


def test_records_after_a_failed_gate_name_what_was_left_out(same):
    from sdrl import analysis as A
    ctx, _ = same
    path, result = A.write_analysis(ctx, ctx.runs / "analysis" / "analysis.json")
    rec, base = result["v10_records"], path.parent / "v10"
    assert not [k for k, v in rec.items() if isinstance(v, dict) and "error" in v], rec
    st = table(base / "student_metrics.csv")
    gone = [r for r in st if r["state"] == "left out"]
    assert {r["condition"] for r in gone} == {"AD", "HI", "LO", "DD"} and all("gate not passed" in r["reason"] for r in gone)
    assert all(r["grpo_pass@1"] == "" for r in gone)                          # a run left out is no zero
    assert "left out" in (base / "tab-main.txt").read_text() and "left out" in (base / "tab-pool.txt").read_text()
    assert rec["differences"]["v10-primary"]["AD - AA"]["status"].startswith("left out")
    assert "hi_lo" not in rec["selection"] and rec["unsolved"] is None
    assert rec["reading"] == ["gate not passed: H3 and H4 are not tested; no claim about students trained on diffusion "
                              "solutions"]


def test_records_before_any_run(main):
    from sdrl import analysis as A
    path, result = A.write_analysis(main, main.runs / "analysis" / "analysis.json")
    rec = result["v10_records"]
    assert not [k for k, v in rec.items() if isinstance(v, dict) and "error" in v], rec
    assert rec["pilot"] is None and rec["gate"] is None and rec["reading"] is None
    assert rec["problems"]["choosing"]["problems"] == rec["problems"]["test"]["problems"] == 100
    cost = {r["stage"]: r for r in rec["costs"]["stages"]}
    for stage in ("check", "pilot", "generation", "selection", "students", "unsolved", "total"):   # table 8
        assert abs(cost[stage]["remaining_planned"] - cost[stage]["registered_estimate"]) < 0.1, stage
        assert cost[stage]["measured"] is None
    text = A.report_text(result)
    assert "DEVIATION: the registration says" in text and "not yet, H3 or H4 is open" in text
    assert table(path.parent / "v10" / "student_metrics.csv")[0]["state"] == "pending"


def test_reading_follows_the_registered_outcomes():
    from sdrl.v10_records import reading
    res = lambda a, b: {"decision": {}, "tests": {"H3": {"supported": a}, "H4": {"supported": b}}}     # noqa: E731
    ax = lambda lo: {"s": {"AD - AX": {"ci95": [lo, 2.0]}}}                                            # noqa: E731
    assert reading(res(None, True), {}, "s") is None and reading({"decision": None}, {}, "s") is None
    assert "do not say that diversity carries it" in reading(res(True, False), ax(0.1), "s")[0]
    assert "larger than with another AR family" in reading(res(True, False), ax(0.1), "s")[1]
    assert "do not claim an advantage of its own" in reading(res(True, True), ax(-0.1), "s")[1]
    assert "how solutions are chosen" in reading(res(False, True), {}, "s")[0]
    assert "withdraw" in reading(res(False, False), {}, "s")[0]


def test_equation_sets_empty_order_and_notation():
    from sdrl.diversity import equations
    from sdrl.v10 import equation_groups
    from sdrl.v10_records import no_equations
    assert equations("We argue by symmetry, so the answer follows.") == frozenset()
    assert equations("3 + 4 = 7") == equations("4 + 3 = 7") == equations("$3+4=7$") == equations("3.0 + 4 = 7")
    assert equations("3 + 4 = 7") != equations("10 - 3 = 7")
    words = ["By symmetry it is seven.", "Counting gives seven.", "3 + 4 = 7"]
    assert equation_groups(words) == [[0, 1], [2]]            # solutions without an equation share one group
    assert no_equations([words, ["3 + 4 = 7"], []]) == {
        "problems": 2, "solutions": 4, "share_without_equation": 0.5, "problems_with_such_a_group": 1,
        "problems_all_in_that_group": 0}
