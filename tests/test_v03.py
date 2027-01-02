"""sft-diffusion-v0.3 additions (src/sdrl/v03.py, docs/DESIGN-v0.3.md) on the real configs (no model is loaded):
the main queue is unchanged task for task, the v0.3 tasks come last with their dependencies in the queue, the
planned GPU hours, the pairwise judge agreement, the intermediate-record check of the long runs, and the
registration. The end-to-end run on tiny CPU models is in tests/test_e2e_tiny.py (test_v03_additions)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ctx(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


def test_main_queue_unchanged_and_v03_last(ctx):
    from sdrl.grid import Context, build_queue
    q = [t for t in build_queue(ctx) if not t["id"].startswith(("v05/", "v06/", "v07/", "v08/", "v10/", "v12/", "v13/", "v14/"))]   # test_v05.py, test_v06.py, test_v07.py
    off = Context({**ctx.cfg, "v03": {**ctx.cfg["v03"], "enabled": False},
                   "v04": {**ctx.cfg["v04"], "enabled": False}, "v05": {**ctx.cfg["v05"], "enabled": False},
                   "v06": {**ctx.cfg["v06"], "enabled": False}, "v07": {**ctx.cfg["v07"], "enabled": False},
                   "v08": {**ctx.cfg["v08"], "enabled": False}, "v10": {**ctx.cfg["v10"], "enabled": False},
                   "v12": {**ctx.cfg["v12"], "enabled": False}, "v13": {**ctx.cfg["v13"], "enabled": False}, "v14": {**ctx.cfg["v14"], "enabled": False}},
                  root=ROOT)
    off.runs = ctx.runs
    base = build_queue(off)
    assert len(base) == 3150 and q[:len(base)] == base      # ids, dependencies, parameters, estimates
    v04 = [t for t in q[len(base):] if t["id"].startswith("v04/")]   # between the main queue and v0.3 (test_v04.py)
    extra = q[len(base) + len(v04):]
    assert q[len(base):len(base) + len(v04)] == v04
    assert all(t["id"].startswith("v03/") for t in extra)
    ids = {t["id"] for t in q}
    assert all(d in ids for t in extra for d in t["deps"])
    blocks = {}
    for t in extra:
        b = blocks.setdefault(t["block"], [0, 0.])
        b[0] += 1
        b[1] += t["hours"] * t["gpus"]
    assert {b: n for b, (n, _) in blocks.items()} == {"v03-rl": 128, "v03-judge": 75, "v03-fit": 4}
    assert abs(sum(h for _, h in blocks.values()) - 259.4) < 0.5, blocks     # README / DESIGN-v0.3 table
    by = {t["id"]: t for t in extra}
    g = by["v03/grpo/qwen2.5-1.5b/math/B/s11"]
    assert g["deps"] == ["sft/qwen2.5-1.5b/math/B/s11"] and g["params"]["updates"] == 600
    assert g["params"]["study"] == "primary-long" and g["params"]["track"] is True
    assert {t["params"]["condition"] for t in extra if t["kind"] == "grpo"} == {"A", "B", "Cp", "D"}
    j = by["v03/judge2/sft/qwen2.5-1.5b/math/Cp/s88/eval/judge"]
    assert j["params"]["judge_model"] == "microsoft/phi-4" and j["params"]["compare"] in j["deps"]
    assert "study" not in j["params"]     # not mixed into the registered judge's tables
    assert len([t for t in extra if t["id"].startswith("v03/judge2/pilot/judge/")]) == 25
    # main-study GRPO tasks carry neither override: their plan (and plan hash) stays as before
    assert not any("updates" in t["params"] or "track" in t["params"] for t in base if t["kind"] == "grpo")


def test_long_steps_every_25_up_to_600(ctx):
    from sdrl.v03 import long_steps
    s = long_steps(ctx.cfg)
    assert s[0] == 25 and s[-1] == 600 and len(s) == 24 and all(b - a == 25 for a, b in zip(s, s[1:]))


def test_agreement_and_kappa():
    from sdrl.judge import Cache, pair_key
    from sdrl.v03 import agreement, key_model
    texts = ["x = 1", "y = 2", "z = 3", "x = 1 "]      # the last equals the first after normalization: left out
    inputs = [{"id": "p", "problem": "Q", "texts": texts}]
    c1, c2 = Cache(None), Cache(None)
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4) if (i, j) != (0, 3)]
    first = {(0, 1): True, (0, 2): False, (1, 2): False, (1, 3): True, (2, 3): False}
    second = {(0, 1): True, (0, 2): True, (1, 2): False, (1, 3): True, (2, 3): False}
    for (i, j) in pairs:
        c1.add([{"key": pair_key("m1", "Q", texts[i], texts[j]), "same": first[(i, j)], "p_same": 0.}])
        c2.add([{"key": pair_key("/copy/m2", "Q", texts[i], texts[j]), "same": second[(i, j)], "p_same": 0.}])
    assert key_model(c2, inputs, ["m2", "/copy/m2", None]) == "/copy/m2"
    a = agreement(inputs, c1, "m1", c2, "/copy/m2")
    po, pa, pb = 4 / 5, 2 / 5, 3 / 5
    pe = pa * pb + (1 - pa) * (1 - pb)
    assert a["pairs"] == 5 and a["missing"] == 0 and a["agreement"] == pytest.approx(po)
    assert a["kappa"] == pytest.approx((po - pe) / (1 - pe))
    assert agreement(inputs, c1, "m1", c2, "m2")["missing"] == 5      # wrong key model: nothing found, nothing filled


def test_check_flags_missing_long_run_points(ctx):
    from sdrl.analysis import check_intermediate, intermediate
    from sdrl.util import write_json
    from sdrl.v03 import long_runs, long_steps
    st, cond, seed, rid = long_runs(ctx.cfg, ctx)[0]
    write_json(ctx.runs / "sdrl" / rid / "COMPLETE.json", {"updates": 600, "train_rewards": [
        {"update": u, "reward_mean": 0.5, "identical_groups": 0.1, "responses": 128} for u in range(1, 601)]})
    snaps = [{"step": s, "pass@1": 0.4, "pass@k": [0.4] * 16} for s in long_steps(ctx.cfg)]
    write_json(ctx.runs / "sdrl" / (rid + "/track") / "COMPLETE.json", {"snapshots": snaps})
    recs = intermediate(ctx)
    mine = next(r for r in recs if r["study"] == "primary-long" and r["seed"] == seed and r["condition"] == cond)
    assert mine["grpo"] == "complete" and not mine["training_batch_reward"]["missing"]
    assert not mine["heldout_eval"]["missing"] and mine["heldout_eval"]["steps"][-1] == 600
    assert not [p for p in check_intermediate(recs, ctx.cfg) if "primary-long" in p and f"s{seed}" in p]
    write_json(ctx.runs / "sdrl" / (rid + "/track") / "COMPLETE.json", {"snapshots": snaps[:-2]})
    ctx = type(ctx)(ctx.cfg, root=ctx.root)      # COMPLETE records are cached per context
    probs = check_intermediate(intermediate(ctx), ctx.cfg)
    assert any("primary-long" in p and "held-out evaluation missing" in p and "575" in p for p in probs), probs
    # a long run missing from the records is reported
    recs = [r for r in intermediate(ctx) if not (r["study"] == "primary-long" and r["seed"] == seed)]
    assert any(p.startswith("primary-long") and "no record" in p for p in check_intermediate(recs, ctx.cfg))


def test_judge2_decide_reruns_the_pilot_rule(ctx):
    from sdrl import pilot
    from sdrl.util import write_json
    from sdrl.v03 import run_judge2_decide
    keys = [s["key"] for s in pilot.settings(ctx.cfg)]
    stats = {k: {"accuracy": 0.6, "verified": 0.6, "unfinished": 0., "samples": 3200, "approaches": 1.5,
                 "problems_with_2_correct": 150, "equation_sets": 3.} for k in keys}
    dream = [k for k in keys if k.startswith("dream")]
    stats[dream[3]]["approaches"] = 2.0
    first = pilot.decide(stats, ctx.cfg)
    write_json(ctx.runs / "sdrl" / "pilot/decide" / "COMPLETE.json", {"stats": stats, "decision": first})
    for k in keys:   # the second judge ranks another Dream setting first and gives AR' more approaches
        a = 2.5 if k == dream[5] else (2.6 if k == first["ar_prime"]["chosen"] else 1.4)
        write_json(ctx.runs / "sdrl" / f"v03/judge2/pilot/judge/{k}" / "COMPLETE.json", {"approaches": a, "problems": 140})
    out = ctx.runs / "sdrl" / "v03/judge2/pilot/decide"
    out.mkdir(parents=True)
    r = run_judge2_decide(ctx, {"params": {}}, out)
    assert r["decision"]["diffusion"]["chosen"] == dream[5] and first["gate"]["passed"] is True
    assert r["same_as_first"] == {"diffusion": False, "ar_prime": True, "gate": False}
    assert (out / "decision.json").exists() and r["judge"] == "microsoft/phi-4"


def test_registration():
    from sdrl.util import read_json
    pre = read_json(ROOT / "configs" / "prereg.json")
    v = pre["v03"]
    assert set(v["hypotheses"]) == {"H7a", "H7b", "H8"} and v["family"]["H7"] == ["H7a", "H7b"]
    lit = {k: " ".join(x) for k, x in v["literature"].items()}
    assert "2505.24864" in lit["long_rl"] and "2404.13076" in lit["judge2"] and "2402.11192" in lit["fit"]
    assert any("sft-diffusion-v0.3" in h for h in pre["registration_history"])
    assert (ROOT / "docs" / "DESIGN-v0.3.md").exists()
