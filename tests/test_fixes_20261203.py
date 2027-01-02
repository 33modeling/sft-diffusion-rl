"""Fixes made before any run (2026-12-03): judge inputs of generator samples use "verified"; the registered tests
report "incomplete" when a registered seed has no value and "degenerate" when every difference is equal (no p = 0);
the secondary common-subset approach count; the answer-conditioned infilling body stops at its first end token; a
worker whose lease was taken over stops before writing; tracking covers all four studies every 25 updates; the
intermediate records of every arm, study and seed are exported (training-batch rewards and held-out values apart)."""
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def test_judge_inputs_use_verified_for_generators():
    from sdrl.grid import judge_inputs
    rows = [{"pid": "p", "j": 0, "text": "a", "correct": 1, "verified": 1},
            {"pid": "p", "j": 1, "text": "b", "correct": 1, "verified": 0},    # correct but unfinished / no marker
            {"pid": "p", "j": 2, "text": "c", "correct": 0, "verified": 0}]
    q = lambda i: "question"   # noqa: E731
    got = judge_inputs(None, rows, ["p"], q, samples=16, key="pid", field="verified")
    assert got[0]["texts"] == ["a"]
    assert judge_inputs(None, rows, ["p"], q, samples=16, key="pid")[0]["texts"] == ["a", "b"]   # student evals


def test_pilot_judge_and_stats_read_verified():
    import inspect
    from sdrl import grid
    assert '"pid", "verified")' in inspect.getsource(grid.judge_sets)   # run_judge's inputs (v0.3 refactor)
    assert 'r["verified"] and r["j"] < J["samples"]' in inspect.getsource(grid.pilot_stats)


def test_paired_t_degenerate_has_no_p():
    from sdrl import stats
    r = stats.paired_t([2.0] * 8, "greater")
    assert r["p"] is None and r["t"] is None and r["status"] == "degenerate"
    r = stats.noninferiority([0.0] * 5, 1.0)
    assert r["p"] is None and r["status"] == "degenerate"
    assert stats.paired_t([1.0, 2.0, 3.0])["status"] == "ok"


def _values(seeds, missing=(), equal=False):
    out = {}
    for s in seeds:
        for cond in ("B", "D"):
            if cond == "B" and s in missing:
                continue
            base = 0.40 + (0.0 if equal else 0.001 * s)
            out[("primary", "grpo", cond, s)] = {"pass@1": base + (0.03 if cond == "B" else 0.)}
    return out


def test_missing_seed_makes_test_incomplete():
    from sdrl.analysis import test
    seeds = [11, 22, 33, 44]
    r = test(_values(seeds, missing=(33,)), "primary", "grpo", "pass@1", "B", "D", seeds=seeds)
    assert r["status"] == "incomplete" and r["missing_seeds"] == [33] and r["p"] is None and r["n"] == 3
    assert r["seeds"] == [11, 22, 44]
    r = test(_values(seeds, equal=True), "primary", "grpo", "pass@1", "B", "D", seeds=seeds)
    assert r["status"] == "degenerate" and r["p"] is None and abs(r["mean"] - 3) < 1e-9


def test_incomplete_member_blocks_holm_and_support(tmp_path):
    from sdrl.analysis import analyze
    from sdrl.grid import Context, load_config
    from test_analysis import plant
    ctx = Context(load_config(overrides={"paths": {"runs": str(tmp_path / "runs")}}), root=ROOT)
    plant(ctx)
    tag = "qwen2.5-1.5b"
    (ctx.runs / "sdrl" / f"grpo/{tag}/math/Cp/s88/eval/COMPLETE.json").unlink()   # one seed of C' not measured
    r = analyze(ctx)["studies"]["primary"]
    assert r["H2"]["status"] == "incomplete" and r["H2"]["missing_seeds"] == [88] and r["H2"]["supported"] is None
    assert r["H1"]["p"] is not None and r["H1"]["p_holm"] is None and r["H1"]["supported"] is None


def test_common_subset_secondary(tmp_path):
    from sdrl.judge import common_subset, problem_counts
    clusters_b = {"p": {"groups": [[0], [1]], "count": 2}, "q": {"groups": [[0, 1, 2]], "count": 1},
                  "r": {"groups": [[0]], "count": 1}}
    clusters_a = {"p": {"groups": [[0, 1]], "count": 1}, "q": {"groups": [[0]], "count": 1},
                  "r": {"groups": [[0], [1], [2]], "count": 3}}
    cb, ca = problem_counts(clusters_b), problem_counts(clusters_a)
    assert cb == {"p": 2, "q": 1} and ca == {"p": 1, "r": 3}
    ids, (mb, ma) = common_subset([cb, ca])
    assert ids == ["p"] and (mb, ma) == (2, 1)
    # in the analysis: approaches_common next to the registered approaches, from the judges' clusters.json
    from sdrl.analysis import analyze
    from sdrl.grid import Context, build_queue, load_config
    from test_analysis import plant
    ctx = Context(load_config(overrides={"paths": {"runs": str(tmp_path / "runs")}}), root=ROOT)
    plant(ctx)
    for t in build_queue(ctx):
        p = t["params"]
        if t["kind"] == "judge" and p.get("phase") == "sft" and p.get("study") == "primary":
            # B: 3 approaches on every problem it solves (p0..p9); A and C': 2 approaches but more problems (p0..p19)
            n, c = (10, 3) if p["condition"] == "B" else (20, 2)
            clusters = {f"p{i}": {"groups": [[k] for k in range(c)], "count": c} for i in range(n)}
            (ctx.dir(t) / "clusters.json").write_text(json.dumps({"final": clusters}))
    r = analyze(ctx)["studies"]["primary"]["H3"]
    sec = r["common_subset"]["approaches_common B-A"]
    assert sec["n"] == 8 and abs(sec["mean"] - 1) < 1e-9 and sec["common_problems"] == [10] * 8
    assert sec["status"] == "degenerate"          # every seed differs by exactly 1: no p-value
    assert set(r["common_subset"]) == {"approaches_common B-C′", "approaches_common B-A"}


def test_infill_body_stops_at_first_end_token():
    from sdrl.runtime import infill_body
    EOS, IM_END, PAD, MASK = 0, 1, 2, 3
    assert infill_body([10, 11, EOS, 12, 13], [EOS, IM_END], {EOS, PAD, MASK}) == [10, 11]
    assert infill_body([10, IM_END, 12], [EOS, IM_END], {PAD}) == [10]
    assert infill_body([10, PAD, 11, MASK, 12], [EOS, IM_END], {PAD, MASK}) == [10, 11, 12]
    assert infill_body([EOS, 10, 11], [EOS], {EOS}) == []


def test_lease_takeover_stops_writes(tmp_path):
    import pytest
    from sdrl.grid import Context, LeaseLost, load_config
    from sdrl.lease import Leases
    from sdrl.train import Run
    t = {"id": "grpo/x/math/B/s1", "pair": "sdrl", "kind": "grpo", "block": "grpo", "hours": 1.}
    mine = Leases(tmp_path, worker="host:gpu0:pid1", beat=0.05, stale=0.2)
    lease = mine.acquire(t)
    assert lease is not None and lease.check()
    lease._stop.set()                       # this worker stalls: no heartbeat
    lease._thread.join(timeout=2)
    time.sleep(0.3)
    other = Leases(tmp_path, worker="host:gpu1:pid2", beat=60, stale=0.2)
    taken = other.acquire(t)
    assert taken is not None
    assert lease.check() is False and lease.lost
    ctx = Context(load_config(), root=tmp_path)
    ctx.lease = lease
    with pytest.raises(LeaseLost):
        ctx.check_lease()
    with pytest.raises(LeaseLost):
        ctx.report(stage="sampling")
    run = Run(None, {"kind": "x", "steps": []}, tmp_path / "run", guard=ctx.check_lease)
    with pytest.raises(LeaseLost):
        run.guard()
    lease.release()                          # must not remove the new owner's lease
    assert (other.root / "sdrl__grpo~x~math~B~s1" / "owner.json").exists()
    assert json.loads((other.root / "sdrl__grpo~x~math~B~s1" / "owner.json").read_text())["worker"] == "host:gpu1:pid2"
    taken.release()


def test_lease_directory_removed_is_lost(tmp_path):
    import shutil
    from sdrl.lease import Leases
    t = {"id": "sft/x", "pair": "sdrl", "kind": "sft", "block": "sft", "hours": 1.}
    lease = Leases(tmp_path, worker="w1", beat=60).acquire(t)
    shutil.rmtree(lease.path)
    assert lease.check() is False
    lease.release()


def test_tracking_every_25_in_all_studies():
    from sdrl.grid import Context, build_queue, load_config, snapshot_steps, track_steps
    cfg = load_config()
    assert cfg["track"]["every"] == 25 and cfg["grpo"]["curve_every"] == 25
    assert snapshot_steps(cfg) == [25, 50, 75, 100, 125, 150, 175]
    assert track_steps(cfg) == [25, 50, 75, 100, 125, 150, 175, 200]
    ctx = Context(cfg, root=ROOT)
    tasks = [t for t in build_queue(ctx) if not t["id"].startswith(("v03/", "v05/", "v06/", "v08/", "v10/", "v12/", "v13/", "v14/"))]   # v0.3 long RL, v0.5, v0.8: tests/test_v03.py, test_v05.py
    grpo = [t for t in tasks if t["kind"] == "grpo"]
    track = {t["id"] for t in tasks if t["kind"] == "track"}
    assert len(grpo) == 138 and all(t["id"] + "/track" in track for t in grpo)
    assert {t["params"]["study"] for t in grpo} == {"primary", "rep-gsm8k", "rep-qwen3", "rep-olmo"}
    judged = {t["id"] for t in tasks if t["id"].endswith("/track/judge")}
    assert len(judged) == 48 and all("/math/" in i and "qwen2.5-1.5b" in i for i in judged)


def plant_intermediate(ctx, skip=()):
    """GRPO and track COMPLETE records for every run of the queue (synthetic values)."""
    from sdrl.grid import build_queue, track_steps
    cfg = ctx.cfg
    steps = track_steps(cfg)
    for t in build_queue(ctx):
        if t["kind"] not in ("grpo", "track") or t["id"] in skip:
            continue
        out = ctx.dir(t)
        out.mkdir(parents=True, exist_ok=True)
        if t["kind"] == "grpo":
            rec = {"updates": cfg["grpo"]["updates"], "curve": [],
                   "train_rewards": [{"update": u, "reward_mean": 0.3, "identical_groups": 0.5, "responses": 128}
                                     for u in range(1, cfg["grpo"]["updates"] + 1)]}
        else:
            rec = {"snapshots": [{"step": u, "pass@1": 0.4, "pass@k": [0.4] * 16, "adapter_sha256": "x"}
                                 for u in steps]}
        (out / "COMPLETE.json").write_text(json.dumps(rec))


def test_intermediate_export_every_arm_study_and_25_updates(tmp_path):
    from sdrl.analysis import HELDOUT_SERIES, TRAIN_SERIES, check_intermediate, intermediate, write_intermediate
    from sdrl.grid import Context, load_config
    # the main study's runs (the v0.3 long runs and their check: tests/test_v03.py)
    ctx = Context(load_config(overrides={"paths": {"runs": str(tmp_path / "runs")}, "v03": {"enabled": False}}),
                  root=ROOT)
    plant_intermediate(ctx)
    recs = [r for r in intermediate(ctx) if r["study"] not in ("rep-olmo-math", "primary-diversity", "primary-paths", "primary-tailsft")]   # v0.5 runs: tests/test_v05.py
    assert len(recs) == 6 * (8 + 5 + 5 + 5)
    assert {r["study"] for r in recs} == {"primary", "rep-gsm8k", "rep-qwen3", "rep-olmo"}
    assert {r["condition"] for r in recs} == {"A", "B", "C", "C′", "D", "E"}
    for r in recs:
        assert [q["update"] for q in r[TRAIN_SERIES]["points"]] == list(range(1, 201))
        assert [q["update"] for q in r[HELDOUT_SERIES]["points"]] == list(range(25, 201, 25))
        assert r[HELDOUT_SERIES]["missing"] == [] and r[TRAIN_SERIES]["missing"] == []
    assert check_intermediate(recs, ctx.cfg) == []
    rows = write_intermediate(tmp_path / "i.jsonl", recs)
    assert len(rows) == len(recs) * (200 + 8)
    # a missing held-out point is listed (never filled in) and the check names it
    from sdrl.grid import grpo_id
    st = ctx.cfg["studies"][2]
    path = ctx.runs / "sdrl" / (grpo_id(st, "E", 33) + "/track") / "COMPLETE.json"
    rec = json.loads(path.read_text())
    rec["snapshots"] = [s for s in rec["snapshots"] if s["step"] != 100]
    path.write_text(json.dumps(rec))
    ctx = Context(ctx.cfg, root=ROOT)          # COMPLETE records are cached per context
    recs = intermediate(ctx)
    bad = [r for r in recs if r["study"] == "rep-qwen3" and r["condition"] == "E" and r["seed"] == 33][0]
    assert bad[HELDOUT_SERIES]["missing"] == [100]
    problems = check_intermediate(recs, ctx.cfg)
    assert len(problems) == 1 and "rep-qwen3 E s33" in problems[0]
    rows = write_intermediate(tmp_path / "j.jsonl", recs)
    assert sum(r["status"] == "not measured" for r in rows) == 1
    # a 32-update interval or an untracked study fails the check
    cfg = json.loads(json.dumps(ctx.cfg))
    cfg["track"]["every"] = 32
    assert any("track.every 32" in p for p in check_intermediate(recs, cfg))
