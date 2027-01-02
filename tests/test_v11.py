"""sft-diffusion-v1.1 (src/sdrl/v11.py): the queue additions, the AR sample count at equal GPU time, both outcomes of the v1.0
gate end to end on the tiny models of test_v10.py, stop and resume of a generation shard, the report, the test sets and the
registration."""
import json
from pathlib import Path

import pytest

import test_v10 as t10
from test_v10 import main, plant  # noqa: F401 - fixture and helper

ROOT = Path(__file__).resolve().parents[1]
GATE = {"gate": {"passed": True}, "measure": "judge"}


def run_all(ctx, until=None):
    """v10 tasks, then v11 tasks, in queue order."""
    from sdrl.grid import build_queue, execute
    t10.run_v10(ctx)
    ran = []
    while True:
        ctx.__dict__.pop("_complete", None)
        todo = [t for t in build_queue(ctx) if t["id"].startswith("v11/") and not ctx.done(t)
                and all(ctx.complete(d) is not None for d in t["deps"])]
        if not todo or (until and until(todo[0])):
            return ran
        execute(ctx, todo[0])
        ran.append(todo[0]["id"])


def world(tiny, root, name):
    ctx = t10.world_ctx(tiny, root, name)
    rows = [{"id": f"amc23:{k}", "set": "amc23", "question": f"Tom has {k + 40} apples and buys 3 more. How many?", "gold": str(k + 43)} for k in range(3)]
    (Path(root) / "data" / "extra").mkdir(parents=True)
    (Path(root) / "data" / "extra" / "tests.json").write_text(json.dumps({"problems": rows}))
    return ctx


@pytest.fixture(scope="module")
def adds(tiny, tmp_path_factory):
    ctx = world(tiny, tmp_path_factory.mktemp("v11-adds"), "adds")
    return ctx, run_all(ctx)


def test_queue_is_empty_before_the_gate_and_last_after_it(main):   # noqa: F811
    from sdrl import v11
    from sdrl.grid import Context, build_queue
    assert not [t for t in build_queue(main) if t["id"].startswith("v11/")]
    plant(main, "v10/pilot/decide", GATE)
    main.cfg["v12"]["enabled"] = main.cfg["v13"]["enabled"] = main.cfg["v14"]["enabled"] = False                                                # v1.2 follows: test_v12.py
    q = build_queue(main)
    mine = [t for t in q if t["id"].startswith("v11/")]
    off = Context({**main.cfg, "v11": {**main.cfg["v11"], "enabled": False}}, root=ROOT)
    off.runs = main.runs
    assert mine and q[:-len(mine)] == build_queue(off) and q[-len(mine):] == mine
    assert not [t for t in mine if t["kind"] == "grpo"]                               # HA waits for v10/select
    ids = main.pool("math")[0][:4000]
    plant(main, "v10/select", {"problems": len(ids)})
    (main.runs / "sdrl/v10/select/selected.json").write_text(json.dumps({"intersection": ids}))
    mine = [t for t in build_queue(main) if t["id"].startswith("v11/")]
    known = {t["id"] for t in build_queue(main)}
    assert all(d in known for t in mine for d in t["deps"]) and len({t["id"] for t in mine}) == len(mine)
    count = lambda k: sum(t["kind"] == k for t in mine)   # noqa: E731
    assert count("grpo") == 16 and count("track") == 16 and count("v11_tests") == 96 + 16
    assert sum(t["params"].get("problems", 0) for t in mine if t["id"].startswith("v11/gen/")) == 4000
    judge = [t for t in mine if t["kind"] == "v11_judge"]
    assert sum(t["params"]["problems"] for t in judge) == 4000 and judge[1]["deps"][0] == "v11/gen/shard016"
    assert max(t["hours"] for t in mine if t["kind"] == "v11_generate") < 2
    hours = {b: round(sum(t["hours"] for t in mine if t["block"] == b), 1) for b in ("v11-pilot", "v11-generate", "v11-students", "v11-tests")}
    print("planned GPU-hours with 4,000 selected problems", hours, round(sum(hours.values()), 1))
    assert v11.rl_runs(main.cfg, main)[0][3] == "v11/grpo/qwen2.5-1.5b/math/HA/s11"
    plant(main, "v10/pilot/decide", {**GATE, "gate": {"passed": False}})
    mine = [t for t in build_queue(main) if t["id"].startswith("v11/")]
    assert {t["params"]["condition"] for t in mine if t["kind"] == "v11_tests"} == {"AA", "AX", "AP", "R"}
    assert not [t for t in mine if t["block"] in ("v11-generate", "v11-students")]


def test_samples_at_equal_time(main, monkeypatch):   # noqa: F811
    from sdrl import v10, v11
    plant(main, "v10/pilot/choose", {"a": {"temperature": 1.0, "chosen": "a1-t1"}})
    for part, keys, rows, seconds in (("all", ("a1-t1", "a2-t1"), 400, 400.), ("test", ("d-test",), 400, 5400.)):
        for key in keys:
            for k in range(len(v10.pilot_parts(main, part))):
                plant(main, f"v10/pilot/gen/{key}/shard{k:02d}", {"decode": {"rows": rows, "seconds": seconds, "nfe": rows}})
    b = v11.run_budget(main, None, None)
    assert b["ratio"] == 13.5 and b["samples"] == 14 * 16 and not b["capped"]
    monkeypatch.setitem(main.cfg["v11"]["budget"], "max_samples", 100)
    b = v11.run_budget(main, None, None)
    assert b["samples"] == 96 and b["capped"] and b["wanted"] == 224


def test_candidates_with_different_equations_come_first():
    from sdrl.v11 import spread
    t = ["1 + 2 = 3", "so 1 + 2 = 3", "3 - 1 = 2", "again 1 + 2 = 3", "2 * 3 = 6"]
    assert spread(t, 4) == [t[0], t[2], t[4], t[1]] and spread(t, 2) == [t[0], t[2]] and spread(t, 9)[3:] == [t[1], t[3]]


def test_whole_block_after_a_passed_gate(adds):
    from sdrl import analysis as A
    from sdrl import v11
    from sdrl.grid import build_queue, format_status, status
    from sdrl.lease import Leases
    from sdrl.measure import read_rows
    ctx, ran = adds
    assert all(ctx.done(t) for t in build_queue(ctx) if t["id"].startswith("v11/"))
    b = ctx.complete("v11/budget")
    assert b["samples"] in (4, 8, 12) and b["speed"]["D"]["samples"] == 16
    c = ctx.complete("v11/pilot/coverage")
    assert c["curve"][-1]["samples"] == b["samples"] and c["curve"][-1]["solved"] == c["solved"]["L"]
    assert c["H5"]["b"] >= 1 and c["H5"]["c"] == 0                    # the AR mode never solves the hard problems of this world
    new = list(read_rows(ctx.runs / "sdrl/v11/pilot/shard00/samples.jsonl.gz"))
    per = {}
    for r in new:
        per.setdefault(r["pid"], []).append(r["j"])
    assert all(sorted(j) == list(range(4, b["samples"])) for j in per.values())       # A2 holds 0..3
    base = json.loads((ctx.runs / "sdrl/v10/select/selected.json").read_text())
    mine = json.loads((ctx.runs / "sdrl/v11/select/selected.json").read_text())
    assert mine["intersection"] == base["intersection"]
    for i in mine["intersection"]:
        row = mine["selected"][i]
        assert len(row["v11-ha"]) == 4 and {k: v for k, v in row.items() if k != "v11-ha"} == base["selected"][i]
    runs = v11.ha_runs(ctx.cfg, ctx)
    assert len(runs) == 2
    s = ctx.complete(runs[0][3])
    assert s["matched"]["to"] == "AA" and s["updates"] == ctx.complete(runs[0][3].replace("v11/", "v10/").replace("/HA/", "/AA/"))["updates"]
    e = ctx.complete(v11.test_id(runs[0][4]))
    assert e["problems"] == 3 and set(e["sets"]) == {"amc23"} and e["all"] == e["sets"]["amc23"]["correct"]
    records = [r for r in A.intermediate(ctx) if r["condition"] == "HA"]
    assert len(records) == 2 and A.check_intermediate(records, ctx.cfg) == [] and records[0][A.TRAIN_SERIES]["missing"] == []
    result = A.analyze(ctx)
    v = result["v11"]
    assert "error" not in v and v["tests"]["H6"]["n"] == 2 and "HI - HA" in v["other_tests"]["amc23"]["pairs"]
    assert "HA" in v["other_tests"]["all"]["means"]
    text = A.report_text(result)
    part = text[text.index("== sft-diffusion-v1.1"):]
    for words in ("N = ", "H5 on the", "H6 pass@1 GRPO HI-HA", "AR samples", "E7 condition HA", "E8 other test sets", "HI - HA"):
        assert words in part, words
    screen = format_status(status(ctx, Leases(ctx.runs)), full=True)
    for words in ("v1.1 equal time", "v1.1 generation", "v1.1 students", "v1.1 other test sets"):
        assert words in screen, words


def test_generation_continues_with_the_same_rows(adds, monkeypatch, tmp_path):
    from sdrl import v10, v11
    ctx, _ = adds
    t = {"id": "v11/pilot/shard00", "params": {"part": "pilot", "shard": 0}}
    monkeypatch.setattr(ctx, "complete", (lambda real: lambda i: {**real(i), "samples": 12} if i == "v11/budget" else real(i))(ctx.complete))
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    whole.mkdir(), cut.mkdir()
    a = v11.run_generate(ctx, t, whole)
    assert a["rounds"] == 2 and a["samples"] == 8 * a["problems"]
    real, seen = v10.sample_shard, []

    def second_dies(*x, **k):
        seen.append(1)
        if len(seen) == 2:
            raise KeyboardInterrupt
        return real(*x, **k)
    monkeypatch.setattr(v10, "sample_shard", second_dies)
    with pytest.raises(KeyboardInterrupt):
        v11.run_generate(ctx, t, cut)
    monkeypatch.setattr(v10, "sample_shard", real)
    b = v11.run_generate(ctx, t, cut)
    assert a["rows_sha256"] == b["rows_sha256"] and a["timed_samples"] == b["timed_samples"] == a["samples"]


def test_gate_not_passed(tiny, tmp_path):
    from sdrl import analysis as A
    ctx = world(tiny, tmp_path, "same")
    ran = run_all(ctx)
    assert "v11/pilot/coverage" in ran and not [i for i in ran if i.startswith(("v11/gen", "v11/grpo", "v11/select"))]
    v = A.analyze(ctx)["v11"]
    assert "error" not in v and "H6" not in v["tests"] and "HA" not in v["other_tests"]["all"]["means"]


def test_sets_are_outside_the_training_pool():
    from sdrl.data import normalize
    from sdrl.scoring import score
    data = json.loads((ROOT / "data/processed/processed.json").read_text())
    known = {normalize(r["question"]) for part in ("train", "eval") for rows in data[part].values() for r in rows}
    rows = json.loads((ROOT / "data/extra/tests.json").read_text())["problems"]
    assert {s: sum(r["set"] == s for r in rows) for s in ("amc23", "aime24", "aime25")} == {"amc23": 40, "aime24": 30, "aime25": 30}
    assert not [r["id"] for r in rows if normalize(r["question"]) in known]
    for r in rows:
        assert score(f"so \\boxed{{{int(r['gold'])}}}", r["gold"])["correct"] and not score("so \\boxed{100003}", r["gold"])["correct"], r["id"]


def test_registration():
    from sdrl.util import read_json, sha256_file
    p = read_json(ROOT / "configs" / "prereg-v11.json")
    c = read_json(ROOT / "configs" / "v11.json")["v11"]
    assert set(p["hypotheses"]) == {"H5", "H6"} and p["alpha"] == c["alpha"] and p["seeds"] == c["seeds"] == 16
    for path, digest in p["files_sha256"].items():
        assert sha256_file(ROOT / path) == digest, path
