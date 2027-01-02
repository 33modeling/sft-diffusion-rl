"""sft-diffusion-v1.3 (src/sdrl/v13.py): the queue additions, the choice of solutions, the audit, and the whole block end to end
on the tiny models of test_v10.py, the report and the registration."""
import json
from pathlib import Path

import pytest

import test_v10 as t10
from test_v10 import main, plant  # noqa: F401 - fixture and helper

ROOT = Path(__file__).resolve().parents[1]
GATE = {"gate": {"passed": True}, "measure": "judge"}


def run_all(ctx):
    from sdrl.grid import build_queue, execute
    t10.run_v10(ctx)
    ran = []
    while True:
        ctx.__dict__.pop("_complete", None)
        todo = [t for t in build_queue(ctx) if t["id"].startswith("v13/") and not ctx.done(t)
                and all(ctx.complete(d) is not None for d in t["deps"])]
        if not todo:
            return ran
        execute(ctx, todo[0])
        ran.append(todo[0]["id"])


@pytest.fixture(scope="module")
def done(tiny, tmp_path_factory):
    from sdrl.judge import FakeJudge

    class SoundJudge(FakeJudge):
        def sound(self, items):
            return [0.9 if len(text) % 2 else 0.1 for _, text in items]
    ctx = t10.world_ctx(tiny, tmp_path_factory.mktemp("v13"), "adds")
    ctx.judge_factory = SoundJudge
    return ctx, run_all(ctx)


def test_queue_waits_for_the_gate_and_is_last(main):   # noqa: F811
    from sdrl import v13
    from sdrl.grid import Context, build_queue
    main.cfg["v14"]["enabled"] = False                                    # v1.4 follows: test_v14.py
    assert not [t for t in build_queue(main) if t["id"].startswith("v13/")]
    plant(main, "v10/pilot/decide", {**GATE, "gate": {"passed": False}})
    assert not [t for t in build_queue(main) if t["id"].startswith("v13/")]
    plant(main, "v10/pilot/decide", GATE)
    q = build_queue(main)
    mine = [t for t in q if t["id"].startswith("v13/")]
    off = Context({**main.cfg, "v13": {**main.cfg["v13"], "enabled": False}}, root=ROOT)
    off.runs = main.runs
    assert mine and q[:-len(mine)] == build_queue(off) and q[-len(mine):] == mine
    known = {t["id"] for t in q}
    assert all(d in known for t in mine for d in t["deps"]) and len(known) == len(q)
    assert not [t for t in mine if t["id"] == "v13/queue-error"]
    runs = v13.rl_runs(main.cfg, main)
    count = {c: sum(r[1] == c for r in runs) for c in main.cfg["v13"]["conditions"]}
    assert count == {"AL": 16, "DW": 16, "AW": 16, "AP": 8, "AD2": 8, "AA2": 8}
    from sdrl import v10
    v10_ids = {r[3].split("/", 1)[1] for r in v10.rl_runs(main.cfg, main)}
    assert not v10_ids & {r[3].split("/", 1)[1] for r in runs}            # the added AP seeds are new ones
    assert sum(t["kind"] == "judge" for t in mine) == 4 * 16 * 2
    hours = {b: round(sum(t["hours"] * t["gpus"] for t in mine if t["block"] == b), 1) for b in ("v13-select", "v13-students", "v13-record")}
    print("planned GPU-hours", hours, round(sum(hours.values()), 1))


def test_closest_pair_and_altered_number():
    from sdrl.v13 import altered, closest_pair
    texts = ["a", "b", "c", "d"]
    tokens = dict(zip(texts, (10, 20, 30, 20)))
    assert closest_pair(texts, tokens, 41) == (0, 2) and closest_pair(texts, tokens, 50) == (1, 2)   # ties: the earliest
    text = "First 12 + 3 = 15. So \\boxed{15}"
    got = altered(text, 7)
    assert got == altered(text, 7) != text and got.endswith("\\boxed{15}")
    assert altered("no number \\boxed{4}", 1) is None
    assert all(altered(text, s) != text for s in range(30))


def test_more_problems_enter_only_their_own_condition():
    from sdrl.grid import condition_examples
    pool = [{"id": i, "solution": f"ref {i}"} for i in "pq"]
    sel = {"intersection": ["p"], "selected": {"p": {"v13-dw": ["x", "y"], "v10-ad": ["x", "y"]}, "q": {"v13-dw": ["z", "z"]}}, "more": {"v13-dw": ["q"]}}
    assert [e[0] for e in condition_examples("DW", pool, sel, 2)] == ["p", "q", "p", "p", "q", "q"]
    assert [e[0] for e in condition_examples("AD", pool, sel, 2)] == ["p", "q", "p", "p"]


def test_whole_block(done):
    from sdrl import v10
    from sdrl.grid import build_queue
    from sdrl.util import read_json
    ctx, ran = done
    mine = [t for t in build_queue(ctx) if t["id"].startswith("v13/")]
    assert all(ctx.done(t) for t in mine) and len(ran) == len(mine)
    base = read_json(ctx.runs / "sdrl/v10/select/selected.json")
    sel = read_json(ctx.runs / "sdrl/v13/select/selected.json")
    k, per = sel["k"], int(ctx.cfg["v10"]["selection"]["per_source"])
    pool = ctx.pool(ctx.cfg["v10"]["task"])[0]
    solved = v10.solved(v10.rows_of(ctx, v10.shards_over(ctx, "A1", 0, len(pool))))
    for i in sel["intersection"]:
        row = sel["selected"][i]
        assert {c: row[s] for c, s in v10.SOURCES.items() if s in base["selected"][i]} == \
            {c: base["selected"][i][s] for c, s in v10.SOURCES.items() if s in base["selected"][i]}      # the v1.0 choice is untouched
        assert row["v13-al"][:per] == row["v10-ad"][:per] and row["v13-dw"] == row["v10-ad"] and row["v13-aw"] == row["v10-aa"]
        assert all(len(row[s]) == k for s in ("v13-al", "v13-dw", "v13-aw", "v13-ad2", "v13-aa2"))
    assert sel["more"]["v13-dw"] and not set(sel["more"]["v13-dw"]) & (solved | set(sel["intersection"]))
    for st, cond, seed, sid, rid in __import__("sdrl.v13", fromlist=["x"]).student_runs(ctx.cfg, ctx):
        plan = read_json(ctx.runs / "sdrl" / sid / "run" / "plan.json")
        aa = read_json(ctx.runs / "sdrl" / sid.replace("v13/", "v10/").replace(f"/{cond}/", "/AA/") / "run" / "plan.json")
        assert len(plan["steps"]) == len(aa["steps"]) and plan["adapter_seed"] == aa["adapter_seed"]
        assert ctx.complete(rid)["train_rewards"] and ctx.complete(rid + "/track")["snapshots"]
    audit = ctx.complete("v13/audit/j1")
    assert audit["counts"]["D"] == audit["problems"] and set(audit["valid"]) == {"A1", "A2", "D", "reference", "altered"}


def test_audit_resumes(done, tmp_path):
    from sdrl import v13
    from sdrl.grid import build_queue
    ctx, _ = done
    t = next(t for t in build_queue(ctx) if t["id"] == "v13/audit/j1")
    path = ctx.runs / "sdrl/v13/audit/j1/audit.jsonl"
    lines = path.read_text().splitlines()
    (tmp_path / "audit.jsonl").write_text("\n".join(lines[:5]) + "\n")
    got = v13.run_audit(ctx, t, tmp_path)
    assert sorted((tmp_path / "audit.jsonl").read_text().splitlines()) == sorted(lines)
    assert got["valid"] == ctx.complete("v13/audit/j1")["valid"]


def test_report_and_intermediate_records(done):
    from sdrl.analysis import intermediate, report_text, write_analysis
    from sdrl.v13 import rl_runs
    ctx, _ = done
    _, result = write_analysis(ctx)
    r = result["v13"]
    assert "error" not in r, r
    assert {h: v["n"] for h, v in r["tests"].items()} == {"H24": 2, "H25": 2, "H26": 2}
    text = report_text(result)
    for part in ("sft-diffusion-v1.3", "H24 pass@1 GRPO AD-AL", "H25 pass@1 GRPO DW-AW", "H26 pass@1 GRPO AD-AP", "reasoning judged valid",
                 "second AR stream", "grpo AD - AA"):
        assert part in text, part
    want = {(c, s) for _, c, s, _ in rl_runs(ctx.cfg, ctx)}
    got = {(x["condition"], x["seed"]) for x in intermediate(ctx) if x["study"] == "v10-primary"}
    assert want <= got


def test_waiting_report(main):   # noqa: F811
    from sdrl import v13
    assert "waits" in "\n".join(v13.text(v13.analysis(main, {})))


def test_registered_files_and_screen_text():
    from sdrl import status
    from sdrl.util import read_json, sha256_file
    reg = read_json(ROOT / "configs" / "prereg-v13.json")
    for path, digest in reg["files_sha256"].items():
        assert sha256_file(ROOT / path) == digest, path
    assert set(reg["hypotheses"]) == {"H24", "H25", "H26"}
    assert ((ROOT / "src/sdrl/v13.py").read_text() + (ROOT / "configs/v13.json").read_text()).isascii()
    assert {"v13-select", "v13-students", "v13-record"} <= {b for b, _, _ in status.BLOCKS}
