"""The summary box and stage table at the top of `run.sh status` (common layout): LEFT = RUNNING + FAILED + WAITING,
LEFT = total - DONE, and the stage table's total row equals the box; on a fixture model and on the real queue."""
import re
import time

import pytest


def rec(i, block, state):
    return {"id": f"{block}/{i}", "block": block, "state": state, "gpus": 1, "deps": []}


@pytest.fixture
def model():
    now = 1_800_000_000.
    states = {"sft": ["done"] * 1200 + ["running"] * 8 + ["ready"] * 30 + ["person"] * 1 + ["retrying"] * 1,
              "grpo": ["done"] * 152 + ["running"] * 16 + ["waiting"] * 255 + ["retrying"] * 1}
    records = [rec(i, b, s) for b, ss in states.items() for i, s in enumerate(ss)]
    left = [r["id"] for r in records if r["state"] != "done"]
    ends = {i: 3600. * (1 + k % 5) for k, i in enumerate(left)}
    eta = {"low": 5 * 3600., "high": 7 * 3600., "slots": 24, "gpus": 24,
           "low_ends": ends, "high_ends": {i: v * 1.4 for i, v in ends.items()}}
    workers = [{"host": f"node{k % 3}", "state": "running", "gpus": 1} for k in range(24)]
    return {"now": now, "records": records, "measured": [], "workers": workers, "eta": eta, "overall": (1., 1.2, 9)}


def test_box_arithmetic_on_fixture(model):
    from sdrl import status as s
    c = s.summary_counts(model["records"])
    assert c == {"total": 1664, "done": 1352, "left": 312, "running": 24, "failed": 3, "waiting": 285}
    assert c["left"] == c["running"] + c["failed"] + c["waiting"] == c["total"] - c["done"]
    rows = s.stage_rows(model)
    assert [r[0] for r in rows] == ["student SFT", "GRPO", "total"]
    assert rows[-1][1:6] == (1352, 1664, 24, 312, 3)
    assert s.box_check(c, rows) == []
    box = "\n".join(s.box_lines(model, c))
    assert "┃ LEFT 312 of 1,664   RUNNING 24   DONE 1,352   FAILED 3   WAITING 285" in box
    assert "KST (in 5h00m–7h00m) · 3 nodes, 24 GPUs working" in box
    table = "\n".join(s.stage_table_lines(model, rows))
    assert re.search(r" total +1,352/1,664 +24 +312 +3 ", table)
    # a wrong total row is caught
    bad = rows[:-1] + [("total", 1352, 1664, 23, 312, 3, "?")]
    assert s.box_check(c, bad)


def test_box_nothing_running_all_done_and_unknown(model):
    from sdrl import status as s
    idle = {**model, "records": [r if r["state"] != "running" else {**r, "state": "ready"} for r in model["records"]]}
    assert "no node is working · start: bash scripts/run.sh" in "\n".join(s.box_lines(idle))
    unmeasured = {**model, "overall": None}
    assert "finish unknown (no measured run yet)" in "\n".join(s.box_lines(unmeasured))
    assert s.stage_rows(unmeasured)[-1][6] == "unknown"
    done = {**model, "records": [{**r, "state": "done"} for r in model["records"]],
            "measured": [{"t": model["now"] - 60}]}
    text = "\n".join(s.box_lines(done))
    assert "LEFT 0 of 1,664" in text and "ALL DONE 1,664 of 1,664" in text and "bash scripts/run.sh report" in text
    assert s.stage_rows(done)[-1][6] == "done"


def test_box_on_real_queue_screen(tmp_path):
    from pathlib import Path
    from sdrl.grid import Context, build_queue, format_status, load_config, run_queue, status
    from sdrl.lease import Leases
    root = Path(__file__).resolve().parents[1]
    import sdrl.grid as grid
    cfg = load_config(f"{root / 'configs' / 'main.json'},{root / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    ctx = Context(cfg, root=root)
    orig = grid.execute

    def fake(ctx, t):
        out = ctx.dir(t)
        out.mkdir(parents=True, exist_ok=True)
        (out / "COMPLETE.json").write_text('{"fake": true}')
        return {"fake": True}
    grid.execute = fake
    try:
        leases = Leases(ctx.runs)
        run_queue(ctx, log=lambda m: None, leases=leases, max_tasks=5)
        tasks = build_queue(ctx)
        ready = [t for t in tasks if not ctx.done(t) and all(ctx.complete(d) for d in t["deps"])]
        for _ in range(leases.max_failures):
            leases.record_failure(ready[0], RuntimeError("boom"))
        screen = format_status(status(ctx, leases), gpus=[], host="here", width=150)
    finally:
        grid.execute = orig
    lines = screen.splitlines()
    assert re.match(r"sft-diffusion-rl status · code \S+ · \d{4}-\d\d-\d\d \d\d:\d\d KST$", lines[0])
    m = re.match(r"┃ LEFT ([\d,]+) of ([\d,]+)   RUNNING ([\d,]+)   DONE ([\d,]+)   FAILED ([\d,]+)   WAITING ([\d,]+)$",
                 lines[2])
    assert m, lines[:4]
    left, total, running, done, failed, waiting = (int(x.replace(",", "")) for x in m.groups())
    assert total == len(tasks) and done == 5 and failed == 1 and running == 0
    assert left == total - done == running + failed + waiting
    assert lines[3].startswith("┃ no node is working · start:")
    t = next(x for x in lines if x.startswith(" total "))
    assert re.search(rf" total +{done:,}/{total:,} +{running} +{left:,} +{failed} ", t)
    assert lines.index(t) < next(i for i, x in enumerate(lines) if x.startswith("this node"))
    assert "box check" not in screen and "screen counts disagree" not in screen
    assert "results: bash scripts/run.sh report" in screen and "interim pass@1" not in screen
