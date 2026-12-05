"""The bottom of `run.sh status` (common layout): needs attention grouped by error, one nodes line, the stage table and
the summary box as the last two lines; LEFT = RUNNING + FAILED + WAITING, LEFT = total - DONE, the table's total row
equals the box; the default screen stays about 30 lines with 50 nodes and 400 running tasks."""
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
    workers = [{"host": f"node{k % 3}", "state": "running", "gpus": 1, "age": 10.} for k in range(24)]
    return {"now": now, "runs": "/nonexistent-runs", "records": records, "measured": [], "workers": workers, "eta": eta, "overall": (1., 1.2, 9)}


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
        model = status(ctx, leases)
        screen = format_status(model, gpus=[], host="here", width=150)
        full = format_status(model, gpus=[], host="here", width=150, full=True)
    finally:
        grid.execute = orig
    lines = screen.splitlines()
    assert re.match(r"sft-diffusion-rl status · code \S+ · \d{4}-\d\d-\d\d \d\d:\d\d KST$", lines[0])
    m = re.match(r"┃ LEFT ([\d,]+) of ([\d,]+)   RUNNING ([\d,]+)   DONE ([\d,]+)   FAILED ([\d,]+)   WAITING ([\d,]+)$",
                 lines[-2])
    assert m, lines[-4:]
    left, total, running, done, failed, waiting = (int(x.replace(",", "")) for x in m.groups())
    assert total == len(tasks) and done == 5 and failed == 1 and running == 0
    assert left == total - done == running + failed + waiting
    assert lines[-1].startswith("┃ no node is working · start:")
    t = next(i for i, x in enumerate(lines) if x.startswith(" total "))
    assert re.search(rf" total +{done:,}/{total:,} +{running} +{left:,} +{failed} ", lines[t]) and t == len(lines) - 4
    assert any(x.startswith(" needs attention (1)") for x in lines) and any("STOPPED: RuntimeError: boom" in x for x in lines)
    assert any(x.startswith(" nodes 0 working") for x in lines)
    assert "this node" not in screen and " health" not in screen and len(lines) <= 32
    assert "box check" not in screen and "screen counts disagree" not in screen and "interim pass@1" not in screen
    # --full: every detail section between the title and the same bottom block, box still the last two lines
    full_lines = full.splitlines()
    assert "this node" in full and " health" in full and "results: bash scripts/run.sh report" in full
    assert full_lines[-2:] == lines[-2:] and full_lines[0].startswith("sft-diffusion-rl status")
    assert full_lines.index(next(x for x in full_lines if x.startswith(" total "))) == len(full_lines) - 4


def test_default_screen_50_nodes_400_tasks():
    """50 nodes x 8 workers, 400 running tasks, 30 failures with 2 errors, 12 hung tasks, 3 idle and 2 silent nodes."""
    from sdrl import status as s
    now = 1_800_000_000.
    records, workers = [], []
    for n in range(50):
        host = f"n{n:02d}"
        for g in range(8):
            workers.append({"host": host, "state": "running", "gpus": 1, "age": 10., "tasks": [f"grpo/{host}/g{g}"]})
            r = {"id": f"grpo/{host}/g{g}", "block": "grpo", "state": "running", "gpus": 1, "deps": [], "host": host,
                 "quiet": 4000. if n < 12 and g == 0 else 60., "progress": {}, "left_s": 600.}
            records.append(r)
    for n in range(50, 53):
        workers.append({"host": f"n{n:02d}", "state": "idle", "gpus": 1, "age": 10.})
    for n in range(53, 55):
        workers.append({"host": f"n{n:02d}", "state": "gone", "gpus": 1, "age": 7200.})
    for k in range(30):
        err = "CUDA out of memory" if k < 20 else "NaN loss at update 37"
        records.append({"id": f"sft/x/{k}", "block": "sft", "state": "person", "gpus": 1, "deps": [],
                        "host": f"n{k % 7:02d}", "why": f"failed 2 times, no more automatic retries · last error: {err}"})
    records += [{"id": f"sft/w/{k}", "block": "sft", "state": "waiting", "gpus": 1, "deps": []} for k in range(500)]
    records += [{"id": f"data/{k}", "block": "data", "state": "done", "gpus": 1, "deps": []} for k in range(2)]
    model = {"now": now, "runs": "/nonexistent-runs", "records": records, "measured": [], "workers": workers,
             "eta": None, "overall": None}
    counts = s.summary_counts(records)
    rows = s.stage_rows(model)
    assert s.box_check(counts, rows) == []
    screen = s.bottom_screen(model, ["sft-diffusion-rl status · code abc1234 · 2026-12-05 14:00 KST"], counts, rows,
                             [], [], 120)
    print(screen)
    lines = screen.splitlines()
    assert len(lines) <= 30, len(lines)
    assert "20× STOPPED: CUDA out of memory · n00 n01 n02 n03 n04 n05 n06" in screen
    assert "10× STOPPED: NaN loss at update 37" in screen and "12× hung?: no progress record > 30 min" in screen
    assert " needs attention (42)" in screen
    assert " nodes 50 working · 3 idle (n50 n51 n52) · 2 silent >30 min (n53 n54)" in screen
    assert "grpo/n0" not in screen   # no per-task running lines
    assert "n00 GRPO ×8" in screen and "n49 GRPO ×8" in screen and "n50 idle" in screen   # what each node holds
    assert lines[-2].startswith("┃ LEFT 930 of 932   RUNNING 400   DONE 2   FAILED 30   WAITING 500")
    assert lines[-1] == "┃ finish unknown (no measured run yet) · 50 nodes, 400 GPUs working"
