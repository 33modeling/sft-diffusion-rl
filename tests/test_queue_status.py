"""The queue on the real configuration (configs/main.json + h100.json, the committed data file) with a fake executor:
leases, failures, waiting workers, and the V8 status screen rendered from fake records (running tasks with progress
on two nodes, a silent lease, a STOPPED task, finished tasks with measured hours)."""
import json
import os
from pathlib import Path
import threading
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    import sdrl.grid as grid
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    c = Context(cfg, root=ROOT)

    def fake(ctx, t):
        out = ctx.dir(t)
        out.mkdir(parents=True, exist_ok=True)
        result = {"fake": True}
        if t["kind"] == "eval":
            result = {"pass@1": 0.5, "samples": 16, "pass@16": 0.8, "diversity": {}}
        (out / "COMPLETE.json").write_text(json.dumps({**result, "task": t["id"]}))
        return result
    monkeypatch.setattr(grid, "execute", fake)
    return c


def test_queue_shape(ctx):
    from sdrl.grid import build_queue, dry_run
    from sdrl.util import write_json
    tasks = build_queue(ctx)
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))
    by = {t["id"]: t for t in tasks}
    assert all(d in by for t in tasks for d in t["deps"])
    sft = lambda study: [t for t in tasks if t["kind"] == "sft" and t["params"]["study"] == study]   # noqa: E731
    assert len(sft("primary")) == 6 * 8 and len(sft("rep-gsm8k")) == len(sft("rep-qwen3")) == len(sft("rep-olmo")) == 6 * 5
    assert {t["params"]["condition"] for t in sft("primary")} == {"A", "B", "C", "Cp", "D", "E"}
    assert by["sft/qwen2.5-1.5b/math/A/s11"]["deps"] == ["data/math"]
    for c in ("B", "C", "Cp", "D", "E"):     # E needs B's update count, so it waits for the selection too
        assert set(by[f"sft/qwen2.5-1.5b/math/{c}/s11"]["deps"]) == {"data/math", "select/math/g1"}
    # pilot: 21 Dream + 4 AR settings, 200 problems in shards of 50, one judge each, then decide and final
    gens = [t for t in tasks if t["kind"] == "pilot_gen"]
    assert len({t["params"]["key"] for t in gens}) == 25 and len(gens) == 25 * 8
    assert {t["params"]["key"] for t in gens if t["params"]["generator"] == "ar"} == {
        "ar-t0.6", "ar-t1", "ar-t1.2", "ar-different-t1"}
    assert len(by["pilot/decide"]["deps"]) == 25 and by["pilot/final"]["deps"] == ["pilot/decide"]
    assert all(t["params"]["task"] == "math" for t in gens)
    assert by["pilot/gen/dream-origin-at0-t0.6/shard00"]["deps"] == ["gen-sft/diffusion/math"]
    # main generation: Dream waits for the final pilot decision, AR' for the first, plain AR for nothing
    assert "pilot/final" in by["gen/diffusion/math/g1/shard000"]["deps"]
    assert "pilot/decide" in by["gen/ar-div/math/g1/shard000"]["deps"]
    assert by["gen/ar/gsm8k/g1/shard000"]["deps"] == ["gen-sft/ar/gsm8k"]
    sel = by["select/math/g1"]["deps"]
    assert {d.split("/")[1] for d in sel} == {"diffusion", "ar", "ar-div"}
    # judge after every SFT eval; after GRPO and on the tracking samples only for the primary study; tracking itself
    # (held-out every 25 updates) in every study
    assert "sft/olmo-2-0425-1b/gsm8k/B/s11/eval/judge" in by and "grpo/qwen2.5-1.5b/math/B/s11/eval/judge" in by
    assert "grpo/qwen3-1.7b-base/math/B/s11/eval/judge" not in by
    assert "grpo/qwen2.5-1.5b/math/E/s88/track" in by and "grpo/qwen2.5-1.5b/gsm8k/E/s11/track" in by
    assert "grpo/olmo-2-0425-1b/gsm8k/A/s55/track" in by and "grpo/qwen3-1.7b-base/math/Cp/s33/track" in by
    assert "grpo/qwen2.5-1.5b/math/E/s88/track/judge" in by and "grpo/qwen2.5-1.5b/gsm8k/E/s11/track/judge" not in by
    assert "judge/calibration" in by
    r = dry_run(ctx)
    assert r["total_gpu_hours"] > 0 and {"pilot", "judge", "generate", "track"} <= set(r["blocks"])
    # a failed gate adds the infilling pilot (21 Dream settings) and makes pilot/final wait for it
    decide = ctx.runs / "sdrl" / "pilot" / "decide"
    write_json(decide / "COMPLETE.json", {"decision": {"gate": {"passed": False}, "ar_prime": {"chosen": "ar-t1.2"}}})
    ctx2 = type(ctx)(ctx.cfg, root=ctx.root)
    by2 = {t["id"]: t for t in build_queue(ctx2)}
    infill = {t["params"]["key"] for t in by2.values() if t["kind"] == "pilot_gen" and "infill" in t["params"]["key"]}
    assert len(infill) == 21 and len(by2["pilot/final"]["deps"]) == 22
    assert all("pilot/decide" in by2[f"pilot/gen/{k}/shard00"]["deps"] for k in infill)
    # an optional student that cannot be downloaded leaves the queue with everything of its study
    from sdrl.models import ModelMissing
    assert ctx2.mark_unavailable("allenai/OLMo-2-0425-1B", ModelMissing("gone"))
    ctx3 = type(ctx)(ctx.cfg, root=ctx.root)
    left = build_queue(ctx3)
    assert not any(t["params"].get("study") == "rep-olmo" for t in left)
    assert all(d in {t["id"] for t in left} for t in left for d in t["deps"])


def test_workers_share_the_queue_and_status_screen(ctx):
    from sdrl.grid import build_queue, format_status, run_queue, status
    from sdrl.lease import Leases
    leases = Leases(ctx.runs)
    screen = format_status(status(ctx, leases), gpus=[], host="here", width=140, full=True)
    n = len(build_queue(ctx))
    assert "no worker has started yet" in screen and f"not finished {n} of {n}" in screen
    assert "screen counts disagree" not in screen
    run_queue(ctx, log=lambda m: None, leases=leases, max_tasks=12)
    tasks = build_queue(ctx)
    ready = [t for t in tasks if not ctx.done(t) and all(ctx.complete(d) for d in t["deps"])]
    # node-b: a worker running a generation shard with progress
    other = Leases(ctx.runs, worker="node-b:gpu3:pid7")
    other.beat_worker("running", gpus=1)
    lease = other.acquire(ready[0])
    (ctx.dir(ready[0])).mkdir(parents=True, exist_ok=True)
    (ctx.dir(ready[0]) / "progress.json").write_text(json.dumps({"stage": "sampling", "done": 40, "total": 128,
                                                                  "time": time.time()}))
    # node-c: a lease silent for an hour (will restart by itself)
    dead = Leases(ctx.runs, worker="node-c:gpu0:pid9").acquire(ready[1])
    dead._stop.set()
    old = time.time() - 3600
    os.utime(dead.path / "owner.json", (old, old))
    # a STOPPED task
    for _ in range(leases.max_failures):
        leases.record_failure(ready[2], RuntimeError("CUDA out of memory"))
    model = status(ctx, leases)
    screen = format_status(model, gpus=[("0", 97, 50000)], host="here", width=150, full=True)
    print(screen)
    assert "STOPPED — needs you (1)" in screen and "CUDA out of memory" in screen
    assert "will restart by itself" in screen and "running now (1)" in screen and "sampled 40 of 128" in screen
    assert "node-b" in screen and "KST" in screen and "done around" in screen
    assert "waiting for an earlier step" in screen and "by study, seed and condition" in screen
    assert "screen counts disagree" not in screen, screen
    assert "recently finished" in screen and " health" in screen and "disk free" in screen
    assert model["eta"] is not None and 0 < model["eta"]["low"] <= model["eta"]["high"]
    lease.release()
    other.beat_worker("stopped")


def test_blocked_work_skips_lease_io_and_rechecks_on_the_next_scan(ctx, monkeypatch):
    from sdrl.grid import next_task
    from sdrl.lease import Leases
    from sdrl.util import write_json
    queue = [dict(pair="sdrl", id=f"sample/{i}", kind="gen", params={}, gpus=1, deps=["data/math"])
             for i in range(100)]
    leases, reads, checked = Leases(ctx.runs), [], []
    complete = ctx.complete
    def lookup(dep):
        reads.append(dep)
        return complete(dep)
    def failed(task):
        checked.append(task["id"])
        return task["id"] == "sample/0"
    monkeypatch.setattr(ctx, "complete", lookup)
    monkeypatch.setattr(leases, "failed", failed)
    assert next_task(ctx, queue, leases) is None
    assert reads == ["data/math"] and not checked
    write_json(ctx.runs / "sdrl/data/math/COMPLETE.json", {"done": True})
    assert next_task(ctx, queue, leases)["id"] == "sample/1"
    assert checked == ["sample/0", "sample/1"]


def test_waiting_worker_does_not_hang_on_stopped_tasks(ctx):
    from sdrl.grid import build_queue, run_queue
    from sdrl.lease import Leases
    leases = Leases(ctx.runs)
    first = build_queue(ctx)[0]           # data/math: most of the queue depends on it
    for _ in range(leases.max_failures):
        leases.record_failure(first, RuntimeError("boom"))
    done = []
    worker = threading.Thread(target=lambda: done.append(run_queue(ctx, log=lambda m: None, leases=leases, wait=True,
                                                                 poll=0.2)), daemon=True)
    worker.start()
    worker.join(timeout=900)      # a busy computer needs minutes for the whole queue
    assert not worker.is_alive(), "worker kept waiting on a STOPPED task"
    assert done and done[0] > 0
    left = [t for t in build_queue(ctx) if not ctx.done(t)]
    by = {t["id"]: t for t in build_queue(ctx)}

    def needs_first(i, seen=set()):
        return i == first["id"] or any(needs_first(d) for d in by[i]["deps"])
    assert left and all(needs_first(t["id"]) for t in left)     # everything else (GSM8K A runs, ...) finished
    assert ctx.done(by["sft/qwen2.5-1.5b/gsm8k/A/s11"]) and ctx.done(by["judge/calibration"])


def test_leases_one_owner_stale_takeover_and_failures(tmp_path):
    from sdrl.grid import task
    from sdrl.lease import Leases, key_of
    t = task("a/b", "x", "eval")
    a, b = Leases(tmp_path, worker="a", stale=5), Leases(tmp_path, worker="b", stale=5)
    lease = a.acquire(t)
    assert lease is not None and b.acquire(t) is None and b.held(t)
    lease._stop.set()
    old = time.time() - 60
    os.utime(tmp_path / ".leases" / key_of(t) / "owner.json", (old, old))
    assert not b.held(t) and b.acquire(t) is not None
    for expected in (1, 2):
        assert b.record_failure(t, RuntimeError("x")) == expected
    assert b.failed(t) and b.clear_failures() == 1


def test_model_download_wait_is_not_a_failure(tmp_path, monkeypatch):
    from sdrl import models
    from sdrl.lease import node_id
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("SDRL_FETCH", "1")
    monkeypatch.setenv("SDRL_PINS", str(tmp_path / "pins.json"))
    lock = models.state_dir() / "Org--Model-7B.lock"
    lock.mkdir()
    (lock / "owner").write_text("othernode 1\n")
    with pytest.raises(models.ModelWait):
        models.ensure("Org/Model-7B")
    (lock / "owner").write_text(f"{models.HOST} 999999999 {node_id()} 1\n")   # dead process of this node: taken at once
    child = ("import os, sys\nos.makedirs(sys.argv[0] if False else %r, exist_ok=True)\nprint('{\"revision\": \"abc\"}')\n"
             % str(tmp_path / "hub" / "models--Org--Model-7B"))
    assert models.download("Org/Model-7B", log=lambda m: None, tick=0.1, child_code=child) == "abc"
    assert json.loads((tmp_path / "pins.json").read_text())["model_revisions"]["Org/Model-7B"] == "abc"


def test_restart_failures_is_bounded(tmp_path):
    """12-16: a node start gives a STOPPED task a fresh budget after newer code or at most twice under the same code
    (12-09..12-15: every start deleted all records and the same tasks failed again for six days)."""
    import json, subprocess
    from sdrl.grid import task
    from sdrl.lease import Leases
    repo = tmp_path / "repo"; repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                    capture_output=True, text=True, check=True).stdout.strip()
    git("init", "-q"); (repo / "f").write_text("1"); git("add", "f"); git("commit", "-qm", "one")
    old = git("rev-parse", "--short", "HEAD")
    (repo / "f").write_text("2"); git("commit", "-qam", "two")
    new = git("rev-parse", "--short", "HEAD")
    runs = tmp_path / "runs"
    t, once = task("a/b", "x", "eval"), task("a/c", "x", "eval")

    a = Leases(runs, worker="a"); a.code = new
    for _ in range(2):
        a.record_failure(t, RuntimeError("same bug"))
    a.record_failure(once, RuntimeError("first failure"))
    assert a.failed(t) and not a.failed(once)
    # same code: two restarts allowed, the third leaves it STOPPED; a task that failed once is left alone
    for k in (1, 2):
        assert a.restart_failures(repo) == {"new_code": 0, "retried": 1, "kept": 0}
        assert not a.failed(t) and a.failure_count(once) == 1
        rec = json.loads(a.failure_path(t).read_text())
        assert rec["resets"] == k and "same bug" in rec["error"]
        for _ in range(2):
            a.record_failure(t, RuntimeError("same bug"))
        assert a.failed(t) and json.loads(a.failure_path(t).read_text())["resets"] == k
    assert a.restart_failures(repo) == {"new_code": 0, "retried": 0, "kept": 1} and a.failed(t)
    # an older checkout does not clear a record written by newer code (nodes on mixed versions)
    stale = Leases(runs, worker="s"); stale.code = old
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", old], check=True)
    assert stale.restart_failures(repo)["new_code"] == 0 and stale.failed(t)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "-"], check=True)
    # newer code than the record: tried again, record gone
    b = Leases(runs, worker="b"); b.code = old
    u = task("a/d", "x", "eval")
    for _ in range(2):
        b.record_failure(u, RuntimeError("fixed later"))
    assert a.restart_failures(repo)["new_code"] == 1 and not a.failed(u) and not a.failure_path(u).exists()
    # a record from before this rule (no code version): cleared once
    v = task("a/e", "x", "eval")
    a.failure_path(v).write_text(json.dumps({"task": v["id"], "pair": v["pair"], "count": 2, "error": "old"}))
    assert a.restart_failures(repo)["new_code"] == 1 and not a.failed(v)
    # a person clears everything
    assert a.failed(t) and a.clear_failures() >= 1 and not a.failed(t)
