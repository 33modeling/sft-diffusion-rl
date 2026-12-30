"""A GPU or node that fails every task must not stop the queue: several workers on one runs/ directory, the real
worker loop and leases, only the GPU work is fake (2026-12-24)."""
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import weakref
from pathlib import Path

import pytest

from test_fixes_20261204 import ROOT, real_ctx

NEUTRAL, DEVICE = "value cannot be converted", "CUDA error: uncorrectable ECC error encountered"


def tasks_of(kinds, n=12):
    from sdrl import grid
    return [grid.task(f"{kinds[i % len(kinds)]}/{i:02d}", "b", kinds[i % len(kinds)], hours=0.1) for i in range(n)]


def simulate(tmp_path, monkeypatch, queue, workers, text, *, fails=lambda worker, t: worker[1], seconds=20.):
    """workers: [(name, broken)]. Returns (done ids, STOPPED ids, {worker: started ids}, {worker: log}, ended)."""
    from sdrl import grid
    from sdrl.lease import Leases
    me = threading.local()
    starts, logs = {w: [] for w, _ in workers}, {w: [] for w, _ in workers}

    def execute(ctx, t):
        starts[me.worker[0]].append(t["id"])
        if fails(me.worker, t):
            time.sleep(0.01)
            raise RuntimeError(text)
        time.sleep(0.1)
        ctx.dir(t).mkdir(parents=True, exist_ok=True)
        (ctx.dir(t) / "COMPLETE.json").write_text("{}")
    monkeypatch.setattr(grid, "execute", execute)
    monkeypatch.setattr(grid, "build_queue", lambda ctx: queue)
    stop = tmp_path / "STOP"

    def work(worker):
        me.worker = worker
        grid.run_queue(real_ctx(tmp_path), leases=Leases(tmp_path / "runs", worker=worker[0]), wait=True, poll=0.03,
                       log=logs[worker[0]].append, stop_file=stop)
    threads = [threading.Thread(target=work, args=(w,), daemon=True) for w in workers]
    began = time.time()
    for x in threads:
        x.start()
    for x in threads:
        x.join(max(0.1, seconds - (time.time() - began)))
    ended = not any(x.is_alive() for x in threads)
    stop.write_text("")
    for x in threads:
        x.join(10)
    ctx, leases = real_ctx(tmp_path), Leases(tmp_path / "runs", worker="reader:cpu:pid0")
    return ([t["id"] for t in queue if ctx.done(t)], [t["id"] for t in queue if leases.failed(t)], starts, logs, ended)


BAD, BAD2, GOOD = ("n1:gpu0:pid1", True), ("n1:gpu1:pid2", True), ("n2:gpu0:pid3", False)


@pytest.mark.parametrize("text", [NEUTRAL, DEVICE])
@pytest.mark.parametrize("kinds", [["generate"], ["generate", "judge", "sft", "grpo"]])
@pytest.mark.parametrize("workers", [[BAD, GOOD], [BAD, BAD2, GOOD]])
def test_a_good_node_finishes_everything(tmp_path, monkeypatch, workers, kinds, text):
    queue = tasks_of(kinds)
    done, stopped, starts, logs, ended = simulate(tmp_path, monkeypatch, queue, workers, text)
    assert ended                                       # a parked worker keeps no lease: nobody waits for ever
    assert len(done) == 12 and not stopped
    for worker, broken in workers:
        if broken:
            assert len(starts[worker]) == len(set(starts[worker])) <= 3


def test_a_lone_broken_gpu_stops_instead_of_burning_the_queue(tmp_path, monkeypatch):
    done, stopped, starts, logs, ended = simulate(tmp_path, monkeypatch, tasks_of(["generate"], 40), [BAD], DEVICE)
    assert ended and not stopped and len(starts[BAD[0]]) == 1          # the error names the GPU
    assert any("stopping this worker" in x for x in logs[BAD[0]])


def test_a_lone_worker_rests_between_tries_and_then_stops(tmp_path, monkeypatch):
    done, stopped, starts, logs, ended = simulate(tmp_path, monkeypatch, tasks_of(["generate"], 40), [BAD], NEUTRAL)
    assert ended and not stopped and len(starts[BAD[0]]) == 3 + 5       # 3 in a row, then one per rest
    assert sum("resting" in x for x in logs[BAD[0]]) == 5


def test_a_bug_in_one_kind_leaves_the_other_kinds_running(tmp_path, monkeypatch):
    queue = tasks_of(["generate", "judge"], 24)
    workers = [("n1:gpu0:pid1", False), ("n2:gpu0:pid2", False)]
    done, stopped, starts, logs, ended = simulate(tmp_path, monkeypatch, queue, workers, NEUTRAL,
                                                  fails=lambda worker, t: t["kind"] == "generate")
    assert ended and sorted(done) == sorted(t["id"] for t in queue if t["kind"] == "judge")


def test_a_finished_cpu_task_does_not_clear_the_row(tmp_path):
    from sdrl import grid
    health = grid.Health()
    a, b, c, d = tasks_of(["generate"], 4)
    for t in (a, b):
        health.failure(t)
    health.success(d, used_gpu=False)
    health.failure(c)
    assert health.row()
    health.success(d)
    assert not health.row()


def test_the_second_try_goes_to_another_node_and_never_waits_for_nobody(tmp_path):
    from sdrl import grid
    from sdrl.lease import Leases
    ctx = real_ctx(tmp_path)
    t = tasks_of(["generate"], 1)[0]
    w = {n: Leases(ctx.runs, worker=n) for n in ("n1:gpu0:pid1", "n1:gpu1:pid2", "n2:gpu0:pid3")}
    pick = lambda n: grid.next_task(ctx, [t], w[n])   # noqa: E731
    w["n1:gpu0:pid1"].record_failure(t, RuntimeError("x"))
    assert all(pick(n) for n in w)                                      # nobody else is live
    w["n1:gpu1:pid2"].beat_worker("running", gpus=1)
    assert pick("n1:gpu0:pid1") is None and pick("n1:gpu1:pid2")        # another GPU of the node
    assert grid.next_task(ctx, [t], Leases(ctx.runs, worker="n1:gpu0:pid99")) is None    # same GPU, new process
    w["n2:gpu0:pid3"].beat_worker("running", gpus=1)
    assert pick("n1:gpu1:pid2") is None and pick("n2:gpu0:pid3")        # another node
    w["n2:gpu0:pid3"].beat_worker("idle", gpus=1, reason="parked after failures in 3 task(s)")
    assert pick("n1:gpu1:pid2")                                         # a parked worker takes nothing
    for x in w.values():
        x.beat_worker("stopped")


def test_dropping_the_models_never_hangs_or_raises(tmp_path, monkeypatch):
    from sdrl import grid
    ctx = real_ctx(tmp_path)
    monkeypatch.setattr(grid, "OWN_SECONDS", 0.1)
    ctx._gc = lambda: time.sleep(3)
    assert "no answer" in grid.drop_models(ctx) and ctx.device_hangs
    ctx._gc = lambda: 1 / 0
    assert "ZeroDivisionError" in grid.drop_models(ctx)

    class Model:
        pass

    def task():
        model = Model()
        held.append(weakref.ref(model))
        raise KeyError("x")
    held = []
    try:
        task()
    except KeyError as error:
        assert held[0]() is not None
        grid.drop_models(ctx, error)
        assert held[0]() is None        # the traceback no longer holds the tensors of the failed task


def test_stall_limit_is_longer_than_the_save_interval(monkeypatch):
    from sdrl import grid
    monkeypatch.delenv("SDRL_SAVE_SECONDS", raising=False)
    assert grid.stall_limit({}) == 7200
    monkeypatch.setenv("SDRL_SAVE_SECONDS", "10000")
    assert grid.stall_limit({}) == 20000
    assert grid.stall_limit({"queue": {"stall_minutes": 0}}) == 0


WORKER = """
import json, os, sys, time
from pathlib import Path
sys.path[:0] = [{src!r}, {tests!r}]
from test_fixes_20261204 import real_ctx
from sdrl import grid
from sdrl.lease import Leases
root, name, mode = Path({root!r}), sys.argv[1], sys.argv[2]
queue = [grid.task(f"generate/{{i:02d}}", "b", "generate", hours=0.1) for i in range(4)]
os.environ["SDRL_SAVE_SECONDS"] = "0"
def execute(ctx, t):
    with open(root / f"starts-{{name.split(':')[0]}}", "a") as f:
        f.write(t["id"] + "\\n")
    if mode == "hang":
        while True:
            time.sleep(1)               # the lease heartbeat goes on
    n1, k = root / "starts-n1", 0
    while k < 24 or (k < 300 and not (n1.exists() and len(n1.read_text().split()) > 1)):
        k += 1                          # longer than the limit, with signs of life, and n1 always finds a second task
        time.sleep(0.5)
        ctx.report(stage="sampling")
    (ctx.dir(t)).mkdir(parents=True, exist_ok=True)
    (ctx.dir(t) / "COMPLETE.json").write_text("{{}}")
grid.execute, grid.build_queue = execute, lambda ctx: queue
ctx = real_ctx(root)
ctx.cfg = {{**ctx.cfg, "queue": {{"min_free_gb": 0, "stall_minutes": 1 / 6}}}}
leases = Leases(ctx.runs, worker=f"{{name}}:pid{{os.getpid()}}")
grid.run_queue(ctx, leases=leases, wait=True, poll=0.1, stop_file=root / "STOP", log=lambda m: print(m, flush=True))
"""


def test_a_hung_task_moves_on_and_the_hanging_gpu_stops(tmp_path):
    """Two real worker processes: every task hangs on n1 (its lease keeps beating), n2 works."""
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent(WORKER).format(src=str(ROOT / "src"), tests=str(ROOT / "tests"), root=str(tmp_path)))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    run = [subprocess.Popen([sys.executable, str(script), name, mode], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True) for name, mode in (("n1:gpu0", "hang"), ("n2:gpu0", "ok"))]
    try:
        out = [p.communicate(timeout=400)[0] for p in run]
    finally:
        (tmp_path / "STOP").write_text("")
        for p in run:
            p.kill()
    assert len(list((tmp_path / "runs").glob("*/generate/*/COMPLETE.json"))) == 4
    hung = (tmp_path / "starts-n1").read_text().split()
    assert len(hung) == len(set(hung)) == 2 and "STALL" in out[0] and "stopping this worker" in out[0]
    assert "in execute" in out[0]                                       # the stack of the hung thread
    assert "STALL" not in out[1]                                        # a long task with signs of life is left alone
