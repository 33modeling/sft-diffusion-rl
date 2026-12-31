"""Failures seen on the cluster that this repository could still have had (2026-12-30): two nodes with one host name, a
clock that is ahead, a worker killed by its task, a volume that is full or does not answer, damaged records, results of
another version, a task that restarts without getting anywhere, and hours that were never measured. CPU only."""
import errno
import json
import os
import subprocess
import sys
import time

import pytest

from sdrl import analysis, grid, lease as lease_module, operations, paperdata, status, storage
from sdrl.lease import Leases, WorkerKilled, myself, node_id, pid_start
from test_fixes_20261204 import ROOT, real_ctx
from test_h100_recovery import Steps

T = grid.task("judge/x", "judge", "judge", hours=1.)
DEAD = 4194303      # above every process id of this machine


def owner_of(leases, t=T, **change):
    """Rewrite the owner record of a lease without a heartbeat thread behind it."""
    path = leases.root / lease_module.key_of(t) / "owner.json"
    record = {**json.loads(path.read_text()), **change}
    path.write_text(json.dumps(record))
    return path


def held_by(leases, t=T, **change):
    lease = leases.acquire(t)
    lease._stop.set()
    return owner_of(leases, t, **change)


# ---------------------------------------------------------------- the same host name on two nodes
def test_a_process_id_counts_only_on_its_own_node(tmp_path):
    import socket
    a, b = Leases(tmp_path, worker=f"{socket.gethostname()}:gpu0:pid{DEAD}"), Leases(tmp_path, worker="b:gpu0:pid1")
    path = held_by(a, node="another-boot/pid:[1]", pid=DEAD)      # alive in a container with our host name
    assert b.held(T) and b.acquire(T) is None
    record = json.loads(path.read_text())
    path.write_text(json.dumps({k: v for k, v in record.items() if k not in ("node", "pid", "start", "token")}))
    assert b.held(T) and b.acquire(T) is None                     # a record of older code: only its age decides
    os.utime(path, (1, 1))
    assert not b.held(T) and b.acquire(T) is not None and b.failure_count(T) == 0


def test_a_process_id_used_again_is_another_process(tmp_path):
    a, b = Leases(tmp_path, worker="a:gpu0:pid1"), Leases(tmp_path, worker="b:gpu0:pid1")
    held_by(a, start=pid_start(os.getpid()) - 1)
    assert not b.held(T) and b.acquire(T) is not None


def test_a_container_started_anew_is_another_node(tmp_path, monkeypatch):
    """The kernel gives the number of an ended pid namespace out again; only the first process tells them apart."""
    a, b = Leases(tmp_path, worker="a:gpu0:pid1"), Leases(tmp_path, worker="b:gpu0:pid1")
    path, real = held_by(a, pid=DEAD, start=5), pid_start
    monkeypatch.setattr(lease_module, "pid_start", lambda pid: 77 if pid == 1 else real(pid))
    node_id.cache_clear()
    try:
        assert b.held(T) and b.acquire(T) is None
        os.utime(path, (1, 1))
        assert b.acquire(T) is not None and b.failure_count(T) == 0      # a lost node costs the task nothing
    finally:
        node_id.cache_clear()


# ---------------------------------------------------------------- the clock
def test_a_clock_that_is_ahead_does_not_take_live_leases(tmp_path, monkeypatch):
    a, b = Leases(tmp_path, worker="a:gpu0:pid1"), Leases(tmp_path, worker="b:gpu0:pid1")
    a.acquire(T)
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 7200)
    assert b.held(T) and b.acquire(T) is None and len(b.live()) == 1


# ---------------------------------------------------------------- a worker killed by its task
def test_one_failure_per_death_whoever_sees_it(tmp_path):
    a, b = Leases(tmp_path, worker="a:gpu0:pid1"), Leases(tmp_path, worker="b:gpu0:pid1")
    path = held_by(a, pid=DEAD, start=5)
    record = path.read_text()
    first = b.acquire(T)                                         # the next worker of this node sees it first
    assert first is not None and b.failure_count(T) == 1 and "signal not seen" in b._failure(T)["error"]
    first.release()
    assert b.worker_ended(DEAD, 9) and b.failure_count(T) == 1   # run.sh sees the same death and knows the signal
    assert "by signal 9 (SIGKILL)" in b._failure(T)["error"]
    path.parent.mkdir()
    path.write_text(record)                                      # the same record once more: the death is known
    assert b.worker_ended(DEAD, 9) and b.failure_count(T) == 1 and not path.parent.exists()


def test_nobody_waits_for_the_heartbeat_of_a_dead_worker(tmp_path):
    """The worker that replaces it on the same GPU took the task again only after 90 s."""
    a, b = Leases(tmp_path, worker="n1:gpu0:pid1"), Leases(tmp_path, worker="n1:gpu0:pid2")
    a.beat_worker("running", gpus=1)
    a.record_failure(T, WorkerKilled("x"))
    assert b.left_to_others(T)
    a._wstop.set()
    path = next((tmp_path / ".workers").glob("*pid1.json"))
    path.write_text(json.dumps({**json.loads(path.read_text()), "pid": DEAD}))
    assert not b.left_to_others(T)


def test_a_worker_asked_to_stop_or_a_lost_node_counts_nothing(tmp_path):
    a, b = Leases(tmp_path, worker="a:gpu0:pid1"), Leases(tmp_path, worker="b:gpu0:pid1")
    lease = a.acquire(T)
    a.stop_asked("SIGTERM")
    lease._stop.set()
    owner_of(a, pid=DEAD, start=5)
    assert not b.worker_ended(DEAD, 9) and b.failure_count(T) == 0 and b.acquire(T) is not None
    other = grid.task("judge/y", "judge", "judge")
    os.utime(held_by(a, other, pid=DEAD, start=5, node="another-boot/pid:[1]"), (1, 1))
    assert b.acquire(other) is not None and b.failure_count(other) == 0


def test_a_stop_is_written_while_the_main_thread_hangs(tmp_path):
    """The Python handler never runs there; the lease has to say it before the SIGKILL comes."""
    code = f"""
import signal, sys, time
from sdrl import grid, stopping
from sdrl.lease import Leases
leases = Leases({str(tmp_path)!r})
signal.signal(signal.SIGTERM, lambda *a: None)
stopping.install(leases.stop_asked)
leases.acquire(grid.task("judge/x", "judge", "judge"))
signal.raise_signal(signal.SIGTERM)
end = time.time() + 5
while time.time() < end and "stopping" not in open(next(leases.root.glob("*/owner.json"))).read():
    pass
print(open(next(leases.root.glob("*/owner.json"))).read())
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert json.loads(out.stdout)["stopping"] == "SIGTERM", out.stderr


# ---------------------------------------------------------------- who owns a lease
def test_an_owner_that_cannot_be_read_is_no_permission_to_write(tmp_path, monkeypatch):
    a, b = Leases(tmp_path, worker="a:gpu0:pid1"), Leases(tmp_path, worker="b:gpu0:pid1")
    lease = a.acquire(T)
    path = lease.path / "owner.json"
    path.write_text("{")                      # another worker is writing its record
    assert not lease.check() and lease.lost
    lease.release()
    assert path.exists()                      # not ours to delete
    lease = b.acquire(grid.task("judge/y", "judge", "judge"))
    replies = [OSError(errno.ESTALE, "stale")] * 3
    real = type(path).read_text
    monkeypatch.setattr(storage, "PAUSE", 0.)
    monkeypatch.setattr(type(path), "read_text", lambda self, *x, **k: (_ for _ in ()).throw(replies.pop())
                        if replies and self.name == "owner.json" else real(self, *x, **k))
    assert not lease.check() and not lease.lost              # not known: no write now, and not given up
    replies += [OSError(errno.ESTALE, "stale")] * 3
    log = []
    b.log = log.append
    assert lease.check(wait=True) and len(log) == 1          # before a result is written the volume is waited for


def test_a_heartbeat_never_touches_the_lease_of_a_successor(tmp_path):
    a, b = Leases(tmp_path, worker="same:gpu0:pid1"), Leases(tmp_path, worker="same:gpu0:pid1")
    lease = a.acquire(T)
    lease._stop.set()
    os.utime(lease.path / "owner.json", (1, 1))
    second = b.acquire(T)                                    # the same worker name again: only the token differs
    second._stop.set()
    os.utime(second.path / "owner.json", (100, 100))
    lease._beat()
    lease.release()
    assert lease.lost and second.check() and (second.path / "owner.json").stat().st_mtime == 100


def test_the_heartbeat_does_not_depend_on_the_inode_number(tmp_path):
    """Some network and FUSE volumes give one file another number later; the lease of a live worker must not expire."""
    lease = Leases(tmp_path, worker="a:gpu0:pid1").acquire(T)
    path = lease.path / "owner.json"
    copy = path.with_name("copy")
    copy.write_text(path.read_text())
    os.replace(copy, path)
    os.utime(path, (1, 1))
    lease._beat()
    assert path.stat().st_mtime > 1


def test_a_stop_mark_is_never_written_into_the_lease_of_a_successor(tmp_path):
    """The signal thread marks the lease while the main thread gives it back and another worker takes it."""
    import threading
    a, b = Leases(tmp_path, worker="a:gpu0:pid1"), Leases(tmp_path, worker="b:gpu0:pid1")
    lease, taken, real = a.acquire(T), [], None
    real = lease.check

    def check():
        lease.check = real
        answer = real()
        thread = threading.Thread(target=lambda: (lease.release(), taken.append(b.acquire(T))))
        threads.append(thread)
        thread.start()
        thread.join(1)
        return answer
    lease.check, threads = check, []
    a.stop_asked("SIGTERM")
    threads[0].join()
    assert taken[0].check() and "stopping" not in json.loads((taken[0].path / "owner.json").read_text())


# ---------------------------------------------------------------- two versions of the code
def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout.strip()


def stop(leases):
    for _ in range(2):
        leases.record_failure(T, RuntimeError("boom"))


def test_two_checkouts_that_do_not_know_each_other_stop(tmp_path):
    a_root, b_root = tmp_path / "a", tmp_path / "b"
    a_root.mkdir()
    git(a_root, "init", "-q")
    git(a_root, "commit", "-q", "--allow-empty", "-m", "old")
    subprocess.run(["git", "clone", "-q", str(a_root), str(b_root)], check=True)
    git(b_root, "commit", "-q", "--allow-empty", "-m", "new")
    a, b = Leases(tmp_path, worker="a:gpu0:pid1"), Leases(tmp_path, worker="b:gpu0:pid1")
    for x, root in ((a, a_root), (b, b_root)):
        x.code, x.repo = git(root, "rev-parse", "--short", "HEAD"), root
    stop(b)
    assert a.drop_older_failures() == 0                      # a cannot place b's commit: a poll leaves the record alone
    assert a.restart_failures(a_root)["new_code"] == 1       # a start of run.sh may try it


def test_a_poll_clears_a_task_at_most_twice(tmp_path):
    x, legacy = Leases(tmp_path, worker="x:gpu0:pid1"), Leases(tmp_path, worker="y:gpu0:pid1")
    x.code, x.repo = "abc", tmp_path                         # legacy: a worker that writes no code version
    dropped = []
    for _ in range(4):
        x.failure_path(T).unlink(missing_ok=True)
        stop(legacy)
        dropped.append(x.drop_older_failures())
    assert dropped == [1, 1, 0, 0]


# ---------------------------------------------------------------- the queue: storage errors and damaged records
@pytest.fixture
def queue(tmp_path, monkeypatch):
    ctx = real_ctx(tmp_path)
    ctx.cfg["queue"] = {"min_free_gb": 0}
    monkeypatch.setattr(grid, "build_queue", lambda ctx: [T])
    monkeypatch.setattr(storage, "PAUSE", 0.)
    monkeypatch.setattr(grid.gpu_check, "node_fault", lambda *a, **k: None)
    runs = []
    monkeypatch.setattr(grid, "run_judge", lambda ctx, t, out: runs.append(1) or {"value": len(runs)})
    return ctx, Leases(ctx.runs, worker="a:gpu0:pid1"), runs


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EIO, errno.ESTALE, errno.EDQUOT])
def test_storage_errors_are_waited_out_and_not_counted(queue, monkeypatch, code):
    ctx, leases, runs = queue
    broken = {"done": 2, "acquire": 2, "execute": 1}
    log = []

    def flaky(name, real):
        def call(*a, **k):
            if broken[name]:
                broken[name] -= 1
                raise OSError(code, os.strerror(code), "/volume/x")
            return real(*a, **k)
        return call
    monkeypatch.setattr(ctx, "done", flaky("done", ctx.done))
    monkeypatch.setattr(leases, "acquire", flaky("acquire", leases.acquire))
    monkeypatch.setattr(grid, "execute", flaky("execute", grid.execute))
    assert grid.run_queue(ctx, leases=leases, wait=True, poll=0.01, log=log.append) == 1
    assert not any(broken.values()) and leases.failure_count(T) == 0 and len(runs) == 1
    assert sum(m.startswith("WAIT  queue scan") for m in log) == 1       # one line per incident, not one per try
    assert not any(m.startswith("FAIL") for m in log)                    # a finished task clears its count: look at the log too


def test_an_unreadable_record_is_not_a_missing_result(queue, monkeypatch):
    ctx, leases, runs = queue
    grid.run_queue(ctx, leases=leases, log=lambda m: None)
    ctx._done.clear()
    ctx._complete.clear()
    replies, real = [OSError(errno.ESTALE, "stale", "x")] * 10, grid.read_json
    monkeypatch.setattr(grid, "read_json", lambda p: (_ for _ in ()).throw(replies.pop())
                        if replies and str(p).endswith("COMPLETE.json") else real(p))
    monkeypatch.setattr(grid.recovery.time, "sleep", lambda s: None)
    with pytest.raises(OSError):
        ctx.done(T)
    assert grid.run_queue(ctx, leases=leases, log=lambda m: None) == 0 and len(runs) == 1 and not replies


def test_finished_work_whose_files_do_not_answer_is_not_undone(queue, monkeypatch):
    ctx, leases, runs = queue
    t = grid.task("sft/x/eval", "sft-eval", "eval")
    out = ctx.dir(t)
    out.mkdir(parents=True)
    rows = out / "eval.rows.jsonl.gz"
    rows.write_bytes(b"x")
    result = {"rows_sha256": grid.sha256_file(rows)}
    (out / "COMPLETE.json").write_text(json.dumps({**result, **operations.seal(t, result, out), "task": t["id"]}))
    real = type(rows).stat

    def stat(self, **k):
        if self.name == rows.name:
            raise OSError(errno.ESTALE, "stale", str(self))
        return real(self, **k)
    monkeypatch.setattr(type(rows), "stat", stat)
    monkeypatch.setattr(grid.recovery.time, "sleep", lambda s: None)
    for ask in (lambda: ctx.done(t), lambda: ctx.complete(t["id"])):
        with pytest.raises(OSError):
            ask()
    ctx.tolerant = True                                      # a screen or a report goes on
    assert not ctx.done(t) and ctx.complete(t["id"]) is None
    ctx.tolerant = False
    ctx._faults = {t["id"]: 20}                              # it stays like this on a volume that works
    assert ctx.done(t) and ctx.complete(t["id"]) is None     # left alone: neither made again nor used
    monkeypatch.setattr(type(rows), "stat", real)
    assert ctx.done(t)


def test_one_file_that_stays_unreadable_does_not_stop_the_queue(queue, monkeypatch):
    ctx, leases, runs = queue
    bad = grid.task("judge/bad", "judge", "judge")
    monkeypatch.setattr(grid, "build_queue", lambda ctx: [bad, T])
    ctx.dir(bad).mkdir(parents=True)
    record = ctx.dir(bad) / "COMPLETE.json"
    record.write_text("{}")
    real, tries = grid.read_json, []

    def read(p):
        if p == record:
            tries.append(1)
            assert len(tries) < 1000, "waits for ever"
            raise OSError(errno.EIO, "input/output error", str(p))
        return real(p)
    monkeypatch.setattr(grid, "read_json", read)
    monkeypatch.setattr(grid.recovery.time, "sleep", lambda s: None)
    log = []
    assert grid.run_queue(ctx, leases=leases, log=log.append) == 1 and ctx.done(T)
    assert record.read_text() == "{}" and not leases.failure_count(bad)
    assert sum("stays unreadable" in m for m in log) == 1

    def down(folder):
        raise OSError(errno.EIO, "input/output error")
    monkeypatch.setattr(grid, "server_time", down)           # the whole volume is gone: nobody gives up
    with pytest.raises(OSError):
        ctx.done(bad)


def test_a_report_and_the_end_of_a_worker_do_not_fail_on_one_unreadable_file(tmp_path, monkeypatch, capsys):
    from sdrl import cli
    ctx = real_ctx(tmp_path)
    first = next(t for t in grid.build_queue(ctx) if not t["deps"])
    record = ctx.dir(first) / "COMPLETE.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    (tmp_path / "over.json").write_text(json.dumps({"paths": {"runs": str(ctx.runs)}}))
    real = grid.read_json
    monkeypatch.setattr(grid, "read_json", lambda p: (_ for _ in ()).throw(OSError(errno.EIO, "input/output error", str(p)))
                        if p == record else real(p))
    monkeypatch.setattr(grid.recovery.time, "sleep", lambda s: None)
    config = ["--root", str(ROOT), "--config", f"{ROOT}/configs/main.json,{ROOT}/configs/h100.json,{tmp_path}/over.json"]
    cli.main([*config, "report", "--out", str(tmp_path / "report.txt")])
    text = (tmp_path / "report.txt").read_text()
    assert "analysis failed" not in text and "status failed" not in text
    capsys.readouterr()
    cli.main([*config, "queue", "worker-ended", "--pid", str(DEAD), "--signal", "7", "--gpus", "1"])
    assert "again" in capsys.readouterr().out


@pytest.mark.parametrize("code", [errno.EACCES, errno.EMFILE])
def test_a_record_that_cannot_be_read_is_not_damaged(queue, monkeypatch, code):
    ctx, leases, runs = queue
    grid.run_queue(ctx, leases=leases, log=lambda m: None)
    ctx._done.clear()
    ctx._complete.clear()
    real = grid.read_json
    monkeypatch.setattr(grid, "read_json", lambda p: (_ for _ in ()).throw(OSError(code, "x", str(p)))
                        if str(p).endswith("COMPLETE.json") else real(p))
    assert ctx.drop_damaged(T) is None and (ctx.dir(T) / "COMPLETE.json").exists()
    assert grid.run_queue(ctx, leases=leases, log=lambda m: None) == 0 and len(runs) == 1


def test_a_stop_while_waiting_for_the_volume_gives_the_lease_back(queue, monkeypatch):
    ctx, leases, runs = queue

    def wait(t):
        assert list(leases.root.iterdir())                   # the lease is held here
        raise KeyboardInterrupt
    monkeypatch.setattr(ctx, "drop_damaged", wait)
    with pytest.raises(KeyboardInterrupt):
        grid.run_queue(ctx, leases=leases, log=lambda m: None)
    assert not list(leases.root.iterdir())


@pytest.mark.parametrize("text", ["", '{"value": 1', "[]", '{"task": "judge/another"}'])
def test_a_damaged_completion_record_is_kept_and_the_task_runs_again(queue, text):
    ctx, leases, runs = queue
    out = ctx.dir(T)
    out.mkdir(parents=True)
    (out / "COMPLETE.json").write_text(text)
    assert not ctx.done(T) and ctx.complete(T["id"]) is None
    assert grid.run_queue(ctx, leases=leases, log=lambda m: None) == 1
    kept, = out.glob("COMPLETE.invalid.*.json")
    assert kept.read_text() == text and ctx.complete(T["id"])["value"] == 1


# ---------------------------------------------------------------- results of another version
def test_results_of_another_scorer_or_other_settings_are_named(queue, monkeypatch):
    ctx, leases, runs = queue
    e = grid.task("pilot/gen/x", "pilot", "pilot_gen", hours=1., generator="ar", temperature=1.)
    monkeypatch.setattr(grid, "build_queue", lambda ctx: [T, e])
    monkeypatch.setattr(grid, "run_pilot_gen", lambda ctx, t, out: {"value": 1})
    assert grid.run_queue(ctx, leases=leases, log=lambda m: None) == 2
    path = ctx.dir(e) / "COMPLETE.json"
    record = json.loads(path.read_text())
    assert len(record["scorer_sha256"]) == len(record["settings_sha256"]) == 64
    assert "scorer_sha256" not in json.loads((ctx.dir(T) / "COMPLETE.json").read_text())      # it scores nothing

    def seen(change):
        path.write_text(json.dumps({k: v for k, v in {**record, **change}.items() if v}))
        ctx._done.clear()
        ctx._complete.clear()
        assert ctx.done(e)                                   # finished GPU work is never thrown away
        return grid.other_versions(ctx), status.compact(grid.status(ctx, leases)), \
            "\n".join(analysis.version_text(grid.other_versions(ctx)))
    assert seen({})[0] == {}
    assert seen({"scorer_sha256": None, "settings_sha256": None})[0] == {}                    # a record of older code
    other, screen, report = seen({"scorer_sha256": "0" * 64})
    assert other == {e["id"]: ["scorer"]} and "1 finished task(s) made with another version of the scorer" in screen
    assert "scoring.py: pilot/gen/x" in report
    e["params"]["temperature"] = 0.5                         # corrected after the task finished
    other, screen, report = seen({})
    assert other == {e["id"]: ["settings"]} and "other settings than this checkout" in screen and e["id"] in report


def test_the_new_hashes_are_inside_the_sealed_record(tmp_path):
    """Older nodes check result_sha256 over every other field."""
    t = grid.task("sft/x/eval", "sft-eval", "eval")
    result = {"pass@1": 1., **grid.result_versions(real_ctx(tmp_path).cfg, t)}
    record = {**result, **operations.seal(t, result, tmp_path), "task": t["id"], "finished": "now"}
    assert operations.valid_record(tmp_path, record)
    assert not operations.valid_record(tmp_path, {**record, "scorer_sha256": "0" * 64})


# ---------------------------------------------------------------- status
def attempt(ctx, t, seconds=3600., saved=None, state="stopped"):
    """One attempt as h100_ops records it; state "running": the process was killed and could not write its end."""
    run = operations.ops.Run(operations.work(ctx), operations.PROJECT, t["id"], gpus=t["gpus"])
    if saved:
        run.progress(saved, 100, stage="train", saved=True)
    run.start -= seconds
    if state == "running":
        run.closed.set()
        run._flush(1.)
    else:
        run.finish(state=state)


def test_a_task_that_restarts_without_saving_more_is_named(queue):
    ctx, leases, runs = queue
    for _ in range(3):
        attempt(ctx, T, saved=20)                            # the first one saved 20, the next two nothing more
    assert operations.starts_without_progress(ctx, T["id"]) == 2
    assert "restarts from the same point" not in status.compact(grid.status(ctx, leases))
    attempt(ctx, T, saved=20, state="running")
    for full in (False, True):
        assert "started 3 times without saving more than before" in grid.format_status(grid.status(ctx, leases), full=full)
    attempt(ctx, T, saved=30)
    assert operations.starts_without_progress(ctx, T["id"]) == 0


def test_time_left_after_a_resume(queue):
    ctx, leases, runs = queue
    leases.acquire(T)
    now = time.time()
    ctx.dir(T).mkdir(parents=True)

    def left(done):
        (ctx.dir(T) / "progress.json").write_text(json.dumps(
            {"stage": "train", "done": done, "total": 275, "time": now + 180, "from": 250, "from_time": now}))
        record, = status.task_model(ctx, leases, now=now + 180)["records"]
        return record["left_s"]
    assert left(250) is None
    assert left(251) == pytest.approx(24 * 180, rel=.05)


def test_the_start_of_an_attempt_is_in_its_progress(queue):
    ctx, leases, runs = queue
    ctx.progress, ctx._from = ctx.runs / "progress.json", None
    for done in (250, 251):
        ctx.report(stage="train", done=done, total=275)
    p = json.loads(ctx.progress.read_text())
    assert (p["from"], p["done"]) == (250, 251) and p["from_time"] <= p["time"]


def test_a_node_on_another_version_of_the_queue_is_busy(queue):
    ctx, leases, runs = queue
    other = Leases(ctx.runs, worker="n07:gpu0:pid1")
    other.beat_worker("running", gpus=1, task="gen/renamed")
    other.acquire(grid.task("gen/renamed", "generate", "generate"))
    text = status.compact(grid.status(ctx, leases))
    assert "other code version: 1 running task(s) are not in the queue of this checkout (gen/renamed)" in text
    assert "1 working" in text and "0 idle" in text and " 1 idle" not in text and "no node is working" not in text
    assert "gen/renamed" in grid.format_status(grid.status(ctx, leases), full=True)
    other.beat_worker("stopped")


def test_tasks_of_silent_nodes_are_not_running(queue, monkeypatch):
    ctx, leases, runs = queue
    t = grid.task("sft/qwen2.5-1.5b/math/B/s11", "sft", "sft", hours=1., study="primary", seed=11, condition="B")
    monkeypatch.setattr(grid, "build_queue", lambda ctx: [t])
    os.utime(held_by(leases, t, node="another-boot/pid:[1]"), (1, 1))
    text = status.compact(grid.status(ctx, leases))
    assert "RUNNING 0" in text and "WAITING 1" in text and "start: bash scripts/run.sh" in text.splitlines()[-1]


# ---------------------------------------------------------------- hours that were not measured
def test_reports_say_how_much_of_the_time_was_measured(queue, monkeypatch):
    ctx, leases, runs = queue
    u = grid.task("judge/old", "judge", "judge", hours=1.)
    monkeypatch.setattr(grid, "build_queue", lambda ctx: [T, u])
    attempt(ctx, T, 7 * 3600)
    attempt(ctx, T, 2 * 3600, state="running")
    attempt(ctx, T, 1800, state="done")
    logs = ctx.runs / "queue-logs"
    logs.mkdir()
    (logs / "a.jsonl").write_text("".join(json.dumps({"task": t["id"], "hours": .5, "gpus": 1, "est_hours": 1.}) + "\n"
                                          for t in (T, u)))      # u: finished before attempts were recorded
    share = paperdata.compute(ctx)["share"]
    assert share == {"finished": 2, "all_attempts": 1, "unfinished_gpu_hours": pytest.approx(9., abs=.01)}
    text = operations.share_text(share)
    assert "9.0 GPU hours of attempts that ended without a result" in text and "1 of 2 finished tasks" in text
    from sdrl import v10_records
    assert operations.measured_share(ctx, lambda task: task.startswith("v10/"))["finished"] == 0
    assert v10_records.share_text is operations.share_text


# ---------------------------------------------------------------- training: three sessions
def test_a_record_found_after_a_kill_is_published_before_training_goes_on(tmp_path, monkeypatch):
    """Kill 1 between latest.pt and latest.json, kill 2 right after the next latest.next.json: the second kill must
    not leave weights that no record names."""
    from sdrl import train
    ref = Steps(tmp_path / "reference").run()
    folder, real = tmp_path / "task", train.write_json

    def kill(at, name):
        def write(path, value):
            if path.name == name and value.get("step") == at:
                if name == "latest.next.json":
                    real(path, value)
                raise KeyboardInterrupt
            return real(path, value)
        monkeypatch.setattr(train, "write_json", write)
        with pytest.raises(KeyboardInterrupt):
            Steps(folder).run()
    kill(3, "latest.json")
    kill(4, "latest.next.json")
    assert json.loads((folder / "latest.json").read_text())["step"] == 3
    for name in ("previous.pt", "previous.json"):            # the other copy is damaged as well
        (folder / name).unlink()                             # (a hard link to latest.pt)
        (folder / name).write_bytes(b"broken")
    monkeypatch.setattr(train, "write_json", real)
    run = Steps(folder)
    assert run.run()["final_policy_hash"] == ref["final_policy_hash"] and run.seen == [3, 4, 5]
