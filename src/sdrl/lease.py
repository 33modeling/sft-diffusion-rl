"""Task leases for several workers (one per GPU, on one or more nodes) sharing one runs/ directory.

A lease is a directory runs/.leases/<pair>__<task id with / as ~>/ made with mkdir, which is atomic on local and
network file systems. Its owner.json names the worker (host, GPU, pid); a heartbeat thread rewrites it every
`beat` seconds. A lease whose owner.json is older than `stale` seconds belongs to a worker that died; another worker
removes it and may take the task (the task then resumes from its latest.pt where the executor supports it).

Failures: runs/.failures/<key>.json counts the exceptions of a task. After `max_failures` the task is skipped by
every worker (STOPPED) until it gets a fresh failure budget: `sdrl queue retry-failed` (a person; deletes every
record) or `sdrl queue restart-failed` (run.sh when it starts; bounded, see Leases.restart_failures). A failure that
the GPU check (gpu_check.py) puts on the node is recorded with "node_fault" and leaves the count alone, until the task
met such faults on three different nodes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
import traceback

from .h100_recovery import io_retry, retry_limit

from .gpu_check import counted


def key_of(t):
    return f"{t['pair']}__{t['id'].replace('/', '~')}"


def host_of(worker):
    return str(worker or "").split(":")[0]


def slot_of(worker):
    """host:gpu of a worker name, without the process id: a worker started again on the same GPU is the same slot."""
    return ":".join(str(worker or "").split(":")[:2])


def worker_name():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "cpu")
    return f"{socket.gethostname()}:gpu{gpu}:pid{os.getpid()}"


class Leases:
    def __init__(self, runs, *, worker=None, beat=60., stale=900., max_failures=2):
        self.root = Path(runs) / ".leases"
        self.failures = Path(runs) / ".failures"
        self.root.mkdir(parents=True, exist_ok=True)
        self.failures.mkdir(parents=True, exist_ok=True)
        self.worker = worker or worker_name()
        self.beat, self.stale, self.max_failures = beat, stale, max_failures

    # ------------------------------------------------------------ leases
    def _owner(self, path):
        try:
            return json.loads((path / "owner.json").read_text())
        except (OSError, ValueError):
            return None

    def _age(self, path):
        for name in ("owner.json", "."):
            try:
                return time.time() - (path / name).stat().st_mtime
            except OSError:
                continue
        return None

    def _dead_local(self, path):
        """The lease's owner ran on this host and its process is gone (killed run, closed terminal)."""
        owner = self._owner(path) or {}
        parts = str(owner.get("worker", "")).split(":")
        if len(parts) < 3 or parts[0] != socket.gethostname() or not parts[-1].startswith("pid"):
            return False
        pid = parts[-1][3:]
        return pid.isdigit() and int(pid) != os.getpid() and not os.path.exists(f"/proc/{pid}")

    def held(self, t):
        """True when a live worker (other than this one) holds the task."""
        path = self.root / key_of(t)
        if not path.exists():
            return False
        age = self._age(path)
        if (age is not None and age > self.stale) or self._dead_local(path):
            return False
        owner = self._owner(path)
        return not (owner and owner.get("worker") == self.worker)

    def live(self):
        out = []
        for path in sorted(self.root.iterdir()) if self.root.exists() else []:
            if path.name.startswith("."):
                continue
            age = self._age(path)
            if age is not None and age <= self.stale:
                out.append({"key": path.name, "age_s": round(age), **(self._owner(path) or {})})
        return out

    def acquire(self, t):
        path = self.root / key_of(t)
        if path.exists():
            age = self._age(path)
            if (age is None or age <= self.stale) and not self._dead_local(path):
                return None
            # Dead owner. Only the worker holding the takeover lock may remove the lease, and it checks the age
            # again under that lock, so two workers cannot both remove and recreate it.
            guard = self.root / f".takeover-{key_of(t)}"
            try:
                guard.mkdir()
            except FileExistsError:
                try:
                    if time.time() - guard.stat().st_mtime > 120:
                        guard.rmdir()  # left by a worker that died during a takeover
                except OSError:
                    pass
                return None
            try:
                age = self._age(path)
                if path.exists() and (age is None or age <= self.stale) and not self._dead_local(path):
                    return None
                shutil.rmtree(path, ignore_errors=True)
                if path.exists():
                    raise OSError(f"cannot remove stale lease {path}")
                path.mkdir()
            finally:
                guard.rmdir()
            return Lease(self, path, t)
        try:
            path.mkdir()
        except FileExistsError:
            return None
        return Lease(self, path, t)

    def adopt(self, t):
        """The lease this process held before it replaced itself after a hang (same worker name), or None when another
        worker has it now."""
        path = self.root / key_of(t)
        if (self._owner(path) or {}).get("worker") != self.worker:
            return None
        return Lease(self, path, t)

    # ------------------------------------------------------------ workers (for status only)
    def beat_worker(self, state, *, gpus=None, task=None, reason=None):
        """runs/.workers/<worker>.json: what this worker does now (starting / running / idle / stopped), rewritten
        every `worker_beat` seconds by a daemon thread so `sdrl queue status` can tell live workers from gone ones."""
        previous = getattr(self, "_wstate", None) or {}
        since = previous.get("since") if previous.get("state") == state and previous.get("task") == task else time.time()
        self._wstate = {"state": state, "gpus": gpus if gpus is not None else previous.get("gpus"), "task": task,
                        "reason": reason, "since": since}
        self._write_worker()
        if state != "stopped" and getattr(self, "_wthread", None) is None:
            self._wstop = threading.Event()
            self._wthread = threading.Thread(target=self._worker_loop, daemon=True)
            self._wthread.start()
        if state == "stopped" and getattr(self, "_wthread", None) is not None:
            self._wstop.set()
            self._wthread = None

    def _worker_loop(self):
        while not self._wstop.wait(getattr(self, "worker_beat", 15.)):
            self._write_worker()

    def _write_worker(self):
        folder = self.root.parent / ".workers"
        try:
            folder.mkdir(exist_ok=True)
            path = folder / (self.worker.replace("/", "_").replace(":", "_") + ".json")
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"worker": self.worker, "host": self.worker.split(":")[0], "pid": os.getpid(),
                                       "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                       "code": getattr(self, "code", None), **self._wstate,
                                       "time": time.time()}))
            os.replace(tmp, path)
        except OSError:
            pass

    def workers(self):
        out = []
        for path in sorted((self.root.parent / ".workers").glob("*.json")):
            try:
                out.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                continue
        return out

    # ------------------------------------------------------------ failures
    def failure_path(self, t):
        return self.failures / f"{key_of(t)}.json"

    def failure_count(self, t):
        path = self.failure_path(t)
        try:
            return int(json.loads(path.read_text()).get("count", 0))
        except (OSError, ValueError):
            return 0

    def failure_workers(self, t):
        """Workers that recorded a failure of `t` (distinct, oldest first)."""
        try:
            rec = json.loads(self.failure_path(t).read_text())
        except (OSError, ValueError):
            return []
        if "workers" in rec:            # without those whose GPU was at fault: they say nothing about the task
            return list(rec["workers"])
        return [rec["worker"]] if rec.get("worker") else []

    def last_failure_worker(self, t):
        """The worker of the newest failure of `t` that still counts or was a fault of its node, or None (no record, or
        its count was reset)."""
        try:
            rec = json.loads(self.failure_path(t).read_text())
            return rec.get("worker") if int(rec.get("count", 0)) > 0 or rec.get("node_fault") else None
        except (OSError, ValueError):
            return None

    def left_to_others(self, t):
        """The next try of `t` belongs to another worker: its last failure was on this node and a worker of another
        node that fits it is live (GPUs of one node share the driver, the disk and the memory: with two bad GPUs in
        one node the neighbour took the second try and STOPPED the task), or it was on this GPU and another worker
        of this node is live. Only the last failure counts, so two nodes never leave a task to each other."""
        last = self.last_failure_worker(t)
        if last is None or host_of(last) != host_of(self.worker):
            return False
        if t["gpus"] <= self.others(elsewhere=True):
            return True
        return slot_of(last) == slot_of(self.worker) and t["gpus"] <= self.others()

    def others(self, now=None, alive=90., elsewhere=False):
        """Largest GPU count among other live workers that take tasks (not stopped, not parked), 0 when none;
        elsewhere: workers of other nodes only."""
        now = now or time.time()
        best = 0
        for w in self.workers():
            if w.get("worker") == self.worker or w.get("state") == "stopped" or \
                    str(w.get("reason") or "").startswith("parked"):
                continue
            if elsewhere and host_of(w.get("worker")) == host_of(self.worker):
                continue
            if now - float(w.get("time", 0)) <= alive:
                best = max(best, int(w.get("gpus") or 1))
        return best

    def failed(self, t):
        try:
            row = json.loads(io_retry(self.failure_path(t).read_text))
            return int(row.get("count", 0)) >= retry_limit(row.get("error"), self.max_failures)
        except (FileNotFoundError, ValueError):
            return False

    def record_failure(self, t, error, node_fault=None):
        """node_fault: why the GPU check puts this failure on the node. Kept in the record, not counted against the task
        until it met such faults on gpu_check.MAX_NODE_FAULTS nodes; then all of them count. Returns the count."""
        path = self.failure_path(t)
        try:
            faults = list(json.loads(path.read_text()).get("node_faults") or [])
        except (OSError, ValueError, AttributeError):
            faults = []
        count, workers = self.failure_count(t), self.failure_workers(t)
        if node_fault:
            before = len(counted(faults))
            faults.append({"worker": self.worker, "node_fault": str(node_fault)[:600],
                           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            count += len(counted(faults)) - before
        else:
            count += 1
            workers = list(dict.fromkeys(workers + [self.worker]))
        text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        try:
            resets = int(json.loads(path.read_text()).get("resets", 0))
        except (OSError, ValueError):
            resets = 0
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"task": t["id"], "pair": t["pair"], "count": count, "worker": self.worker,
                                   "workers": workers, "code": getattr(self, "code", None), "resets": resets,
                                   **({"node_fault": str(node_fault)[:600]} if node_fault else {}),
                                   **({"node_faults": faults} if faults else {}),
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "error": text[-4000:]}, indent=1))
        os.replace(tmp, path)
        return count

    def restart_failures(self, root=None, max_resets=2):
        """What run.sh does when it starts. 12-09..12-15 on the cluster: two code bugs stopped tasks, every node
        start deleted all failure records, and with nodes restarting all the time the same tasks failed again and
        again (about 5,700 worker starts, no finished task for six days). So a start no longer deletes everything.
        A STOPPED task (failed `max_failures` times) gets a fresh failure budget only when
          - this checkout is newer than the code that recorded the failure (a fix may be in): record deleted; a
            record whose code differs and cannot be compared (shallow clone, no git) counts as older, or
          - the record has no code version (written before this rule): record deleted, once, or
          - it was reset fewer than `max_resets` times under the same code: count back to 0, history kept.
        Otherwise it stays STOPPED until a person runs `retry-failed`. Tasks that failed fewer than `max_failures`
        times are left alone (workers retry them anyway). Returns the three counts."""
        current = getattr(self, "code", None)
        out = {"new_code": 0, "retried": 0, "kept": 0}
        for path in sorted(self.failures.glob("*.json")):
            try:
                rec = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if int(rec.get("count", 0)) < retry_limit(rec.get("error"), self.max_failures):
                continue
            code = rec.get("code")
            if self._older(root, code):
                path.unlink(missing_ok=True)
                out["new_code"] += 1
            elif int(rec.get("resets", 0)) < max_resets:
                rec["resets"] = int(rec.get("resets", 0)) + 1
                rec["count"] = 0
                rec.pop("node_fault", None)
                rec.pop("node_faults", None)
                rec["reset_time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(rec, indent=1))
                os.replace(tmp, path)
                out["retried"] += 1
            else:
                out["kept"] += 1
        return out

    def _older(self, root, code):
        """The failure record was written by code older than this checkout: no code version in it, or a different
        version that is an ancestor of HEAD, or a different version that git cannot place (a shallow clone or no
        git: 12-20, such a record stayed STOPPED across the update that fixed it). A record from code newer than
        this checkout is not older."""
        current = getattr(self, "code", None)
        if code is None:
            return True
        if not current or code == current:
            return False
        cache = self.__dict__.setdefault("_older_cache", {})
        if code not in cache:
            cache[code] = self._is_ancestor(root, code) or not self._is_ancestor(root, current, of=code)
        return cache[code]

    def drop_older_failures(self, root=None):
        """Delete the records of STOPPED tasks that older code wrote (the first rule of restart_failures). Workers
        call it at every poll: a worker still running the code from before an update can stop a task again after
        the updated nodes started (12-20: planned/gen-sft stopped again with the message of the old annotation
        prompt), and no node start would follow to clear it."""
        root = root or getattr(self, "repo", None)
        if not getattr(self, "code", None):     # a worker that does not know its own code version clears nothing
            return 0
        removed = 0
        for path in sorted(self.failures.glob("*.json")):
            try:
                rec = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if (int(rec.get("count", 0)) >= retry_limit(rec.get("error"), self.max_failures)
                    and self._older(root, rec.get("code"))):
                path.unlink(missing_ok=True)
                removed += 1
        return removed

    def clear_done(self, t):
        """A finished task keeps no failure count: a later redo of it starts with the full budget."""
        try:
            self.failure_path(t).unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def _is_ancestor(root, code, of="HEAD"):
        """True when commit `code` is an ancestor of `of` (default: this checkout's HEAD, so this checkout is newer)."""
        if not root or not code or " " in code or " " in of:
            return False
        try:
            return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), "merge-base", "--is-ancestor",
                                   code, of], capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def clear_failures(self):
        removed = 0
        for path in self.failures.glob("*.json"):
            path.unlink()
            removed += 1
        return removed

    def failed_list(self):
        out = []
        for path in sorted(self.failures.glob("*.json")):
            try:
                out.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                continue
        return out


class Lease:
    """A held lease. `lost` becomes True when another worker took the task over (its lease directory was removed as
    stale, or owner.json names another worker); the heartbeat then stops writing, and the task checks `check()`
    before every checkpoint / result write (grid.Context.check_lease) and aborts without writing."""

    def __init__(self, leases, path, t):
        self.leases, self.path, self.task = leases, path, t
        self.lost = False
        self._no_owner = 0
        self._stop = threading.Event()
        self._write(initial=True)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def check(self):
        """True while this worker still owns the lease (reads owner.json); sets `lost` otherwise."""
        if self.lost:
            return False
        if not self.path.exists():
            self.lost = True            # removed as stale by another worker
        else:
            current = self.leases._owner(self.path)
            if current is not None and current.get("worker") != self.leases.worker:
                self.lost = True        # taken over after a stall
        if self.lost:
            self._stop.set()
        return not self.lost

    def _write(self, initial=False):
        if not initial:
            if not self.check():
                return
            if self.leases._owner(self.path) is None:
                # the directory exists without owner.json: another worker may have just recreated it after a
                # takeover; never write into it; a second beat without an owner means the lease is gone
                self._no_owner += 1
                if self._no_owner >= 2:
                    self.lost = True
                    self._stop.set()
                return
            self._no_owner = 0
        info = {"worker": self.leases.worker, "task": self.task["id"], "pair": self.task["pair"],
                "kind": self.task["kind"], "block": self.task["block"], "est_hours": self.task.get("hours"),
                "started": getattr(self, "started", None) or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "started_epoch": getattr(self, "started_epoch", None) or time.time(),
                "beat": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        self.started = info["started"]
        self.started_epoch = info["started_epoch"]
        tmp = self.path / f"owner.{os.getpid()}.tmp"
        try:
            tmp.write_text(json.dumps(info))
            os.replace(tmp, self.path / "owner.json")
        except OSError:
            pass  # lease removed by another worker that judged it stale; the task re-checks COMPLETE.json

    def _loop(self):
        while not self._stop.wait(self.leases.beat):
            self._write()

    def release(self):
        self._stop.set()
        self._thread.join(timeout=5)
        if self.lost:
            return                      # the directory belongs to the worker that took the task over
        owner = self.leases._owner(self.path)
        if owner is None or owner.get("worker") == self.leases.worker:  # never remove a lease taken over by another
            shutil.rmtree(self.path, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False
