"""Task leases for several workers (one per GPU, on one or more nodes) sharing one runs/ directory.

A lease is a directory runs/.leases/<pair>__<task id with / as ~>/ made with mkdir, which is atomic on local and
network file systems. Its owner.json names the worker (host, GPU, pid) and its node (node_id); a heartbeat thread touches
it every `beat` seconds. A lease whose owner.json is older than `stale` seconds by the clock of the file server belongs to
a worker that died; another worker removes it and may take the task (the task then resumes from its latest.pt where the
executor supports it). A process id is looked up only when the record names this very node: two containers can report one
host name. Records of older code name no node, so only their age counts.

A worker that dies without being asked to stop (SIGSEGV, the out-of-memory killer) costs the task it held one failure,
once per death (worker_ended for run.sh, or acquire for the next worker of this node).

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
import signal
import socket
import subprocess
import threading
import time
import traceback
import uuid
from functools import lru_cache

from . import storage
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


@lru_cache(maxsize=1)
def node_id():
    """This node (container): boot id, pid namespace and start of its first process (the number of a namespace that ended is
    given out again, so a container started anew on one machine can have it). Process ids can be compared only where it is
    equal."""
    try:
        return (Path("/proc/sys/kernel/random/boot_id").read_text().strip() + "/" + os.readlink("/proc/self/ns/pid")
                + f"/{pid_start(1) or ''}")
    except OSError:
        return ""


def pid_start(pid):
    """Start time of a process in clock ticks since the boot; None when it is gone (a zombie is gone)."""
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, ValueError, TypeError, IndexError):
        return None
    return None if fields[0] in "ZX" else int(fields[19])


def myself():
    return {"node": node_id(), "pid": os.getpid(), "start": pid_start(os.getpid())}


def gone(record):
    """The process that wrote this record ran on this very node and is dead. False when that cannot be known."""
    if not isinstance(record, dict) or not record.get("node") or record["node"] != node_id():
        return False
    return pid_start(record.get("pid")) != record.get("start")


def server_time(folder):
    """Now by the clock of the file server: the modification time of a file written there this moment."""
    probe = Path(folder) / f".clock-{uuid.uuid4().hex}"
    try:
        probe.touch()
        return probe.stat().st_mtime
    finally:
        probe.unlink(missing_ok=True)


class WorkerKilled(RuntimeError):
    """The worker process died during the task without being asked to stop."""


def _death_text(signum):
    name = f"by signal {signum} ({signal.Signals(signum).name})" if signum else "(signal not seen)"
    return f"worker killed {name}; see the end of the worker log"


class Leases:
    def __init__(self, runs, *, worker=None, beat=60., stale=900., max_failures=2, read_only=False):
        self.root = Path(runs) / ".leases"
        self.failures = Path(runs) / ".failures"
        for folder in (self.root, self.failures):
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError:
                if not read_only:        # `status` also shows a volume this account may only read
                    raise
        self.read_only = read_only
        self.worker = worker or worker_name()
        self.beat, self.stale, self.max_failures = beat, stale, max_failures
        self.taken, self.stop_signal = set(), None      # leases held by this process; why it was asked to stop

    log = staticmethod(print)

    # ------------------------------------------------------------ leases
    def _owner(self, path):
        try:
            owner = json.loads((path / "owner.json").read_text())
        except (OSError, ValueError):
            return None
        return owner if isinstance(owner, dict) else None

    def now(self):
        """The clock of the file server, asked once a minute. A node whose own clock is ahead must not see live leases
        as stale."""
        at, base = getattr(self, "_clock", (None, 0.))
        if at is None or time.monotonic() - at > 60:
            try:
                at, base = time.monotonic(), server_time(self.root)
            except OSError as error:
                if storage.fault(error) and not self.read_only:
                    raise
                return time.time()
            self._clock = at, base
        return base + time.monotonic() - at

    def _age(self, path):
        for name in ("owner.json", "."):
            try:
                written = (path / name).stat().st_mtime
            except OSError as error:
                if storage.fault(error):
                    raise
                continue
            return self.now() - written
        return None

    def _mine(self, owner):
        """This process wrote the record (a worker that replaced itself after a hang keeps its process id)."""
        return (bool(owner and owner.get("node")) and owner.get("worker") == self.worker
                and {k: owner.get(k) for k in ("node", "pid", "start")} == myself())

    def _free(self, path):
        """Nobody works on the task of this lease: too old, its owner died on this node, or this process could not
        give it back (the volume did not answer)."""
        age, owner = self._age(path), self._owner(path)
        return (age is not None and age > self.stale) or gone(owner) or \
            (self._mine(owner) and owner.get("token") not in {x.token for x in list(self.taken)})

    def held(self, t):
        """True when a live worker (other than this one) holds the task."""
        path = self.root / key_of(t)
        if not path.exists() or self._free(path):
            return False
        return not self._mine(self._owner(path))

    def live(self):
        out = []
        for path in sorted(self.root.iterdir()) if self.root.exists() else []:
            if path.name.startswith("."):
                continue
            age = self._age(path)
            if age is not None and age <= self.stale:
                out.append({"key": path.name, "age_s": round(age), **(self._owner(path) or {})})
        return out

    def _remove(self, path):
        """Rename, then delete: a delete in place could hit a lease that another worker has just made anew."""
        old = self.root / f".old-{uuid.uuid4().hex}"
        try:
            os.rename(path, old)
        except OSError as error:
            if storage.fault(error):
                raise
            return
        shutil.rmtree(old, ignore_errors=True)

    def _guard(self, key):
        """Only the worker that makes this folder may remove a lease. False when another one has it."""
        guard = self.root / f".takeover-{key}"
        try:
            guard.mkdir()
            return True
        except FileExistsError:
            try:
                if self.now() - guard.stat().st_mtime > 120:
                    guard.rmdir()  # left by a worker that died during a takeover
            except OSError:
                pass
            return False

    def _unguard(self, key):
        try:
            (self.root / f".takeover-{key}").rmdir()
        except FileNotFoundError:
            pass

    def acquire(self, t):
        key = key_of(t)
        path = self.root / key
        if path.exists():
            if not self._free(path) or not self._guard(key):
                return None
            try:
                if path.exists():       # looked at again under the guard: two workers cannot both remove and make it
                    if not self._free(path):
                        return None
                    died = self._count_death(t, self._owner(path))
                    self._remove(path)
                    if died and (self.failed(t) or self.left_to_others(t)):
                        return None
                try:
                    path.mkdir()
                except FileExistsError:
                    return None
            finally:
                self._unguard(key)
            return self._claim(path, t)
        try:
            path.mkdir()
        except FileExistsError:
            return None
        return self._claim(path, t)

    def _claim(self, path, t):
        try:
            return Lease(self, path, t)
        except OSError:                 # a folder without an owner would block the task for `stale` seconds
            shutil.rmtree(path, ignore_errors=True)
            raise

    def adopt(self, t):
        """The lease this process held before it replaced itself after a hang (same worker name), or None when another
        worker has it now."""
        path = self.root / key_of(t)
        owner = self._owner(path) or {}
        if owner.get("worker") != self.worker or (owner.get("node") and not self._mine(owner)):
            return None
        return Lease(self, path, t)

    def stop_asked(self, name):
        """A stop signal came: written into the leases held now. A worker that dies after that did not die of its task."""
        self.stop_signal = name
        for lease in list(self.taken):
            lease.mark()

    # ------------------------------------------------------------ workers that died
    def _count_death(self, t, owner, signum=None):
        """One failure of the task for an owner that died on this node without being asked to stop; once per death,
        whoever sees it first. False when that is not what happened."""
        if not gone(owner) or owner.get("stopping"):
            return False
        death = f"{owner['node']}:{owner['pid']}:{owner['start']}"
        if death not in (self._failure(t).get("deaths") or []):
            self.record_failure(t, WorkerKilled(_death_text(signum)), death=death, worker=owner.get("worker"),
                                code=owner.get("code"))
        return True

    def worker_ended(self, pid, signum=None, asked=False):
        """run.sh saw the end of worker `pid` of this node: frees the leases it left. asked: it was told to stop. True
        when it died during a task by itself."""
        died = False
        for path in sorted(self.root.iterdir()):
            owner = {} if path.name.startswith(".") else self._owner(path) or {}
            if owner.get("pid") != pid or not gone(owner) or not self._guard(path.name):
                continue
            try:
                owner = self._owner(path) or {}
                if owner.get("pid") == pid and gone(owner):
                    if not asked:
                        died |= self._count_death({"id": owner["task"], "pair": owner["pair"]}, owner, signum)
                    self._remove(path)
            finally:
                self._unguard(path.name)
        if signum and not asked:        # another worker of this node was faster and could not know the signal
            for path in self.failures.glob("*.json"):
                rec = self._failure(path)
                if str((rec.get("deaths") or [""])[-1]).startswith(f"{node_id()}:{pid}:"):
                    died = True
                    if _death_text(None) in str(rec.get("error")):
                        self._write_failure(path, {**rec, "error": rec["error"].replace(_death_text(None),
                                                                                       _death_text(signum))})
        return died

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
                                       "code": getattr(self, "code", None), **self._wstate, **myself(),
                                       "time": time.time()}))
            os.replace(tmp, path)
        except OSError:
            pass

    def workers(self):
        out = []
        for path in sorted((self.root.parent / ".workers").glob("*.json")):
            try:
                w = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            out.append({**w, "state": "stopped"} if gone(w) else w)     # killed: nobody waits for its last heartbeat
        return out

    # ------------------------------------------------------------ failures
    def failure_path(self, t):
        return self.failures / f"{key_of(t)}.json"

    def _failure(self, t):
        """The failure record of a task (or of a path); {} when there is none. A volume that does not answer is not
        an empty record."""
        path = t if isinstance(t, Path) else self.failure_path(t)
        try:
            rec = json.loads(io_retry(path.read_text))
        except (FileNotFoundError, ValueError):
            return {}
        return rec if isinstance(rec, dict) else {}

    @staticmethod
    def _write_failure(path, rec):
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, path)

    def failure_count(self, t):
        return int(self._failure(t).get("count", 0))

    def failure_workers(self, t):
        """Workers that recorded a failure of `t` (distinct, oldest first)."""
        rec = self._failure(t)
        if "workers" in rec:            # without those whose GPU was at fault: they say nothing about the task
            return list(rec["workers"])
        return [rec["worker"]] if rec.get("worker") else []

    def last_failure_worker(self, t):
        """The worker of the newest failure of `t` that still counts or was a fault of its node, or None (no record, or
        its count was reset)."""
        rec = self._failure(t)
        return rec.get("worker") if int(rec.get("count", 0)) > 0 or rec.get("node_fault") else None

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
        rec = self._failure(t)
        return bool(rec) and int(rec.get("count", 0)) >= retry_limit(rec.get("error"), self.max_failures)

    def record_failure(self, t, error, node_fault=None, *, death=None, worker=None, code=None):
        """node_fault: why the GPU check puts this failure on the node. Kept in the record, not counted against the task
        until it met such faults on gpu_check.MAX_NODE_FAULTS nodes; then all of them count. death: which process died
        (_count_death), with the worker and code of that process. Returns the count."""
        old, worker = self._failure(t), worker or self.worker
        faults = list(old.get("node_faults") or [])
        count, workers = self.failure_count(t), self.failure_workers(t)
        if node_fault:
            before = len(counted(faults))
            faults.append({"worker": worker, "node_fault": str(node_fault)[:600],
                           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            count += len(counted(faults)) - before
        else:
            count += 1
            workers = list(dict.fromkeys(workers + [worker]))
        text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        deaths = [*(old.get("deaths") or []), *([death] if death else [])][-20:]
        self._write_failure(self.failure_path(t), {
            "task": t["id"], "pair": t["pair"], "count": count, "worker": worker, "workers": workers,
            "code": code or getattr(self, "code", None), "resets": int(old.get("resets", 0)),
            **({"node_fault": str(node_fault)[:600]} if node_fault else {}),
            **({"node_faults": faults} if faults else {}), **({"deaths": deaths} if deaths else {}),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "error": text[-4000:]})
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
        Otherwise it stays STOPPED until newer code starts. Tasks that failed fewer than `max_failures`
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
            if self._older(root, code, unplaced=True):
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

    def _older(self, root, code, unplaced=False):
        """The failure record was written by code older than this checkout: no code version in it, or a different
        version that is an ancestor of HEAD. A record from code newer than this checkout is not older. unplaced: the
        answer for a version that git cannot place (a shallow clone or no git). A start of run.sh takes it as older
        (12-20: such a record stayed STOPPED across the update that fixed it), a poll does not."""
        current = getattr(self, "code", None)
        if code is None:
            return True
        if not current or code == current:
            return False
        cache = self.__dict__.setdefault("_older_cache", {})
        if code not in cache:
            cache[code] = True if self._is_ancestor(root, code) else \
                False if self._is_ancestor(root, current, of=code) else None
        return unplaced if cache[code] is None else cache[code]

    def drop_older_failures(self, root=None):
        """Delete the records of STOPPED tasks that older code wrote (the first rule of restart_failures). Workers
        call it at every poll: a worker still running the code from before an update can stop a task again after
        the updated nodes started (12-20: planned/gen-sft stopped again with the message of the old annotation
        prompt), and no node start would follow to clear it. A poll needs proof that the record is older and clears a
        task at most twice, so two code versions cannot clear each other's records forever."""
        root = root or getattr(self, "repo", None)
        if not getattr(self, "code", None):     # a worker that does not know its own code version clears nothing
            return 0
        removed, polls = 0, self.__dict__.setdefault("_poll_drops", {})
        for path in sorted(self.failures.glob("*.json")):
            try:
                rec = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if (int(rec.get("count", 0)) >= retry_limit(rec.get("error"), self.max_failures)
                    and polls.get(path.name, 0) < 2 and self._older(root, rec.get("code"))):
                path.unlink(missing_ok=True)
                polls[path.name] = polls.get(path.name, 0) + 1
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
    stale, or owner.json has another token); the heartbeat then stops writing, and the task checks `check()`
    before every checkpoint / result write (grid.Context.check_lease) and aborts without writing."""

    def __init__(self, leases, path, t):
        self.leases, self.path, self.task = leases, path, t
        self.lost, self.token = False, uuid.uuid4().hex
        self._stop, self._lock = threading.Event(), threading.RLock()
        self.started, self.started_epoch = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
        self._write()
        leases.taken.add(self)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _owned(self):
        """owner.json has the token of this claim. None: the volume does not answer, so it cannot be known."""
        try:
            owner = json.loads(io_retry(self.path.joinpath("owner.json").read_text, attempts=3))
        except (FileNotFoundError, NotADirectoryError, ValueError):
            return False
        except OSError:
            return None
        return isinstance(owner, dict) and owner.get("token") == self.token

    def check(self, wait=False):
        """True while this worker still owns the lease; sets `lost` when it does not. An owner that cannot be read is no
        permission to write: False, or with `wait` the answer once the volume is back."""
        if self.lost:
            return False
        owned = self._owned()
        if owned is None and wait:
            self.leases.log(f"WAIT  {self.task['id']}: the lease cannot be read (storage error); waiting for the volume")
            while owned is None:
                time.sleep(storage.PAUSE)
                owned = self._owned()
        if owned is False:
            self.lost = True
            self._stop.set()
        return owned is True

    def _write(self):
        stopping = self.leases.stop_signal
        info = {"worker": self.leases.worker, "token": self.token, **myself(), "code": getattr(self.leases, "code", None),
                "task": self.task["id"], "pair": self.task["pair"],
                "kind": self.task["kind"], "block": self.task["block"], "est_hours": self.task.get("hours"),
                "started": self.started, "started_epoch": self.started_epoch,
                **({"stopping": stopping} if stopping else {})}
        with self._lock:
            tmp = self.path / f"owner.{os.getpid()}.tmp"
            with open(tmp, "w") as handle:
                json.dump(info, handle)
            os.replace(tmp, self.path / "owner.json")

    def _beat(self):
        """Only the time of our own file: works on a full volume, and never touches the file of a successor."""
        if not self.check():
            return
        try:
            with self._lock, open(self.path / "owner.json", "rb") as handle:
                if json.load(handle).get("token") == self.token:     # not its inode number: some volumes change that
                    os.utime(handle.fileno())
        except (OSError, ValueError, AttributeError):
            pass  # the next beat looks again who owns it

    def mark(self):
        """Write that this worker was asked to stop (Leases.stop_asked). Never beside release(), which gives the folder to
        others."""
        try:
            with self._lock:
                if not self._stop.is_set() and self.check():
                    self._write()
        except OSError:
            pass

    def _loop(self):
        while not self._stop.wait(self.leases.beat):
            self._beat()

    def release(self):
        self._stop.set()
        self._thread.join(timeout=5)
        self.leases.taken.discard(self)
        with self._lock:
            if self.check():            # never remove a lease that is not confirmed to be ours; it expires
                try:
                    self.leases._remove(self.path)
                except OSError:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False
