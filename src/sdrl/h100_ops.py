"""Optional observations, never an authority for leases or scientific results."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

from . import h100_recovery as recovery

_STARTED = time.time()


def _num(value, default=None):
    try:
        x = float(value)
        return x if math.isfinite(x) and x >= 0 else default
    except (TypeError, ValueError, OverflowError):
        return default


def remaining_seconds():
    deadlines = [_num(os.getenv(k)) for k in ("H100_DEADLINE_EPOCH", "SLURM_JOB_END_TIME")]
    life = _num(os.getenv("H100_EXPECTED_LIFETIME_SECONDS"))
    if life:
        deadlines.append(_STARTED + life)
    valid = [d for d in deadlines if d]
    return max(0., min(valid) - time.time()) if valid else None


def interval(default=3600, *, save_seconds=None):
    """Cap an existing policy. A zero interval means save at each safe point."""
    limit = max(0., float(default))
    cost = _num(save_seconds, _num(os.getenv("H100_SAVE_SECONDS"), 60.))
    lifetime = _num(os.getenv("H100_EXPECTED_LIFETIME_SECONDS"))
    if lifetime and cost:
        limit = min(limit, math.sqrt(2 * cost * lifetime))
    left = remaining_seconds()
    if left is not None:
        limit = min(limit, max(0., (left - cost - 60.) / 2))
    return limit


def audit_curve(train_steps, heldout_steps, final_step, max_gap=25):
    if final_step < 1 or not 1 <= max_gap <= 25:
        raise ValueError("invalid curve horizon or interval")
    errors = []
    for name, steps in (("train", train_steps), ("heldout", heldout_steps)):
        seen = set()
        for step in steps:
            if type(step) is not int or not 0 <= step <= final_step or step in seen:
                errors.append(f"{name}: invalid or duplicate step {step!r}")
            else:
                seen.add(step)
        prev = 0
        for step in sorted(seen):
            if step - prev > max_gap:
                errors.append(f"{name}: gap {prev}..{step}")
            prev = step
        if final_step not in seen:
            errors.append(f"{name}: missing final {final_step}")
    return errors


def _digest(obj):
    try:
        body = json.dumps(obj, sort_keys=True, default=str)
    except (ValueError, TypeError, RecursionError):
        body = repr(obj)
    return hashlib.sha256(body.encode()).hexdigest()


@lru_cache(maxsize=1)
def _revision():
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            timeout=3, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def read(path):
    try:
        obj = json.loads(Path(path).read_text(encoding="utf8"))
        if isinstance(obj, dict):
            return obj
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _write(path, row):
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(row, allow_nan=False, ensure_ascii=False), encoding="utf8")
        os.replace(tmp, path)
        return True
    except (OSError, ValueError, TypeError):
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def cause(reason):
    if reason is None:
        return "unknown"
    msg = (type(reason).__name__ + " " + str(reason)).lower()
    for category, keys in (
        ("out_of_memory", ("outofmemory", "out of memory", "memoryerror", "oom-kill", "oom_kill")),
        ("disk_full", ("no space left", "disk quota exceeded", "lowdisk")),
        ("collective_timeout", ("watchdog caught collective", "nccl timeout", "worknccl", "collective timeout")),
        ("time_limit", ("time limit", "timelimit", "walltime", "deadline exceeded")),
        ("gpu_fault", ("xid", "uncorrectable ecc", "gpu fault", "gpu has fallen", "gpucheckerror")),
        ("lease_lost", ("leaselost", "lease lost")),
        ("termination_signal", ("sigterm", "sighup", "sigusr1", "signal 15", "signal 1 ")),
        ("interrupt", ("keyboardinterrupt", "sigint")),
        ("killed_unknown", ("sigkill", "exit 137")),
    ):
        if any(k in msg for k in keys):
            return category
    return "unknown"


def _gpu_util(count):
    if count <= 0 or not shutil.which("nvidia-smi"):
        return None
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible in ("", "-1", "NoDevFiles"):
        return None
    cmd = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    if visible:
        cmd.append("--id=" + visible)
    try:
        values = [int(x) for x in subprocess.check_output(
            cmd, timeout=4, stderr=subprocess.DEVNULL, text=True).splitlines()]
        if len(values) == count and all(0 <= x <= 100 for x in values):
            return max(values)
    except (ValueError, OSError, subprocess.SubprocessError):
        pass
    return None


class Run:
    def __init__(self, work, project, task_id, gpus=1, config=None, code=None, estimated_seconds=None):
        now = time.time()
        self.work = Path(work)
        task = str(task_id)
        key = _digest([project, task])
        folder = Path(work) / ".h100-ops" / "attempts" / key[:2] / key
        self.path = folder / (uuid.uuid4().hex + ".json")
        # One compact roll-up per worker process. Status never has to open every
        # checkpoint, every training step, or every attempt to calculate costs.
        worker = _digest([socket.gethostname(), os.getpid(), _STARTED, threading.get_ident()])
        self.worker_path = Path(work) / ".h100-ops" / "workers" / (worker + ".json")
        last = read(self.worker_path)
        self.cost = {k: _num(last.get(k), 0.) for k in
                     ("completed", "useful_hours", "retry_hours", "repeat_hours", "estimated_hours",
                      "expected_hours", "sample_hours", "save_count", "save_time", "save_bytes")}
        self.closed = threading.Event()
        self.lock = threading.Lock()
        self.last_write = now
        self.start = time.monotonic()
        self.disk = self.idle = None
        self.previous = {}
        self.starts = {}
        self.replayed = {}
        self.high = {}
        self.period = max(10., _num(os.getenv("H100_SAMPLE_SECONDS"), 60))
        self.stall = max(self.period, _num(os.getenv("H100_STALL_SECONDS"), 1800))
        try:
            prev = max((read(p) for p in folder.glob("*.json")),
                       key=lambda r: _num(r.get("started"), 0), default={})
        except OSError:
            prev = {}
        revision = str(code) if code else _revision()
        fingerprint = _digest(config) if config is not None else None
        changed = [k for k, v in (("config", fingerprint), ("code", revision))
                   if v and prev.get(k) and prev[k] != v]
        if "config" not in changed and isinstance(prev.get("high"), dict):
            self.previous = {k: _num(v, 0) for k, v in prev["high"].items()}
        self.high.update(self.previous)
        restarts = 0
        if prev and prev.get("state") not in ("done", "skipped") and "config" not in changed:
            restarts = 1 + (0 if prev.get("growth") else int(_num(prev.get("restarts"), 0)))
        self.row = dict(project=project, task=task, host=socket.gethostname(), pid=os.getpid(),
                        environment=recovery.environment(), environment_changed=recovery.changes(
                            prev.get("environment"), recovery.environment()),
                        config=fingerprint, code=revision, changed=changed, state="running",
                        started=now, progress_at=now, gpus=int(gpus), restarts=restarts,
                        prior_unclosed=prev.get("state") == "running", high=self.high,
                        estimated_seconds=_num(estimated_seconds), repeat_gpu_hours=0., sample_period=self.period,
                        repeat_estimated=False, growth=False)
        if self._flush(now):
            try:
                threading.Thread(target=self._monitor, daemon=True, name="h100-ops").start()
            except RuntimeError:
                pass

    def _flush(self, now):
        r = self.row
        r.update(heartbeat=now, elapsed=max(0., time.monotonic() - self.start))
        r["stalled"] = r["state"] == "running" and now - r["progress_at"] >= self.stall
        r["restart_loop"] = r["restarts"] >= 3 and not r["growth"]
        r["gpu_idle"] = r["stalled"] and self.idle is not None and now - self.idle >= self.stall
        if not _write(self.path, r):
            return False
        self.last_write = now
        totals = self.cost.copy()
        totals["estimated_hours" if r["repeat_estimated"] else "repeat_hours"] += r["repeat_gpu_hours"]
        if r["state"] == "done":
            totals["completed"] += 1
            totals["useful_hours"] += r["elapsed"] * r["gpus"] / 3600
            if r["estimated_seconds"] and not (r["restarts"] or r["prior_unclosed"]) and r["elapsed"] >= 1:
                totals["expected_hours"] += r["estimated_seconds"] * r["gpus"] / 3600
                totals["sample_hours"] += r["elapsed"] * r["gpus"] / 3600
        elif r["state"] in ("failed", "stopped", "lost"):
            # Only the unsaved suffix is at risk. Never treat all interrupted work as wasted.
            totals["retry_hours"] += min(r["elapsed"], max(0., now - r.get("saved_at", r["started"]))) * r["gpus"] / 3600
        _write(self.worker_path, {**totals, "last": {k: v for k, v in r.items() if k != "high"}})
        return True

    def checkpoint_cost(self, seconds, size):
        with self.lock:
            if not self.closed.is_set():
                self.cost["save_count"] += 1
                self.cost["save_time"] += _num(seconds, 0)
                self.cost["save_bytes"] += _num(size, 0)

    def _monitor(self):
        while not self.closed.wait(self.period):
            self.sample()

    def sample(self):
        util = _gpu_util(self.row["gpus"])
        try:
            free = shutil.disk_usage(self.path.parent).free
        except OSError:
            free = None
        with self.lock:
            if self.closed.is_set():
                return
            now = time.time()
            r = self.row
            if util is None or util > 2:
                self.idle = None
            elif self.idle is None:
                self.idle = now
            eta = None
            if free is not None:
                if self.disk and self.disk[1] > free and now > self.disk[0]:
                    eta = free * (now - self.disk[0]) / (self.disk[1] - free)
                if not self.disk or now - self.disk[0] >= 600 or self.disk[1] < free:
                    self.disk = (now, free)
            minimum = _num(os.getenv("H100_MIN_FREE_GIB"), 10) * 2**30
            r.update(gpu_util_max=util, free_bytes=free, disk_seconds=eta,
                     disk_risk=(free is not None and free < minimum) or
                     (eta is not None and eta < max(3600, r.get("stage_eta") or 0)))
            self._flush(now)

    def progress(self, step, total=None, *, stage="train", saved=False):
        with self.lock:
            if self.closed.is_set():
                return
            now, tick = time.time(), time.monotonic()
            r = self.row
            stage, step = str(stage), int(step)
            entering = stage != r.get("stage")
            if entering:
                r.update(stage=stage, step=step, stage_eta=None, progress_at=now)
            if stage not in self.starts:
                self.starts[stage] = (step, tick)
                self.replayed[stage] = (step, tick)
            first, start = self.starts[stage]
            if step > r["step"]:
                r.update(step=step, progress_at=now)
            prior = self.previous.get(stage, 0)
            old, then = self.replayed[stage]
            if step > old:
                if old < prior:
                    r["repeat_gpu_hours"] += (tick - then) * r["gpus"] / 3600 * (
                        min(step, prior) - old) / (step - old)
                    r["repeat_estimated"] |= step > prior
                self.replayed[stage] = step, tick
            if step > self.high.get(stage, 0):
                self.high[stage] = step
                if step > first:
                    r["growth"] = True
            r["total"] = int(total) if total is not None else None
            if total and step > first:
                r["stage_eta"] = max(0, total - step) * (tick - start) / (step - first)
            if saved:
                r.update(saved_step=step, saved_at=now, saved_stage=stage)
            if entering or saved or step == total or now - self.last_write >= min(self.period, 15):
                self._flush(now)

    def finish(self, state="done", reason=None):
        with self.lock:
            if self.closed.is_set():
                return
            self.closed.set()
            now = time.time()
            self.row.update(state=state, ended=now,
                            cause=cause(reason) if state not in ("done", "skipped") else None)
            self._flush(now)
            recovery.observe_speed(self.work, self.row)


def publish(work, project, total, done, *, failed=0, running=0, remaining_gpu_hours=None, issues=(),
            calibrated=False):
    issues = list(issues)
    row = dict(project=project, generated=time.time(), total=int(total), done=int(done), calibrated=calibrated,
               failed=int(failed), running=int(running), issues=[str(s)[:180] for s in issues[:20]],
               issue_count=len(issues), remaining_gpu_hours=_num(remaining_gpu_hours),
               complete=bool(total > 0 and done == total and not failed and not running and not issues))
    return _write(Path(work) / ".h100-ops" / "summary.json", row)


def summary(work):
    row = read(Path(work) / ".h100-ops" / "summary.json")
    if not row:
        return "H100: no audited snapshot"
    title = ("H100: {done}/{total}  failed={failed}  running={running}  issues={issue_count}"
             .format_map({**dict.fromkeys(("total", "done", "failed", "running", "issue_count"), "?"), **row}))
    return title + "\n" + fleet(work)


PROJECTS = {
    "opd-multilingual": ("OPD", "opd-grid"),
    "offpolicy-misranking": ("Switch", "offpolicy-misranking"),
    "tailsft-rebuttal": ("TailSFT", "tailsft-rebuttal"),
    "sft-diffusion-rl": ("SFT-Diffusion", "sft-diffusion-rl"),
}


def _plain(s):
    return "".join(ch if " " <= ch <= "~" else "?" for ch in str(s))[:110]


def _workers(work, now):
    result = dict(active=0, completed=0, useful_hours=0., retry_hours=0.,
                  expected_hours=0., sample_hours=0., save_count=0, save_time=0., save_bytes=0,
                  repeat_hours=0., estimated_hours=0., alerts=[], observed=0, stale=0)
    try:
        paths = list((work / ".h100-ops" / "workers").glob("*.json"))
    except OSError:
        paths = []
    for path in paths:
        totals = read(path)
        r = totals.get("last")
        if not isinstance(r, dict):
            result["alerts"].append("unreadable worker record")
            continue
        result["observed"] += 1
        for k in ("completed", "useful_hours", "retry_hours", "repeat_hours", "estimated_hours",
                  "expected_hours", "sample_hours", "save_count", "save_time", "save_bytes"):
            result[k] += _num(totals.get(k), 0)
        tags = []
        if r.get("state") == "running":
            if now - _num(r.get("heartbeat"), 0) > 3 * _num(r.get("sample_period"), 60) + 30:
                result["stale"] += 1
                tags.append("heartbeat lost, cause unknown")
            else:
                result["active"] += int(_num(r.get("gpus"), 0))
                tags.extend(k for k in ("stalled", "gpu_idle", "restart_loop", "disk_risk") if r.get(k))
                disk_seconds = _num(r.get("disk_seconds"))
                if r.get("disk_risk") and disk_seconds is not None:
                    tags.append("disk full in ~%.1fh" % (disk_seconds / 3600))
        elif r.get("cause"):
            tags.append(_plain(r["cause"]))
        if r.get("changed"):
            tags.append("configuration/code changed")
        if r.get("environment_changed"):
            tags.append("environment changed " + _plain(",".join(map(str, r["environment_changed"]))))
        if tags:
            result["alerts"].append(f"{_plain(r.get('task'))}: " + ", ".join(tags))
    return result


def fleet(work):
    """One ASCII screen for the shared volume. Mark missing or old observations explicitly."""
    work = Path(work)
    current = read(work / ".h100-ops" / "summary.json").get("project")
    lines = ["H100 fleet | audited tasks | live GPUs | ETA | repeated GPU-h | snapshot age"]
    now = time.time()
    for project, (label, name) in PROJECTS.items():
        folder = work if project == current else work.parent / name
        row = read(folder / ".h100-ops" / "summary.json")
        stats = _workers(folder, now)
        if not row and not stats["observed"]:
            lines.append(f"{label}: no snapshot")
            continue
        active = stats["active"]
        valid = (row.get("project") == project and _num(row.get("generated")) is not None
                 and all(type(row.get(k)) is int and row[k] >= 0
                         for k in ("done", "total", "failed", "running", "issue_count"))
                 and row["done"] <= row["total"])
        age = max(0, now - float(row["generated"])) if valid else None
        recent = age is not None and age <= 3600
        status = f"{row['done']}/{row['total']}" if valid else "unverified"
        eta = "-"
        forecast = None
        if recent and row.get("complete") and not active:
            status += " complete"
        elif recent and active and row["total"] > row["done"]:
            remaining = _num(row.get("remaining_gpu_hours"))
            useful, count = stats["useful_hours"], stats["completed"]
            if remaining and not row.get("calibrated") and stats["expected_hours"] and stats["sample_hours"]:
                remaining *= max(.2, min(5., stats["sample_hours"] / stats["expected_hours"]))
            if not remaining and count and useful:
                remaining = useful * (row["total"] - row["done"]) / count
            if remaining:
                factor = 1 + stats["retry_hours"] / useful if useful else 1.
                forecast = remaining * factor
                eta = f"~{forecast / active:.2f}h"
        repeat = f"{stats['repeat_hours']:.3f}" if stats["observed"] else "-"
        if stats["estimated_hours"]:
            repeat += f" + ~{stats['estimated_hours']:.3f}"
        stamp = (f"{int(age // 60)}m" + ("" if recent else " old")) if valid else "-"
        lines.append(f"{label}: {status} | {active if stats['observed'] else '-'} | {eta} | {repeat} | {stamp}")
        if stats["observed"]:
            detail = (f"  GPU-h: successful attempts {stats['useful_hours']:.3f},"
                      f" unsaved at stop ~{stats['retry_hours']:.3f}")
            if forecast is not None:
                detail += f", remaining ~{forecast:.2f}"
                rate = _num(os.getenv("H100_USD_PER_GPU_HOUR"))
                if rate is not None:
                    detail += f" (~USD {rate * forecast:.2f})"
            lines.append(detail)
        if stats["save_count"]:
            lines.append(f"  checkpoints: {int(stats['save_count'])} writes,"
                         f" {stats['save_time']:.1f}s, {stats['save_bytes'] / 2**30:.3f} GiB")
        review = read(folder / ".h100-ops" / "review.json")
        if review.get("count") and isinstance(review.get("examples"), list):
            lines.extend("  review: " + _plain(s) for s in review["examples"][:2])
        if valid and (row["failed"] or row["issue_count"]):
            lines.append(f"  failed={row['failed']} issues={row['issue_count']}")
            if isinstance(row.get("issues"), list):
                lines.extend("  ! " + _plain(issue) for issue in row["issues"][:2])
        if stats["alerts"]:
            lines.extend("  ! " + s for s in stats["alerts"][:3])
            if len(stats["alerts"]) > 3:
                lines.append(f"  + {len(stats['alerts']) - 3} more worker alerts")
    return "\n".join(lines)
