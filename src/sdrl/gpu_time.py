#!/usr/bin/env python3
"""Where the time of a task goes: seconds per part (load, generate, train, save, ...), GPU-hours and how busy the GPU was.

The same file in every cluster project (origin: space-cloud-dev/template/src/spaceproj/gpu_time.py); it needs only the
standard library. It measures and never changes a result: a failure in here is dropped and the task goes on.

  CLOCK.begin(gpus)                     when a worker starts a task
  with span("train"): ...               a part; a part inside another one is not counted twice
  wrap(Runtime, "sample", "generate", tokens=...)   the same around an existing function, without editing its code
  rec = CLOCK.end()                     {"seconds", "gpus", "parts", "tokens", "gpu_busy"}: goes into the task's log line
  text(rec)                             "load 41s 5% | generate 12m 80% (31,000 tokens, 43/s) | ... | GPU busy 71%"

  python gpu_time.py <folder with *.jsonl>     the table of a report from the task records of all workers

A record of a finished task is one JSON line: {"task", "block", "hours", "gpus", "worker", "finished"} and, when known,
{"kind", "est_hours", "parts", "tokens", "gpu_busy"}. GPU calls return before the GPU is done, so a part that ends
without reading a value back can leave a little of its time to the next part; the total is exact."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import functools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

UTIL_EVERY = float(os.environ.get("GPU_TIME_UTIL_SECONDS", "30"))


def gpu_util(count, timeout=5):
    """Percent of time each of the first `count` visible GPUs computed (nvidia-smi), or None."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if count < 1 or visible in ("", "-1", "NoDevFiles") or not shutil.which("nvidia-smi"):
        return None
    cmd = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    if visible:
        cmd.append("--id=" + ",".join(visible.split(",")[:count]))
    try:
        out = subprocess.run(cmd, timeout=timeout, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, check=True).stdout
        values = [int(x) for x in out.split()][:count]
        return values if len(values) == count and all(0 <= x <= 100 for x in values) else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class Clock:
    def __init__(self, util=gpu_util, every=UTIL_EVERY):
        self.util, self.every = util, every
        self.began = self.stop = self.last = None
        self.parts, self.tokens, self.open, self.busy, self.gpus = {}, 0, [], [], 1

    def begin(self, gpus=1):
        self.end()
        self.parts, self.tokens, self.open, self.busy, self.gpus = {}, 0, [], [], int(gpus)
        self.thread, self.began, self.stop = threading.get_ident(), time.monotonic(), threading.Event()
        threading.Thread(target=self._watch, args=(self.stop, self.busy, self.gpus), daemon=True).start()

    def _watch(self, stop, busy, gpus):
        missed = 0
        while missed < 3 and not stop.wait(self.every):
            value = self.util(gpus)
            missed = missed + 1 if value is None else 0        # no nvidia-smi, or it hangs: stop asking
            if value is not None:
                busy.append(sum(value) / len(value))

    @contextmanager
    def span(self, name):
        if self.began is None or threading.get_ident() != self.thread:
            yield
            return
        mine, parts, opened = [time.monotonic(), 0.], self.parts, self.open     # start, seconds of the parts inside
        opened.append(mine)
        try:
            yield
        finally:
            took = time.monotonic() - mine[0]
            if mine in opened:
                del opened[opened.index(mine):]
            parts[name] = parts.get(name, 0.) + max(0., took - mine[1])
            if opened:
                opened[-1][1] += took

    def end(self, **parts):
        """The record of the task, or None when none was begun. parts: seconds measured elsewhere (child processes)."""
        if self.began is None:
            return None
        seconds = time.monotonic() - self.began
        self.stop.set()
        self.began = None
        known = {k: round(v, 1) for k, v in {**self.parts, **parts}.items() if v}
        out = {"seconds": round(seconds, 1), "gpus": self.gpus, "parts": known}
        if known:
            known["other"] = round(max(0., seconds - sum(known.values())), 1)
        if self.tokens:
            out["tokens"] = self.tokens
        if self.busy:
            out["gpu_busy"] = round(sum(self.busy) / len(self.busy))
        self.last = out                # for the caller that writes the log line after somebody else ended the clock
        return out


CLOCK = Clock()
span = CLOCK.span


def wrap(owner, name, part, tokens=None):
    """Put span(part) around owner.name (a class or module). tokens(result) = how many tokens it produced. Twice is once;
    a name that does not exist is passed over."""
    inner = getattr(owner, name, None)
    if inner is None or getattr(inner, "gpu_time_part", None):
        return

    @functools.wraps(inner)
    def timed(*args, **kwargs):
        with CLOCK.span(part):
            result = inner(*args, **kwargs)
        if tokens is not None and CLOCK.began is not None and threading.get_ident() == CLOCK.thread:
            try:
                CLOCK.tokens += int(tokens(result))
            except Exception:  # noqa: BLE001 - a count for the log must not end the task
                pass
        return result
    timed.gpu_time_part = part
    setattr(owner, name, timed)


def duration(seconds):
    seconds = float(seconds)
    if seconds < 100:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.0f}m" if seconds < 6000 else f"{seconds / 3600:.1f}h"


def shares(parts):
    total = sum(parts.values())
    return [(k, v, 100 * v / total) for k, v in sorted(parts.items(), key=lambda x: -x[1])] if total > 0 else []


def text(rec):
    """One line for the log of the worker."""
    if not rec:
        return ""
    out = []
    for name, seconds, share in shares(rec.get("parts") or {}):
        more = ""
        if name == "generate" and rec.get("tokens") and seconds > 0:
            more = f" ({rec['tokens']:,} tokens, {rec['tokens'] / seconds:,.0f}/s)"
        out.append(f"{name} {duration(seconds)} {share:.0f}%{more}")
    if rec.get("gpu_busy") is not None:
        out.append(f"GPU busy {rec['gpu_busy']}%")
    return " | ".join(out)


# ---------------------------------------------------------------- the table of a report
def read(folder):
    rows = []
    for path in sorted(Path(folder).glob("*.jsonl")):
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                r = json.loads(line)
                r["end"] = _epoch(r["finished"])
                r["hours"], r["gpus"] = float(r["hours"]), int(r.get("gpus") or 1)
                r["task"] = str(r["task"])
                rows.append(r)
            except (ValueError, KeyError, TypeError):      # a line cut off by a full disk
                continue
    return rows


def _epoch(value):
    if isinstance(value, (int, float)):
        return float(value)
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S%z").timestamp()


def kind_of(r):
    last = r["task"].rsplit("/", 1)[-1]
    return str(r.get("kind") or ("train" if re.fullmatch(r"s\d+", last) else re.sub(r"\d+", "", last)[:14]) or "-")


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def day_line(rows, now, hours):
    """GPU-hours of work, tasks, and the share of the time between tasks that each worker worked."""
    start, work, span_ = now - hours * 3600, 0., 0.
    by, count = {}, 0
    for r in rows:
        if r["end"] > start:
            count += 1
            by.setdefault(r.get("worker"), []).append((max(start, r["end"] - r["hours"] * 3600), r["end"], r["gpus"]))
    for tasks in by.values():
        work += sum((b - a) * g for a, b, g in tasks) / 3600
        span_ += (max(b for _, b, _ in tasks) - min(a for a, _, _ in tasks)) * max(g for *_, g in tasks) / 3600
    if not count:
        return f"last {hours}h: no finished task"
    return (f"last {hours}h: {count} tasks, {work:.1f} GPU-h, {len(by)} workers; "
            f"{100 * work / span_ if span_ else 100:.0f}% of the time from their first to their last task was work")


def table(rows, now=None, days=3, limit=24):
    """Lines of a report. Newest kinds of task first; what ended longer than `days` ago is one line."""
    now = now or time.time()
    if not rows:
        return ["(no finished task with a time yet)"]
    out = [day_line(rows, now, 6), day_line(rows, now, 24),
           "median and slowest-quarter hours per task; x plan = median of measured / planned hours; "
           "parts = share of the time (only tasks since the parts are recorded)"]
    groups = {}
    for r in rows:
        groups.setdefault((str(r.get("block") or "-"), kind_of(r), r["gpus"]), []).append(r)
    recent = {k: v for k, v in groups.items() if max(r["end"] for r in v) > now - days * 86400}
    order = sorted(recent, key=lambda k: -sum(r["hours"] * r["gpus"] for r in recent[k]))
    out.append(f"{'design':18s} {'kind':12s} GPU  tasks  median  slow q  x plan   GPU-h  parts")
    for k in order[:limit]:
        v = recent[k]
        plan = [r["hours"] / r["est_hours"] for r in v if r.get("est_hours")]
        parts, busy, tokens, generated = {}, [], 0, 0.
        for r in v:
            for name, seconds in (r.get("parts") or {}).items():
                parts[name] = parts.get(name, 0.) + seconds
            if r.get("gpu_busy") is not None:
                busy.append((r["gpu_busy"], r["hours"]))
            if r.get("tokens"):
                tokens, generated = tokens + r["tokens"], generated + (r.get("parts") or {}).get("generate", 0.)
        note = " ".join(f"{n} {s:.0f}%" for n, _, s in shares(parts)) or "-"
        if generated:
            note += f" | {tokens / generated:,.0f} tokens/s"
        if busy and sum(h for _, h in busy):
            note += f" | GPU busy {sum(b * h for b, h in busy) / sum(h for _, h in busy):.0f}%"
        hours = [r["hours"] for r in v]
        ratio = f"{quantile(plan, .5):.2f}" if plan else "-"
        out.append(f"{k[0][:18]:18s} {k[1][:12]:12s} {k[2]:3d} {len(v):6d} {quantile(hours, .5):7.2f} "
                   f"{quantile(hours, .75):7.2f} {ratio:>7s} {sum(hours) * k[2]:7.1f}  {note}")
    if len(order) > limit:
        out.append(f"({len(order) - limit} more kinds of task with fewer GPU-hours)")
    old = [r for k, v in groups.items() if k not in recent for r in v]
    if old:
        out.append(f"earlier: {len(old)} tasks, {sum(r['hours'] * r['gpus'] for r in old):.0f} GPU-h")
    return out


if __name__ == "__main__":
    print("\n".join(table(read(sys.argv[1]))))
