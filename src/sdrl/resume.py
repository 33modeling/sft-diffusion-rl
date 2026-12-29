"""Sampling that continues after a kill (nodes live about 3 to 9 hours).

ar_sample: an autoregressive sampling call (evaluations) runs batch by batch in the runtime's own order (prompts by
length) and flushes each finished batch; a restarted task generates only the rows that are not there. Every
row draws with its own generator, so its draw does not depend on when the other rows were generated.

dream_chunks: Dream seeds a batch from its first row, so the batches of a call must not change. The whole call is
repeated with the same rows; a batch that is already in the file is read instead of generated.

A stored batch or row is used only when prompt, seed, sampler settings and policy are the same.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from . import h100_ops as ops, operations
from .util import sha256_json


def save_seconds():
    """Interval between fsync calls. A normal exit or stop signal also syncs the last batch."""
    return float(os.environ.get("SDRL_SAVE_SECONDS", "3600"))


def read_lines(path):
    rows = []
    try:
        handle = Path(path).open("rb")
    except FileNotFoundError:
        return rows
    with handle:
        for line in handle:
            try:
                rows.append(json.loads(line.decode("utf-8")))
            except ValueError:
                continue      # a torn JSON record, including a cut inside a UTF-8 code point
    return rows


def _open_log(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = False
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as handle:
            handle.seek(-1, os.SEEK_END)
            torn = handle.read(1) != b"\n"
    handle = open(path, "a", encoding="utf-8")
    if torn:
        handle.write("\n")
    return handle


def _write_batch(handle, rows):
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def append(path, rows):
    operations.before_save()
    with _open_log(path) as handle:
        _write_batch(handle, rows)
        os.fsync(handle.fileno())


class Saver:
    """Flush each batch out of Python before starting the next one. A process kill skips finally.
    Retain the existing fsync cadence for shared storage and sync before handing over to scoring."""

    def __init__(self, path):
        self.path, self.handle, self.last = path, None, time.monotonic()
        self.cost = self.progress = None

    def add(self, rows, *, progress=None):
        operations.before_save()
        if self.handle is None:
            self.handle = _open_log(self.path)
        _write_batch(self.handle, rows)
        self.progress = progress
        if time.monotonic() - self.last >= ops.interval(default=save_seconds(), save_seconds=self.cost):
            self.close()

    def close(self):
        if self.handle is not None:
            with self.handle as handle:
                self.handle = None
                began = time.monotonic()
                handle.flush()
                os.fsync(handle.fileno())
                self.cost = time.monotonic() - began
                if self.progress:
                    operations.progress(*self.progress, saved=True)
        self.last = time.monotonic()


def policy(runtime):
    f = getattr(runtime, "policy_hash", None)
    return f() if f is not None else None


def _verified_rows(path, field):
    for row in read_lines(path):
        if not isinstance(row, dict) or not isinstance(row.get("key"), str) or field not in row:
            continue
        # Legacy partial files did not carry a digest. A damaged new row must be drawn again.
        if "sha256" in row and row["sha256"] != sha256_json([row["key"], row[field]]):
            continue
        yield row


def ar_sample(runtime, prompts, seeds, *, path, batch_seqs, **settings):
    """runtime.sample(prompts, seeds, batch_seqs=..., **settings), saved by batch. The caller removes the
    file once its own result is written."""
    base = sha256_json({"settings": settings, "policy": policy(runtime)})
    keys = [sha256_json([base, list(map(int, p)), int(s)]) for p, s in zip(prompts, seeds)]
    stored = {r["key"]: r["out"] for r in _verified_rows(path, "out")}
    out = [stored.get(k) for k in keys]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    parts = [order[s:s + batch_seqs] for s in range(0, len(order), batch_seqs)]
    done = sum(o is not None for o in out)
    if done:
        print(f"sampling continues: {done} of {len(out)} responses were saved before the restart", flush=True)
    report = getattr(runtime, "on_batch", None)
    saver = Saver(path)
    try:
        for part in parts:
            left = sorted(i for i in part if out[i] is None)      # input order, as one call has it
            if not left:
                continue
            if report is not None:
                runtime.on_batch = lambda d, total, done=done: report(done + d, len(out))
            got = runtime.sample([prompts[i] for i in left], [seeds[i] for i in left], batch_seqs=batch_seqs,
                                 **settings)
            if len(got) != len(left):
                raise ValueError(f"sampling returned {len(got)} rows for {len(left)} prompts")
            saver.add([{"key": keys[i], "out": o, "sha256": sha256_json([keys[i], o])} for i, o in zip(left, got)],
                      progress=("sampling", done + len(left), len(out)))
            for i, o in zip(left, got):
                out[i] = o
            done += len(left)
    finally:
        if report is not None:
            runtime.on_batch = report
        # A stop can also arrive in scoring, embedding, or held-out loss. Keep the final
        # batch until the caller has committed both rows and summary.
        saver.close()
    return out


@contextmanager
def dream_chunks(runtime, path):
    """Inside: every DreamRuntime batch (_sample_chunk) is kept for `path`, or read from it
    when it is there. Yields {"seconds": sampling time of the batches that were read, as measured when drawn}."""
    kept = {"seconds": 0.}
    original = getattr(runtime, "_sample_chunk", None)
    if original is None:
        yield kept
        return
    target = runtime
    while "_rt" in getattr(target, "__dict__", {}):      # v0.5 wrappers hold the runtime in _rt
        target = object.__getattribute__(target, "_rt")
    original = target._sample_chunk
    own = "_sample_chunk" in vars(target)
    base = {"policy": policy(target)}
    lines = list(_verified_rows(path, "rows"))
    stored, took = {r["key"]: r["rows"] for r in lines}, {r["key"]: r.get("seconds") or 0. for r in lines}
    if stored:
        print(f"sampling continues: {len(stored)} batch(es) were saved before the restart", flush=True)

    def chunk(index, prompts, seeds, suffixes, settings, max_new, out):
        key = sha256_json({**base, "settings": settings, "early": getattr(target, "_early", None),
                           "model_call": getattr(target.model.diffusion_generate, "__qualname__", None),
                           "max_new": int(max_new),
                           "rows": [[list(map(int, prompts[i])), int(seeds[i]),
                                     None if suffixes is None else list(map(int, suffixes[i]))] for i in index]})
        rows = stored.get(key)
        if not isinstance(rows, list) or len(rows) != len(index) or not all(isinstance(r, dict) for r in rows):
            began = time.monotonic()
            original(index, prompts, seeds, suffixes, settings, max_new, out)
            stored[key] = [out[i] for i in index]
            saver.add([{"key": key, "rows": stored[key], "seconds": time.monotonic() - began,
                        "sha256": sha256_json([key, stored[key]])}],
                      progress=("dream", sum(item is not None for item in out), len(out)))
        else:
            kept["seconds"] += took.pop(key, 0.)
            for i, row in zip(index, rows):
                out[i] = dict(row)
    target._sample_chunk = chunk
    saver = Saver(path)
    try:
        yield kept
    finally:
        if own:
            target._sample_chunk = original
        else:
            del target._sample_chunk
        saver.close()
