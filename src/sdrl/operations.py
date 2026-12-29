"""H100 task lifecycle, deadline-aware dispatch and checks for the SFT-Diffusion queue."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
from pathlib import Path

from . import h100_ops as ops
from .util import read_json, sha256_file, sha256_json, write_json


PROJECT = "sft-diffusion-rl"
_current = ContextVar("sdrl_run", default=None)


def work(ctx):
    return Path(ctx.runs).resolve().parent


@contextmanager
def task(ctx, t):
    from .grid import LeaseLost, LowDisk, ModelWait
    lease = getattr(ctx, "lease", None)
    code = getattr(getattr(lease, "leases", None), "code", None)
    config = {k: ctx.cfg[k] for k in ("runtime", "model_revisions", "grpo", "track", "eval") if k in ctx.cfg}
    config.update(kind=t["kind"], params=t.get("params", {}))
    run = ops.Run(work(ctx), PROJECT, t["id"], gpus=t.get("gpus", 1), code=code, config=config,
                  estimated_seconds=t.get("hours", 0.) * 3600 or None)
    token = _current.set((run, ctx))
    state, reason = "done", None
    try:
        yield
    except BaseException as error:
        reason = error
        if isinstance(error, LeaseLost):
            state = "lost"
        elif isinstance(error, (KeyboardInterrupt, SystemExit)):
            state = "stopped"
        elif isinstance(error, (LowDisk, ModelWait)):
            state = "skipped"
        else:
            state = "failed"
        raise
    finally:
        _current.reset(token)
        try:
            run.finish(state=state, reason=reason)
        except OSError as error:
            ctx.log(f"could not write task event: {error}")


def progress(stage, step, total=None, *, saved=False):
    active = _current.get()
    if active is not None:
        run, _ = active
        run.progress(int(step or 0), total, stage=stage, saved=saved)


def before_save():
    active = _current.get()
    if active is not None:
        active[1].check_lease()


def retry_first(tasks, leases):
    """A previous failed worker still yields to its peers via left_to_others at claim time."""
    if leases is None or not hasattr(leases, "failed_list"):
        return tasks
    retry = {m.get("task") for m in leases.failed_list()
             if m.get("worker") != leases.worker and (m.get("node_fault") or 0 < m.get("count", 0) < leases.max_failures)}
    return sorted(tasks, key=lambda t: t["id"] not in retry) if retry else tasks


def time_rank(ctx, task, seconds):
    """Prefer work likely to finish. A resumable shard can still use a longer allocation in several pieces."""
    if seconds is None:
        return 0
    if seconds <= 60:
        return None
    seconds -= 60  # leave room to persist state and release leases
    estimate = task.get("hours", 0) * 3600
    if estimate <= seconds:
        return 0
    try:
        p = read_json(ctx.dir(task) / "progress.json")
        done, total = int(p["done"]), int(p["total"])
        if 0 < done < total and estimate * (1 - done / total) <= seconds:
            return 0
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if task["kind"] in {"grpo", "sft", "gen_sft", "eval", "track", "pilot_gen", "generate", "judge", "v11_tests"}:
        return 1
    return None


def _score(value):
    return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1


def check_rewards(training, snapshots=None):
    """Keep an update's on-policy rewards separate from measurements on the fixed tracking subset."""
    n = training["updates"]
    rows = training.get("train_rewards") or []
    train_steps = [item["update"] for item in rows]
    if n < 1 or train_steps != list(range(1, n + 1)) or any(not _score(r.get("reward_mean")) for r in rows):
        raise ValueError("GRPO training-batch reward history is incomplete")
    if snapshots is None:
        return
    heldout = [item["step"] for item in snapshots]
    expected = [item["step"] for item in training["snapshots"]] + [n]
    if heldout != expected or any(not _score(s.get("pass@1")) for s in snapshots):
        raise ValueError("fixed held-out tracking rewards are incomplete")
    issues = ops.audit_curve(train_steps, heldout, n, max_gap=25)
    if issues:
        raise ValueError("invalid reward curve: " + ", ".join(issues))


def checked_snapshot(folder, name, key):
    try:
        record = read_json(folder / f"{name}.verified.json")
        return (record["key"] == key and record["summary"] == sha256_file(folder / f"{name}.json")
                and record["rows"] == sha256_file(folder / f"{name}.rows.jsonl.gz"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def commit_snapshot(folder, name, key, problems, samples):
    from .measure import read_rows
    rows = read_rows(folder / f"{name}.rows.jsonl.gz")
    required = {(p["id"], j) for p in problems for j in range(samples)}
    if not required or len(rows) != len(required) or {(r["id"], r["j"]) for r in rows} != required:
        raise ValueError("snapshot responses do not cover the fixed tracking set")
    before_save()
    record = {"key": key, "summary": sha256_file(folder / f"{name}.json"),
              "rows": sha256_file(folder / f"{name}.rows.jsonl.gz")}
    write_json(folder / f"{name}.verified.json", record)
    return record["rows"]


def _files(folder, result):
    if result.get("adapter"):
        yield Path(result["adapter"]), result["adapter_sha256"]
    if result.get("updates_sha256"):
        yield folder / "run" / "updates.jsonl", result["updates_sha256"]
    if result.get("rows_sha256"):
        yield folder / "eval.rows.jsonl.gz", result["rows_sha256"]
    for snap in result.get("snapshots") or []:
        if snap.get("adapter"):
            yield Path(snap["adapter"]), snap["sha256"]
        if snap.get("rows"):
            yield folder / snap["rows"], snap["rows_sha256"]


def seal(t, result, folder=None):
    if t["kind"] == "grpo":
        check_rewards(result)
    if t["kind"] in {"sft", "grpo", "gen_sft", "track", "eval"}:
        files = {}
        if folder is not None:
            for path, digest in _files(folder, result):
                stat = path.stat()
                rel = str(path.relative_to(folder))
                files[rel] = [stat.st_size, stat.st_mtime_ns, digest]
        body = {**result, "task": t["id"], "checked_files": files}
        return {"checked_files": files, "result_sha256": sha256_json(json.loads(json.dumps(body)))}
    return {}


def valid_record(folder, record):
    if not isinstance(record, dict):
        return False
    if "result_sha256" not in record:
        return True  # pre-existing experiments and versioned records
    result = {k: v for k, v in record.items() if k not in ("finished", "result_sha256")}
    if record["result_sha256"] != sha256_json(result):
        return False
    # The task records hashes when writing files. Avoid rereading many GB on every queue scan.
    for name, (size, modified, digest) in result["checked_files"].items():
        path = folder / name
        try:
            stat = path.stat()
            if stat.st_size != size or (stat.st_mtime_ns != modified and sha256_file(path) != digest):
                return False
        except OSError:
            return False
    return True


def publish(ctx, model):
    from .status import summary_counts
    records = model["records"]
    n = summary_counts(records)
    remaining = sum(float(row.get("est", 0)) * int(row.get("gpus", 1)) * (1 - float(row.get("frac") or 0))
                    for row in records if row["state"] != "done")
    issues = [f"{row['id']} {row['state']}" for row in records if row["state"] in ("person", "retrying")]
    try:
        ops.publish(work(ctx), PROJECT, n["total"], n["done"], failed=n["failed"], running=n["running"],
                    remaining_gpu_hours=remaining, issues=issues)
    except OSError as error:
        ctx.log(f"could not publish queue status: {error}")
