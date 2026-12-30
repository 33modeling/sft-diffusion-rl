"""H100 task lifecycle, deadline-aware dispatch and checks for the SFT-Diffusion queue."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import threading
import time

from . import h100_ops as ops, h100_recovery as rec, storage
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
    ctx._ops_run = run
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
        ctx._ops_run = None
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


def _attempt_rows(folder):
    rows = [ops.read(p) for p in folder.glob("*.json")]
    return sorted((r for r in rows if r.get("task")), key=lambda r: ops._num(r.get("started"), 0))


def starts_without_progress(ctx, task_id):
    """How many times in a row the task was started (h100_ops keeps one record per attempt) without saving more than
    was saved before. An interruption is no failure, so nothing else shows a task that never gets anywhere."""
    key = ops._digest([PROJECT, str(task_id)])
    try:
        rows = _attempt_rows(work(ctx) / ".h100-ops" / "attempts" / key[:2] / key)
    except OSError:
        return 0
    count, saved = 0, {}
    for row in rows:
        if row.get("state") == "skipped":       # a model or the disk was not ready: no work was done
            continue
        if row.get("state") == "done":
            count, saved = 0, {}
            continue
        count += 1
        stage, step = row.get("saved_stage"), ops._num(row.get("saved_step"), 0)
        if step > saved.get(stage, 0):
            saved[stage] = step
            count = 0
    return count


def unfinished_hours(ctx):
    """({task: GPU hours of its attempts that ended without a result}, every task with attempt records). A queue-log
    row has only the hours of the attempt that finished the task."""
    lost, seen = {}, set()
    for folder in sorted((work(ctx) / ".h100-ops" / "attempts").glob("*/*")):
        for row in _attempt_rows(folder):
            seen.add(row["task"])
            alive = row.get("state") == "running" and time.time() - ops._num(row.get("heartbeat"), 0) < 900
            if row.get("state") not in ("done", "skipped") and not alive:
                lost[row["task"]] = lost.get(row["task"], 0.) + (
                    ops._num(row.get("elapsed"), 0.) * ops._num(row.get("gpus"), 1) / 3600)
    return lost, seen


def measured_share(ctx, wanted=lambda task: True):
    """What the measured GPU hours leave out: {"finished": tasks in the queue logs, "all_attempts": those of them whose
    earlier attempts were recorded too, "unfinished_gpu_hours": hours of attempts that ended without a result}."""
    logged = set()
    for log in sorted((ctx.runs / "queue-logs").glob("*.jsonl")):
        for line in log.read_text().splitlines():
            try:
                logged.add(json.loads(line).get("task"))
            except (ValueError, AttributeError):
                continue
    lost, seen = unfinished_hours(ctx)
    logged = {t for t in logged if t and wanted(t)}
    return {"finished": len(logged), "all_attempts": len(logged & seen),
            "unfinished_gpu_hours": sum(h for t, h in lost.items() if wanted(t))}


def share_text(share):
    if not share:
        return "attempts that ended without a result are not in these hours"
    return (f"not in these hours: {share['unfinished_gpu_hours']:.1f} GPU hours of attempts that ended without a result. "
            f"Every attempt is recorded for {share['all_attempts']} of {share['finished']} finished tasks; for the others "
            "only the attempt that finished was measured, so their hours are a lower bound")


def checkpoint_cost(seconds, size):
    active = _current.get()
    if active is not None:
        active[0].checkpoint_cost(seconds, size)


def communication_stalled(watch, frame, quiet):
    """Count time in one collective, clearing the clock on progress or on leaving that call."""
    limit = ops._num(os.getenv("H100_COMM_TIMEOUT_SECONDS"), 600)
    if limit and quiet > 0:
        while frame is not None:
            name = frame.f_code.co_name
            if ("torch/distributed/" in frame.f_code.co_filename.replace("\\", "/")
                    and name in {"all_reduce", "broadcast", "barrier", "all_gather", "all_gather_into_tensor",
                                 "reduce_scatter", "reduce_scatter_tensor", "all_to_all_single"}):
                key = (id(frame), frame.f_lineno)
                now = time.monotonic()
                last, began, prior = getattr(watch, "_collective", (None, now, 0))
                if key != last or quiet < prior:
                    began = now
                watch._collective = (key, began, quiet)
                return quiet >= limit and now - began >= limit
            frame = frame.f_back
    watch._collective = (None, 0, 0)
    return False


def record_stall(ctx, message):
    active = getattr(ctx, "_ops_run", None)
    if active is not None:
        # A hung shared store must not hold up the existing worker restart path.
        writer = threading.Thread(target=active.finish, args=("failed", message), daemon=True)
        writer.start()
        writer.join(timeout=1)


def retry_first(tasks, leases):
    """A previous failed worker still yields to its peers via left_to_others at claim time."""
    if leases is None or not hasattr(leases, "failed_list"):
        return tasks
    retry = {m.get("task") for m in leases.failed_list()
             if m.get("worker") != leases.worker and (m.get("node_fault") or 0 < m.get("count", 0) < leases.max_failures)}
    return sorted(tasks, key=lambda t: t["id"] not in retry) if retry else tasks


def time_rank(ctx, task, seconds):
    """Prefer work likely to finish. A resumable shard can still use a longer allocation in several pieces."""
    if seconds is not None and seconds <= 60:
        return None
    loaded = tuple(key[1] for key in getattr(ctx, "_runtime", {}) if isinstance(key, tuple) and len(key) > 1)
    if seconds is None and not loaded:
        return (0, 0)
    models = task.get("params", {}).get("models") or ()
    model = models[0] if models else task.get("params", {}).get("student")
    estimate = (task.get("hours") or 0) * 3600
    if seconds is not None:
        seconds -= 60  # leave room to persist state and release leases
        p = ops.read(ctx.dir(task) / "progress.json")
        done, total = ops._num(p.get("done"), 0), ops._num(p.get("total"))
        if total and 0 < done < total:
            estimate *= 1 - done / total
    fit, cold, _ = rec.rank(work(ctx), task["id"], estimate or None, seconds, model=model, loaded=loaded)
    if fit < 2 or task["kind"] in {"grpo", "sft", "gen_sft", "eval", "track", "pilot_gen", "generate", "judge",
                                   "v11_tests"}:
        return fit, cold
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
        except OSError as error:
            if storage.fault(error):         # the volume does not answer: that says nothing about the file
                raise
            return False
    return True


def _evidence(ctx, records, issues):
    for row in records:
        task = row.get("task") or {}
        if "id" not in task:
            continue
        params, kind = task.get("params", {}), task["kind"]
        item = dict(id=task["id"], done=row["state"] == "done")
        for name, field in (("seed", "seed"), ("arm", "condition"), ("model", "student")):
            if params.get(field) is not None:
                item[name] = params[field]
        if item["done"] and kind in {"grpo", "sft", "gen_sft", "eval", "track"}:
            try:
                result = ctx.complete(task["id"])
                if not result:
                    raise ValueError("missing completion record")
                item["config"] = result.get("plan_hash") or sha256_json(params)
                item["outputs"] = {k: result[k] for k in ("adapter_sha256", "rows_sha256", "updates_sha256")
                                   if result.get(k)}
                if kind == "grpo":
                    check_rewards(result)
                    item["train"] = {r["update"]: r["reward_mean"] for r in result["train_rewards"]}
                    item["budget"] = int(params.get("updates") or ctx.cfg["grpo"]["updates"])
                    item["used"] = result["updates"]
                    if all(k in params for k in ("study", "student", "task", "seed")):
                        item["group"] = sha256_json([params[k] for k in ("study", "student", "task", "seed")])
                elif kind == "track":
                    snapshots = result["snapshots"]
                    check_rewards(ctx.complete(task["deps"][0]), snapshots)
                    item["heldout"] = {s["step"]: s["pass@1"] for s in snapshots}
                    item["outputs"].update({f"u{s['step']}": s["rows_sha256"] for s in snapshots if s.get("rows_sha256")})
                elif kind == "eval":
                    item["required"] = ["pass@1", "items", "samples", "responses"]
                    item["metrics"] = {k: result.get(k) for k in item["required"]}
                    if result.get("items") and result.get("samples"):
                        item.update(used=result.get("responses"), budget=result["items"] * result["samples"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                issues.append(f"{task['id']}: incomplete evidence ({error})")
        yield item


def publish(ctx, model):
    from .status import summary_counts
    records = model["records"]
    n = summary_counts(records)
    remaining = sum(float(row.get("est", 0)) * int(row.get("gpus", 1)) * (1 - float(row.get("frac") or 0))
                    for row in records if row["state"] != "done")
    issues = [f"{row['id']} {row['state']}" for row in records if row["state"] in ("person", "retrying")]
    try:
        issues.extend(rec.audit(work(ctx), PROJECT, _evidence(ctx, records, issues)))
        ops.publish(work(ctx), PROJECT, n["total"], n["done"], failed=n["failed"], running=n["running"],
                    remaining_gpu_hours=remaining, issues=issues)
    except OSError as error:
        ctx.log(f"could not publish queue status: {error}")
