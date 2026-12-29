"""Queue-independent recovery and reproducibility checks. Never changes a training plan."""
from __future__ import annotations

import errno
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import socket
import statistics
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path

_TRANSIENT = {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN, errno.EINTR,
              errno.ENOSPC, errno.EDQUOT, errno.ENOTCONN, errno.ECONNRESET}


def io_retry(action, guard=None, attempts=4):
    """Only repeat idempotent operations. Recheck lease ownership before each attempt."""
    for i in range(attempts):
        if guard is not None:
            guard()
        try:
            return action()
        except OSError as error:
            if i + 1 == attempts or error.errno not in _TRANSIENT:
                raise
            time.sleep(min(8., .25 * 2**i))
    raise ValueError("attempts must be positive")


def retry_limit(reason, default):
    """Bound repeated deterministic failures. Schedulers still enforce their configured hard cap."""
    text = str(reason).lower()
    if any(k in text for k in ("plan hash differs", "plan mismatch", "invalid configuration",
                                "incompatible checkpoint", "incompatible dataset", "manifest mismatch")):
        return min(default, 1)
    if "out of memory" in text or "outofmemoryerror" in text:
        return min(default, 2)
    return default


@lru_cache(maxsize=1)
def environment():
    """Read installed versions without importing or initializing CUDA on a supervisor."""
    info = {"python": platform.python_version(), "platform": platform.machine()}
    for package in ("torch", "transformers", "accelerate", "vllm", "verl", "numpy", "nvidia-nccl-cu12"):
        try:
            info[package] = importlib.metadata.version(package)
        except (OSError, ValueError, importlib.metadata.PackageNotFoundError):
            pass
    torch = sys.modules.get("torch")
    cuda = getattr(getattr(torch, "version", None), "cuda", None)
    if cuda:
        info["cuda"] = str(cuda)
    try:
        info["driver"] = Path("/sys/module/nvidia/version").read_text().strip()
    except OSError:
        pass
    return info


def changes(old, new):
    if not old or not isinstance(old, dict):
        return []
    return sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _id(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _load(path):
    try:
        val = json.loads(path.read_bytes())
        if isinstance(val, dict):
            return val
    except FileNotFoundError:
        return {}
    raise ValueError(f"invalid {path.name}")


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True)
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".next")
    try:
        with tmp.open("x") as f:
            f.write(data + "\n")
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _worker_key():
    return _id([socket.gethostname(), os.getenv("CUDA_VISIBLE_DEVICES", "")])


def _speed_path(work):
    return Path(work) / ".h100-ops" / "throughput" / (_worker_key() + ".json")


@lru_cache(maxsize=64)
def _speed(work, window):
    try:
        row = _load(_speed_path(work))
        if row.get("environment") == environment() and _number(row.get("ratio")):
            return max(.2, min(5., row["ratio"]))
    except (OSError, ValueError):
        pass
    return 1.


def observe_speed(work, row):
    elapsed, estimate = row.get("elapsed"), row.get("estimated_seconds")
    if (row.get("state") != "done" or not row.get("gpus") or row.get("prior_unclosed")
            or row.get("restarts") or row.get("repeat_gpu_hours") or not _number(elapsed)
            or not _number(estimate) or elapsed < 1 or estimate <= 0):
        return
    path = _speed_path(work)
    try:
        old = _load(path)
        prior = old.get("samples", []) if old.get("environment") == environment() else []
        samples = [v for v in prior if _number(v) and v > 0][-30:] + [elapsed / estimate]
        _write(path, dict(samples=samples, ratio=statistics.median(samples), environment=environment()))
        _speed.cache_clear()
    except (OSError, ValueError, TypeError):
        pass  # optional dispatch estimate


def rank(work, task_id, seconds, remaining=None, *, model=None, loaded=()):
    """Stable ordering for eligible tasks only. Unknown duration stays behind known fits."""
    estimate = max(0., seconds) * _speed(str(work), int(time.time() / 60)) if _number(seconds) else None
    fit = 0 if remaining is None else 1 if estimate is None else int(estimate > remaining) * 2
    cold = 0 if not model or not loaded or model in loaded else 1
    return fit, cold, estimate if estimate is not None else math.inf


def curve_issues(name, series):
    """Flag unusable measurements and robust outliers. Never alter the series."""
    if not isinstance(series, dict):
        return [f"{name}: invalid series"]
    errors, values = [], {}
    for key, value in series.items():
        try:
            k = int(key)
        except (ValueError, TypeError, OverflowError):
            errors.append(f"{name}: invalid step")
            continue
        if k < 0 or k in values or str(k) != str(key) or not _number(value):
            errors.append(f"{name}: invalid or duplicate measurement at {key}")
            continue
        values[k] = value
    if len(values) >= 5:
        median = statistics.median(values.values())
        mad = statistics.median(abs(v - median) for v in values.values())
        for k, v in values.items():
            if mad > 0 and abs(v - median) > 8 * 1.4826 * mad:
                errors.append(f"{name}: review outlier at {k}")
        if not mad and len(set(values.values())) == 2 and list(values.values()).count(median) == len(values) - 1:
            errors.append(f"{name}: review isolated change at {next(k for k, v in values.items() if v != median)}")
    return errors


def audit(work, project, records):
    """Write an atomic, allow-listed manifest. Preserve first evidence of completed inputs/outputs."""
    root = Path(work) / ".h100-ops"
    path = root / "reproduction.json"
    issues, warnings, groups, tasks = [], [], {}, {}
    try:
        previous = io_retry(lambda: _load(path))
        if previous and (previous.get("project") != project or not isinstance(previous.get("baseline"), dict)):
            return ["reproduction: incompatible manifest"]
        baseline = previous.get("baseline", {})
        for item in records:
            key = str(item["id"])
            if key in tasks:
                issues.append(f"{key}: duplicate task")
                continue
            row = {k: item[k] for k in ("seed", "arm", "model", "group", "budget", "used", "required") if k in item}
            row["done"] = item.get("done") is True
            if item.get("config") is not None:
                row["config"] = _id(item["config"])
            tasks[key] = row
            if not row["done"]:
                continue
            for field in ("train", "heldout"):
                if field not in item:
                    continue
                series = item[field]
                for issue in curve_issues(field, series):
                    (warnings if "review " in issue else issues).append(f"{key}: {issue}")
                if isinstance(series, dict):
                    row[field] = {str(k): v for k, v in series.items() if _number(v)}
            required = item.get("required") or ()
            metrics = item.get("metrics") or {}
            for field in required:
                if not _number(metrics.get(field)):
                    issues.append(f"{key}: missing table value {field}")
            row["metrics"] = {str(k): v for k, v in metrics.items() if _number(v)}
            if item.get("outputs"):
                row["outputs"] = {str(k): str(v) for k, v in item["outputs"].items()}
            group = row.get("group")
            if group is not None and _number(row.get("budget")):
                groups.setdefault(str(group), set()).add(row["budget"])
            if _number(row.get("used")) and _number(row.get("budget")) and row["used"] != row["budget"]:
                issues.append(f"{key}: actual and declared budgets differ")
            # Missing evidence may be filled in later. Compare like fields only.
            evidence = {k: _id(row[k]) for k in ("config", "seed", "arm", "model", "outputs", "train",
                                                 "heldout", "metrics") if row.get(k) not in (None, {}, [])}
            known = baseline.setdefault(key, {})
            for name, value in evidence.items():
                if known.setdefault(name, value) != value:
                    issues.append(f"{key}: prior result conflict ({name})")
        for name, sizes in groups.items():
            if len(sizes) > 1:
                issues.append(f"{name}: unequal comparison budgets")
        manifest = dict(schema=1, project=project, generated=time.time(), inspector=environment(),
                        tasks=tasks, baseline=baseline, issues=issues, warnings=warnings)
        io_retry(lambda: _write(path, manifest))
        io_retry(lambda: _write(root / "review.json", dict(count=len(warnings), examples=warnings[:3])))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        issues.append("reproduction: unable to validate or persist evidence (" + type(error).__name__ + ")")
    return issues
