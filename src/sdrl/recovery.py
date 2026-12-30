"""Two verified training states. A failed read never removes the evidence or resets a run."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import uuid
import pickle
import random
import shutil
import signal
import threading

from .util import read_json, read_jsonl, sha256_file, sha256_json, write_json


def rng_state():
    """Store only safe torch-load types. Per-sample Generators still use the registered seeds."""
    import numpy as np
    import torch
    name, keys, at, gaussian, value = np.random.get_state()
    return {"python": random.getstate(), "numpy": (name, keys.tolist(), at, gaussian, value),
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(state):
    import numpy as np
    import torch
    if state["cuda"]:
        if not torch.cuda.is_initialized() or torch.cuda.device_count() != len(state["cuda"]):
            raise RuntimeError("resume requires the same number of visible CUDA devices")
        torch.cuda.set_rng_state_all(state["cuda"])
    torch.set_rng_state(state["cpu"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


@contextmanager
def stop_at_boundary():
    """A GRPO update has several optimizer steps. Never publish a partial update under its old number."""
    pending, previous = [], {}

    def stop(sig, frame):
        if not pending:
            pending.append(signal.Signals(sig).name)

    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                previous[sig] = signal.signal(sig, stop)
        yield pending
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if pending:
        raise KeyboardInterrupt(pending[0])


def check_rows(rows, step, plan):
    if len(rows) != step or not 0 <= step <= len(plan["steps"]):
        raise ValueError("checkpoint update count differs from the saved history")
    for index, row in enumerate(rows):
        if row["step"] != index:
            raise ValueError("checkpoint update numbers are not consecutive")
        if any(not math.isfinite(row[key]) for key in ("loss", "gradient_norm", "seconds") if key in row):
            raise ValueError(f"nonfinite training measurement at update {index + 1}")
        if plan["kind"] == "grpo":
            rewards = row["rewards"]
            spec = plan["steps"][index]
            if ("problems" in row and row["problems"] != spec["problems"]
                    or "cycle" in row and row["cycle"] != spec.get("cycle", 0)):
                raise ValueError(f"GRPO update {index + 1} belongs to another training batch")
            if (not rewards or len(rewards) != row["responses"]
                    or len(rewards) != len(plan["steps"][index]["problems"]) * plan["group"]
                    or not all(r in (0, 1) for r in rewards)
                    or not math.isclose(sum(rewards) / len(rewards), row["reward_mean"])):
                raise ValueError(f"invalid GRPO reward at update {index + 1}")


def _history(state, folder, step):
    if "history" in state:
        return json.loads(state["history"])
    # Legacy updates.jsonl can contain later, uncommitted updates after a kill.
    with (folder / "updates.jsonl").open("rb") as stream:
        return [json.loads(next(stream)) for _ in range(step)]


def snapshots(folder, plan, step):
    every = int(plan.get("snapshot_every") or 0)
    if not every:
        return []
    return [folder / "snapshots" / f"u{k}.pt"
            for k in range(every, min(step + 1, len(plan["steps"])), every)]


def verify_complete(path, plan):
    result = read_json(path)
    if result.get("plan_hash") != sha256_json(plan):
        raise ValueError(f"{path}: plan hash differs; refusing to resume")
    if result["updates"] != len(plan["steps"]):
        raise ValueError(f"{path}: incomplete training updates")
    if result.get("updates_sha256") and result["updates_sha256"] != sha256_file(path.parent / "updates.jsonl"):
        raise ValueError(f"{path}: training history changed")
    if plan["kind"] == "grpo" and "train_rewards" in result:
        rows = read_jsonl(path.parent / "updates.jsonl")
        check_rows(rows, result["updates"], plan)
        if [(r["update"], r["reward_mean"]) for r in result["train_rewards"]] != [
                (i + 1, r["reward_mean"]) for i, r in enumerate(rows)]:
            raise ValueError(f"{path}: exported rewards differ from update history")
    if sha256_file(result["adapter"]) != result["adapter_sha256"]:
        raise ValueError(f"{path}: final adapter hash mismatch")
    expected = snapshots(path.parent, plan, result["updates"])
    if [int(p.stem[1:]) for p in expected] != [s["step"] for s in result["snapshots"]]:
        raise ValueError(f"{path}: incomplete snapshot series")
    if any(sha256_file(s["adapter"]) != s["sha256"] for s in result["snapshots"]):
        raise ValueError(f"{path}: snapshot hash mismatch")
    return result


def restore(run, optimizer):
    import torch
    from . import lora
    runtime, folder = run.runtime, run.out
    errors = []
    for slot in ("latest", "previous"):
        path = folder / f"{slot}.pt"
        if not path.exists():
            if (folder / f"{slot}.json").exists():
                errors.append(f"{slot} data missing")
            continue
        digest = sha256_file(path)
        meta = None
        for name in (("latest.json", "latest.next.json") if slot == "latest" else ("previous.json",)):
            try:
                candidate = read_json(folder / name)
            except (FileNotFoundError, ValueError):
                continue
            if isinstance(candidate, dict) and candidate.get("sha256") == digest:
                meta = candidate
                break
        if not meta:
            errors.append(f"{slot} checksum or metadata mismatch")
            continue
        if meta.get("plan_hash") != run.plan_hash:
            raise ValueError(f"{path}: plan hash differs; refusing to resume")
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
            step = state["step"]
            if step != meta["step"] or state.get("plan_hash", run.plan_hash) != run.plan_hash:
                raise ValueError("checkpoint header mismatch")
            rows = _history(state, folder, step)
            check_rows(rows, step, run.plan)
            saved = state.get("snapshots")
            found = {p.name: sha256_file(p) for p in snapshots(folder, run.plan, step)}
            if saved is not None and found != saved:
                raise ValueError("snapshot checksum mismatch")
            lora.load_adapter_state(runtime.model, state["adapter"])
            if runtime.policy_hash() != meta["policy_hash"]:
                raise ValueError("adapter policy hash mismatch")
            optimizer.load_state_dict(state["optimizer"])
        except (KeyError, ValueError, RuntimeError, TypeError, EOFError, FileNotFoundError, StopIteration,
                pickle.UnpicklingError) as error:
            errors.append(f"{slot}: {error}")
            continue
        if "rng" in state:
            restore_rng(state["rng"])
        run._validated = (slot, meta)
        run._snapshots = found
        if name == "latest.next.json":      # a kill came between the weights and their record: publish it now, or
            run.guard()                     # the next kill at that point would leave weights that no record names
            write_json(folder / "latest.json", meta)
        if errors:
            print(f"Recovered {slot} update {step}: {', '.join(errors)}", flush=True)
        return rows, step
    if errors:
        raise ValueError("no verified checkpoint; kept both copies: " + ", ".join(errors))
    return [], 0


def retain_previous(run):
    """Preserve the last known good state before replacing latest. Never rotate a damaged latest over it."""
    if not run._validated or run._validated[0] != "latest":
        return
    meta = run._validated[1]
    src = run.out / "latest.pt"
    tmp = run.out / f"previous.{uuid.uuid4().hex}.tmp"
    try:
        tmp.unlink(missing_ok=True)
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        if sha256_file(tmp) != meta["sha256"]:
            raise ValueError("latest changed after verification; keeping previous")
        run.guard()
        tmp.replace(run.out / "previous.pt")
        write_json(run.out / "previous.json", meta)
    finally:
        tmp.unlink(missing_ok=True)
