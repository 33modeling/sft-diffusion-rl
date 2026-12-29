"""Choose free worker slots before any queue claim using the shared Space GPU checker."""
import os
from pathlib import Path
import re
import sys

import gpu_check


def report(text):
    print(text, file=sys.stderr, flush=True)


def current_workers(log_dir, proc=Path("/proc")):
    """A detached worker may be idle with almost no GPU memory in use."""
    for path in proc.glob("[0-9]*/cmdline"):
        try:
            argv = path.read_bytes()
            if b"-m\0sdrl\0" not in argv or b"queue\0worker\0" not in argv:
                continue
            values = (path.parent / "environ").read_bytes().split(b"\0")
            if os.fsencode("SDRL_LOG_DIR=" + log_dir) not in values:
                continue
            for value in values:
                if value.startswith(b"CUDA_VISIBLE_DEVICES="):
                    yield os.fsdecode(value.split(b"=", 1)[1]).split(",")
        except OSError:
            continue  # worker exited or belongs to a different user


def select(ids, pairs, workers):
    free = list(dict.fromkeys(ids))
    for group in workers:
        if any(i in free for i in group):
            report(f"existing worker on {','.join(group)} left running")
            free = [i for i in free if i not in group]
            pairs = max(0, pairs - int(len(group) == 2))
    if not free:
        return 0, []
    checked = gpu_check.check(free, idle=True, log=report)
    for device, reason in checked["bad"].items():
        report(f"GPU {device} excluded before queue claim: {reason}")
    for device, reason in checked["notes"].items():
        report(f"GPU {device} not tested: {reason}")
    good = checked["good"]
    paired = []
    # Two-device SFT uses a balanced device map inside one process.
    while pairs > 0 and len(good) >= 2:
        group, good = good[:2], good[2:]
        fault = gpu_check.node_fault(ids=group, group="copy")
        if fault:
            report(f"GPU pair {','.join(group)} excluded: {fault}")
            continue
        paired.extend(group)
        pairs -= 1
    return len(paired) // 2, paired + good


def main(pairs, requested):
    ids = re.split(r"[,\s]+", requested.strip()) if requested.strip() else gpu_check.visible()
    if not ids:
        report("no GPUs detected, no worker started")
        return 1
    owners = list(current_workers(os.environ["SDRL_LOG_DIR"]))
    n, ready = select(ids, pairs, owners)
    if not ready:
        if any(set(ids).intersection(group) for group in owners):
            report("no free GPU, existing workers left running")
            return 6
        report("NODE FAULT: no usable GPU, no task claimed")
        return gpu_check.NODE_FAULT_EXIT
    print(n, *ready)
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), sys.argv[2]))
