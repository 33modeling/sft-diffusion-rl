"""Does every GPU of this node really compute? The same file in every cluster project (only the standard library here;
torch is imported in child processes, so a GPU that hangs cannot hang the caller).

    python -m <package>.gpu_check [--ids 0,1,2,3] [--idle] [--group [copy]]

prints the usable GPU ids (comma separated) on stdout and one line per broken GPU on stderr. Exit code 0: all usable,
3: some are broken, 4: none is usable.

A GPU is called broken only on evidence: it gave no answer, a wrong result or a GPU error, twice. What says nothing about
the GPU (torch cannot be imported, no memory left next to a running program) is a note and the GPU stays in use.
--idle: no program of ours should be on the GPUs now, so memory held by something else also excludes a GPU.
--group: tasks use all GPUs together (torchrun), so an NCCL sum over all of them must work too.
--group copy: a task places one model over the GPUs in one process, without NCCL; copies between them must arrive."""
from __future__ import annotations

import argparse
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

GPU_SECONDS = float(os.environ.get("GPU_CHECK_SECONDS", "180"))      # for the calculation, counted from the end of `import torch`
IMPORT_SECONDS = 900.0   # `import torch` from a slow shared folder; too slow is a note, not a broken GPU
AGAIN_AFTER = float(os.environ.get("GPU_CHECK_AGAIN", "15"))       # a GPU error is tried a second time (a program that just ended may still hold the GPU)
LOAD_SECONDS = 10.0      # --idle: time under full load
MIN_FREE = 0.8           # --idle: share of the memory that must be free
NODE_FAULT_EXIT = 5      # exit code of a worker that ends because of its GPU
MAX_NODE_FAULTS = 3      # a task whose tries broke on this many different nodes is suspect itself

# Text of an error that only a broken GPU, driver or link gives. Errors a bug can cause as well (device-side assert,
# illegal memory access, out of memory, NCCL timeouts) are not here: for those the check above decides.
HARDWARE = re.compile(
    r"uncorrectable (?:NVLink|ECC)|uncorrectable ECC error|GPU is lost|fallen off the bus|\bXid\b.{0,60}\b(?:48|62|63|64|74|79|94|95|119|120)\b"
    r"|CUDA driver initialization failed|No CUDA GPUs are available|system not yet initialized"
    r"|Unable to determine the device handle|CUDA_ERROR_(?:ECC_UNCORRECTABLE|NVLINK_UNCORRECTABLE|SYSTEM_NOT_READY|DEVICE_UNAVAILABLE)"
    r"|CUDA-capable device\(s\) is/are busy or unavailable", re.I)

CHILD = r'''
import ctypes, os, sys
try:      # end with the caller, also when it is killed: a check that hangs would keep the GPU
    ctypes.CDLL(None, use_errno=True).prctl(1, 9)      # PR_SET_PDEATHSIG, SIGKILL
except Exception:
    pass
if os.getppid() != int(os.environ["GPUCHECK_PARENT"]):
    os._exit(0)
def say(word, text=""):
    print("GPUCHECK", word, " ".join(str(text).split())[:400], flush=True)
try:
    import torch
except Exception as e:
    say("NOTE", f"cannot import torch: {type(e).__name__}: {e}"); sys.exit(0)
say("READY")
idle, group = os.environ["GPUCHECK_IDLE"] == "1", os.environ.get("GPUCHECK_GROUP", "")
try:
    if not getattr(torch.version, "cuda", None):
        say("NOTE", "this torch has no CUDA support"); sys.exit(0)
    torch.zeros(1, device="cuda:0")          # the driver's own error text when CUDA does not start
    if group == "copy":
        n = torch.cuda.device_count()
        for i in range(n):
            x = torch.arange(1 << 22, device=f"cuda:{i}")
            for j in range(n):
                if not bool((x.to(f"cuda:{j}").to(f"cuda:{i}") == x).all()):
                    say("BAD", f"a copy from the GPU at place {i} to the one at place {j} and back changes the values"); sys.exit(0)
        say("OK"); os._exit(0)
    if group:
        import datetime
        import torch.distributed as dist
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=120))
        x = torch.full((1 << 20,), float(rank + 1), device="cuda:0")
        dist.all_reduce(x)
        want = world * (world + 1) / 2
        if not bool((x == want).all()):
            say("BAD", f"the sum over all GPUs is wrong: {float(x[0])} instead of {want}"); sys.exit(0)
        say("OK"); os._exit(0)
    free, total = torch.cuda.mem_get_info(0)
    if idle and free < float(os.environ["GPUCHECK_MIN_FREE"]) * total:
        say("BUSY", f"only {free / 2**30:.1f} of {total / 2**30:.1f} GB free; another program holds this GPU"); sys.exit(0)
    if free < 1.0 * 2**30:
        say("NOTE", f"only {free / 2**30:.1f} GB free, not tested"); sys.exit(0)
    n = 1024
    a = torch.ones(n, n, device="cuda:0")
    for _ in range(50):
        b = a @ a
        if not bool((b == n).all()):
            say("BAD", "wrong result of a matrix product"); sys.exit(0)
    if idle:      # some broken GPUs pass a small product and fail under load ("unspecified launch failure")
        import time
        n = min(4096, int((free * 0.1 / 8) ** 0.5))
        a, until = torch.ones(n, n, device="cuda:0"), time.monotonic() + float(os.environ["GPUCHECK_LOAD"])
        while time.monotonic() < until:
            for _ in range(20):
                b = a @ a
            if not bool((b == n).all()):
                say("BAD", "wrong result of a large matrix product"); sys.exit(0)
    m = torch.arange(int(min(free * 0.3, 4 * 2**30)) // 8, device="cuda:0", dtype=torch.int64)
    m.bitwise_xor_(0x5555555555555555).bitwise_xor_(0x5555555555555555)
    part = 1 << 24
    for k in range(0, len(m), part):
        if not bool((m[k:k + part] == torch.arange(k, min(k + part, len(m)), device="cuda:0")).all()):
            say("BAD", "memory gives back other values than were written"); sys.exit(0)
    torch.cuda.synchronize()
    say("OK"); os._exit(0)
except torch.cuda.OutOfMemoryError as e:
    say("BUSY" if idle else "NOTE", f"out of memory during the check: {e}")
except Exception as e:
    if "out of memory" in str(e).lower():      # no room even for the CUDA context: a plain error, not OutOfMemoryError
        say("BUSY" if idle else "NOTE", f"out of memory during the check: {e}")
    else:
        say("BAD", f"{type(e).__name__}: {e}")
os._exit(0)
'''


def hardware_error(text):
    """The words of a GPU, driver or link fault in an error text or log tail, else None."""
    m = HARDWARE.search(str(text or ""))
    return " ".join(m.group(0).split()) if m else None


def smi_ids(seconds=60.0):
    """GPU ids by nvidia-smi; when it fails or hangs (one lost GPU can do that) as many as the driver has device files.
    CUDA counts from 0 whatever the numbers of those files are (a container may hold only nvidia4 and nvidia5)."""
    code = None
    try:
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True, start_new_session=True)
        try:
            out, _ = p.communicate(timeout=seconds)
            code = p.returncode
        except subprocess.TimeoutExpired:
            _kill(p)
            p.stdout.close()
            out = ""
    except OSError:
        out = ""
    ids = [x.strip() for x in out.splitlines() if x.strip().isdigit()]
    if code == 0 and ids:
        return ids
    devices = sum(f.name[6:].isdigit() for f in Path("/dev").glob("nvidia[0-9]*"))
    return [str(k) for k in range(devices)] if devices > len(ids) else ids


def visible():
    """The GPU ids this process may use."""
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is not None:
        return [x.strip() for x in value.split(",") if x.strip() and x.strip() != "-1"]
    return smi_ids()


def _kill(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        pass
    try:
        p.wait(timeout=10)       # a process stuck in the driver does not end: it is left behind
    except subprocess.TimeoutExpired:
        pass


def _probe(sets, *, idle, seconds, import_seconds):
    """Runs one child per entry of sets ({name: extra environment}) at the same time: {name: (word, text)}."""
    drop = {"RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "CUDA_LAUNCH_BLOCKING"}
    base = {k: v for k, v in os.environ.items() if k not in drop and not k.startswith("TORCHELASTIC")}
    base.update(GPUCHECK_PARENT=str(os.getpid()), GPUCHECK_IDLE="1" if idle else "0", GPUCHECK_MIN_FREE=str(MIN_FREE), GPUCHECK_LOAD=str(min(LOAD_SECONDS, seconds / 4)), PYTHONUNBUFFERED="1")
    running, answers = {}, {}
    with tempfile.TemporaryDirectory(prefix="gpucheck-", ignore_cleanup_errors=True) as tmp:
        for k, (name, extra) in enumerate(sets.items()):
            path = Path(tmp) / f"{k}.log"
            with open(path, "wb") as log:
                p = subprocess.Popen([sys.executable, "-c", CHILD], env={**base, **extra}, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            running[name] = [p, path, time.monotonic(), None]
        try:
            while running:
                for name, state in list(running.items()):
                    p, path, began, ready = state
                    ended = p.poll() is not None      # before reading: the last line is then complete
                    said = [x.split(" ", 2)[1:] for x in path.read_text(errors="replace").splitlines()
                            if x.startswith("GPUCHECK ")]
                    final = next((x for x in said if x[0] != "READY"), None)
                    if ready is None and said:
                        ready = state[3] = time.monotonic()
                    if final:
                        answers[name] = (final[0], final[1] if len(final) > 1 else "")
                    elif ended:
                        text = " ".join(path.read_text(errors="replace").split())[-300:]
                        answers[name] = (("BAD", f"the check died with exit code {p.returncode}: {text}") if ready else
                                         ("NOTE", f"the check did not start (exit code {p.returncode}): {text}"))
                    elif ready is not None and time.monotonic() - ready > seconds:
                        answers[name] = ("HANG", f"no answer in {seconds:.0f} s")
                    elif ready is None and time.monotonic() - began > import_seconds:
                        answers[name] = ("NOTE", f"import torch took more than {import_seconds:.0f} s")
                    if name in answers:
                        del running[name]
                        if not ended:
                            try:
                                p.wait(timeout=20 if final else 0)   # it has answered and is leaving
                            except subprocess.TimeoutExpired:
                                _kill(p)
                time.sleep(0.1)
        finally:
            for p, *_ in running.values():
                _kill(p)
    return answers


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _group(ids, how, **limits):
    if how == "copy":
        word, text = _probe({"all": {"CUDA_VISIBLE_DEVICES": ",".join(ids), "GPUCHECK_GROUP": "copy"}}, idle=False, **limits)["all"]
        return text[:600] if word in ("BAD", "HANG") else None
    port = str(_free_port())
    ranks = {i: {"CUDA_VISIBLE_DEVICES": i, "GPUCHECK_GROUP": "1", "RANK": str(k), "LOCAL_RANK": "0", "WORLD_SIZE": str(len(ids)),
                 "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port} for k, i in enumerate(ids)}
    answers = _probe(ranks, idle=False, **limits)
    bad = [f"GPU {i}: {text}" for i, (word, text) in answers.items() if word in ("BAD", "HANG")]
    return "; ".join(bad)[:600] or None


def check(ids=None, *, idle=False, group=False, seconds=None, import_seconds=None, again=None, log=None):
    """{"good": [ids], "bad": {id: reason}, "notes": {id: text}, "group": reason or None}. Without a GPU all are empty.
    group: True = NCCL over all GPUs, "copy" = copies between them inside one process."""
    ids = list(dict.fromkeys(str(i) for i in (visible() if ids is None else ids)))
    limits = {"seconds": GPU_SECONDS if seconds is None else seconds,
              "import_seconds": IMPORT_SECONDS if import_seconds is None else import_seconds}
    again = AGAIN_AFTER if again is None else again
    out = {"good": [], "bad": {}, "notes": {}, "group": None}
    if not ids:
        return out
    answers = _probe({i: {"CUDA_VISIBLE_DEVICES": i} for i in ids}, idle=idle, **limits)
    doubtful = [i for i in ids if answers[i][0] in ("BAD", "HANG", "BUSY")]
    if doubtful:
        if log:
            log(f"GPU check: {', '.join(f'GPU {i}: {answers[i][1]}' for i in doubtful)}; second try")
        time.sleep(again)
        answers.update(_probe({i: {"CUDA_VISIBLE_DEVICES": i} for i in doubtful}, idle=idle, **limits))
    for i in ids:
        word, text = answers[i]
        if word in ("BAD", "HANG", "BUSY"):
            out["bad"][i] = text
        else:
            out["good"].append(i)
            if word == "NOTE":
                out["notes"][i] = text
    if group and len(ids) > 1 and not out["bad"] and not out["notes"]:
        out["group"] = _group(ids, group, **limits)
        if out["group"]:
            if log:
                log(f"GPU check, all GPUs together: {out['group']}; second try")
            time.sleep(again)
            out["group"] = _group(ids, group, **limits)
    return out


def node_fault(error="", ids=None, *, group=False, **limits):
    """Why a failure is the fault of this node's GPUs and not of the task, else None. Call it after the task's own
    processes ended or its models were dropped."""
    try:
        result = check(ids, group=group, **limits)
    except (OSError, subprocess.SubprocessError, MemoryError) as e:
        # full disk, no more processes: says nothing about the GPU and must not end the worker. Nothing wider: a signal
        # handler of the caller may raise here to stop the worker.
        print(f"the GPU check itself failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        result = {"bad": {}, "group": None}
    if result["bad"]:
        return "; ".join(f"GPU {i}: {text}" for i, text in result["bad"].items())
    if result["group"]:
        return f"the GPUs do not work together: {result['group']}"
    words = hardware_error(error)
    return f"the error names the GPU: {words}" if words else None


def counted(failures):
    """The failures that count against a task: those with "node_fault" do not, until the task has met them on
    MAX_NODE_FAULTS different nodes (then the task itself may be the cause and every one of them counts)."""
    failures = list(failures)
    hosts = {str(f.get("worker") or f.get("host") or "").split(":")[0] for f in failures if f.get("node_fault")}
    return [f for f in failures if not f.get("node_fault") or len(hosts) >= MAX_NODE_FAULTS]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpu_check", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", help="comma or space separated; default: CUDA_VISIBLE_DEVICES, else all GPUs of the node")
    ap.add_argument("--idle", action="store_true")
    ap.add_argument("--group", nargs="?", const="nccl", choices=("nccl", "copy"))
    ap.add_argument("--list", action="store_true", help="only print the GPU ids of the node, space separated; no check")
    a = ap.parse_args(argv)
    if argv is None:
        try:      # started as a program: end with the caller, and the children with this process
            import ctypes
            ctypes.CDLL(None).prctl(1, int(signal.SIGTERM))
        except Exception:
            pass
    if a.list:
        ids = smi_ids()
        print(" ".join(ids))
        return 0 if ids else 4

    def say(text):
        print(text, file=sys.stderr, flush=True)
    ids = re.split(r"[,\s]+", a.ids.strip()) if a.ids and a.ids.strip() else None
    result = check(ids, idle=a.idle, group=a.group, log=say)
    for i, text in result["notes"].items():
        say(f"GPU {i}: not tested ({text}); it stays in use")
    for i, text in result["bad"].items():
        say(f"BROKEN GPU {i} on {socket.gethostname()}: {text}")
    if result["group"]:
        say(f"BROKEN NODE {socket.gethostname()}: the GPUs do not work together: {result['group']}")
        result["good"] = []
    print(",".join(result["good"]))
    if not result["good"]:
        say("no usable GPU on this node: start on another node")
        return 4
    return 3 if result["bad"] else 0


if __name__ == "__main__":
    sys.exit(main())
