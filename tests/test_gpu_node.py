"""Broken GPUs on a node (2026-12-29): the real scripts/run.sh, GPU check, worker processes, leases and restarts in a copy
of the checkout. Only torch and nvidia-smi are fake (tests/fake_gpu) and the tasks are small functions (HOOK)."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Appended to grid.py of the copy: a small queue and tasks that fail the way TEST_TASKS says ("<id>=<fault>,...").
HOOK = '''
import torch as _torch
_gpu, _dir = os.environ.get("CUDA_VISIBLE_DEVICES", ""), Path(os.environ["FAKE_GPU_DIR"])
_faults = dict(x.split("=") for x in os.environ.get("TEST_TASKS", "").split(",") if x)
_spoiled = []
_torch.cuda.is_available = lambda: True
_torch.cuda.empty_cache = lambda: None
_torch.cuda.device_count = lambda: 1
_torch.cuda.is_initialized = lambda: bool(_spoiled)
run_queue.__kwdefaults__["poll"] = 0.2


def build_queue(ctx):
    kinds, p = ["generate", "judge", "sft", "eval"], {"generator": "ar", "source": "ar", "task": "math"}
    return [task(f"{kinds[i % 4]}/t{i}", "generate", kinds[i % 4], hours=0.1, **p) for i in range(5)] + \\
        [task(f"gen_sft/p{i}", "gen-sft", "gen_sft", hours=0.1, gpus=2, **p) for i in range(int(os.environ.get("TEST_PAIRS", 0)))]


def execute(ctx, t):
    out, name = ctx.dir(t), t["id"].split("/")[1]
    out.mkdir(parents=True, exist_ok=True)
    failed = ctx.runs / ".failures" / f"{t['pair']}__{t['id'].replace('/', '~')}.json"
    with open(_dir / "starts", "a") as f:
        f.write(json.dumps({"id": name, "gpu": _gpu, "pid": os.getpid(),
                            "record": json.loads(failed.read_text()) if failed.exists() else None}) + "\\n")
    fault = _faults.get(name, "")
    first = not (_dir / f"once-{name}").exists()
    (_dir / f"once-{name}").touch()
    if fault.startswith("break") and first:        # the GPU breaks while the task runs on it
        (_dir / f"broken-{_gpu.split(',')[0]}").touch()
        if fault == "breakkill":
            os.kill(os.getpid(), 9)
        if fault == "breakhang":
            while True:
                time.sleep(0.1)
        raise KeyError("a neutral error")
    if fault == "bug":
        raise KeyError("the bug")
    if fault == "oom":
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    if fault == "assert" and first:                # CUDA of this process is dead from here on, the GPU is fine
        _spoiled.append(1)
        def ones(*a, **k):
            raise RuntimeError("CUDA error: device-side assert triggered")
        _torch.ones = ones
        ones()
    if fault == "deaf":                            # a GPU call that hangs: no signal is ever handled
        import signal
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        while True:
            time.sleep(0.1)
    if fault == "segv" or fault == "segv1" and first:     # a crash inside a library: no Python error
        import resource
        import signal
        resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))  # no core dump
        os.kill(os.getpid(), signal.SIGSEGV)
    if fault == "slow":
        for _ in range(40):
            ctx.report(stage="sampling")
            time.sleep(0.2)
    time.sleep(0.3)
    (out / "COMPLETE.json").write_text("{}")
'''


class Node:
    def __init__(self, tmp):
        self.tmp, self.repo, self.work = tmp, tmp / "repo", tmp / "work"
        for d in ("scripts", "src", "configs"):
            shutil.copytree(ROOT / d, self.repo / d, ignore=shutil.ignore_patterns("__pycache__"))
        self.runs = self.work / "runs"
        self.runs.mkdir(parents=True)
        (self.work / ".setup.done").write_text("test test test \n")
        with open(self.repo / "src/sdrl/grid.py", "a") as f:
            f.write(HOOK)
        self.edit("src/sdrl/gpu_check.py", "def smi_ids(seconds=60.0)", "def smi_ids(seconds=1.0)")
        self.edit("src/sdrl/status.py", "communicate(timeout=20)", "communicate(timeout=1)")
        config = json.loads((self.repo / "configs/main.json").read_text())
        config["queue"] = {**config.get("queue", {}), "min_free_gb": 0, "stall_minutes": 1 / 20}
        (self.repo / "configs/main.json").write_text(json.dumps(config))
        self.py = tmp / "python"
        self.py.write_text(f'#!/bin/bash\ncase " $* " in *" -m sdrl.models "*) exit 0 ;; esac\nexec "{sys.executable}" "$@"\n')
        self.py.chmod(0o755)
        self.children = []

    def edit(self, name, old, new):
        path = self.repo / name
        text = path.read_text()
        assert text.count(old) == 1, (name, old)
        path.write_text(text.replace(old, new))

    def start(self, kinds, tasks="", smi=None, **env):
        lines = "".join(f"{i}\\n" for i in range(len(kinds)))
        (self.tmp / "nvidia-smi").write_text("#!/bin/sh\n" + (smi or f"printf '{lines}'") + "\n")
        (self.tmp / "nvidia-smi").chmod(0o755)
        base = {k: v for k, v in os.environ.items() if not k.startswith("SDRL_") and k != "CUDA_VISIBLE_DEVICES"}
        env = {**base, "PATH": f"{self.tmp}:{os.environ['PATH']}", "GROUP_VOLUME": str(self.tmp), "SDRL_PYTHON": str(self.py),
               "SDRL_USER": "test", "SDRL_WORK": str(self.work), "PYTHONPATH": str(ROOT / "tests/fake_gpu"),
               "FAKE_GPU": ",".join(f"{i}:{k}" for i, k in enumerate(kinds)), "FAKE_GPU_DIR": str(self.tmp),
               "SDRL_LOCK_ROOT": str(self.tmp), "SDRL_ALLOW_ANY_WORK": "1", "GPU_CHECK_SECONDS": "2", "GPU_CHECK_AGAIN": "0", "SDRL_SAVE_SECONDS": "0", "TEST_TASKS": tasks, **env}
        self.log = self.tmp / f"run{len(self.children)}.log"
        with open(self.log, "w") as log:
            p = subprocess.Popen(["bash", "scripts/run.sh"], cwd=self.repo, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        self.children.append(p)
        return p

    def run(self, *args, **env):
        p = self.start(*args, **env)
        code = p.wait(timeout=100)
        assert self.left_behind() == [], self.text()
        return code, self.text()

    def text(self):
        return self.log.read_text(errors="replace")

    def starts(self):
        path = self.tmp / "starts"
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def done(self):
        return sorted(p.parent.name for p in self.runs.glob("sdrl/*/*/COMPLETE.json"))

    def failures(self):
        return {f["task"].split("/")[1]: f for f in (json.loads(p.read_text()) for p in self.runs.glob(".failures/*.json"))}

    def workers(self):
        """GPU ids of the workers that were started on this node."""
        return sorted(p.stem.rsplit("-gpu", 1)[1] for p in self.work.glob("logs/queue-*-gpu*.log"))

    def processes(self):
        out, mark = [], f"FAKE_GPU_DIR={self.tmp}".encode()
        for p in Path("/proc").glob("[0-9]*"):
            try:
                if mark in (p / "environ").read_bytes().split(b"\0"):
                    out.append((int(p.name), (p / "cmdline").read_bytes().replace(b"\0", b" ").decode()[:120]))
            except OSError:
                continue
        return out

    def left_behind(self):
        """Processes that could hold GPU memory (python) after run.sh ended."""
        for _ in range(20):
            left = [x for x in self.processes() if "python" in x[1]]
            if not left:
                break
            time.sleep(0.1)
        return left


@pytest.fixture
def node(tmp_path):
    n = Node(tmp_path)
    yield n
    for p in n.children:
        if p.poll() is None:
            p.kill()
        p.wait(10)
    for pid, _ in n.processes():
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


ALL = [f"t{i}" for i in range(5)]


# ---------------------------------------------------------------- A. before a task is taken
def test_broken_gpus_get_no_worker(node):
    code, text = node.run(["hang", "ok", "ecc"])
    assert code == 0, text
    assert "BROKEN GPU 0" in text and "BROKEN GPU 2" in text and "ECC" in text and "1 workers running" in text
    assert node.done() == ALL and node.workers() == ["1"] and node.failures() == {}


def test_a_node_without_a_good_gpu_takes_no_task(node):
    code, text = node.run(["lost", "wrong"], TEST_PAIRS="1")
    assert code == 5, text
    assert "NODE BROKEN" in text and "BROKEN GPU on" in text.splitlines()[-1]
    assert not node.starts() and not node.workers() and node.failures() == {}
    assert not list(node.runs.glob(".leases/*"))


@pytest.mark.parametrize("smi", ["exec sleep 600", "exit 9", "printf '0\\n'; exit 15"])
def test_nvidia_smi_that_hangs_or_fails_does_not_hang_run_sh(node, smi):
    code, text = node.run(["ok", "lost"], smi=smi)
    if "printf" in smi or Path("/dev/nvidia0").exists():     # without nvidia-smi: the device files of this machine
        assert code == 0 and node.done() == ALL, text
    else:
        assert code == 1 and "no GPUs detected" in text, text


def test_gpus_named_by_uuid(node):
    code, text = node.run([], GPUS="GPU-a,GPU-b", FAKE_GPU="GPU-a:ecc,GPU-b:ok")
    assert code == 0 and node.workers() == ["GPU-b"] and node.done() == ALL, text


def test_pairs_are_made_of_good_gpus(node):
    code, text = node.run(["ok", "ecc", "ok", "ok"], TEST_PAIRS="1")
    assert code == 0, text
    assert node.workers() == ["0-2", "3"] and node.done() == ["p0", *ALL]


def test_a_pair_task_never_runs_on_one_gpu(node):
    code, text = node.run(["ok", "ecc"], TEST_PAIRS="1")
    assert code == 3 and node.workers() == ["0"] and node.done() == ALL, text
    assert "p0" not in {s["id"] for s in node.starts()} and node.failures() == {}


def test_a_gpu_held_by_another_program_gets_no_worker(node):
    code, text = node.run(["full"])
    assert code == 5 and "another program holds this GPU" in text and not node.starts(), text


@pytest.mark.parametrize("sig, group", [(signal.SIGINT, True), (signal.SIGTERM, False)])
def test_stopping_run_sh_during_the_check(node, sig, group):
    p = node.start(["hang"], GPU_CHECK_SECONDS="60")
    wait_for(lambda: "testing GPU" in node.text())
    time.sleep(1.5)
    (os.killpg if group else os.kill)(p.pid, sig)
    assert p.wait(15) == 130 and not node.workers() and not node.starts(), node.text()
    assert node.left_behind() == []


def test_a_start_check_that_cannot_run_keeps_all_gpus(node):
    node.edit("src/sdrl/gpu_check.py", "def main(argv=None):", 
              "def main(argv=None):\n    if '--list' not in sys.argv: raise SystemError('x')")
    code, text = node.run(["ok"])
    assert code == 0 and "the GPU check itself failed" in text and node.done() == ALL, text


# ---------------------------------------------------------------- B. while a task runs
@pytest.mark.parametrize("task, kind", [("break", "later-ecc"), ("break", "later-hang"), ("breakhang", "later-hang")])
def test_a_gpu_that_breaks_costs_the_task_nothing(node, task, kind):
    code, text = node.run([kind, kind], tasks=f"t0={task}")
    assert code == 5, text
    assert "stopping this worker: broken GPU" in text and "BROKEN GPU on" in text.splitlines()[-1]
    first, second = [s for s in node.starts() if s["id"] == "t0"]
    assert first["gpu"] != second["gpu"] and first["pid"] != second["pid"]
    record = second["record"]
    assert record["count"] == 0 and record["node_fault"] and record["workers"] == []
    assert ("no sign of life" if task == "breakhang" else "a neutral error") in record["error"]
    assert node.starts()[[s["id"] for s in node.starts()].index("t0") + 1:] and \
        not [s for s in node.starts()[node.starts().index(first) + 1:] if s["gpu"] == first["gpu"]]   # took no other task
    assert node.done() == ALL and not list(node.runs.glob(".leases/*"))


def test_a_pair_with_one_gpu_that_breaks(node):
    code, text = node.run(["later-ecc", "ok", "ok"], tasks="p0=break", TEST_PAIRS="1")
    assert code == 5 and "GPU 0: " in text and node.done() == ALL, text
    record = node.failures()["p0"]
    assert record["count"] == 0 and record["node_fault"] and [s["gpu"] for s in node.starts() if s["id"] == "p0"] == ["0,1"]


@pytest.mark.parametrize("task, sig, group", [("break", signal.SIGINT, True), ("breakhang", signal.SIGTERM, False)])
def test_stopping_run_sh_during_the_check_after_a_failure(node, task, sig, group):
    p = node.start(["later-hang"], tasks=f"t0={task}", GPU_CHECK_SECONDS="60")
    checks = lambda: [c for _, c in node.processes() if "import ctypes" in c]   # noqa: E731
    wait_for(node.starts)
    wait_for(checks)
    (os.killpg if group else os.kill)(p.pid, sig)
    assert p.wait(20) == 130 and "did not stop" not in node.text(), node.text()
    assert node.failures() == {} and not list(node.runs.glob(".leases/*")) and node.left_behind() == []


def test_a_broken_node_leaves_the_queue_to_another(node):
    """Two nodes, one queue: the task of the broken GPU is finished by the other node."""
    node.edit("scripts/run.sh", "    ids=$(sed -n 's/^CUDA", """    grep -qxF "TEST_HOST=$TEST_HOST" <<< "$env" || continue
    ids=$(sed -n 's/^CUDA""")                           # both "nodes" are this machine
    with open(node.repo / "src/sdrl/grid.py", "a") as f:
        f.write("\nimport socket\nsocket.gethostname = lambda: os.environ['TEST_HOST']\n")
    runs = []
    for host, kind, tasks in (("bad", "later-ecc", "t0=break"), ("good", "ok", "")):
        d = node.tmp / host
        d.mkdir()
        (d / "hostname").write_text(f"#!/bin/sh\necho {host}\n")
        (d / "hostname").chmod(0o755)
        runs.append((node.start([kind], tasks=tasks, TEST_HOST=host, FAKE_GPU_DIR=str(d), SDRL_LOCK_ROOT=str(d),
                                PATH=f"{d}:{node.tmp}:{os.environ['PATH']}"), node.log, d / "starts"))
        wait_for((d / "starts").exists)
    codes = [p.wait(100) for p, *_ in runs]
    assert codes == [5, 0] and node.done() == ALL, [log.read_text() for _, log, _ in runs]
    assert len(runs[0][2].read_text().splitlines()) == 1 and node.failures() == {}


def test_a_broken_gpu_does_not_block_the_v10_generator(tmp_path, monkeypatch):
    """v10/check gives a model up for good after two tries; an empty answer of a broken GPU is no reason for that."""
    from test_fixes_20261204 import real_ctx
    from sdrl import grid, v10
    from sdrl.lease import Leases
    from sdrl.nemotron import Blocked
    ctx = real_ctx(tmp_path)
    t = grid.task("v10/check", "v10-check", "v10_check", hours=0.1)
    errors = [Blocked("ar mode returned no text"), KeyError("x"), KeyError("x"), KeyError("x")]

    def check_models(ctx, out):
        raise errors.pop(0)
    monkeypatch.setattr(v10, "check_models", check_models)
    monkeypatch.setattr(v10, "vcfg", lambda cfg: {"generator": {"model": "m"}})
    monkeypatch.setattr(grid, "build_queue", lambda ctx: [t])
    fault = ["GPU 0: wrong result"]
    monkeypatch.setattr(grid.gpu_check, "node_fault", lambda *a, **k: fault[0])
    blocked = ctx.runs / grid.PAIR / v10.V / "blocked.json"
    for _ in range(2):                                  # a broken GPU: "for good" at once, then the first of two tries
        leases = Leases(ctx.runs)
        ctx.node_fault = None
        assert grid.run_queue(ctx, leases=leases, log=lambda m: None) == 0 and ctx.node_fault
        assert not blocked.exists() and not (ctx.dir(t) / "tries").exists() and leases.failure_count(t) == 0
    fault[0] = ctx.node_fault = None
    assert grid.run_queue(ctx, leases=Leases(ctx.runs), log=lambda m: None) == 1
    assert blocked.exists() and not errors              # with a good GPU: both tries were made


# ---------------------------------------------------------------- C. a bug of the task
@pytest.mark.parametrize("fault", ["bug", "oom"])
def test_a_bug_still_stops_the_task(node, fault):
    code, text = node.run(["ok", "ok"], tasks=f"t1={fault}")
    assert code == 3 and node.done() == ["t0", "t2", "t3", "t4"], text
    record = node.failures()["t1"]
    assert record["count"] == 2 and "node_fault" not in record
    assert len([s for s in node.starts() if s["id"] == "t1"]) == 2


def test_a_spoiled_cuda_context_restarts_the_worker(node):
    """A device-side assert: counted once, and the next tasks run in a new process image on the same, healthy GPU."""
    code, text = node.run(["ok"], tasks="t1=assert")
    assert code == 0 and node.done() == ALL, text
    record = [s for s in node.starts() if s["id"] == "t1"][1]["record"]
    assert record["count"] == 1 and "device-side assert triggered" in record["error"] and "node_fault" not in record
    assert len({s["pid"] for s in node.starts()}) == 1 and "restarts, checks again" in text


def test_a_task_lost_during_the_check(tmp_path, monkeypatch):
    """The other worker's task gets no failure from here, and spoiled CUDA still restarts this process."""
    from test_fixes_20261204 import real_ctx
    from sdrl import grid
    from sdrl.lease import Leases
    ctx, t = real_ctx(tmp_path), grid.task("v10/check", "v10-check", "v10_check", hours=0.1)
    leases, restarted = Leases(ctx.runs), []

    class Restart(BaseException):
        pass

    def execute(ctx, t):
        raise KeyError("x")

    def fault(*a, **k):
        for owner in ctx.runs.glob(".leases/*/owner.json"):
            owner.write_text(json.dumps({"worker": "other:gpu0:pid1"}))

    def restart(health):
        restarted.append(health.open)
        raise Restart
    monkeypatch.setattr(grid, "build_queue", lambda ctx: [t])
    monkeypatch.setattr(grid, "execute", execute)
    monkeypatch.setattr(grid.gpu_check, "node_fault", fault)
    monkeypatch.setattr(grid, "_restart_worker", restart)
    log = []
    assert grid.run_queue(ctx, leases=leases, log=log.append) == 0
    assert leases.failure_count(t) == 0 and any(m.startswith("LOST") for m in log) and not restarted
    for lease in leases.root.iterdir():
        shutil.rmtree(lease)
    monkeypatch.setattr(grid, "own_cuda", lambda ctx: "device-side assert")
    with pytest.raises(Restart):
        grid.run_queue(ctx, leases=leases, log=log.append)
    assert restarted == [None] and leases.failure_count(t) == 0


def test_a_fault_found_after_the_restart_does_not_block_the_v10_generator(tmp_path, monkeypatch):
    from test_fixes_20261204 import real_ctx
    from sdrl import grid
    from sdrl.lease import Leases
    ctx, t = real_ctx(tmp_path), grid.task("v10/check", "v10-check", "v10_check", hours=0.1)
    leases, health = Leases(ctx.runs), grid.Health()
    leases.acquire(t)._stop.set()
    ctx.dir(t).mkdir(parents=True)
    (ctx.dir(t) / "tries").write_text("1")
    health.open = (t, "Spoiled", "KeyError: x")
    monkeypatch.setattr(grid.gpu_check, "node_fault", lambda *a, **k: "GPU 0: wrong result")
    assert grid._after_restart(ctx, leases, health, lambda m: None)
    assert leases.failure_count(t) == 0 and not (ctx.dir(t) / "tries").exists() and not list(leases.root.iterdir())


def test_faults_on_three_nodes_count(tmp_path):
    from sdrl.lease import Leases
    t = {"pair": "sdrl", "id": "sft/x", "kind": "sft", "block": "sft", "gpus": 1}
    on = lambda n: Leases(tmp_path, worker=f"n{n}:gpu0:pid{n}")   # noqa: E731
    assert [on(n).record_failure(t, KeyError("x"), node_fault="GPU 0: hang") for n in (1, 1, 2, 2)] == [0] * 4
    assert not on(1).failed(t) and on(1).last_failure_worker(t).startswith("n2")
    assert on(3).record_failure(t, KeyError("x"), node_fault="GPU 0: hang") == 5 and on(1).failed(t)
    on(1).restart_failures()                            # a new start: a fresh budget, old faults are not counted twice
    assert on(1).record_failure(t, KeyError("x"), node_fault="GPU 0: hang") == 0
    assert on(1).record_failure(t, KeyError("x")) == 1


# ---------------------------------------------------------------- D. a healthy GPU stays
def test_a_failing_check_never_stops_a_worker(node):
    node.edit("src/sdrl/gpu_check.py", "    ids = list(dict.fromkeys(",
              "    raise OSError('no space left')\n    ids = list(dict.fromkeys(")
    code, text = node.run(["ok"], tasks="t1=bug")
    assert code == 3 and "the GPU check itself failed" in text and len(node.done()) == 4, text
    assert node.failures()["t1"]["count"] == 2


@pytest.mark.parametrize("kind", ["noimport", "oom", "once-hang"])
def test_the_check_after_a_failure_keeps_a_healthy_gpu(tmp_path, monkeypatch, kind):
    from test_fixes_20261204 import real_ctx
    from sdrl import grid
    for k, v in {"CUDA_VISIBLE_DEVICES": "0", "FAKE_GPU": f"0:{kind}", "FAKE_GPU_DIR": str(tmp_path),
                 "PYTHONPATH": str(ROOT / "tests/fake_gpu")}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(grid.gpu_check, "GPU_SECONDS", 1)
    monkeypatch.setattr(grid.gpu_check, "AGAIN_AFTER", 0)
    assert grid.node_fault(real_ctx(tmp_path), KeyError("x")) is None


# ---------------------------------------------------------------- live workers, E. nothing stays behind
def wait_for(what, seconds=40):
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end
        time.sleep(0.05)


def test_workers_of_an_earlier_start_are_followed(node):
    p = node.start(["ok"], tasks="t0=slow")
    wait_for(node.starts)
    p.kill()                                            # only run.sh: a closed terminal
    p.wait(10)
    code, text = node.run(["held"], tasks="t0=slow")    # its memory is in use now
    assert code == 0 and node.done() == ALL, text
    assert "of an earlier start is still running" in text and "BROKEN" not in text
    assert len({s["pid"] for s in node.starts()}) == 1


def test_ctrl_c_leaves_no_hung_worker_behind(node):
    p = node.start(["ok"], tasks="t0=deaf", SDRL_STOP_SECONDS="1")
    wait_for(node.starts)
    time.sleep(0.3)
    p.send_signal(signal.SIGTERM)
    assert p.wait(20) == 130 and "did not stop; killed" in node.text()
    assert node.left_behind() == []


# ---------------------------------------------------------------- E. workers that die, two starts at once, the shell
def test_a_worker_killed_by_its_task_costs_one_failure_and_is_replaced(node):
    code, text = node.run(["ok"], tasks="t1=segv1")
    assert code == 0 and node.done() == ALL, text
    record = [s for s in node.starts() if s["id"] == "t1"][1]["record"]
    assert record["count"] == 1 and "worker killed by signal 11 (SIGSEGV)" in record["error"]
    assert "a new worker takes over (1 of at most 3)" in text and "Fatal Python error" in text
    assert len({s["pid"] for s in node.starts()}) == 2


def test_a_task_that_always_kills_its_worker_stops(node):
    code, text = node.run(["ok"], tasks="t1=segv")
    assert code != 0 and node.done() == ["t0", "t2", "t3", "t4"], text
    assert node.failures()["t1"]["count"] == 2 and len([s for s in node.starts() if s["id"] == "t1"]) == 2


def test_stopping_run_sh_during_the_check_after_a_death(node):
    p = node.start(["later-hang"], tasks="t0=breakkill", GPU_CHECK_SECONDS="60")
    wait_for(lambda: "was killed by signal 9" in node.text())
    wait_for(lambda: [c for _, c in node.processes() if "import ctypes" in c])
    began = time.monotonic()
    p.send_signal(signal.SIGTERM)
    assert p.wait(40) == 130 and time.monotonic() - began < 10, node.text()
    assert node.failures()["t0"]["count"] == 1 and not list(node.runs.glob(".leases/*")) and node.left_behind() == []


def test_a_worker_that_was_asked_to_stop_costs_nothing(node):
    """It hangs in a GPU call, so run.sh kills it: SIGKILL after TERM is no failure of the task."""
    node.edit("configs/main.json", '"stall_minutes": 0.05', '"stall_minutes": 5')
    p = node.start(["ok"], tasks="t0=deaf", SDRL_STOP_SECONDS="2")
    wait_for(node.starts)
    p.send_signal(signal.SIGTERM)
    assert p.wait(30) == 130 and "did not stop; killed" in node.text(), node.text()
    assert node.failures() == {} and not list(node.runs.glob(".leases/*")) and node.left_behind() == []


def test_two_starts_at_once_give_one_worker_per_gpu(node):
    first, log = node.start(["ok", "ok"], tasks="t0=slow"), node.log
    second = node.start(["ok", "ok"], tasks="t0=slow")
    most = 0

    def worker(pid):         # leads its own session; a child it is just forking still has its command line
        try:
            return os.getsid(pid) == pid and b"queue\0worker" in Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return False
    while first.poll() is None or second.poll() is None:
        most = max(most, sum(worker(pid) for pid, _ in node.processes()))
        time.sleep(0.05)
    text = log.read_text() + node.text()
    assert (first.returncode, second.returncode) == (0, 0) and node.done() == ALL, text
    assert most == 2 and "following it" in text
    assert len(node.starts()) == len(ALL)


def test_sh_instead_of_bash(node):
    p = subprocess.run(["sh", "scripts/run.sh", "nonsense"], cwd=node.repo, capture_output=True, text=True,
                       env={**os.environ, "SDRL_WORK": str(node.work), "GROUP_VOLUME": str(node.tmp), "SDRL_PYTHON": str(node.py)})
    assert p.returncode == 2 and "Three commands" in p.stdout and "Syntax" not in p.stderr, p.stderr


@pytest.mark.skipif(os.getuid() == 0, reason="root can write anywhere")
def test_status_of_a_work_folder_that_cannot_be_written(node):
    (node.runs / ".leases").mkdir()
    (node.repo / "runs").symlink_to(node.runs)
    folders = [node.runs / ".leases", node.runs, node.work]
    try:
        for f in folders:
            f.chmod(0o555)
        p = subprocess.run(["bash", "scripts/run.sh", "status"], cwd=node.repo, capture_output=True, text=True, timeout=60,
                           env={**os.environ, "SDRL_WORK": str(node.work), "GROUP_VOLUME": str(node.tmp), "SDRL_USER": "test",
                                "SDRL_PYTHON": str(node.py), "PYTHONPATH": str(ROOT / "tests/fake_gpu"), "FAKE_GPU_DIR": str(node.tmp)})
    finally:
        for f in folders:
            f.chmod(0o755)
    assert p.returncode == 0 and "LEFT" in p.stdout, p.stdout + p.stderr
