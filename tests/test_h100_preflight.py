"""Run the launcher in a disposable checkout. GPU calculations are replaced before any child can use CUDA."""
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def device_check(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/h100"))
    preflight = importlib.import_module("preflight")
    calls = []
    def probe(sets, *, idle, **kwargs):
        calls.append((list(sets), idle))
        return {k: ("BAD", "bad product") if k == "1" else ("OK", "") for k in sets}
    monkeypatch.setattr(preflight.gpu_check, "_probe", probe)
    monkeypatch.setattr(preflight.gpu_check, "AGAIN_AFTER", 0)
    return preflight, calls


def test_busy_workers_skipped_and_pair_uses_copy_probe(device_check, tmp_path):
    check, calls = device_check
    proc = tmp_path / "314"
    proc.mkdir()
    (proc / "cmdline").write_bytes(b"python\0-m\0sdrl\0--config\0x\0queue\0worker\0--wait\0")
    (proc / "environ").write_bytes(b"SDRL_LOG_DIR=volume/logs\0CUDA_VISIBLE_DEVICES=0\0")
    workers = list(check.current_workers("volume/logs", tmp_path))
    assert workers == [["0"]] and not list(check.current_workers("elsewhere/logs", tmp_path))
    assert check.select(["0", "1", "2", "3"], 1, workers) == (1, ["2", "3"])
    assert calls == [(["1", "2", "3"], True), (["1"], True), (["2", "3"], False), (["all"], False)]
    calls.clear()
    assert check.select(["0"], 1, workers) == (0, []) and not calls


def test_broken_pair_does_not_block_independent_worker(device_check, monkeypatch):
    check, _ = device_check
    monkeypatch.setattr(check.gpu_check, "node_fault", lambda **kw: "bad copy")
    assert check.select(["2", "3", "4"], 1, []) == (0, ["4"])


def test_eight_slots_recheck_only_bad_devices_and_preserve_running_pair(device_check):
    check, calls = device_check
    ids = list(map(str, range(8)))
    pairs, ready = check.select(ids, 2, [["2", "3"]])
    assert pairs == 1 and ready == ["0", "4", "5", "6", "7"]
    assert calls[:2] == [(["0", "1", "4", "5", "6", "7"], True), (["1"], True)]


@pytest.fixture
def launch(tmp_path):
    repo, work = tmp_path / "repo", tmp_path / "shared"
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    work.mkdir()
    (work / ".setup.done").write_text("test test test \n")
    native = "good_gpus() {" in (repo / "scripts/run.sh").read_text()
    with (repo / "scripts/h100/gpu_check.py").open("a") as stream:
        stream.write("""
def _probe(sets, *, idle, **kwargs):
    if idle:
        with (Path(os.environ["SDRL_WORK"]) / "checks").open("a") as f:
            print("standalone", ",".join(sets), file=f)
    return {i: ("BAD", "wrong answer") if i == "1" else ("OK", "") for i in sets}
""")
    py = tmp_path / "python"
    py.write_text("""#!/bin/bash
case " $* " in
  *" -c "*"build_queue"*) echo 0 ;;
  *"/h100/preflight.py "*) exec "$TEST_PY" "$@" ;;
  *" -m sdrl.gpu_check --idle "*) echo "native ${!#}" >> "$SDRL_WORK/checks"
      if [ "${!#}" = 1 ]; then exit 4; fi
      echo '0,2'; exit 3 ;;
  *" queue worker --wait "*) echo "$CUDA_VISIBLE_DEVICES" >> "$SDRL_WORK/starts"; exit "$WORKER_RC" ;;
  *" report --out "*) echo "== status" > "${!#}" ;;
  *"short_report.py"*) echo short ;;
esac
""")
    py.chmod(0o755)
    sleep = tmp_path / "sleep"
    sleep.write_text("#!/bin/sh\nexit 0\n")
    sleep.chmod(0o755)
    def run(*action, gpus="0,1,2", status=0):
        env = dict(PATH=f"{tmp_path}:{os.environ['PATH']}", GROUP_VOLUME=str(tmp_path), SDRL_PYTHON=str(py),
                   SDRL_USER="test", SDRL_WORK=str(work), SDRL_LOCK_ROOT=str(tmp_path), SDRL_ALLOW_ANY_WORK="1", GPUS=gpus, PAIRS="1", TEST_PY=sys.executable,
                   GPU_CHECK_AGAIN="0", CUDA_VISIBLE_DEVICES="", WORKER_RC=str(status))
        return subprocess.run(["bash", "scripts/run.sh", *action], cwd=repo, env=env, timeout=15,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return run, work, native


def test_real_launcher_preflight_runs_once_and_preserves_worker_exit(launch):
    run, work, native = launch
    result = run(status=37)
    assert result.returncode == 37, result.stdout
    checks = (work / "checks").read_text().splitlines()
    assert checks == (["native 0 1 2"] if native else ["standalone 0,1,2", "standalone 1"])
    assert (work / "starts").read_text().splitlines() == ["0,2"]


def test_no_device_takes_no_lease_and_status_or_report_skip_the_probe(launch):
    run, work, _ = launch
    for action in ("status", "report"):
        assert run(action).returncode == 0
    assert not (work / "checks").exists()
    result = run(gpus="1")
    assert result.returncode == 5 and not (work / "starts").exists(), result.stdout
    assert not (work / "runs/.failures").exists()
