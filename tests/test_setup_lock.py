"""Run the real H100 launcher in an isolated checkout, without pip, CUDA or a network."""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import pytest


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "mock setup did not reach the expected state"
        time.sleep(0.02)


@pytest.fixture
def launcher(tmp_path):
    repo, work = tmp_path / "repo", tmp_path / "shared volume"
    shutil.copytree(Path(__file__).resolve().parents[1] / "scripts", repo / "scripts")
    work.mkdir()
    py = tmp_path / "fake-python"
    py.write_text("""#!/bin/bash
if [[ $1 == - ]]; then
  cat >/dev/null
  echo "$PPID" >> "$SDRL_WORK/data-check"
  while [[ ! -f "$SDRL_WORK/release" ]]; do /bin/sleep 0.02; done
  exit "$CHECK_RC"
fi
case " $* " in
  *" queue restart-failed "*) echo "setup finished"; exit 19 ;;
esac
""")
    py.chmod(0o755)
    # Accelerate only polling. File mtimes are real, with expired ones set explicitly.
    sleep = tmp_path / "sleep"
    sleep.write_text("""#!/bin/bash
if [[ $1 == 30 ]]; then echo tick >> "$SDRL_WORK/beats"; fi
exec /bin/sleep 0.04
""")
    sleep.chmod(0o755)
    processes = []

    def start(check=0):
        env = dict(PATH=f"{tmp_path}:{os.environ['PATH']}", GROUP_VOLUME=str(tmp_path), SDRL_PYTHON=str(py),
                   SDRL_USER="test", SDRL_WORK=str(work), CHECK_RC=str(check), BASE_PYTHON="/bin/false")
        p = subprocess.Popen(["bash", "scripts/run.sh"], cwd=repo, env=env, start_new_session=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        processes.append(p)
        return p

    try:
        yield work, start
    finally:
        (work / "release").touch()
        for p in processes:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.communicate(timeout=5)


@pytest.mark.parametrize("owner", [None, "former-node 99", "former-node stale-token 99"])
def test_stale_setup_is_reclaimed(launcher, owner):
    work, start = launcher
    lock = work / ".setup.lock"
    lock.mkdir()
    old = lock
    if owner:
        old = lock / "owner"
        old.write_text(owner)
        (lock / "stamp.next").write_text("unfinished")
    os.utime(old, (1, 1))
    (work / "release").touch()
    p = start()
    text = p.communicate(timeout=6)[0]
    assert p.returncode == 19 and "setup finished" in text, text
    assert not lock.exists() and (work / ".setup.done").is_file()
    assert (work / ".python").read_text().strip().endswith("fake-python")


def test_setup_replacement_survives_old_heartbeat_and_exit(launcher):
    work, start = launcher
    lock = work / ".setup.lock"
    p = start()
    wait_until(lambda: (work / "data-check").is_file() and (work / "beats").is_file())
    # Even the same owner text must not grant access to a replacement directory.
    token = (lock / "owner").read_text()
    lock.rename(work / "old-lock")
    lock.mkdir()
    owner = lock / "owner"
    owner.write_text(token)
    os.utime(owner, (1, 1))
    time.sleep(0.2)
    (work / "release").touch()
    text = p.communicate(timeout=6)[0]
    assert p.returncode != 0 and "ownership changed" in text, text
    assert owner.read_text() == token and owner.stat().st_mtime == 1
    assert not (work / ".setup.done").exists() and not (work / ".python").exists()


def test_orphan_heartbeat_stops_and_another_node_can_recover(launcher):
    work, start = launcher
    owner = work / ".setup.lock/owner"
    p = start()
    wait_until(lambda: (work / "data-check").is_file() and (work / "beats").is_file())
    p.kill()  # only the launcher dies. Its background heartbeat is deliberately left running.
    p.wait(timeout=5)
    (work / "release").touch()
    p.communicate(timeout=5)
    time.sleep(0.1)
    beats = (work / "beats").read_bytes()
    os.utime(owner, (1, 1))
    time.sleep(0.2)
    assert owner.stat().st_mtime == 1 and (work / "beats").read_bytes() == beats
    q = start()
    text = q.communicate(timeout=6)[0]
    assert q.returncode == 19 and "setup finished" in text, text
    assert not owner.parent.exists()


def test_failing_setup_does_not_publish_and_releases(launcher):
    work, start = launcher
    (work / "release").touch()
    p = start(check=17)
    text = p.communicate(timeout=6)[0]
    assert p.returncode == 17, text
    assert not (work / ".setup.lock").exists()
    assert not (work / ".setup.done").exists() and not (work / ".python").exists()


@pytest.mark.parametrize("own", [True, False])
def test_a_dead_setup_is_recognised_only_on_its_own_node(launcher, own):
    """Two nodes can have the same host name: a process id that is unknown here says nothing about the other node."""
    from sdrl.lease import node_id
    work, start = launcher
    lock = work / ".setup.lock"
    lock.mkdir()
    node = node_id() if own else "another-boot/pid:[1]"
    (lock / "owner").write_text(f"{os.uname().nodename.split('.')[0]} token {node} 1 999999999\n")
    (work / "release").touch()
    p = start()
    if own:                  # a fresh heartbeat of a process that is gone from this node: taken at once
        text = p.communicate(timeout=6)[0]
        assert p.returncode == 19 and "setup finished" in text, text
        return
    time.sleep(1.5)
    assert p.poll() is None and "another-boot" in (lock / "owner").read_text()
    os.utime(lock / "owner", (1, 1))         # its heartbeat stopped
    text = p.communicate(timeout=6)[0]
    assert p.returncode == 19 and "setup finished" in text, text
