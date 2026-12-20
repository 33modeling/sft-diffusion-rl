"""12-20: a STOPPED task stayed stopped across the update that fixed it, or was stopped again by a worker on old code."""
import json
import subprocess

from sdrl.lease import Leases


def record(leases, task, *, count, code, resets=0):
    leases.failure_path(task).write_text(json.dumps({"task": task["id"], "pair": task["pair"], "count": count,
                                                     "code": code, "resets": resets, "worker": "n1:0:1"}))


def task(name):
    return {"pair": "sdrl", "id": name}


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    heads = []
    for name in ("a", "b"):
        (root / name).write_text(name)
        git(root, "add", name)
        git(root, "commit", "-q", "-m", name)
        heads.append(git(root, "rev-parse", "--short", "HEAD"))
    return root, heads


def test_record_of_code_git_cannot_place_counts_as_older(tmp_path):
    leases = Leases(tmp_path / "runs")
    leases.code = "abc1234"
    t = task("planned/gen-sft/math")
    record(leases, t, count=2, code="0ld0ld0", resets=2)       # no git here: a shallow clone behaves the same
    assert leases.restart_failures(tmp_path) == {"new_code": 1, "retried": 0, "kept": 0}
    assert not leases.failed(t)


def test_same_code_keeps_the_bounded_resets(tmp_path):
    leases = Leases(tmp_path / "runs")
    leases.code = "abc1234"
    t = task("x")
    record(leases, t, count=2, code="abc1234", resets=2)
    assert leases.restart_failures(tmp_path)["kept"] == 1
    assert leases.drop_older_failures(tmp_path) == 0
    assert leases.failed(t)


def test_record_of_newer_code_is_kept(tmp_path):
    root, (old, new) = repo(tmp_path)
    git(root, "checkout", "-q", old)
    leases = Leases(tmp_path / "runs")
    leases.code = old
    t = task("x")
    record(leases, t, count=2, code=new, resets=2)
    assert leases.drop_older_failures(root) == 0
    assert leases.failed(t)


def test_worker_drops_a_stop_written_by_older_code(tmp_path):
    root, (old, new) = repo(tmp_path)
    leases = Leases(tmp_path / "runs")
    leases.code, leases.repo = new, root
    stopped, once = task("planned/gen-sft/math"), task("y")
    record(leases, stopped, count=2, code=old)
    record(leases, once, count=1, code=old)
    assert leases.drop_older_failures() == 1
    assert not leases.failed(stopped)
    assert leases.failure_count(once) == 1      # below the limit: workers retry it anyway


def test_finished_task_keeps_no_failure_count(tmp_path):
    leases = Leases(tmp_path / "runs")
    t = task("planned/annotate/math/shard00")
    record(leases, t, count=1, code="abc1234")
    leases.clear_done(t)
    assert leases.failure_count(t) == 0


def test_worker_without_a_code_version_clears_nothing(tmp_path):
    leases = Leases(tmp_path / "runs")
    t = task("x")
    record(leases, t, count=2, code=None)
    assert leases.drop_older_failures(tmp_path) == 0
    assert leases.failed(t)
