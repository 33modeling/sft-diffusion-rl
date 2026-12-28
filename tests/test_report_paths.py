"""Report routing and worker log lookup without a cluster or model downloads."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from sdrl.status import worker_log_line

ROOT = Path(__file__).resolve().parents[1]


def test_worker_tail_reads_only_its_log(tmp_path, monkeypatch):
    def fail(*args):
        raise AssertionError("worker status must not scan the log directory")

    model = {"log_dir": tmp_path}
    w = {"host": "node1", "visible": "0,1"}
    (tmp_path / "queue-node10-gpu0-1.log").write_text("other worker")
    monkeypatch.setattr(os, "scandir", fail)
    assert worker_log_line(model, w) is None
    (tmp_path / "queue-node1-gpu0-1.log").write_text("first\nlast\n\n")
    assert worker_log_line(model, w) == "last"


def test_report_paths(tmp_path):
    repo, work = tmp_path / "repo", tmp_path / "shared work"
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    legacy = work / "logs/report-old.txt"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("existing")
    # Replace the analysis commands, keeping the real short-report formatter.
    py = tmp_path / "python"
    py.write_text(f"""#!/bin/bash
if [[ $1 == *short_report.py ]]; then exec "{sys.executable}" "$@"; fi
while [[ $# -gt 1 && $1 != --out ]]; do shift; done
[[ $1 == --out ]] || exit 1
echo "== status" > "$2"
""")
    py.chmod(0o755)
    env = dict(PATH=os.environ["PATH"], GROUP_VOLUME=str(tmp_path), SDRL_PYTHON=str(py),
               SDRL_USER="test", SDRL_WORK=str(work))
    subprocess.run(["bash", "scripts/run.sh", "report"], cwd=repo, env=env, timeout=30, check=True)
    short, = (work / "reports").glob("*/*-short.txt")
    assert short.stat().st_size > 0
    full = short.with_name(short.name.replace("-short.txt", ".txt"))
    assert full.read_text() == "== status\n"
    assert legacy.read_text() == "existing"
    assert list(legacy.parent.glob("*report*")) == [legacy]
