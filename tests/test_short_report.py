"""scripts/short_report.py: the copy of a report that is pasted into Overleaf."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "short_report.py"


def big_report():
    lines = ["== report 2026-12-24 code abc", "", "== status", "┃ LEFT 1 of 9   RUNNING 0   DONE 8   FAILED 1   WAITING 0"]
    lines += [f"   task/{i} done" for i in range(5000)] + ["  task/x STOPPED · CUDA error"]
    for part in ("design v4 (acc)", "sft-diffusion-v1.0: newest"):
        lines += ["", f"== {part}", "  H1 pass@1 B-D  n 8  mean 4.18  p 0.0000  p_holm 0.0001 -> supported"]
        lines += [f"{part[:9]} table row {i} 12.34 56.78" for i in range(3000)]
    lines += ["  H2 pass@1 B-C  n 8  mean -2.55  p 0.9914  p_holm 0.9914 -> not supported", "", "== measured hours"]
    lines += ['{"task": "a", "hours": 1.0}'] * 4000
    lines += ["", "== failures (runs/.failures)", "-- task/x (2x, n1:gpu0:pid1, 2026-12-24)", "RuntimeError: CUDA error"]
    return "\n".join(lines) + "\n"


def test_short_copy_fits_and_keeps_what_matters(tmp_path):
    full = tmp_path / "report-n1.txt"
    full.write_text(big_report())
    out = subprocess.run([sys.executable, str(SCRIPT), str(full)], capture_output=True, text=True, check=True).stdout
    short = tmp_path / "report-n1-short.txt"
    assert str(short) in out and full.read_text() == big_report()
    text = short.read_text()
    assert 30_000 < len(text.encode()) <= 60_000
    for must in ("LEFT 1 of 9", "task/x STOPPED", "p_holm 0.0001 -> supported", "p_holm 0.9914 -> not supported",
                 "-- task/x (2x", "RuntimeError: CUDA error", "only in the full file: measured hours"):
        assert must in text
    source = set(big_report().splitlines())
    own = [x for x in text.splitlines() if x.strip() and x not in source]
    assert all("full file" in x for x in own)                 # nothing rewritten: every other line is copied
    assert text.count("sft-diffu table") > text.count("design v4 table")     # the newest study first


def test_a_small_report_is_kept_whole(tmp_path):
    full = tmp_path / "r.txt"
    full.write_text("== report x\n\n== design v4\nR1  supported  estimate +5.24pp  Holm 0.0000\nrow 1.0\n")
    subprocess.run([sys.executable, str(SCRIPT), str(full)], check=True, capture_output=True)
    text = (tmp_path / "r-short.txt").read_text()
    assert "row 1.0" in text and "lines of this part only" not in text


def test_many_parts_stay_below_the_limit(tmp_path):
    lines = ["== report x"]
    for i in range(160):
        lines += ["", f"== part {i} " + "n" * 60, "=" * 100, *[f"  row {j} of part {i} 12.34 56.78" for j in range(60)]]
        lines += [f"===== FILE paper/{i}{'x' * 30}.json bytes=1 =====", "{}"]
    full = tmp_path / "r.txt"
    full.write_text("\n".join(lines) + "\n")
    subprocess.run([sys.executable, str(SCRIPT), str(full)], check=True, capture_output=True)
    text = (tmp_path / "r-short.txt").read_text()
    assert 50_000 < len(text.encode()) <= 60_000 and "=" * 100 not in text
    assert all(f"== part {i} " in text for i in range(160))


def test_failures_do_not_push_the_results_out(tmp_path):
    """2026-12-30: thousands of failure lines filled the copy and no table was left."""
    lines = ["== report x", "", "== status"] + [f"  task/{i} STOPPED: RuntimeError: CUDA error" for i in range(4000)]
    lines += ["┃ LEFT 9 of 99   RUNNING 0   DONE 90   FAILED 9   WAITING 0"]
    lines += ["", "===== UNFINISHED TASKS ====="] + [f"  log {i} Error" for i in range(4000)]
    for name in ("design v24 (reward)", "design v29 (instruction)", "sft-diffusion-v1.1", "design v4 (acc)"):
        lines += ["", f"== {name}", f"  T1 {name} p 0.0100 -> supported"] + [f"  {name} row {i} 12.34" for i in range(40)]
    lines += ["  T2 not measured: mean - pairs 0/16 -> incomplete (0/16 pairs)"]
    full = tmp_path / "r.txt"
    full.write_text("\n".join(lines) + "\n")
    subprocess.run([sys.executable, str(SCRIPT), str(full)], check=True, capture_output=True)
    text = (tmp_path / "r-short.txt").read_text()
    assert len(text.encode()) <= 60_000 and "LEFT 9 of 99" in text
    for name in ("design v24 (reward)", "design v29 (instruction)", "sft-diffusion-v1.1", "design v4 (acc)"):
        assert f"T1 {name} p 0.0100" in text and f"{name} row 39 12.34" in text
    assert sum(len(x.encode()) + 1 for x in text.splitlines() if "Error" in x) <= 6_000
