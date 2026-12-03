"""Every module compiles; the CLI commands run.sh calls (status, dry-run, retry-failed, report, prompts) run on the
real configuration; the data file matches its manifest and no pool problem is in an evaluation set."""
import json
from pathlib import Path
import py_compile

ROOT = Path(__file__).resolve().parents[1]


def test_compile_and_cli(tmp_path, capsys):
    for path in sorted((ROOT / "src" / "sdrl").rglob("*.py")):
        py_compile.compile(str(path), doraise=True)
    from sdrl.cli import main
    config = tmp_path / "c.json"
    config.write_text(json.dumps({"paths": {"runs": str(tmp_path / "runs")}}))
    configs = f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'},{config}"
    for argv in (["queue", "status"], ["queue", "status", "--all-nodes"], ["queue", "dry-run"], ["queue", "retry-failed"],
                 ["prompts"], ["report", "--out", str(tmp_path / "r.txt")]):
        main(["--config", configs, "--root", str(ROOT), *argv])
    out = capsys.readouterr().out
    assert "sft-diffusion-rl status" in out and "GPU-hours" in out and "cleared 0 failure record(s)" in out
    report = (tmp_path / "r.txt").read_text()
    assert "== status" in report and "== failures" in report and "== pilot decision" in report
    assert "judge calibration" in report


def test_data_manifest_pools_and_overlap():
    from sdrl.data import Dataset, normalize
    from sdrl.grid import load_config
    from sdrl.util import read_json, sha256_file
    m = read_json(ROOT / "data" / "processed" / "manifest.json")
    assert sha256_file(ROOT / "data" / "processed" / "processed.json") == m["processed_sha256"]
    d = Dataset.load(ROOT / "data" / "processed" / "processed.json", cfg=load_config())
    evals = d.eval_questions()
    for task, size in (("gsm8k", 7473), ("math", 7495)):    # MATH levels 1-5: 1 problem also in MATH-500, dropped
        ids, info = d.pool(task)
        assert len(ids) == size and not any(normalize(d.problem(i)["question"]) in evals for i in ids)
    assert {d.problem(i)["level"] for i in d.pool("math")[0]} == {1, 2, 3, 4, 5}
    assert len(d.eval_set("math500")) == 500 and len(d.eval_set("gsm8k")) == 1319
    assert all(r["solution"] for r in d.eval_set("math500") + d.eval_set("gsm8k"))   # held-out loss references
    cal = read_json(ROOT / "data" / "calibration" / "approaches.json")
    assert len(cal["items"]) == 446 and cal["source"]["revision"].startswith("9057288")
    from sdrl.scoring import score
    sample = [d.problem(i) for i in d.pool("gsm8k")[0][:50]] + [d.problem(i) for i in d.pool("math")[0][:200]]
    assert all(score(p["solution"], p["gold"])["correct"] for p in sample)   # references pass the answer rule
