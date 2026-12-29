"""Every module compiles; the CLI commands run.sh calls (status, dry-run, retry-failed, report, prompts) run on the
real configuration; the data file matches its manifest, no pool problem is in an evaluation set and the near-duplicate
list (committed, recomputed by the data task) is applied."""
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
    for argv in (["queue", "status"], ["queue", "status", "--all-nodes"], ["queue", "dry-run"], ["queue", "retry-failed"], ["queue", "restart-failed"],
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
    # MATH levels 1-5: 7,496 problems; 1 equal to a MATH-500 question after normalization and 16 near-duplicates with
    # the same gold answer (data.NEAR_DUP) dropped; GSM8K: none
    for task, size, near in (("gsm8k", 7473, 0), ("math", 7479, 16)):
        ids, info = d.pool(task)
        assert len(ids) == size and not any(normalize(d.problem(i)["question"]) in evals for i in ids)
        assert len(info["dropped_near_duplicate"]) == near and info["near_duplicate_list"]
    assert "math:algebra:train:1509" in m["near_duplicates"]["dropped"]          # = MATH-500 237, reworded
    assert m["near_duplicates"]["sha256"] == sha256_file(ROOT / "data" / "processed" / "near_duplicates.json")
    assert m["near_duplicates"]["counts"]["math"]["dropped_same_gold"] == 16
    assert {d.problem(i)["level"] for i in d.pool("math")[0]} == {1, 2, 3, 4, 5}
    assert len(d.eval_set("math500")) == 500 and len(d.eval_set("gsm8k")) == 1319
    assert all(r["solution"] for r in d.eval_set("math500") + d.eval_set("gsm8k"))   # held-out loss references
    cal = read_json(ROOT / "data" / "calibration" / "approaches.json")
    assert len(cal["items"]) == 446 and cal["source"]["revision"].startswith("9057288")
    from sdrl.scoring import score
    sample = [d.problem(i) for i in d.pool("gsm8k")[0][:50]] + [d.problem(i) for i in d.pool("math")[0][:200]]
    assert all(score(p["solution"], p["gold"])["correct"] for p in sample)   # references pass the answer rule


def test_generator_runtime_settings_override(monkeypatch):
    """generators.<g>.runtime replaces runtime fields for that generator only (e.g. Dream on the CPU of a small-GPU
    machine while the students use the GPU)."""
    from sdrl import grid, runtime
    seen = []
    monkeypatch.setattr(runtime, "load", lambda kind, model, settings, **kw: seen.append((model, settings)) or type("R", (), {})())
    cfg = grid.load_config(None, {"generators": {"diffusion": {"runtime": {"device": "cpu"}}}})
    ctx = grid.Context(cfg)
    ctx.revision = lambda repo: None
    grid.generator_runtime(ctx, "diffusion", "math")
    grid.generator_runtime(ctx, "ar", "math")
    assert seen[0][1]["device"] == "cpu" and seen[0][1]["dtype"] == cfg["runtime"]["dtype"]
    assert seen[1][1]["device"] == cfg["runtime"]["device"] and "runtime" not in cfg["generators"]["ar"]


def test_final_status_rejects_unfinished_queue(tmp_path, capsys, monkeypatch):
    import pytest
    from sdrl import cli, grid
    config = tmp_path / "c.json"
    config.write_text(json.dumps({"paths": {"runs": str(tmp_path / "runs")}}))
    args = ["--config", str(config), "--root", str(ROOT), "queue", "status"]
    rows = [{"state": "done"}, {"state": "ready"}, {"state": "running"}]
    monkeypatch.setattr(grid, "status", lambda *a, **kw: {"records": rows})
    monkeypatch.setattr(grid, "format_status", lambda *a, **kw: "status\n")
    cli.main(args)
    with pytest.raises(SystemExit) as error:
        cli.main(args + ["--require-complete"])
    assert error.value.code == 3 and "2 of 3 tasks unfinished" in capsys.readouterr().err
    rows[:] = rows[:1]
    cli.main(args + ["--require-complete"])
