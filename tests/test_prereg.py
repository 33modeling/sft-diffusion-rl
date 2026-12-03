"""configs/prereg.json names the hypotheses and conditions of design v0.2.0 and the sha256 of the configs, the data
and the calibration file as they are."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_prereg_matches_files():
    from sdrl.util import read_json, sha256_file
    pre = read_json(ROOT / "configs" / "prereg.json")
    for path, digest in pre["config_sha256"].items():
        assert sha256_file(ROOT / path) == digest, f"{path} changed after registration: record the change"
    assert pre["data_sha256"] == read_json(ROOT / "data" / "processed" / "manifest.json")["processed_sha256"]
    assert pre["calibration_sha256"] == sha256_file(ROOT / "data" / "calibration" / "approaches.json")
    assert pre["near_duplicates_sha256"] == sha256_file(ROOT / "data" / "processed" / "near_duplicates.json")
    assert any("amendment before any run" in h for h in pre["registration_history"])
    h = pre["hypotheses"]
    assert h["H1"]["comparison"] == "B > D" and h["H2"]["comparison"] == "B > C'"
    assert h["H3"]["comparison"] == "B > C' and B > A" and "AUC" in h["H4"]["metric"]
    assert set(pre["conditions"]) == {"A", "B", "C", "C'", "D", "E"}
    main = read_json(ROOT / "configs" / "main.json")
    assert main["conditions"] == ["A", "B", "C", "Cp", "D", "E"] and main["eval"]["samples_grpo"] >= 64
