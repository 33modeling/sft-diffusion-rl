"""sft-diffusion-v0.8 (src/sdrl/v08.py): the queue additions and their isolation, the repeated lists, coverage at N
from planted judgments, and the registration. The end-to-end run on tiny CPU models is
tests/test_e2e_tiny.py::test_v08_solution_paths."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ctx(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


def full(ctx):
    return ctx


def test_queue_v08_isolated_counts_and_hours(ctx):
    from sdrl.grid import Context, build_queue
    on = full(ctx)
    q = build_queue(on)
    off = Context({**on.cfg, "v08": {**on.cfg["v08"], "enabled": False}}, root=ROOT)
    off.runs = on.runs
    v08 = [t for t in q if t["id"].startswith("v08/")]
    assert [t for t in q if not t["id"].startswith("v08/")] == build_queue(off)      # nothing else changes
    rest = [t for t in q if not t["id"].startswith(("v10/", "v12/", "v13/", "v14/"))]                         # v1.0 is listed after v0.8 (test_v10.py)
    assert rest[-len(v08):] == v08                                                   # listed last of v0.x
    ids = {t["id"] for t in q}
    assert len(ids) == len(q) and all(d in ids for t in v08 for d in t["deps"])
    assert not any(t["kind"].endswith(("generate", "gen")) for t in v08)             # no new generation
    assert [t["kind"] for t in v08].count("v08_select") == 1 and v08[0]["deps"] == ["select/math/g1"]
    runs = [t for t in v08 if t["kind"] == "grpo"]
    assert len(runs) == 2 * 8 and {t["params"]["study"] for t in runs} == {"primary-paths"}
    assert {t["params"]["condition"] for t in runs} == {"P1", "P2"}
    assert {t["params"]["seed"] for t in runs} == set(on.cfg["studies"][0]["seeds"])
    for cond in ("P1", "P2"):
        s = next(t for t in v08 if t["id"] == f"v08/sft/qwen2.5-1.5b/math/{cond}/s11")
        assert s["params"]["match"] == "B" and s["params"]["match_study"] == "primary" and s["params"]["k"] == 4
        assert s["params"]["select"] == "v08/select/paths/math/g1" and s["params"]["select"] in s["deps"]
    assert sum(t["kind"] == "track" for t in v08) == 16
    hours = sum(t["hours"] * t["gpus"] for t in v08)
    assert abs(hours - 63.9) < 0.3, hours


def test_bad_settings_become_one_error_task(ctx):
    from sdrl.grid import Context, build_queue
    on = full(ctx)
    bad = Context({**on.cfg, "v08": {**on.cfg["v08"], "distinct": {"P1": 3}}}, root=ROOT)
    bad.runs = on.runs
    v08 = [t for t in build_queue(bad) if t["id"].startswith("v08/")]
    assert [t["id"] for t in v08] == ["v08/queue-error"] and "divide" in v08[0]["params"]["error"]


def test_repeated_lists():
    from sdrl.v08 import repeated
    assert repeated(["a", "b", "c", "d"], 1, 4) == ["a"] * 4
    assert repeated(["a", "b", "c", "d"], 2, 4) == ["a", "b", "a", "b"]
    assert repeated(["a", "b", "c", "d"], 4, 4) == ["a", "b", "c", "d"]
    for n, k, texts in ((3, 4, "abcd"), (2, 4, "a"), (0, 4, "abcd")):
        with pytest.raises(ValueError):
            repeated(list(texts), n, k)


def test_coverage_curve_from_stored_judgments():
    from sdrl.judge import pair_key
    from sdrl.v08 import coverage_curve, set_coverage
    q, m = "problem", "judge"
    # correct solutions at samples 1, 2, 5 and 9: u and v are the same approach, w and x are two more
    samples = [(1, "u"), (2, "v"), (5, "w"), (9, "x")]
    same = {("u", "v"): True, ("u", "w"): False, ("v", "w"): False, ("u", "x"): False, ("v", "x"): False,
            ("w", "x"): False}
    data = {pair_key(m, q, a, b): {"same": s} for (a, b), s in same.items()}
    c = coverage_curve(samples, q, m, data, 12)
    assert c == [0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3]
    assert coverage_curve([], q, m, data, 4) == [0, 0, 0, 0]
    assert coverage_curve([(0, "A b"), (3, "a  B")], q, m, {}, 4) == [1, 1, 1, 1]     # equal after normalisation
    assert coverage_curve([(0, "u"), (1, "z")], q, m, data, 4) is None                # a pair without a judgment
    rows = [{"id": "p1", "j": j, "text": t, "correct": True} for j, t in samples] + \
           [{"id": "p1", "j": 0, "text": "bad", "correct": False}, {"id": "p3", "j": 0, "text": "u", "correct": True},
            {"id": "p3", "j": 1, "text": "z", "correct": True}]
    r = set_coverage(rows, ["p1", "p2", "p3"], lambda i: q, "id", "correct", m, data, 12)
    assert r["problems"] == 2 and r["left_out"] == 1                                   # p2 has no correct sample: zero
    assert r["coverage"][0] == 0 and r["coverage"][1] == 0.5 and r["coverage"][-1] == 1.5
    assert all(a <= b for a, b in zip(r["coverage"], r["coverage"][1:]))


def test_prereg_v08_registered():
    from sdrl.util import read_json, sha256_file
    pre = read_json(ROOT / "configs" / "prereg.json")
    v = pre["v08"]
    assert v["registered_before_any_v08_run"] is True and set(v["hypotheses"]) == {"H20", "H21"}
    for path, digest in v["files_sha256"].items():
        assert sha256_file(ROOT / path) == digest, path


def test_names_in_ascii_and_status_rows():
    from sdrl import status
    from sdrl.grid import CONDITION_SOURCE
    from sdrl.v08 import SOURCES
    assert (ROOT / "src" / "sdrl" / "v08.py").read_text().isascii()
    assert status._study("v08-students") == "v0.8" and {b for b, *_ in status.BLOCKS} >= {"v08-select", "v08-students"}
    m = status.EXP_RE.match("v08/grpo/qwen2.5-1.5b/math/P1/s11/eval")
    assert m and m.group(1) == "v08" and m.group(4) == "P1"
    assert all(CONDITION_SOURCE[c] == s for c, s in SOURCES.items())
