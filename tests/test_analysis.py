"""Analysis on synthetic evaluation and judge records with a planted effect: B beats D, A, C', C and E by 3 points of
pass@1 after GRPO, has 0.5 more approaches before RL than A and C', and the same AUC as A. H1 and H2 are detected with
Holm over {H1, H2}, the secondary tests are recorded, H3 needs both of its tests, H4 non-inferiority holds; the
report text has every section; the pass@k curve, AUC and approach count are computed as registered."""
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]


def plant(ctx, b_gain=3.0, approach_gain=0.5, only_one_h3=False):
    from sdrl.grid import build_queue
    rng = random.Random(0)
    seed_effect = {}
    for t in build_queue(ctx):
        p = t["params"]
        if t["kind"] not in ("eval", "judge") or "study" not in p or p.get("phase") == "track":
            continue
        s = seed_effect.setdefault((p["study"], p["seed"]), rng.gauss(0, 2))
        cond = p["condition"]
        out = ctx.dir(t)
        out.mkdir(parents=True, exist_ok=True)
        if t["kind"] == "eval":
            base = 40 + s + (b_gain if cond == "B" and p["phase"] == "grpo" else 0) + rng.gauss(0, 0.5)
            auc = 70 + s + rng.gauss(0, 0.5)
            rec = {"pass@1": base / 100, "pass@k_auc": auc if p["phase"] == "grpo" else None, "samples": 64,
                   "pass@k": [base / 100] * 64, "entropy": 0.5 + rng.gauss(0, .1), "heldout_loss": 1 + rng.gauss(0, .1),
                   "mixed_groups_first_window": 0.4 + rng.gauss(0, .05),
                   "diversity": {"embedding_distance": 0.2, "equation_sets": 2.0 + rng.gauss(0, 0.05),
                                 "ngram_distance": 0.5, "ngram_distinct": 3.0}}
        else:
            gain = approach_gain if cond == "B" else (approach_gain if only_one_h3 and cond == "Cp" else 0)
            rec = {"approaches": 2.0 + gain + rng.gauss(0, 0.05), "problems": 150}
        (out / "COMPLETE.json").write_text(json.dumps(rec))


def test_planted_effect(tmp_path):
    from sdrl.analysis import report_text, write_analysis
    from sdrl.grid import Context, load_config
    from sdrl import stats
    ctx = Context(load_config(overrides={"paths": {"runs": str(tmp_path / "runs")}}), root=ROOT)
    plant(ctx)
    path, result = write_analysis(ctx)
    r = result["studies"]["primary"]
    assert r["H1"]["n"] == 8 and r["H1"]["supported"] is True and abs(r["H1"]["mean"] - 3) < 1
    assert r["H2"]["comparison"] == "B - C′" and r["H2"]["supported"] is True
    holm = stats.holm({"H1": r["H1"]["p"], "H2": r["H2"]["p"]})
    assert r["H1"]["p_holm"] == holm["H1"] and r["H1"]["p_holm"] >= r["H1"]["p"]
    assert all(v["supported"] for v in r["secondary"].values()) and "p_holm" not in r["secondary"]["B > A"]
    assert r["H3"]["supported"] is True and len(r["H3"]["tests"]) == 2 and len(r["H3"]["auxiliary"]) == 4
    assert r["H4"]["supported"] is True and abs(r["H4"]["mean"]) < 1
    assert result["studies"]["rep-math" if "rep-math" in result["studies"] else "rep-qwen3"]["H1"]["n"] == 5
    assert "outside" in result["studies"]["rep-olmo"]["family"]
    assert r["exploratory"]["predictors"]["entropy"]["runs"] == 48
    text = report_text(result)
    for part in ("== pilot decision", "== intersection", "H1 pass@1 GRPO B-D", "H2 pass@1 GRPO B-C'",
                 "H3 SFT approaches B-C′", "H3 aux. SFT equations", "H4 AUC(1..64)", "sec. pass@1 GRPO B > E",
                 "per-seed values", "exploratory: Spearman", "GPU hours", "judge calibration"):
        assert part in text, part


def test_h3_needs_both_tests(tmp_path):
    from sdrl.analysis import analyze
    from sdrl.grid import Context, load_config
    ctx = Context(load_config(overrides={"paths": {"runs": str(tmp_path / "runs")}}), root=ROOT)
    plant(ctx, only_one_h3=True)        # B beats A but not C' in approaches
    r = analyze(ctx)["studies"]["primary"]
    assert r["H3"]["tests"]["approaches B-A"]["p"] < 0.05 and r["H3"]["tests"]["approaches B-C′"]["p"] > 0.05
    assert r["H3"]["supported"] is False


def test_pass_curve_auc_and_pass1():
    from sdrl.measure import pass_at_k, summarize
    rows = []
    for j in range(64):    # problem p: 16 of 64 correct; problem q: none
        rows.append({"id": "p", "j": j, "text": f"{j} + 1 = {j + 1}\n#### {j + 1}", "tokens": 3, "finished": 1,
                     "correct": int(j % 4 == 0), "lenient": 0, "source": "marker"})
        rows.append({"id": "q", "j": j, "text": "x", "tokens": 1, "finished": 1, "correct": 0, "lenient": 0,
                     "source": "none"})
    s = summarize(rows, samples=64, pass1_samples=4, auc_k=64)
    assert s["pass@1"] == 16 / 128 and s["pass@1_first4"] == 1 / 8
    expected = [(pass_at_k(64, 16, k) + 0.) / 2 for k in range(1, 65)]
    assert all(abs(a - b) < 1e-12 for a, b in zip(s["pass@k"], expected))
    assert abs(s["pass@k_auc"] - 100 * sum(expected) / 64) < 1e-9 and s["pass@k"][-1] == 0.5
    assert abs(pass_at_k(4, 1, 2) - 0.5) < 1e-12
    assert summarize(rows, samples=64, pass1_samples=4, auc_k=0)["pass@k_auc"] is None
    # diversity only on the first 16 samples: 4 correct there
    assert s["diversity"]["problems_with_2_correct"] == 1 and s["diversity"]["equation_sets"] == 4


def test_null_effect_is_not_supported():
    from sdrl import stats
    rng = random.Random(1)
    diffs = [rng.gauss(0, 1) for _ in range(8)]
    r = stats.paired_t(diffs, "greater")
    assert r["p"] > 0.05 or abs(r["mean"]) > 0.5
    assert stats.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
