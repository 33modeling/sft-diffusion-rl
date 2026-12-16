"""What the manuscript's figures read from the report (analysis only, stored outputs): the pass@k list per seed and
condition, the approach count per seed at every tracked update, and the count of approach values next to the count
of pass@1 values. The reader is the paper repository's paper/figures/make_figure_data.py; its copy at commit c22708b
is tests/fixtures/make_figure_data.py and is run here on the report of planted run files, without --runs."""
import subprocess
import sys
from pathlib import Path

import pytest

from test_v04 import plant

ROOT = Path(__file__).resolve().parents[1]
STEPS = list(range(25, 201, 25))


@pytest.fixture
def ctx(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


def curve(base, n):
    return [round(min(1.0, base + 0.004 * k), 6) for k in range(n)]


def plant_primary(c, lagging=("B", 44, 200)):
    """Finished run files of the primary study; the track/judge value of one (condition, seed, update) is absent."""
    from sdrl.grid import grpo_id
    st = next(s for s in c.cfg["studies"] if s["name"] == "primary")
    for ci, cond in enumerate(c.cfg["conditions"]):
        for seed in st["seeds"]:
            base = 0.30 + 0.01 * ci + 0.0005 * seed
            rid = grpo_id(st, cond, seed)
            sid = rid.replace("grpo/", "sft/", 1)
            head = {"study": "primary", "condition": cond, "seed": seed}
            plant(c, sid + "/eval", {**head, "phase": "sft", "pass@1": base, "pass@k": curve(base, 16),
                                     "pass@k_auc": 1.0})
            plant(c, rid + "/eval", {**head, "phase": "grpo", "pass@1": base + 0.05, "pass@k": curve(base + 0.05, 64),
                                     "pass@k_auc": 2.0})
            plant(c, rid, {**head, "train_rewards": [{"update": u, "reward_mean": 0.2 + 0.001 * u,
                                                      "identical_groups": 0.5} for u in range(1, 201)],
                           "curve": [{"updates": [u - 24, u], "reward": 0.2 + 0.001 * u, "identical_groups": 0.5}
                                     for u in STEPS]})
            plant(c, rid + "/track", {**head, "snapshots": [{"step": u, "pass@1": base + u / 10000,
                                                             "pass@k": curve(base + u / 10000, 16),
                                                             "adapter_sha256": "0" * 64} for u in STEPS]})
            plant(c, rid + "/track/judge", {**head, "sets": {
                f"u{u}": {"approaches": 2.0 + 0.1 * ci + 0.001 * seed + u / 1000, "problems": 100, "pairs": 10}
                for u in STEPS if (cond, seed, u) != lagging}})
    return st


def test_report_values_and_the_figure_reader(ctx, tmp_path):
    from sdrl.analysis import write_analysis
    from sdrl.grid import grpo_id, label
    from sdrl.util import read_json, read_jsonl
    st = plant_primary(ctx)
    write_analysis(ctx)
    out = ctx.runs / "analysis"
    study = read_json(out / "analysis.json")["studies"]["primary"]
    for cond in ctx.cfg["conditions"]:
        for seed in st["seeds"]:
            rid = grpo_id(st, cond, seed)
            before = study["per_seed"][f"sft {label(cond)}"][str(seed)]
            after = study["per_seed"][f"grpo {label(cond)}"][str(seed)]
            assert before["pass@k"] == ctx.complete(rid.replace("grpo/", "sft/", 1) + "/eval")["pass@k"]
            assert after["pass@k"] == ctx.complete(rid + "/eval")["pass@k"]
            assert len(before["pass@k"]) == 16 and len(after["pass@k"]) == 64
            assert abs(after["pass@1"] - 100 * after["pass@k"][0]) < 1e-6          # metrics unchanged next to it
    tracking = study["exploratory"]["tracking"]
    n = len(st["seeds"])
    for cond in ctx.cfg["conditions"]:
        for u in STEPS:
            point = tracking[label(cond)][str(u)]
            sets = {s: ctx.complete(grpo_id(st, cond, s) + "/track/judge")["sets"] for s in st["seeds"]}
            want = {str(s): v[f"u{u}"]["approaches"] for s, v in sets.items() if f"u{u}" in v}
            assert point["approaches_per_seed"] == want and point["n_approaches"] == len(want) and point["n"] == n
            assert abs(point["approaches"] - sum(want.values()) / len(want)) < 1e-9
    last = tracking["B"]["200"]
    assert last["n"] == n and last["n_approaches"] == n - 1 and "44" not in last["approaches_per_seed"]
    rows = [r for r in read_jsonl(out / "intermediate.jsonl") if r["study"] == "primary" and r["series"] == "heldout_eval"]
    assert len(rows) == 6 * n * len(STEPS) and all(r["status"] == "measured" for r in rows)
    lag = next(r for r in rows if (r["condition"], r["seed"], r["update"]) == ("B", 44, 200))
    assert lag["approaches"] is None and lag["pass@1"] is not None        # an unmeasured value stays unmeasured
    assert sum(r["approaches"] is None for r in rows) == 1

    # the paper repository's reader on these two files only
    data = tmp_path / "data"
    run = subprocess.run([sys.executable, str(ROOT / "tests" / "fixtures" / "make_figure_data.py"), "--analysis",
                          str(out / "analysis.json"), "--intermediate", str(out / "intermediate.jsonl"),
                          "--out", str(data)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "MISSING" not in run.stdout
    assert "passk_after.dat: from analysis.json per_seed" in run.stdout
    assert "passk_before.dat: from analysis.json per_seed" in run.stdout
    assert "per-seed values from intermediate.jsonl (key approaches)" in run.stdout
    assert "\\def\\FigApproachRange{1}" in (data / "available.tex").read_text()

    def table(name):
        lines = (data / name).read_text().splitlines()
        head = lines[0].split()
        return [dict(zip(head, x.split())) for x in lines[1:]]
    after = table("passk_after.dat")
    assert [int(r["k"]) for r in after] == list(range(1, 65)) and all(r["B_n"] == str(n) for r in after)
    values = [100 * ctx.complete(grpo_id(st, "B", s) + "/eval")["pass@k"][0] for s in st["seeds"]]
    assert abs(float(after[0]["B_mean"]) - sum(values) / n) < 1e-3
    assert abs(float(after[0]["B_min"]) - min(values)) < 1e-3 and abs(float(after[0]["B_max"]) - max(values)) < 1e-3
    assert [int(r["k"]) for r in table("passk_before.dat")] == list(range(1, 17))
    appr = {int(r["update"]): r for r in table("track_approaches.dat")}
    assert sorted(appr) == STEPS and appr[200]["B_n"] == str(n - 1) and appr[175]["B_n"] == str(n)
    assert float(appr[25]["Cp_min"]) < float(appr[25]["Cp_mean"]) < float(appr[25]["Cp_max"])
