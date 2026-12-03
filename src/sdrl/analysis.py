"""Registered analysis (configs/prereg.json, design v0.2.0; manuscript eb69f37 Sec. 4) and the report text.

Per study (student x task), values are per training seed on the task's evaluation set (GSM8K test or MATH-500).
Tests are one-sided paired t tests over seeds (the same seed for all conditions), alpha 0.05; Cp = C'.
  H1 (primary)   pass@1 after GRPO (mean accuracy over the 64 samples), B > D       Holm over {H1, H2} per study
  H2 (primary)   pass@1 after GRPO, B > Cp
  secondary      pass@1 after GRPO, B > C, B > E, B > A (recorded, unadjusted)
  H3 (mechanism) before GRPO (SFT checkpoint): approach count (judge.py; correct solutions among the first 16
                 samples of the judge subset, problems with >= 2 correct), B > Cp and B > A; supported only if both
                 one-sided tests reject (no adjustment inside H3). Auxiliary (recorded tests): distinct equation sets
                 and MiniLM embedding distance, same comparisons.
  H4             pass@k AUC after GRPO (mean of pass@k over k = 1..64, percent), B - A > -1 point (t on B - A + 1)
The primary family is the study named "primary"; the other studies apply the same tests and are reported outside it.
Exploratory (no tests): approach count, pass@1 and pass@16 at the snapshots every 32 RL updates (tracking subset),
reward and identical-reward-group fraction per window; Spearman rank correlations over runs of a study between
pass@1 after RL and, before RL, the token entropy, the held-out loss and the mixed-reward fraction of the first
window of GRPO. Also reported: the pilot decision, the intersection's difficulty distribution, generator statistics,
judge calibration, GPU hours, optional studies left out.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import stats
from .grid import PAIR, all_studies, build_queue, label, studies
from .util import mean, read_json, write_json

METRICS = {"pass@1": ("pass@1", 100.), "auc": ("pass@k_auc", 1.), "pass@16": (None, 100.),
           "approaches": ("approaches", 1.), "embedding": ("embedding_distance", 1.),
           "equations": ("equation_sets", 1.), "ngram_distance": ("ngram_distance", 1.),
           "ngram_distinct": ("ngram_distinct", 1.), "entropy": ("entropy", 1.), "heldout_loss": ("heldout_loss", 1.)}
DIVERSITY = ("embedding", "equations", "ngram_distance", "ngram_distinct")


def metric(c, name):
    key, scale = METRICS[name]
    if name == "pass@16":
        curve = c.get("pass@k") or []
        value = curve[15] if len(curve) >= 16 else None
    elif name in DIVERSITY:
        value = (c.get("diversity") or {}).get(key)
    else:
        value = c.get(key)
    return None if value is None else float(value) * scale


def collect(ctx):
    """{(study, phase, condition, seed): evaluation COMPLETE + "approaches" of its judge task when finished}."""
    out = {}
    tasks = build_queue(ctx)
    for t in tasks:
        if t["kind"] != "eval":
            continue
        c = ctx.complete(t["id"])
        if c is not None:
            p = t["params"]
            rec = dict(c)
            j = ctx.complete(t["id"] + "/judge")
            rec["approaches"] = j.get("approaches") if j else None
            out[(p["study"], p["phase"], p["condition"], p["seed"])] = rec
    return out


def paired(values, study, phase, name, x, y):
    seeds = sorted({k[3] for k in values if k[0] == study})
    diffs, used = [], []
    for s in seeds:
        a, b = values.get((study, phase, x, s)), values.get((study, phase, y, s))
        if a is None or b is None:
            continue
        va, vb = metric(a, name), metric(b, name)
        if va is None or vb is None:
            continue
        diffs.append(va - vb)
        used.append(s)
    return diffs, used


def test(values, study, phase, name, x, y, *, margin=None, alpha=0.05):
    diffs, seeds = paired(values, study, phase, name, x, y)
    res = stats.noninferiority(diffs, margin) if margin is not None else stats.paired_t(diffs, "greater")
    res = {k: v for k, v in res.items() if k != "values"}
    res.update({"comparison": f"{label(x)} - {label(y)}", "metric": name, "phase": phase, "seeds": seeds,
                "diffs": diffs,
                "mde": stats.mde(res.get("sd"), len(diffs), alpha=alpha) if len(diffs) >= 2 and res.get("sd") else None})
    return res


def supported(r, alpha=0.05, key="p"):
    return None if r.get(key) is None else bool(r[key] < alpha)


def spearman(x, y):
    import numpy as np
    if len(x) < 3:
        return None

    def ranks(v):
        v = np.asarray(v, float)
        order = v.argsort()
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for val in np.unique(v):   # average ranks for ties
            idx = v == val
            r[idx] = r[idx].mean()
        return r
    a, b = ranks(x), ranks(y)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def analyze(ctx):
    cfg = ctx.cfg
    values = collect(ctx)
    alpha = 0.05
    out = {"studies": {}, "alpha": alpha}
    for st in studies(cfg, ctx):
        name = st["name"]
        r = {"student": st["student"], "task": st["task"], "seeds": st["seeds"],
             "family": "primary" if name == "primary" else "replication (outside the primary family)"}
        r["H1"] = test(values, name, "grpo", "pass@1", "B", "D")
        r["H2"] = test(values, name, "grpo", "pass@1", "B", "Cp")
        adjusted = stats.holm({"H1": r["H1"]["p"], "H2": r["H2"]["p"]})
        for h in ("H1", "H2"):
            r[h]["p_holm"] = adjusted.get(h)
            r[h]["supported"] = supported(r[h], alpha, "p_holm")
        r["secondary"] = {f"B > {label(y)}": test(values, name, "grpo", "pass@1", "B", y) for y in ("C", "E", "A")}
        for v in r["secondary"].values():
            v["supported"] = supported(v, alpha)
        h3 = {f"approaches B-{label(y)}": test(values, name, "sft", "approaches", "B", y) for y in ("Cp", "A")}
        ps = [v["p"] for v in h3.values()]
        r["H3"] = {"tests": h3, "supported": None if any(p is None for p in ps) else all(p < alpha for p in ps),
                   "auxiliary": {f"{m} B-{label(y)}": test(values, name, "sft", m, "B", y)
                                 for m in ("equations", "embedding") for y in ("Cp", "A")}}
        r["H4"] = test(values, name, "grpo", "auc", "B", "A", margin=1.0)
        r["H4"]["supported"] = supported(r["H4"], alpha)
        desc = {}
        for phase in ("sft", "grpo"):
            for m in ("pass@1", "pass@16", "auc", "approaches", "equations", "embedding", "entropy", "heldout_loss"):
                for x, y in (("B", "A"), ("B", "Cp"), ("B", "C"), ("B", "D"), ("B", "E"), ("A", "D")):
                    diffs, _ = paired(values, name, phase, m, x, y)
                    if diffs:
                        desc[f"{phase} {m} {label(x)}-{label(y)}"] = {
                            "mean": mean(diffs), "sd": stats.paired_t(diffs)["sd"] if len(diffs) >= 2 else None,
                            "n": len(diffs)}
        r["descriptive"] = desc
        table = {}
        for (s_, phase, cond, seed), c in values.items():
            if s_ == name:
                table.setdefault(f"{phase} {label(cond)}", {})[str(seed)] = {m: metric(c, m) for m in METRICS}
        r["per_seed"] = table
        r["exploratory"] = exploratory(ctx, values, st)
        out["studies"][name] = r
    out["pilot"] = pilot_summary(ctx)
    out["intersection"] = intersection_summary(ctx)
    out["calibration"] = ctx.complete("judge/calibration")
    out["unavailable"] = [read_json(p) for p in sorted((ctx.runs / PAIR / "unavailable").glob("*.json"))]
    out["not_run"] = [st["name"] for st in all_studies(cfg) if st not in studies(cfg, ctx)]
    out["generators"] = generator_table(ctx)
    out["curves"] = curves(ctx)
    out["gpu_hours"] = gpu_hours(ctx)
    return out


def exploratory(ctx, values, st):
    """Tracking every 32 updates and pre-RL predictors of pass@1 after RL (no tests)."""
    from .grid import grpo_id
    name = st["name"]
    track = {}
    for cond in ctx.cfg["conditions"]:
        for seed in st["seeds"]:
            rid = grpo_id(st, cond, seed)
            t = ctx.complete(f"{rid}/track")
            j = ctx.complete(f"{rid}/track/judge")
            g = ctx.complete(rid)
            for snap in (t or {}).get("snapshots", []):
                step = snap["step"]
                row = track.setdefault(label(cond), {}).setdefault(step, {"pass@1": [], "pass@16": [], "approaches": [],
                                                                           "reward": [], "identical_groups": []})
                row["pass@1"].append(100 * snap["pass@1"])
                curve = snap.get("pass@k") or []
                if len(curve) >= 16:
                    row["pass@16"].append(100 * curve[15])
                a = ((j or {}).get("sets") or {}).get(f"u{step}", {}).get("approaches")
                if a is not None:
                    row["approaches"].append(a)
            for w in (g or {}).get("curve") or []:
                row = track.setdefault(label(cond), {}).setdefault(w["updates"][1], {"pass@1": [], "pass@16": [],
                                                                                    "approaches": [], "reward": [],
                                                                                    "identical_groups": []})
                row["reward"].append(w["reward"])
                row["identical_groups"].append(w["identical_groups"])
    tracking = {c: {str(s): {k: mean(v) for k, v in row.items()} | {"n": len(row["pass@1"]) or len(row["reward"])}
                    for s, row in sorted(steps.items())} for c, steps in track.items()}
    runs = []
    for (s_, phase, cond, seed), c in values.items():
        if s_ != name or phase != "sft":
            continue
        after = values.get((name, "grpo", cond, seed))
        if after is None:
            continue
        runs.append({"condition": label(cond), "seed": seed, "entropy": c.get("entropy"),
                     "heldout_loss": c.get("heldout_loss"), "mixed_groups": after.get("mixed_groups_first_window"),
                     "pass@1_after": metric(after, "pass@1")})
    corr = {}
    for k in ("entropy", "heldout_loss", "mixed_groups"):
        pairs = [(r[k], r["pass@1_after"]) for r in runs if r[k] is not None and r["pass@1_after"] is not None]
        corr[k] = {"spearman": spearman(*zip(*pairs)) if len(pairs) >= 3 else None, "runs": len(pairs)}
    return {"tracking": tracking, "predictors": corr, "runs": runs}


def pilot_summary(ctx):
    for tid in ("pilot/final", "pilot/decide"):
        c = ctx.complete(tid)
        if c is not None:
            return {k: c.get(k) for k in ("stage", "problems", "samples", "stats", "decision", "infill_stats", "infill",
                                           "final")}
    return None


def intersection_summary(ctx):
    out = {}
    for t in build_queue(ctx):
        if t["kind"] == "select":
            c = ctx.complete(t["id"])
            if c:
                out[t["params"]["task"]] = {"pool": c["pool"], "intersection": c["intersection"], "k": c["k"],
                                            "difficulty": c.get("difficulty")}
    return out


def generator_table(ctx):
    out = {}
    for t in build_queue(ctx):
        c = ctx.complete(t["id"]) if t["kind"] in ("select", "gen_sft") else None
        if not c:
            continue
        if t["kind"] == "select":
            out[t["id"]] = {"generators": c["generators"]}
        else:
            out[t["id"]] = {"updates": c["updates"], "examples": c["examples"], "lr": c["lr"],
                            "dropped": c["dropped_longer_than_generation_length"],
                            "loss_first": c.get("loss_first"), "loss_last": c.get("loss_last")}
    return out


def curves(ctx):
    out = {}
    for t in build_queue(ctx):
        if t["kind"] != "grpo":
            continue
        c = ctx.complete(t["id"])
        if c:
            p = t["params"]
            out.setdefault(p["study"], {}).setdefault(label(p["condition"]), {})[str(p["seed"])] = c.get("curve")
    return out


def gpu_hours(ctx):
    by_block, by_id = {}, {t["id"]: t for t in build_queue(ctx)}
    for log in sorted((ctx.runs / "queue-logs").glob("*.jsonl")):
        for line in log.read_text().splitlines():
            try:
                m = json.loads(line)
            except ValueError:
                continue
            t = by_id.get(m.get("task"))
            block = t["block"] if t else m.get("block", "?")
            b = by_block.setdefault(block, {"tasks": 0, "gpu_hours": 0., "planned": 0.})
            b["tasks"] += 1
            b["gpu_hours"] += m["hours"] * m.get("gpus", 1)
            b["planned"] += (m.get("est_hours") or 0.) * m.get("gpus", 1)
    return by_block


# ---------------------------------------------------------------- text
def fmt(v, digits=2):
    return "-" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))


def test_line(label_, r):
    return (f"  {label_:<30} n {r.get('n')}  mean {fmt(r.get('mean'))}  sd {fmt(r.get('sd'))}  t {fmt(r.get('t'))}  "
            f"p {fmt(r.get('p'), 4)}" + (f"  p_holm {fmt(r.get('p_holm'), 4)}" if "p_holm" in r else "")
            + f"  MDE {fmt(r.get('mde'))}" + (f"  -> {'supported' if r['supported'] else 'not supported'}"
                                              if r.get("supported") is not None else ""))


def pilot_text(p):
    lines = ["\n== pilot decision (200 MATH training problems x 16 samples per setting; rule in src/sdrl/pilot.py)"]
    if not p:
        return lines + ["  (not made yet)"]
    d = p["decision"]
    lines.append(f"  floor {fmt(100 * d['floor'], 1)}% = AR T=1.0 accuracy {fmt(100 * d['reference_accuracy'], 1)}% - 5")
    lines.append("  setting                               accuracy  approaches  equation sets  unfinished  problems>=2")
    for table in (p.get("stats") or {}, p.get("infill_stats") or {}):
        for k, v in table.items():
            lines.append(f"  {k:<38} {fmt(100 * v['accuracy'] if v['accuracy'] is not None else None, 1):>7}%  "
                         f"{fmt(v['approaches']):>10}  {fmt(v['equation_sets']):>13}  "
                         f"{fmt(100 * v['unfinished'] if v['unfinished'] is not None else None, 1):>9}%  "
                         f"{fmt(v.get('problems_with_2_correct')):>11}")
    for g in ("diffusion", "ar_prime"):
        c = d[g]
        lines.append(f"  chosen {g:<10} {c['chosen']} (eligible: {', '.join(c['eligible'])}"
                     + ("; NO setting reached the floor: most accurate taken" if c["no_setting_reached_floor"] else "")
                     + ")")
    gt = d["gate"]
    lines.append(f"  gate: {'passed' if gt['passed'] else 'failed'} — approaches Dream {fmt(gt['diffusion_approaches'])} "
                 f"vs AR' {fmt(gt['ar_prime_approaches'])}")
    if p.get("infill"):
        gi = p["infill"]
        lines.append(f"  infilling: chosen {gi['diffusion']['chosen']}; gate {'passed' if gi['gate']['passed'] else 'failed'}"
                     f" — approaches {fmt(gi['gate']['diffusion_approaches'])} vs AR' {fmt(gi['gate']['ar_prime_approaches'])}")
    f = p.get("final")
    if f:
        lines.append(f"  main study: Dream {f['diffusion']} ({f['diffusion_mode']}), C {f['ar']}, C' {f['ar_prime']} — "
                     f"{f['outcome']}")
    return lines


def report_text(result):
    lines = pilot_text(result.get("pilot"))
    lines.append("\n== intersection (problems where Dream, AR and AR' each have >= k verified distinct solutions)")
    for task, v in (result.get("intersection") or {}).items():
        lines.append(f"  {task}: {v['intersection']} of {v['pool']} pool problems (k {v['k']})")
        for part in ("pool", "intersection"):
            d = (v.get("difficulty") or {}).get(part) or {}
            lines.append(f"    {part:<12} level {d.get('level')}  AR(T=1.0) accuracy bins {d.get('ar_accuracy')}")
            lines.append(f"    {'':<12} subject {d.get('subject')}")
    cal = result.get("calibration")
    lines.append("\n== judge calibration (Qwen3-14B against the approach counts released with arXiv 2606.29985)")
    if not cal:
        lines.append("  (not run yet)")
    elif not cal.get("available"):
        lines.append(f"  not possible: {cal.get('reason')}")
    else:
        lines.append(f"  {cal['problems']} problems: exact count agreement {fmt(cal['exact_count_agreement'], 3)}, "
                     f"within one {fmt(cal['within_one'], 3)}, mean count judge {fmt(cal['mean_judge_count'])} vs "
                     f"labels {fmt(cal['mean_label_count'])}, all-distinct agreement {fmt(cal['all_distinct_agreement'], 3)}"
                     f" (kappa {fmt(cal['all_distinct_kappa'], 3)})")
    lines.append("\n== analysis (one-sided paired t over training seeds, alpha 0.05; pass@k and AUC in percentage points)")
    for name, r in result["studies"].items():
        lines.append(f"\n-- study {name}: {r['student']} on {r['task']} ({r['family']}), seeds {r['seeds']}")
        lines.append(test_line("H1 pass@1 GRPO B-D", r["H1"]))
        lines.append(test_line("H2 pass@1 GRPO B-C'", r["H2"]))
        for k, v in r["H3"]["tests"].items():
            lines.append(test_line(f"H3 SFT {k}", v))
        lines.append(f"  H3 both reject: {r['H3']['supported']}")
        for k, v in r["H3"]["auxiliary"].items():
            lines.append(test_line(f"H3 aux. SFT {k}", v))
        lines.append(test_line("H4 AUC(1..64) GRPO B-A>-1", r["H4"]))
        lines.append("  secondary (recorded, unadjusted):")
        for k, v in r["secondary"].items():
            lines.append(test_line(f"sec. pass@1 GRPO {k}", v))
        lines.append("  descriptive (mean / sd / n of paired differences):")
        for k, v in r["descriptive"].items():
            lines.append(f"    {k:<36} {fmt(v['mean'])} / {fmt(v['sd'])} / {v['n']}")
        lines.append("  per-seed values (pass@1, AUC, pass@16 in points; approaches; equation sets; embedding distance):")
        for key in sorted(r["per_seed"]):
            for seed, v in sorted(r["per_seed"][key].items(), key=lambda x: int(x[0])):
                lines.append(f"    {key:<10} s{seed:<4} p@1 {fmt(v['pass@1'])}  AUC {fmt(v['auc'])}  "
                             f"p@16 {fmt(v['pass@16'])}  appr {fmt(v['approaches'])}  eq {fmt(v['equations'])}  "
                             f"emb {fmt(v['embedding'], 4)}  H {fmt(v['entropy'], 3)}  loss {fmt(v['heldout_loss'], 3)}")
        ex = r["exploratory"]
        lines.append("  exploratory: every 32 RL updates (mean over seeds; tracking subset for p@1, p@16, approaches)")
        for cond, steps in ex["tracking"].items():
            for step, v in steps.items():
                lines.append(f"    {cond:<3} u{step:<4} p@1 {fmt(v['pass@1'])}  p@16 {fmt(v['pass@16'])}  "
                             f"appr {fmt(v['approaches'])}  reward {fmt(v['reward'], 3)}  "
                             f"identical groups {fmt(v['identical_groups'], 3)}")
        lines.append("  exploratory: Spearman over runs, pre-RL quantity vs pass@1 after RL: " + ", ".join(
            f"{k} {fmt(v['spearman'], 3)} (n {v['runs']})" for k, v in ex["predictors"].items()))
    if result.get("not_run"):
        lines.append(f"\n== studies not run: {result['not_run']} — " + "; ".join(
            f"{u.get('model')}: {u.get('error', '')[:200]}" for u in result.get("unavailable", [])))
    lines.append("\n== generators")
    for k, v in result["generators"].items():
        lines.append(f"  {k}: {json.dumps(v, default=str)[:1500]}")
    lines.append("\n== reward curves (mean reward per window of updates)")
    for study, conds in result["curves"].items():
        for cond, seeds in conds.items():
            windows = list(zip(*[c for c in seeds.values() if c])) if seeds else []
            text = " ".join(fmt(mean([w["reward"] for w in win]), 3) for win in windows)
            lines.append(f"  {study} {cond}: {text}")
    lines.append("\n== GPU hours (measured, from runs/queue-logs) by block: tasks, measured, planned")
    for b, v in result["gpu_hours"].items():
        lines.append(f"  {b:<12} {v['tasks']:5d} {v['gpu_hours']:9.1f} {v['planned']:9.1f}")
    return "\n".join(lines) + "\n"


def write_analysis(ctx, out=None):
    result = analyze(ctx)
    path = Path(out) if out else ctx.runs / "analysis" / "analysis.json"
    write_json(path, result)
    return path, result
