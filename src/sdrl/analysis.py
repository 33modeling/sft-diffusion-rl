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
A test is run only when every registered seed of the study has both values ("incomplete" otherwise: no p, supported
None); all-equal differences are "degenerate" (no p). Holm over {H1, H2} needs both p-values.
H3 secondary (recorded): "approaches_common", the approach count of both compared conditions of a seed over the
problems with >= 2 correct in both (judge.common_subset), next to the registered measure.
Intermediate records (intermediate, check_intermediate, runs/analysis/intermediate.jsonl): for every study,
condition and seed, the training-batch reward of every GRPO update and, separately, the held-out tracking values
every 25 updates and at the last update; missing points are listed, never filled.
Exploratory (no tests): approach count, pass@1 and pass@16 at the snapshots every 25 RL updates (tracking subset),
reward and identical-reward-group fraction per window; Spearman rank correlations over runs of a study between
pass@1 after RL and, before RL, the token entropy, the held-out loss and the mixed-reward fraction of the first
window of GRPO. Also reported: the pilot decision, the intersection's difficulty distribution, generator statistics,
judge calibration, GPU hours, optional studies left out.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import operations, stats
from .grid import PAIR, all_studies, build_queue, label, other_versions, studies
from .util import mean, read_json, write_json

METRICS = {"pass@1": ("pass@1", 100.), "auc": ("pass@k_auc", 1.), "pass@16": (None, 100.),
           "approaches": ("approaches", 1.), "embedding": ("embedding_distance", 1.),
           "equations": ("equation_sets", 1.), "ngram_distance": ("ngram_distance", 1.),
           "ngram_distinct": ("ngram_distinct", 1.), "entropy": ("entropy", 1.), "heldout_loss": ("heldout_loss", 1.)}
DIVERSITY = ("embedding", "equations", "ngram_distance", "ngram_distinct")


def seed_row(c):
    """The per-seed values of one evaluation: every metric and the stored pass@k list (fractions, k = 1..samples of
    that evaluation: 16 before RL, 64 after RL; None when the evaluation file has none)."""
    curve = c.get("pass@k")
    return {**{m: metric(c, m) for m in METRICS}, "pass@k": [float(x) for x in curve] if curve else None}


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
            rec["approach_counts"] = None
            clusters = ctx.runs / PAIR / (t["id"] + "/judge") / "clusters.json"
            if j and clusters.exists():
                from .judge import problem_counts
                rec["approach_counts"] = problem_counts(read_json(clusters).get("final", {}),
                                                        ctx.cfg["judge"]["min_correct"])
            out[(p["study"], p["phase"], p["condition"], p["seed"])] = rec
    return out


def pair_values(a, b, name):
    """(value of x, value of y, extra) of one seed, or None when not measured. "approaches_common" (secondary): the
    mean approach counts of both conditions over the problems with >= 2 correct in both (judge.common_subset)."""
    if name == "approaches_common":
        ca, cb = a.get("approach_counts"), b.get("approach_counts")
        if ca is None or cb is None:
            return None
        from .judge import common_subset
        ids, (va, vb) = common_subset([ca, cb])
        return None if not ids else (va, vb, {"problems": len(ids)})
    va, vb = metric(a, name), metric(b, name)
    return None if va is None or vb is None else (va, vb, {})


def paired(values, study, phase, name, x, y, seeds=None):
    """Paired differences x - y per seed. seeds: the registered seeds of the study (default: the seeds present).
    Returns (diffs, seeds used, registered seeds without a value for x or y, per-seed extras)."""
    if seeds is None:
        seeds = sorted({k[3] for k in values if k[0] == study})
    diffs, used, missing, extra = [], [], [], []
    for s in seeds:
        a, b = values.get((study, phase, x, s)), values.get((study, phase, y, s))
        v = pair_values(a, b, name) if a is not None and b is not None else None
        if v is None:
            missing.append(s)
            continue
        diffs.append(v[0] - v[1])
        used.append(s)
        extra.append(v[2])
    return diffs, used, missing, extra


def test(values, study, phase, name, x, y, *, seeds, margin=None, alpha=0.05):
    """One-sided paired t over the registered seeds. A registered seed without a value makes the result
    "incomplete": no t, no p, supported None (no test on a subset of seeds); all differences equal makes it
    "degenerate" (stats.paired_t: no p)."""
    diffs, used, missing, extra = paired(values, study, phase, name, x, y, seeds)
    if missing:
        res = {"n": len(diffs), "mean": mean(diffs) if diffs else None, "sd": None, "se": None, "t": None,
               "df": None, "p": None, "status": "incomplete", "missing_seeds": missing,
               "note": f"no test: registered seeds {missing} have no value yet"}
        if margin is not None:
            res["margin"] = margin
    else:
        res = stats.noninferiority(diffs, margin) if margin is not None else stats.paired_t(diffs, "greater")
        res = {k: v for k, v in res.items() if k != "values"}
    res.update({"comparison": f"{label(x)} - {label(y)}", "metric": name, "phase": phase, "seeds": used,
                "diffs": diffs,
                "mde": stats.mde(res.get("sd"), len(diffs), alpha=alpha) if len(diffs) >= 2 and res.get("sd") else None})
    if name == "approaches_common":
        res["common_problems"] = [e.get("problems") for e in extra]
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


def holm_family(values, study, specs, seeds, alpha=0.05):
    """{name: test} for specs = {name: (phase, metric, x, y)}, Holm-adjusted over the family only when every member
    has a p-value (an incomplete or degenerate member leaves the family open)."""
    out = {h: test(values, study, phase, m, x, y, seeds=seeds) for h, (phase, m, x, y) in specs.items()}
    full = all(out[h]["p"] is not None for h in out)
    adjusted = stats.holm({h: out[h]["p"] for h in out}) if full else {}
    for h in out:
        out[h]["p_holm"] = adjusted.get(h)
        out[h]["supported"] = supported(out[h], alpha, "p_holm")
    return out


def primary_family(values, study, seeds, alpha=0.05):
    """H1 (B > D) and H2 (B > C'), pass@1 after GRPO, Holm over {H1, H2}. Also read by the Planned Diffusion trigger
    T2 (grid.planned_trigger_t2) on the same evaluation files."""
    return holm_family(values, study, {"H1": ("grpo", "pass@1", "B", "D"), "H2": ("grpo", "pass@1", "B", "Cp")},
                       seeds, alpha)


def analyze(ctx):
    cfg = ctx.cfg
    values = collect(ctx)
    alpha = 0.05
    out = {"studies": {}, "alpha": alpha, "track_every": int(cfg["track"]["every"])}
    for st in studies(cfg, ctx):
        name = st["name"]
        r = {"student": st["student"], "task": st["task"], "seeds": st["seeds"],
             "family": "primary" if name == "primary" else "replication (outside the primary family)"}
        seeds = st["seeds"]
        r.update(primary_family(values, name, seeds, alpha))
        r["secondary"] = {f"B > {label(y)}": test(values, name, "grpo", "pass@1", "B", y, seeds=seeds)
                          for y in ("C", "E", "A")}
        for v in r["secondary"].values():
            v["supported"] = supported(v, alpha)
        h3 = {f"approaches B-{label(y)}": test(values, name, "sft", "approaches", "B", y, seeds=seeds)
              for y in ("Cp", "A")}
        ps = [v["p"] for v in h3.values()]
        r["H3"] = {"tests": h3, "supported": None if any(p is None for p in ps) else all(p < alpha for p in ps),
                   "auxiliary": {f"{m} B-{label(y)}": test(values, name, "sft", m, "B", y, seeds=seeds)
                                 for m in ("equations", "embedding") for y in ("Cp", "A")},
                   # secondary (recorded, no decision): approach count on the problems with >= 2 correct in both
                   # compared conditions of the seed (judge.common_subset), next to the registered measure
                   "common_subset": {f"approaches_common B-{label(y)}": test(values, name, "sft", "approaches_common",
                                                                              "B", y, seeds=seeds)
                                     for y in ("Cp", "A")}}
        r["H4"] = test(values, name, "grpo", "auc", "B", "A", margin=1.0, seeds=seeds)
        r["H4"]["supported"] = supported(r["H4"], alpha)
        desc = {}
        for phase in ("sft", "grpo"):
            for m in ("pass@1", "pass@16", "auc", "approaches", "approaches_common", "equations", "embedding",
                      "entropy", "heldout_loss"):
                for x, y in (("B", "A"), ("B", "Cp"), ("B", "C"), ("B", "D"), ("B", "E"), ("A", "D")):
                    diffs, *_ = paired(values, name, phase, m, x, y)
                    if diffs:
                        desc[f"{phase} {m} {label(x)}-{label(y)}"] = {
                            "mean": mean(diffs), "sd": stats.paired_t(diffs)["sd"] if len(diffs) >= 2 else None,
                            "n": len(diffs)}
        r["descriptive"] = desc
        table = {}
        for (s_, phase, cond, seed), c in values.items():
            if s_ == name:
                table.setdefault(f"{phase} {label(cond)}", {})[str(seed)] = seed_row(c)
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
    out["intermediate"] = intermediate(ctx)
    out["intermediate_check"] = check_intermediate(out["intermediate"], cfg)
    out["gpu_hours"] = gpu_hours(ctx)
    out["gpu_hours_share"] = operations.measured_share(ctx)
    out["other_versions"] = other_versions(ctx)
    out["planned"] = planned_analysis(ctx, values, alpha)
    from . import v03, v04
    out["v03"] = v03.analysis(ctx, values, alpha)
    out["v04"] = v04.analysis(ctx, values, alpha)
    from . import postreg   # added after registration: reads stored judgments only, decides nothing
    try:
        out["postreg"] = postreg.analysis(ctx)
    except Exception as e:   # never breaks the report
        out["postreg"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    from . import v05, v06
    try:   # sft-diffusion-v0.6 (registered 2026-12-16): its own section; an error here never breaks the report
        out["v06"] = v06.analysis(ctx, values, alpha)
    except Exception as e:
        out["v06"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:   # sft-diffusion-v0.7 (registered 2026-12-17): its own section; an error here never breaks the report
        from . import v07
        out["v07"] = v07.analysis(ctx, values, alpha)
    except Exception as e:
        out["v07"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:   # sft-diffusion-v0.8 (registered 2026-12-17): its own section; an error here never breaks the report
        from . import v08
        out["v08"] = v08.analysis(ctx, values, alpha)
    except Exception as e:
        out["v08"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:   # sft-diffusion-v1.0 (registered 2026-12-22): its own section; an error here never breaks the report
        from . import v10
        out["v10"] = v10.analysis(ctx, values, alpha)
    except Exception as e:
        out["v10"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:   # sft-diffusion-v1.1 (registered 2026-12-29): its own section; an error here never breaks the report
        from . import v11
        out["v11"] = v11.analysis(ctx, values)
    except Exception as e:
        out["v11"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:   # sft-diffusion-v1.2 (registered 2026-12-31): its own section; an error here never breaks the report
        from . import v12
        out["v12"] = v12.analysis(ctx, values)
    except Exception as e:
        out["v12"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:   # sft-diffusion-v1.3 (registered 2027-01-02): its own section; an error here never breaks the report
        from . import v13
        out["v13"] = v13.analysis(ctx, values)
    except Exception as e:
        out["v13"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:   # sft-diffusion-v1.4 (registered 2027-01-02): its own section; an error here never breaks the report
        from . import v14
        out["v14"] = v14.analysis(ctx, values)
    except Exception as e:
        out["v14"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:   # sft-diffusion-v0.5 (registered 2026-12-16): its own section; an error here never breaks the report
        out["v05"] = v05.analysis(ctx, values, alpha)
        if out["v05"] is not None:
            out["v05"]["power"] = v05.power_table(out, cfg)
    except Exception as e:
        out["v05"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:   # values the manuscript reads (added 2026-12-21, stored outputs only); an error never breaks the report
        from . import paperdata
        out["paper"] = paperdata.analysis(ctx, values, out)
    except Exception as e:
        out["paper"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return out


def planned_analysis(ctx, values, alpha=0.05):
    """Planned Diffusion follow-up (configs/prereg.json "planned_diffusion"): trigger, PD pilot decision, generator,
    intersection, H5a/H5b (Holm over the pair), H6, recorded comparisons. None when the follow-up is disabled."""
    from .grid import planned_cfg, planned_study, planned_trigger
    cfg = ctx.cfg
    P = planned_cfg(cfg)
    if not P.get("enabled"):
        return None
    trig = planned_trigger(ctx)
    res = {"trigger": {k: v for k, v in trig.items() if k != "recorded"}}
    if not trig["fired"]:
        return res
    st = planned_study(cfg)
    name, seeds = st["name"], st["seeds"]
    vals = dict(values)
    main = P.get("main_study", "primary")
    for (s_, phase, cond, seed), c in values.items():   # A: the main study's A (no intersection in its data)
        if s_ == main and cond == "A":
            vals[(name, phase, "A", seed)] = c
    res["H5"] = holm_family(vals, name, {"H5a": ("grpo", "pass@1", "B_PD", "Cp"),
                                         "H5b": ("grpo", "pass@1", "B_PD", "D")}, seeds, alpha)
    h6 = test(vals, name, "sft", "approaches", "B_PD", "Cp", seeds=seeds)
    h6["supported"] = supported(h6, alpha)
    res["H6"] = h6
    rec = {"pass@1 GRPO B_PD > B": test(vals, name, "grpo", "pass@1", "B_PD", "B", seeds=seeds),
           "AUC GRPO B_PD > C'": test(vals, name, "grpo", "auc", "B_PD", "Cp", seeds=seeds),
           "AUC GRPO B_PD > D": test(vals, name, "grpo", "auc", "B_PD", "D", seeds=seeds),
           "AUC GRPO B_PD - A > -1": test(vals, name, "grpo", "auc", "B_PD", "A", seeds=seeds, margin=1.0),
           "approaches_common SFT B_PD - C'": test(vals, name, "sft", "approaches_common", "B_PD", "Cp", seeds=seeds)}
    for v in rec.values():
        v["supported"] = supported(v, alpha)
    res["recorded"] = rec
    table = {}
    for (s_, phase, cond, seed), c in vals.items():
        if s_ == name:
            table.setdefault(f"{phase} {label(cond)}", {})[str(seed)] = seed_row(c)
    res["per_seed"] = table
    tn = P["task"]
    res["pilot"] = ctx.complete("planned/pilot/decide")
    g = ctx.complete(f"planned/gen-sft/{tn}")
    res["generator"] = None if g is None else {k: g.get(k) for k in (
        "annotated", "kept", "kept_share", "examples", "dropped_longer_than_generation_length", "updates",
        "loss_first", "loss_last", "attention")}
    sel = ctx.complete(f"planned/select/{tn}/g{cfg['generation']['generation_seed']}")
    res["intersection"] = None if sel is None else {k: sel.get(k) for k in ("pool", "intersection", "k", "difficulty",
                                                                             "generators")}
    return res


def planned_text(r):
    lines = ["\n== Planned Diffusion follow-up (docs/PLAN-planned-diffusion.md; registered 2026-12-05)"]
    if not r:
        return lines + ["  disabled (planned.enabled false)"]
    t = r["trigger"]
    if not t.get("fired"):
        lines.append(f"  not triggered: T1 {t.get('T1', {}).get('state')}; T2 {t.get('T2', {}).get('state')}")
        return lines
    lines.append(f"  triggered by {', '.join(t.get('triggers') or [])} (T1: {json.dumps(t.get('T1'), default=str)[:300]};"
                 f" T2: {json.dumps(t.get('T2'), default=str)[:300]})")
    g = r.get("generator")
    if g:
        lines.append(f"  annotation kept {g['kept']} of {g['annotated']} ({fmt(100 * (g['kept_share'] or 0), 1)}%), "
                     f"training examples {g['examples']} (longer than the generation length: "
                     f"{g['dropped_longer_than_generation_length']}), {g['updates']} updates, loss "
                     f"{fmt(g['loss_first'], 3)} -> {fmt(g['loss_last'], 3)}, attention {g['attention']}")
        if g.get("kept_before_reread") is not None:   # pd-render-v2 (12-20): the kept share depends on code repairs
            n = g["annotated"] or 1
            lines.append(f"  of these: kept as answered {g['kept_before_reread']} ({fmt(100 * g['kept_before_reread'] / n, 1)}%), "
                         f"kept after the stored answers were repaired and read again {g.get('kept_by_reread')} "
                         f"(read again {g.get('reread')}); kept rows with a repair {g.get('kept_with_repairs')}; repairs "
                         f"{json.dumps(g.get('repairs') or {}, sort_keys=True)}")
    d = r.get("pilot")
    if d:
        lines.append(f"  PD pilot (floor {fmt(100 * d['floor'], 1)}%):")
        for k, v in d["stats"].items():
            lines.append(f"    {k:<20} accuracy {fmt(100 * v['accuracy'] if v['accuracy'] is not None else None, 1)}%  "
                         f"approaches {fmt(v['approaches'])}  equation sets {fmt(v['equation_sets'])}  unfinished "
                         f"{fmt(100 * v['unfinished'] if v['unfinished'] is not None else None, 1)}%")
        gt = d["gate"]
        lines.append(f"  chosen {d['chosen']}; gate vs C' ({d['ar_prime']}): {'passed' if gt['passed'] else 'FAILED'} — "
                     f"approaches PD {fmt(gt['diffusion_approaches'])} vs C' {fmt(gt['ar_prime_approaches'])}"
                     + ("" if gt["passed"] else " (negative result; the main PD comparison still runs)"))
    i = r.get("intersection")
    if i:
        lines.append(f"  intersection (Dream, AR, AR', PD each >= k): {i['intersection']} of {i['pool']} problems")
    if "H5" in r:
        lines.append(test_line("H5a pass@1 GRPO B_PD-C'", r["H5"]["H5a"]))
        lines.append(test_line("H5b pass@1 GRPO B_PD-D", r["H5"]["H5b"]))
        lines.append(test_line("H6 SFT approaches B_PD-C'", r["H6"]))
        lines.append("  recorded (unadjusted):")
        for k, v in r["recorded"].items():
            lines.append(test_line(k, v))
        for key in sorted(r.get("per_seed") or {}):
            for seed, v in sorted(r["per_seed"][key].items(), key=lambda x: int(x[0])):
                lines.append(f"    {key:<12} s{seed:<4} p@1 {fmt(v['pass@1'])}  AUC {fmt(v['auc'])}  "
                             f"appr {fmt(v['approaches'])}")
    return lines


def exploratory(ctx, values, st):
    """Tracking every track.every (25) updates and pre-RL predictors of pass@1 after RL (no tests). "reward" and
    "identical_groups" are training-batch means over the window ending at that update; pass@1 / pass@16 /
    approaches are held-out tracking values at that update."""
    from .grid import grpo_id
    name = st["name"]
    track, seed_values = {}, {}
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
                    seed_values.setdefault((label(cond), step), {})[str(seed)] = a
            for w in (g or {}).get("curve") or []:
                row = track.setdefault(label(cond), {}).setdefault(w["updates"][1], {"pass@1": [], "pass@16": [],
                                                                                    "approaches": [], "reward": [],
                                                                                    "identical_groups": []})
                row["reward"].append(w["reward"])
                row["identical_groups"].append(w["identical_groups"])
    # "n": seeds with a pass@1 value (training-batch values when there is none); "n_approaches": seeds with an
    # approach count (the track/judge task can lag behind the track task); "approaches_per_seed": those values
    tracking = {c: {str(s): {k: mean(v) for k, v in row.items()} | {"n": len(row["pass@1"]) or len(row["reward"]),
                                                                    "n_approaches": len(row["approaches"]),
                                                                    "approaches_per_seed": seed_values.get((c, s), {})}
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


# ---------------------------------------------------------------- intermediate records (every 25 updates)
TRAIN_SERIES = "training_batch_reward"
HELDOUT_SERIES = "heldout_eval"


def intermediate(ctx):
    """Per GRPO run (every study, condition and seed in the queue) two separate series:
      training_batch_reward  mean reward of the update's own P x g rollouts (training problems), at every update
                             (COMPLETE "train_rewards", or run/updates.jsonl while the run is unfinished);
      heldout_eval           pass@1 and pass@16 on the fixed tracking subset of the evaluation set (track.problems
                             problems, track.samples samples, evaluation sampler and seeds) at every track step
                             (every track.every updates and the final update; track task).
    Steps without a value are listed under "missing" (never filled in). Returns a list of run records."""
    from . import v03
    from .grid import grpo_id, track_steps, tracked
    cfg = ctx.cfg
    out = []
    for st in studies(cfg, ctx):
        for cond in cfg["conditions"]:
            for seed in st["seeds"]:
                out.append(run_record(ctx, st, cond, seed, grpo_id(st, cond, seed), int(cfg["grpo"]["updates"]),
                                      track_steps(cfg), tracked(cfg, st["name"])))
    from . import v04
    for st, cond, seed, rid in v04.rl_runs(cfg, ctx):   # sft-diffusion-v0.4 RL stage (study primary-path)
        out.append(run_record(ctx, st, cond, seed, rid, int(cfg["grpo"]["updates"]), track_steps(cfg), True))
    if v03.enabled(cfg):   # sft-diffusion-v0.3 long-RL runs: the same two series up to their last update
        for st, cond, seed, rid in v03.long_runs(cfg, ctx):
            out.append(run_record(ctx, st, cond, seed, rid, v03.long_updates(cfg), v03.long_steps(cfg), True))
    from . import v05, v06
    for st, cond, seed, rid in v06.rl_runs(cfg, ctx):   # sft-diffusion-v0.6: diversity contrasts
        out.append(run_record(ctx, st, cond, seed, rid, int(cfg["grpo"]["updates"]), track_steps(cfg), True))
    for st, cond, seed, rid in v05.rl_runs(cfg, ctx):   # sft-diffusion-v0.5: OLMo on MATH, student-level controls
        out.append(run_record(ctx, st, cond, seed, rid, int(cfg["grpo"]["updates"]), track_steps(cfg), True))
    from . import v08
    for st, cond, seed, rid in v08.rl_runs(cfg, ctx):   # sft-diffusion-v0.8: path-count conditions
        out.append(run_record(ctx, st, cond, seed, rid, int(cfg["grpo"]["updates"]), track_steps(cfg), True))
    from . import v10
    from . import v11
    for st, cond, seed, rid in v10.rl_runs(cfg, ctx) + v11.rl_runs(cfg, ctx):   # sft-diffusion-v1.0 and v1.1: up to 600 updates
        out.append(run_record(ctx, st, cond, seed, rid, int(v10.vcfg(cfg)["updates"]), v10.steps(cfg), True))
    from . import v12
    for st, cond, seed, rid in v12.rl_runs(cfg, ctx):   # sft-diffusion-v1.2: TailSFT
        out.append(run_record(ctx, st, cond, seed, rid, int(cfg["grpo"]["updates"]), track_steps(cfg), True))
    from . import v13
    for st, cond, seed, rid in v13.rl_runs(cfg, ctx):   # sft-diffusion-v1.3: controls of v1.0, 600 updates
        out.append(run_record(ctx, st, cond, seed, rid, int(v10.vcfg(cfg)["updates"]), v10.steps(cfg), True))
    from . import v14
    for st, cond, seed, rid in v14.rl_runs(cfg, ctx):   # sft-diffusion-v1.4: logic puzzles, 600 updates
        out.append(run_record(ctx, st, cond, seed, rid, int(v10.vcfg(cfg)["updates"]), v10.steps(cfg), True))
    return out


def run_record(ctx, st, cond, seed, rid, updates, steps, is_tracked):
    """The intermediate record of one GRPO run (see intermediate)."""
    from .util import read_jsonl
    cfg = ctx.cfg
    T, E = cfg["track"], cfg["eval"]
    set_name = cfg["tasks"][st["task"]]["eval_set"]
    g = ctx.complete(rid)
    if g is not None and g.get("train_rewards") is not None:
        train = [{"update": r["update"], "reward_mean": r["reward_mean"],
                  "identical_groups": r["identical_groups"]} for r in g["train_rewards"]]
        state = "complete"
    else:
        path = ctx.runs / PAIR / rid / "run" / "updates.jsonl"
        rows = read_jsonl(path) if path.exists() else []
        train = [{"update": k + 1, "reward_mean": r["reward_mean"], "identical_groups": r["identical_groups"]}
                 for k, r in enumerate(rows)]
        state = "running" if rows else "not started"
    have = {r["update"] for r in train}
    rec = {"study": st["name"], "student": st["student"], "task": st["task"], "condition": label(cond),
           "seed": seed, "grpo": state, "updates": updates, "tracked": bool(is_tracked),
           TRAIN_SERIES: {"protocol": f"mean 0/1 reward of the update's {cfg['grpo']['problems_per_update']}"
                                      f" x {cfg['grpo']['group']} training rollouts (T "
                                      f"{cfg['grpo']['temperature']})",
                          "points": train,
                          "missing": [u for u in range(1, updates + 1) if u not in have]}}
    if is_tracked:
        t = ctx.complete(f"{rid}/track")
        sets = (ctx.complete(f"{rid}/track/judge") or {}).get("sets") or {}
        pts = []
        for snap in (t or {}).get("snapshots", []):
            curve = snap.get("pass@k") or []
            pts.append({"update": snap["step"], "pass@1": snap["pass@1"],
                        "pass@16": curve[15] if len(curve) >= 16 else None,
                        # approach count of the snapshot's judged samples (None until track/judge has it)
                        "approaches": (sets.get(f"u{snap['step']}") or {}).get("approaches"),
                        "adapter_sha256": snap.get("adapter_sha256")})
        got = {q["update"] for q in pts}
        rec[HELDOUT_SERIES] = {"protocol": f"{set_name}: first {T['problems']} judge-subset problems, "
                                           f"{T['samples']} samples, T {E['temperature']}, eval seed "
                                           f"{E['eval_seed']}",
                               "steps": steps, "points": pts, "missing": [u for u in steps if u not in got]}
    else:
        rec[HELDOUT_SERIES] = {"protocol": "not tracked (study not in track.studies)", "steps": [],
                               "points": [], "missing": []}
    return rec


def check_intermediate(records, cfg, max_interval=25):
    """Problems with the exported intermediate records (empty list = fine): every study and condition in the queue
    has a record per seed; a finished GRPO run has a training-batch reward at every update; every tracked study's
    held-out steps are at most `max_interval` updates apart and end at the last update; a finished track task has a
    value at every step."""
    problems = []
    keys = {(r["study"], r["condition"], r["seed"]) for r in records}
    for st in cfg["studies"]:
        if not any(r["study"] == st["name"] for r in records):
            continue      # an optional study left out of the queue (recorded in "unavailable")
        for cond in cfg["conditions"]:
            for seed in st["seeds"]:
                if (st["name"], label(cond), seed) not in keys:
                    problems.append(f"{st['name']} {label(cond)} s{seed}: no record")
    from . import v03
    L = v03.long_study(cfg) if v03.enabled(cfg) else None
    if L is not None and any(r["study"] == L["main"] for r in records):   # v0.3 long RL: every arm and seed
        for cond in v03.vcfg(cfg)["long_rl"]["conditions"]:
            for seed in L["seeds"]:
                if (L["name"], label(cond), seed) not in keys:
                    problems.append(f"{L['name']} {label(cond)} s{seed}: no record")
    every = int(cfg["track"]["every"])
    if every > max_interval:
        problems.append(f"track.every {every} > {max_interval}")
    for r in records:
        tag_ = f"{r['study']} {r['condition']} s{r['seed']}"
        tr, ho = r[TRAIN_SERIES], r[HELDOUT_SERIES]
        if r["grpo"] == "complete" and tr["missing"]:
            problems.append(f"{tag_}: training-batch reward missing at updates {tr['missing'][:5]}")
        if r.get("tracked", r["study"] in cfg["track"]["studies"]):
            s = ho["steps"]
            gaps = [b - a for a, b in zip([0] + s, s)]
            if not s or max(gaps) > max_interval or s[-1] != r["updates"]:
                problems.append(f"{tag_}: held-out steps {s} not every <= {max_interval} updates up to {r['updates']}")
            if ho["points"] and ho["missing"]:
                problems.append(f"{tag_}: held-out evaluation missing at updates {ho['missing']}")
    return problems


def write_intermediate(path, records):
    """One JSON line per (run, series, update): measured values; missing updates as "status": "not measured"."""
    rows = []
    for r in records:
        head = {k: r[k] for k in ("study", "student", "task", "condition", "seed")}
        for q in r[TRAIN_SERIES]["points"]:
            rows.append({**head, "series": TRAIN_SERIES, "update": q["update"], "reward_mean": q["reward_mean"],
                         "identical_groups": q["identical_groups"], "status": "measured"})
        for u in r[TRAIN_SERIES]["missing"]:
            rows.append({**head, "series": TRAIN_SERIES, "update": u, "status": "not measured"})
        for q in r[HELDOUT_SERIES]["points"]:
            rows.append({**head, "series": HELDOUT_SERIES, "update": q["update"], "pass@1": q["pass@1"],
                         "pass@16": q["pass@16"], "approaches": q.get("approaches"),
                         "protocol": r[HELDOUT_SERIES]["protocol"], "status": "measured"})
        for u in r[HELDOUT_SERIES]["missing"]:
            rows.append({**head, "series": HELDOUT_SERIES, "update": u, "status": "not measured"})
    from .util import write_jsonl
    write_jsonl(path, rows)
    return rows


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
    """Per block: distinct finished tasks, finished runs (a task finished again, e.g. the Planned Diffusion
    annotate shards redone under pd-annotate-v2, is one task and two runs), measured GPU hours of every run (the
    compute spent, repeated runs included) and planned GPU hours of each distinct task once."""
    by_block, by_id = {}, {t["id"]: t for t in build_queue(ctx)}
    for log in sorted((ctx.runs / "queue-logs").glob("*.jsonl")):
        for n, line in enumerate(log.read_text().splitlines()):
            try:
                m = json.loads(line)
            except ValueError:
                continue
            t = by_id.get(m.get("task"))
            block = t["block"] if t else m.get("block", "?")
            b = by_block.setdefault(block, {"tasks": 0, "runs": 0, "gpu_hours": 0., "planned": 0., "_ids": set()})
            b["runs"] += 1
            b["gpu_hours"] += m["hours"] * m.get("gpus", 1)
            key = m.get("task") or (log.name, n)   # a row without a task id counts as a task of its own
            if key not in b["_ids"]:
                b["_ids"].add(key)
                b["tasks"] += 1
                b["planned"] += (m.get("est_hours") or 0.) * m.get("gpus", 1)
    for b in by_block.values():
        b.pop("_ids")
    return by_block


# ---------------------------------------------------------------- text
def version_text(other):
    """Finished tasks recorded under other settings or another scorer than this checkout; their numbers are in the
    tables above as they were measured."""
    if not other:
        return []
    lines = ["\n== results of other versions (in the tables above, not measured again)"]
    for name, text in (("scorer", "scored by another version of src/sdrl/scoring.py"),
                       ("settings", "made under other settings than this checkout has")):
        ids = sorted(i for i, what in other.items() if name in what)
        if ids:
            lines.append(f"  {len(ids)} finished task(s) {text}: " + ", ".join(ids[:20])
                         + (f", ... {len(ids) - 20} more" if len(ids) > 20 else ""))
    return lines


def fmt(v, digits=2):
    return "-" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))


def test_line(label_, r):
    status = r.get("status")
    if status == "incomplete":
        return (f"  {label_:<30} INCOMPLETE: seeds {r.get('missing_seeds')} not measured; n {r.get('n')}  "
                f"mean so far {fmt(r.get('mean'))}  (no test)")
    if status == "degenerate":
        return (f"  {label_:<30} DEGENERATE: all {r.get('n')} differences equal {fmt(r.get('mean'))} (se 0, no p-value)")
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
        for k, v in r["H3"].get("common_subset", {}).items():
            lines.append(test_line(f"H3 sec. SFT {k}", v) + f"  problems/seed {v.get('common_problems')}")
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
        lines.append(f"  exploratory: every {result.get('track_every', 25)} RL updates (mean over seeds; held-out tracking "
                     "subset for p@1, p@16, approaches; reward = training-batch mean over the window)")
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
    lines += planned_text(result.get("planned"))
    from . import v03, v04
    lines += v04.text(result.get("v04"))
    lines += v03.text(result.get("v03"))
    from . import postreg
    lines += postreg.text(result.get("postreg") if not (result.get("postreg") or {}).get("error") else None)
    from . import v05, v06
    r6 = result.get("v06")
    if r6 and r6.get("error"):
        lines += ["\n== sft-diffusion-v0.6", f"  analysis error: {r6['error']}"]
    elif "v06" in result:
        lines += v06.text(r6)
    r5 = result.get("v05")
    if r5 and r5.get("error"):
        lines += ["\n== sft-diffusion-v0.5", f"  analysis error: {r5['error']}"]
    elif "v05" in result:
        lines += v05.text(r5, (r5 or {}).get("power"))
    from . import v07
    r7 = result.get("v07")
    if r7 and r7.get("error"):
        lines += ["\n== sft-diffusion-v0.7", f"  analysis error: {r7['error']}"]
    elif "v07" in result:
        lines += v07.text(r7)
    from . import v08
    r8 = result.get("v08")
    if r8 and r8.get("error"):
        lines += ["\n== sft-diffusion-v0.8", f"  analysis error: {r8['error']}"]
    elif "v08" in result:
        lines += v08.text(r8)
    from . import v10
    r10 = result.get("v10")
    if r10 and r10.get("error"):
        lines += [v10.TITLE, f"  analysis error: {r10['error']}"]
    elif "v10" in result:
        lines += v10.text(r10)
    from . import v11
    r11 = result.get("v11")
    if r11 and r11.get("error"):
        lines += [v11.TITLE, f"  analysis error: {r11['error']}"]
    elif "v11" in result:
        lines += v11.text(r11)
    from . import v12
    r12 = result.get("v12")
    if r12 and r12.get("error"):
        lines += [v12.TITLE, f"  analysis error: {r12['error']}"]
    elif "v12" in result:
        lines += v12.text(r12)
    from . import v13
    r13 = result.get("v13")
    if r13 and r13.get("error"):
        lines += [v13.TITLE, f"  analysis error: {r13['error']}"]
    elif "v13" in result:
        lines += v13.text(r13)
    from . import v14
    r14 = result.get("v14")
    if r14 and r14.get("error"):
        lines += [v14.TITLE, f"  analysis error: {r14['error']}"]
    elif "v14" in result:
        lines += v14.text(r14)
    if "v10_records" in result:
        from . import v10_records
        rec = result["v10_records"]
        lines += [v10_records.TITLE, f"  analysis error: {rec['error']}"] if rec and isinstance(rec.get("error"), str) \
            else v10_records.text(rec)
    if "paper" in result:
        from . import paperdata
        try:
            lines += paperdata.text(result["paper"])
        except Exception as e:   # the rest of the report is still written
            lines += [paperdata.TITLE, f"  text error: {type(e).__name__}: {e}"[:300]]
    lines.append("\n== generators")
    for k, v in result["generators"].items():
        lines.append(f"  {k}: {json.dumps(v, default=str)[:1500]}")
    lines.append("\n== reward curves (mean reward per window of updates)")
    for study, conds in result["curves"].items():
        for cond, seeds in conds.items():
            windows = list(zip(*[c for c in seeds.values() if c])) if seeds else []
            text = " ".join(fmt(mean([w["reward"] for w in win]), 3) for win in windows)
            lines.append(f"  {study} {cond}: {text}")
    recs = result.get("intermediate") or []
    lines.append("\n== intermediate records (runs/analysis/intermediate.jsonl; training-batch reward every update, "
                 "held-out tracking every 25 updates and the last)")
    for study in sorted({r["study"] for r in recs}):
        mine = [r for r in recs if r["study"] == study]
        lines.append(f"  {study}: {len(mine)} runs; GRPO finished {sum(r['grpo'] == 'complete' for r in mine)}; "
                     f"training series complete {sum(r['grpo'] == 'complete' and not r[TRAIN_SERIES]['missing'] for r in mine)}; "
                     f"held-out series complete "
                     f"{sum(bool(r[HELDOUT_SERIES]['points']) and not r[HELDOUT_SERIES]['missing'] for r in mine)}")
    check = result.get("intermediate_check")
    lines.append("  check: " + ("ok" if not check else f"{len(check)} problem(s): " + "; ".join(check[:10])))
    lines.append("\n== GPU hours (measured, from runs/queue-logs) by block: tasks, measured, planned (measured counts "
                 "every finished run, repeated runs too; tasks and planned count each task once)")
    for b, v in result["gpu_hours"].items():
        runs = v.get("runs", v["tasks"])
        extra = f"  ({runs} runs, {runs - v['tasks']} repeated)" if runs != v["tasks"] else ""
        lines.append(f"  {b:<12} {v['tasks']:5d} {v['gpu_hours']:9.1f} {v['planned']:9.1f}{extra}")
    lines.append("  " + operations.share_text(result.get("gpu_hours_share")))
    lines += version_text(result.get("other_versions") or {})
    return "\n".join(lines) + "\n"


def write_analysis(ctx, out=None):
    result = analyze(ctx)
    path = Path(out) if out else ctx.runs / "analysis" / "analysis.json"
    try:   # files and denominators the plan of 2026-12-27 asks for (stored outputs only); never breaks the report
        from . import v10_records
        result["v10_records"] = v10_records.records(ctx, collect(ctx), result, path.parent / "v10")
    except Exception as e:
        result["v10_records"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    write_json(path, result)
    write_intermediate(path.with_name("intermediate.jsonl"), result["intermediate"])
    return path, result
