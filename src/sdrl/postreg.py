"""Analyses added after registration (2026-12-16). They read finished outputs only: stored samples, stored pairwise
judgments (judgments.jsonl) and clusters. They start no task, call no model, write nothing under runs/sdrl and decide
nothing: the gate, the chosen settings, the hypotheses and the queue are exactly as before. `report` prints them in
their own section and analysis.json holds them under "postreg".

1. Share of different pairs. The approach count of a problem can only grow with its number of correct solutions, so a
   more accurate generator or student can show more approaches without being more varied. Next to every approach
   count: over the pairs of correct solutions of a problem (the same solutions the judge grouped), the share the
   judge called "different" (identical normalised texts are the same, as in judge.cluster_problems), averaged over the
   problems with >= judge.min_correct solutions. A pair without a stored judgment is counted as missing and its
   problem is left out; nothing is judged here.

2. Split-half form of the main diversity check. The gate (pilot.gate) compares the best of 21 Dream settings with the
   best of 4 AR settings on the same 200 problems; a maximum over more candidates is larger by chance. Here each
   family chooses its setting on the selection half (rule and floor of pilot.choose, floor from the half) and the two
   choices are compared on the test half by a one-sided paired t over problems, with the split of v04.frontier. The
   registered gate is unchanged and still decides what runs."""
from __future__ import annotations

from .judge import Cache, norm, pair_key
from .util import mean, read_json

NOTE = "added after registration (2026-12-16); analysis only, decides nothing"


def pair_share(problem, texts, model, data):
    """(different pairs, judged pairs, missing pairs) of one problem's correct solutions, from stored judgments."""
    diff = judged = missing = 0
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if norm(texts[i]) == norm(texts[j]):
                judged += 1
                continue
            row = data.get(pair_key(model, problem, texts[i], texts[j]))
            if row is None:
                missing += 1
            else:
                judged += 1
                diff += not row["same"]
    return diff, judged, missing


def problem_shares(inputs, model, data, min_correct=2):
    """{problem id: share of different pairs} over the problems with >= min_correct solutions and no missing pair,
    and the number of missing pairs."""
    out, missing = {}, 0
    for p in inputs:
        if len(p["texts"]) < max(2, min_correct):
            continue
        d, n, m = pair_share(p["problem"], p["texts"], model, data)
        missing += m
        if not m and n:
            out[p["id"]] = d / n
    return out, missing


def summary(shares, missing):
    return {"different_share": mean(list(shares.values())), "problems": len(shares), "missing_pairs": missing}


def judgments(ctx, t):
    """The stored judgments a judge task used (its own file and, for tracking, the final evaluation's). Read only."""
    from .grid import PAIR
    data = {}
    for dep in [d for d in t["deps"] if t["params"]["on"] == "track" and d.endswith("/eval/judge")]:
        data.update(Cache(ctx.runs / PAIR / dep / "judgments.jsonl").data)
    data.update(Cache(ctx.runs / PAIR / t["id"] / "judgments.jsonl").data)
    return data


def task_shares(ctx, t, done):
    """{set name: {problem id: share}} and missing pairs of one finished judge task."""
    from .grid import judge_inputs, judge_sets
    J = ctx.cfg["judge"]
    data = judgments(ctx, t)
    out, missing = {}, 0
    for name, (rows, ids, question, key, field) in judge_sets(ctx, t["params"]).items():
        inputs = judge_inputs(ctx, rows, ids, question, samples=J["samples"], key=key, field=field)
        out[name], m = problem_shares(inputs, done["judge"], data, J["min_correct"])
        missing += m
    return out, missing


def pair_shares(ctx, tasks=None):
    """Share of different pairs for every finished judge task (first judge). {"settings": {key: ...}, "runs":
    {study: {phase: {condition: {seed: ...}}}}, "tracking": {run id: {set: ...}}, "differences": per study the paired
    B - C' and B - A differences before RL over seeds (mean, sd, n; no test), "errors": [...]}."""
    from .grid import build_queue
    from . import stats as S
    out = {"settings": {}, "runs": {}, "tracking": {}, "differences": {}, "errors": []}
    per = {}
    for t in tasks if tasks is not None else build_queue(ctx):
        if t["kind"] != "judge" or t["params"].get("on") == "calibration" or t["params"].get("judge_model"):
            continue
        done = ctx.complete(t["id"])
        if done is None:
            continue
        try:
            shares, missing = task_shares(ctx, t, done)
        except Exception as e:   # a missing or unreadable file must never break the report
            out["errors"].append(f"{t['id']}: {type(e).__name__}: {e}"[:300])
            continue
        p = t["params"]
        if p["on"] in ("pilot", "pd-pilot", "v04-pilot"):
            out["settings"][p["key"]] = summary(shares["pilot"], missing)
            per[("setting", p["key"])] = shares["pilot"]
        elif p["on"] == "eval":
            s = summary(shares["final"], missing)
            out["runs"].setdefault(p["study"], {}).setdefault(p["phase"], {}).setdefault(p["condition"], {})[
                str(p["seed"])] = s
        else:
            out["tracking"][t["id"]] = {name: summary(v, missing) for name, v in shares.items()}
    for study, phases in out["runs"].items():
        sft = phases.get("sft", {})
        for y in ("Cp", "A"):
            b, o = sft.get("B", {}), sft.get(y, {})
            seeds = sorted(s for s in set(b) & set(o)
                           if b[s]["different_share"] is not None and o[s]["different_share"] is not None)
            diffs = [b[s]["different_share"] - o[s]["different_share"] for s in seeds]
            if diffs:
                out["differences"].setdefault(study, {})[f"sft B-{y}"] = {
                    "mean": mean(diffs), "sd": S.paired_t(diffs)["sd"] if len(diffs) >= 2 else None, "n": len(diffs)}
    out["_per_problem"] = per
    return out


def split_half_check(ctx, per=None, alpha=0.05):
    """The main diversity check in split-half form (module docstring), or None until every main pilot setting has its
    samples and clusters. per: {("setting", key): {problem id: share}} from pair_shares, for the shares on the test
    half."""
    from . import pilot, stats as S, v04
    from .grid import PAIR, pilot_ids, pilot_shards
    from .util import draw
    cfg = ctx.cfg
    fam = {"diffusion": [], "ar": []}
    for s in pilot.settings(cfg):
        fam[s["generator"]].append(s["key"])
    keys = fam["diffusion"] + fam["ar"]
    base = ctx.runs / PAIR / "pilot"
    for k in keys:
        if not (base / "judge" / k / "clusters.json").exists() or not all(
                (base / "gen" / k / f"shard{kk:02d}" / "samples.jsonl.gz").exists()
                for kk in range(len(pilot_shards(ctx)))):
            return None
    ids = pilot_ids(ctx)
    seed = v04.vcfg(cfg)["split_seed"]
    sel_ids = draw(ids, len(ids) // 2, seed, "v04-split")
    test_ids = sorted(set(ids) - set(sel_ids))
    sel_stats, _ = v04.half_stats(ctx, keys, sel_ids)
    test_stats, test_counts = v04.half_stats(ctx, keys, test_ids)
    ref = pilot.reference_key(cfg)
    floor = sel_stats[ref]["accuracy"] - cfg["pilot"]["floor_points"] / 100.
    d, drec = pilot.choose(sel_stats, fam["diffusion"], floor)
    a, arec = pilot.choose(sel_stats, fam["ar"], floor)
    common = sorted(set(test_counts[d]) & set(test_counts[a]))
    t = S.paired_t([test_counts[d][i] - test_counts[a][i] for i in common], "greater")
    t = {k: v for k, v in t.items() if k != "values"}

    def share(k):
        v = (per or {}).get(("setting", k))
        return None if v is None else mean([v[i] for i in test_ids if i in v])
    return {"note": NOTE, "split": {"seed": seed, "label": "v04-split", "selection": len(sel_ids), "test": len(test_ids)},
            "candidates": {f: len(k) for f, k in fam.items()}, "reference": ref, "floor": floor,
            "diffusion": drec, "ar": arec, "comparison": f"{d} - {a}", "problems": len(common), **t,
            "favours_diffusion": None if t["p"] is None else bool(t["p"] < alpha),
            "test": {k: {"accuracy": test_stats[k]["accuracy"], "approaches": test_stats[k]["approaches"],
                         "different_share": share(k)} for k in (d, a)}}


def analysis(ctx):
    out = {"note": NOTE}
    try:
        shares = pair_shares(ctx)
        per = shares.pop("_per_problem")
        out["different_share"] = shares
    except Exception as e:
        per = None
        out["different_share"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:
        out["split_half"] = split_half_check(ctx, per)
    except Exception as e:
        out["split_half"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return out


def fmt(v, digits=3):
    return "-" if v is None else f"{v:.{digits}f}"


def text(r):
    lines = [f"\n== post-registration analyses ({NOTE})"]
    if not r:
        return lines + ["  (not computed)"]
    ds = r.get("different_share") or {}
    lines.append("  share of different pairs (pairs of correct solutions the judge called different; reported next to "
                 "the approach count, which grows with the number of correct solutions)")
    if ds.get("error"):
        lines.append(f"  not available: {ds['error']}")
    else:
        for k, v in (ds.get("settings") or {}).items():
            lines.append(f"    setting {k:<38} {fmt(v['different_share'])}  problems {v['problems']}"
                         + (f"  missing pairs {v['missing_pairs']}" if v["missing_pairs"] else ""))
        for study, phases in (ds.get("runs") or {}).items():
            for phase, conds in phases.items():
                for cond, seeds in conds.items():
                    vals = [s["different_share"] for s in seeds.values() if s["different_share"] is not None]
                    lines.append(f"    {study} {phase} {cond}: mean {fmt(mean(vals))} over {len(vals)} seeds")
        for study, d in (ds.get("differences") or {}).items():
            for k, v in d.items():
                lines.append(f"    {study} {k}: mean difference {fmt(v['mean'])} sd {fmt(v['sd'])} n {v['n']} (no test)")
        if ds.get("tracking"):
            lines.append(f"    tracking snapshots: {len(ds['tracking'])} runs (analysis.json, postreg.different_share.tracking)")
        if ds.get("errors"):
            lines.append(f"    {len(ds['errors'])} task(s) could not be read: " + "; ".join(ds["errors"][:3]))
        if not (ds.get("settings") or ds.get("runs")):
            lines.append("    (no finished judge task yet)")
    sh = r.get("split_half")
    lines.append("  main diversity check in split-half form (each family chooses on the selection half; compared on the "
                 "test half; the registered gate is unchanged)")
    if not sh:
        lines.append("    (waiting for the samples and clusters of every main pilot setting)")
    elif sh.get("error"):
        lines.append(f"    not available: {sh['error']}")
    else:
        lines.append(f"    chosen on the selection half: Dream {sh['diffusion']['chosen']}, AR {sh['ar']['chosen']} "
                     f"(candidates {sh['candidates']['diffusion']} and {sh['candidates']['ar']}; floor "
                     f"{fmt(100 * sh['floor'], 1)}%)")
        for k, v in sh["test"].items():
            lines.append(f"    test half {k}: accuracy {fmt(100 * v['accuracy'], 1) if v['accuracy'] is not None else '-'}% "
                         f"approaches {fmt(v['approaches'], 2)} different share {fmt(v['different_share'])}")
        lines.append(f"    {sh['comparison']}: mean {fmt(sh.get('mean'))} over {sh['problems']} problems, "
                     f"t {fmt(sh.get('t'), 2)}, one-sided p {fmt(sh.get('p'), 4)}"
                     + ("" if sh["favours_diffusion"] is None else
                        f" — {'favours' if sh['favours_diffusion'] else 'does not favour'} the Dream choice"))
    return lines
