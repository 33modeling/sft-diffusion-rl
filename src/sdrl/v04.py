"""sft-diffusion-v0.4: does Dream find solution paths that AR does not, when its decoding is perturbed in ways only a
diffusion model allows? (registered 2026-12-15 before any v0.4 run; docs/DESIGN-v0.4.md, configs/prereg.json "v04",
configs/main.json "v04"). Nothing of the main study, the Planned Diffusion follow-up or v0.3 changes: every one of
their tasks keeps its id, dependencies, parameters and estimate; the v0.4 tasks have ids under v04/ and come after
the main study and the Planned Diffusion follow-up, before v0.3.

Stage F, the frontier pilot (block v04-pilot). The main pilot's 200 MATH problems x 16 samples, the fine-tuned
generators of the main study, the same judge. New settings, built on the first pilot decision (pilot/decide):
  Dream early phase  the chosen Dream setting, with its first f x steps denoising steps changed: token temperature
                     T_e (dream-early-f<f>-t<T_e>) and/or the committed positions chosen at random
                     (dream-early-f<f>-random); later steps unchanged (runtime.DreamRuntime.sample). Motivation:
                     the early denoising steps fix the semantic course of a sample (TAPS, arXiv 2601.22629), and
                     RLVR narrows the solution space mostly at the opening move (arXiv 2608.29188).
  AR early phase     the AR' setting with its first f x max_new tokens drawn at T_e (ar-early-f<f>-t<T_e>): the same
                     knob in left-to-right order, so a gain of Dream over AR is not only "more noise at the start".
  AR strategy        the plain AR prompt plus one of eight fixed approaches per sample (prompts.STRATEGIES),
                     temperatures 0.6 and 1.0 (ar-strategy-t<T>): the strongest AR way to ask for different paths
                     in the literature (arXiv 2605.08472, 2609.32482).
The frontier rule (v04/pilot/decide) uses the main pilot's 25 settings and these 13. The 200 problems are split by a
fixed seed into a selection half and a test half. On the selection half, per family (Dream: 21 + 7 settings; AR:
4 + 6), the setting with the most approaches among those with accuracy >= floor (floor = plain AR at T 1.0 minus
5 points, on the selection half) is chosen (pilot.choose). H9: on the test half, over the problems where both chosen
settings have >= 2 verified solutions, the approach count of the Dream choice minus that of the AR choice is > 0
(one-sided paired t over problems, alpha 0.05). The split keeps the choice from being tested on the problems it
was chosen on (Dream has more settings to pick a maximum from).

Stage R, RL (blocks v04-generate, v04-students), listed only when v04/pilot/decide is complete, H9 is supported and
at least one chosen setting differs from what the main study uses (Dream: pilot/final's setting in standard mode;
AR: the AR' choice). New sources path-dream (the Dream choice) and path-ar (the AR choice) are generated over the
MATH pool only when they differ; the five-source intersection (main sources + new ones) and the main selection rule
give study "primary-path": B, C', D, B_X (path-dream, when new) and S_X (path-ar, when new), 8 seeds, the main
study's student and GRPO, held-out tracking every 25 updates and the judge after RL. H10a: pass@1 after GRPO,
X_dream > X_ar; H10b: X_dream > D (Holm over the pair), where X_dream is B_X (or B when the Dream choice is the main
one) and X_ar is S_X (or C' when the AR choice is AR').
"""
from __future__ import annotations

from .pilot import fmt_num

V = "v04"
DREAM_SOURCE, AR_SOURCE = "path-dream", "path-ar"


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled"))


# ---------------------------------------------------------------- settings
def settings(cfg):
    """Ordered v0.4 pilot settings (keys and the fields that do not depend on the pilot decision)."""
    C = vcfg(cfg)
    out = []
    for e in C["dream_early"]:
        key = f"dream-early-f{fmt_num(e['fraction'])}"
        if e.get("temperature") is not None:
            key += f"-t{fmt_num(e['temperature'])}"
        if e.get("order"):
            key += f"-{e['order']}"
        out.append({"key": key, "generator": "diffusion", "base": "dream", "early_fraction": float(e["fraction"]),
                    "early_temperature": None if e.get("temperature") is None else float(e["temperature"]),
                    "early_order": e.get("order")})
    for e in C["ar_early"]:
        out.append({"key": f"ar-early-f{fmt_num(e['fraction'])}-t{fmt_num(e['temperature'])}", "generator": "ar",
                    "base": "ar_prime", "early_fraction": float(e["fraction"]),
                    "early_temperature": float(e["temperature"])})
    S = C["ar_strategy"]
    for t in S["temperature"]:
        out.append({"key": f"ar-strategy-t{fmt_num(t)}", "generator": "ar", "base": None, "temperature": float(t),
                    "top_p": S["top_p"], "prompt": "strategy"})
    return out


def setting_by_key(cfg, key):
    for s in settings(cfg):
        if s["key"] == key:
            return s
    raise KeyError(key)


def resolve(cfg, key, decision):
    """Sampler settings of a v0.4 key (or of a main pilot key) given the first pilot decision (pilot.decide)."""
    from . import pilot
    if not key.startswith(("dream-early-", "ar-early-", "ar-strategy-")):
        return dict(pilot.setting_by_key(cfg, key))
    s = dict(setting_by_key(cfg, key))
    base = s.pop("base")
    if base is None:
        return s
    chosen = decision["diffusion"]["chosen"] if base == "dream" else decision["ar_prime"]["chosen"]
    b = dict(pilot.setting_by_key(cfg, chosen))
    b.pop("key")
    out = {**b, **{k: v for k, v in s.items() if v is not None}, "base_key": chosen}
    if base == "dream" and s.get("early_order") == "random" and b.get("alg") == "origin":
        out["order_note"] = "the base order is already random (alg origin): early_order changes nothing"
    return out


def is_v04_key(key):
    return key.startswith(("dream-early-", "ar-early-", "ar-strategy-"))


def family_keys(cfg):
    """{"diffusion": [...], "ar": [...]}: the main pilot's standard settings and the v0.4 settings of each family."""
    from . import pilot
    out = {"diffusion": [], "ar": []}
    for s in pilot.settings(cfg) + settings(cfg):
        out[s["generator"]].append(s["key"])
    return out


def prefix_of(key):
    return "v04/pilot" if is_v04_key(key) else "pilot"


# ---------------------------------------------------------------- tasks
def pilot_tasks(ctx):
    from .grid import judge_hours, pilot_ids, pilot_shards, task
    cfg = ctx.cfg
    e, G, Pi, J = cfg["estimates_hours"], cfg["generators"], cfg["pilot"], cfg["judge"]
    ve = vcfg(cfg)["estimates_hours"]
    pt = Pi["task"]
    parts = pilot_shards(ctx)
    out, judges = [], []
    for s in settings(cfg):
        g = s["generator"]
        per = e[f"{G[g]['kind']}_per_1000_samples"][pt]
        if s["base"] == "ar_prime":   # the AR' setting may be the sequential "different method" prompt
            per *= e["ar_different_factor"]
        if s.get("prompt") == "strategy":
            per *= ve["strategy_factor"]
        for kk, ids in enumerate(parts):
            out.append(task(f"v04/pilot/gen/{s['key']}/shard{kk:02d}", "v04-pilot", "v04_pilot_gen",
                            deps=[f"gen-sft/{g}/{pt}", "pilot/decide"], hours=per * len(ids) * Pi["samples"] / 1000,
                            generator=g, task=pt, key=s["key"], shard=kk, problems=len(ids), models=[G[g]["model"]]))
        jid = f"v04/pilot/judge/{s['key']}"
        out.append(task(jid, "v04-pilot", "judge", deps=[f"v04/pilot/gen/{s['key']}/shard{kk:02d}"
                                                         for kk in range(len(parts))],
                        hours=judge_hours(cfg, len(pilot_ids(ctx)) * e["judge_pairs_per_problem"]["pilot"]),
                        on="v04-pilot", key=s["key"], task=pt, models=[J["model"]]))
        judges.append(jid)
    from . import pilot
    main_judges = [f"pilot/judge/{s['key']}" for s in pilot.settings(cfg)]
    out.append(task("v04/pilot/decide", "v04-pilot", "v04_decide", deps=judges + main_judges + ["pilot/final"],
                    hours=e["select_hours"], task=pt, models=[]))
    return out


def rl_plan(decision):
    """(new sources {source: key}, conditions, match) from a v04/pilot/decide record, or None when no RL stage."""
    r = decision.get("rl") or {}
    if not r.get("run"):
        return None
    return r["sources"], r["conditions"], r["match"]


def path_study(cfg):
    R = vcfg(cfg)["rl"]
    main = next(x for x in cfg["studies"] if x["name"] == R.get("main_study", "primary"))
    return {**main, "name": R["study"], "optional": False}


def rl_tasks(ctx, decision):
    from .grid import shards, source_shards, student_tasks, task
    cfg = ctx.cfg
    plan = rl_plan(decision)
    if plan is None:
        return []
    sources, conditions, match = plan
    e, G = cfg["estimates_hours"], cfg["generators"]
    ve = vcfg(cfg)["estimates_hours"]
    tn = vcfg(cfg)["task"]
    gs = cfg["generation"]["generation_seed"]
    N = cfg["generation"]["samples_per_problem"]
    out, gen_ids = [], []
    for src, key in sources.items():
        g = "diffusion" if src == DREAM_SOURCE else "ar"
        s = decision["frontier"]["settings"][key]
        per = e[f"{G[g]['kind']}_per_1000_samples"][tn]
        if s.get("prompt") == "different":
            per *= e["ar_different_factor"]
        if s.get("prompt") == "strategy":
            per *= ve["strategy_factor"]
        part_src = "ar-div" if s.get("prompt") == "different" else src   # sequential prompting: AR-batch shards
        for kk, ids in enumerate(shards(ctx, tn, part_src)):
            tid = f"v04/gen/{src}/{tn}/g{gs}/shard{kk:03d}"
            out.append(task(tid, "v04-generate", "v04_generate", deps=[f"gen-sft/{g}/{tn}", "v04/pilot/decide"],
                            hours=per * len(ids) * N / 1000, generator=g, source=src, key=key, shard_source=part_src,
                            task=tn, gen_seed=gs, shard=kk, problems=len(ids), models=[G[g]["model"]]))
            gen_ids.append(tid)
    main_shards = [sid for ids in source_shards(ctx, tn, gs).values() for sid in ids]
    sel = f"v04/select/{tn}/g{gs}"
    out.append(task(sel, "v04-generate", "v04_select", deps=gen_ids + main_shards, hours=e["select_hours"], task=tn,
                    gen_seed=gs, models=[cfg["eval"]["embedding_model"]]))
    st = path_study(cfg)
    for seed in st["seeds"]:
        for cond in conditions:
            out += student_tasks(ctx, st, cond, seed, gs, prefix="v04/", select=sel, block="v04-students",
                                 judge_after_rl=True, track=True,
                                 extra={"select": sel, "match": match, "track": True})
    return out


def v04_tasks(ctx):
    if not enabled(ctx.cfg):
        return []
    out = pilot_tasks(ctx)
    d = ctx.complete("v04/pilot/decide")
    if d is not None:
        out += rl_tasks(ctx, d)
    return out


def rl_runs(cfg, ctx):
    """[(study, condition, seed, grpo id)] of the v0.4 RL stage once it is planned."""
    from .grid import grpo_id
    if not enabled(cfg) or ctx is None:
        return []
    d = ctx.complete("v04/pilot/decide")
    plan = rl_plan(d) if d else None
    if plan is None:
        return []
    st = path_study(cfg)
    return [(st, cond, seed, "v04/" + grpo_id(st, cond, seed)) for seed in st["seeds"] for cond in plan[1]]


# ---------------------------------------------------------------- executors
def decision_of(ctx):
    from .grid import NotReady
    first = ctx.complete("pilot/decide")
    if first is None:
        raise NotReady("the first pilot decision (pilot/decide) is not written yet")
    return first["decision"]


def run_pilot_gen(ctx, t, out):
    from .grid import gen_length, pilot_shards, sample_source, shard_result
    p, cfg = t["params"], ctx.cfg
    s = resolve(cfg, p["key"], decision_of(ctx))
    g = s.pop("generator")
    s.pop("key", None)
    if g == "ar" and cfg["generators"]["ar"].get("engine", "hf") != "hf":
        raise ValueError("v0.4 settings need the hf AR engine (early temperature, strategy prompt)")
    problems = [ctx.dataset.problem(i) for i in pilot_shards(ctx)[p["shard"]]]
    rows, engine, seconds, settings_ = sample_source(ctx, t, out, generator=g, task_name=p["task"], problems=problems,
                                                     settings=s, seed_name=f"pilot:{p['key']}",
                                                     n=cfg["pilot"]["samples"], gen_seed=cfg["pilot"]["seed"])
    return shard_result(rows, engine, seconds, settings_, gen_length(cfg, p["task"]), out, key=p["key"], generator=g,
                        problems=len(problems))


def half_stats(ctx, keys, ids):
    """{key: accuracy, approaches, problems} over the problems `ids` (rows and judge clusters of each key)."""
    from .grid import PAIR, pilot_shards
    from .judge import problem_counts
    from .measure import read_rows
    from .util import mean, read_json
    J = ctx.cfg["judge"]
    ids = set(ids)
    out, counts = {}, {}
    for key in keys:
        pre = prefix_of(key)
        rows = []
        for kk in range(len(pilot_shards(ctx))):
            rows += read_rows(ctx.runs / PAIR / f"{pre}/gen/{key}/shard{kk:02d}" / "samples.jsonl.gz")
        c = problem_counts(read_json(ctx.runs / PAIR / f"{pre}/judge/{key}" / "clusters.json").get("pilot", {}),
                           J["min_correct"])
        c = {i: v for i, v in c.items() if i in ids}
        counts[key] = c
        out[key] = {"accuracy": mean([r["correct"] for r in rows if r["pid"] in ids]),
                    "approaches": mean(list(c.values())), "problems_with_2_correct": len(c)}
    return out, counts


def pareto(stats, keys):
    """Keys not dominated in (accuracy, approaches) within `keys`."""
    def ok(k):
        return stats[k]["accuracy"] is not None and stats[k]["approaches"] is not None
    live = [k for k in keys if ok(k)]
    return [k for k in live if not any(
        stats[o]["accuracy"] >= stats[k]["accuracy"] and stats[o]["approaches"] >= stats[k]["approaches"]
        and (stats[o]["accuracy"] > stats[k]["accuracy"] or stats[o]["approaches"] > stats[k]["approaches"])
        for o in live if o != k)]


def frontier(ctx, alpha=0.05):
    """The frontier rule and H9 (module docstring)."""
    from . import pilot, stats as S
    from .grid import pilot_ids
    from .util import draw
    cfg = ctx.cfg
    C = vcfg(cfg)
    decision = decision_of(ctx)
    fam = family_keys(cfg)
    keys = fam["diffusion"] + fam["ar"]
    ids = pilot_ids(ctx)
    sel_ids = draw(ids, len(ids) // 2, C["split_seed"], "v04-split")
    test_ids = sorted(set(ids) - set(sel_ids))
    sel_stats, _ = half_stats(ctx, keys, sel_ids)
    test_stats, test_counts = half_stats(ctx, keys, test_ids)
    all_stats, _ = half_stats(ctx, keys, ids)
    ref = pilot.reference_key(cfg)
    floor = sel_stats[ref]["accuracy"] - cfg["pilot"]["floor_points"] / 100.
    d, drec = pilot.choose(sel_stats, fam["diffusion"], floor)
    a, arec = pilot.choose(sel_stats, fam["ar"], floor)
    common = sorted(set(test_counts[d]) & set(test_counts[a]))
    diffs = [test_counts[d][i] - test_counts[a][i] for i in common]
    t = S.paired_t(diffs, "greater")
    t = {k: v for k, v in t.items() if k != "values"}
    h9 = {**t, "comparison": f"{d} - {a}", "problems": len(common), "supported": None if t["p"] is None else
          bool(t["p"] < alpha), "test_accuracy": {d: test_stats[d]["accuracy"], a: test_stats[a]["accuracy"]},
          "test_floor": test_stats[ref]["accuracy"] - cfg["pilot"]["floor_points"] / 100.}
    # recorded: the early-phase knob in both orders, each against its own base (all 200 problems)
    knob = {}
    for e in C["ar_early"]:
        tail = f"f{fmt_num(e['fraction'])}-t{fmt_num(e['temperature'])}"
        dk, ak = f"dream-early-{tail}", f"ar-early-{tail}"
        if dk in all_stats and ak in all_stats:
            db, ab = decision["diffusion"]["chosen"], decision["ar_prime"]["chosen"]

            def gain(k, b, m):
                x, y = all_stats[k][m], all_stats[b][m]
                return None if x is None or y is None else x - y
            knob[tail] = {"dream_approach_gain": gain(dk, db, "approaches"), "ar_approach_gain": gain(ak, ab, "approaches"),
                          "dream_accuracy_change": gain(dk, db, "accuracy"),
                          "ar_accuracy_change": gain(ak, ab, "accuracy")}
    resolved = {k: {x: v for x, v in resolve(cfg, k, decision).items() if x != "key"} for k in keys}
    return {"split": {"seed": C["split_seed"], "selection": len(sel_ids), "test": len(test_ids)},
            "reference": ref, "floor": floor, "diffusion": drec, "ar": arec, "H9": h9,
            "selection_stats": sel_stats, "test_stats": test_stats, "all_stats": all_stats,
            "pareto": {f: pareto(all_stats, k) for f, k in fam.items()}, "early_knob": knob, "settings": resolved}


def run_decide(ctx, t, out):
    from .grid import PAIR
    from .util import write_json
    cfg = ctx.cfg
    f = frontier(ctx, float(vcfg(cfg).get("alpha", 0.05)))
    final = ctx.complete("pilot/final")["final"]
    d, a = f["diffusion"]["chosen"], f["ar"]["chosen"]
    sources = {}
    if not (d == final["diffusion"] and final["diffusion_mode"] == "standard"):
        sources[DREAM_SOURCE] = d
    if a != final["ar_prime"]:
        sources[AR_SOURCE] = a
    run = bool(f["H9"]["supported"]) and bool(sources)
    conds = list(vcfg(cfg)["rl"]["conditions"]) + (["B_X"] if DREAM_SOURCE in sources else []) + \
        (["S_X"] if AR_SOURCE in sources else [])
    rl = {"run": run, "sources": sources, "conditions": conds if run else [],
          "match": "B_X" if DREAM_SOURCE in sources else "B",
          "x_dream": "B_X" if DREAM_SOURCE in sources else "B", "x_ar": "S_X" if AR_SOURCE in sources else "Cp",
          "why": ("H9 supported; new sources " + ", ".join(f"{s}={k}" for s, k in sources.items())) if run else
                 ("H9 not supported: no RL stage (negative result recorded)" if not f["H9"]["supported"] else
                  "H9 supported but both choices equal the main study's B and C' settings: the main study already "
                  "compares them")}
    record = {"frontier": f, "main_final": final, "rl": rl}
    write_json(ctx.runs / PAIR / V / "decision.json", record)
    return record


def run_generate(ctx, t, out):
    from .grid import gen_length, sample_source, shard_result, shards
    p, cfg = t["params"], ctx.cfg
    d = ctx.complete("v04/pilot/decide")
    s = dict(d["frontier"]["settings"][p["key"]])
    for k in ("kind", "batch", "steps", "base_key", "order_note"):
        s.pop(k, None)
    s.pop("generator", None)
    problems = [ctx.dataset.problem(i) for i in shards(ctx, p["task"], p["shard_source"])[p["shard"]]]
    rows, engine, seconds, settings_ = sample_source(ctx, t, out, generator=p["generator"], task_name=p["task"],
                                                     problems=problems, settings=s, seed_name=p["source"],
                                                     n=cfg["generation"]["samples_per_problem"], gen_seed=p["gen_seed"])
    return shard_result(rows, engine, seconds, settings_, gen_length(cfg, p["task"]), out, generator=p["generator"],
                        source=p["source"], setting=p["key"], problems=len(problems))


def run_select(ctx, t, out):
    from .grid import select_from, source_shards
    p = t["params"]
    paths = dict(source_shards(ctx, p["task"], p["gen_seed"]))
    for src in (DREAM_SOURCE, AR_SOURCE):
        ids = [x for x in t["deps"] if x.startswith(f"v04/gen/{src}/")]
        if ids:
            paths[src] = ids
    return {**select_from(ctx, p, out, paths), "sources": list(paths)}


def run_error(ctx, t, out):
    raise RuntimeError(f"the v0.4 tasks could not be listed: {t['params']['error']} (fix the code or configs/main.json "
                       "v04; the main study is not affected)")


EXECUTORS = {"v04_pilot_gen": run_pilot_gen, "v04_decide": run_decide, "v04_generate": run_generate,
             "v04_select": run_select, "v04_error": run_error}


# ---------------------------------------------------------------- analysis and report
def analysis(ctx, values, alpha=0.05):
    """The frontier record (H9) and, when the RL stage runs, H10a/H10b (Holm over the pair) and recorded tests."""
    from .analysis import METRICS, holm_family, label, metric, supported, test
    cfg = ctx.cfg
    if not enabled(cfg):
        return None
    d = ctx.complete("v04/pilot/decide")
    res = {"decision": d}
    if d is None or rl_plan(d) is None:
        return res
    st = path_study(cfg)
    name, seeds = st["name"], st["seeds"]
    alpha = float(vcfg(cfg).get("alpha", alpha))
    xd, xa = d["rl"]["x_dream"], d["rl"]["x_ar"]
    res["H10"] = holm_family(values, name, {"H10a": ("grpo", "pass@1", xd, xa), "H10b": ("grpo", "pass@1", xd, "D")},
                             seeds, alpha)
    rec = {f"AUC GRPO {label(xd)} > {label(xa)}": test(values, name, "grpo", "auc", xd, xa, seeds=seeds),
           f"approaches SFT {label(xd)} > {label(xa)}": test(values, name, "sft", "approaches", xd, xa, seeds=seeds),
           f"approaches GRPO {label(xd)} > {label(xa)}": test(values, name, "grpo", "approaches", xd, xa, seeds=seeds)}
    for other in ("B", "Cp"):
        if other not in (xd, xa):
            rec[f"pass@1 GRPO {label(xd)} > {label(other)}"] = test(values, name, "grpo", "pass@1", xd, other,
                                                                     seeds=seeds)
    for v in rec.values():
        v["supported"] = supported(v, alpha)
    res["recorded"] = rec
    table = {}
    for (s_, phase, cond, seed), c in values.items():
        if s_ == name:
            table.setdefault(f"{phase} {label(cond)}", {})[str(seed)] = {m: metric(c, m) for m in METRICS}
    res["per_seed"] = table
    tn = vcfg(cfg)["task"]
    sel = ctx.complete(f"v04/select/{tn}/g{cfg['generation']['generation_seed']}")
    res["intersection"] = None if sel is None else {k: sel.get(k) for k in ("pool", "intersection", "k", "sources")}
    return res


def text(r):
    from .analysis import fmt, test_line
    lines = ["\n== sft-diffusion-v0.4: solution paths of perturbed Dream vs AR (docs/DESIGN-v0.4.md; registered "
             "2026-12-15)"]
    if r is None:
        return lines + ["  disabled (v04.enabled false)"]
    d = r.get("decision")
    if d is None:
        return lines + ["  frontier pilot not decided yet (v04/pilot/decide)"]
    f = d["frontier"]
    pct = lambda v: fmt(None if v is None else 100 * v, 1)   # noqa: E731
    lines.append(f"  split {f['split']['selection']} selection / {f['split']['test']} test problems (seed "
                 f"{f['split']['seed']}); floor on the selection half {pct(f['floor'])}% ({f['reference']} - 5)")
    lines.append("  all 200 problems: setting, accuracy, approaches (Pareto front of its family marked *)")
    for fam in ("diffusion", "ar"):
        for k, v in f["all_stats"].items():
            if (k.startswith("dream") and fam == "diffusion") or (k.startswith("ar") and fam == "ar"):
                mark = "*" if k in f["pareto"][fam] else " "
                lines.append(f"   {mark} {k:<28} accuracy {pct(v['accuracy'])}%  approaches {fmt(v['approaches'])}  "
                             f"(problems with >= 2 correct {v['problems_with_2_correct']})")
    lines.append(f"  chosen on the selection half: Dream {f['diffusion']['chosen']} (approaches "
                 f"{fmt(f['diffusion']['approaches'])}), AR {f['ar']['chosen']} (approaches {fmt(f['ar']['approaches'])})")
    h = f["H9"]
    status = "-> supported" if h["supported"] else "-> not supported" if h["supported"] is False else \
        f"-> no test ({h.get('status') or 'fewer than 2 common problems'})"
    lines.append(f"  H9 test half, approaches {h['comparison']}: {h['problems']} common problems, mean "
                 f"{fmt(h['mean'])}, sd {fmt(h['sd'])}, t {fmt(h['t'])}, p {fmt(h['p'], 4)} {status}")
    lines.append("  test-half accuracy: " + ", ".join(f"{k} {pct(v)}%" for k, v in h["test_accuracy"].items())
                 + f" (floor {pct(h['test_floor'])}%)")
    for tail, v in f["early_knob"].items():
        lines.append(f"  early {tail}: approach gain over its base Dream {fmt(v['dream_approach_gain'])} vs AR "
                     f"{fmt(v['ar_approach_gain'])}; accuracy change Dream {pct(v['dream_accuracy_change'])} vs AR "
                     f"{pct(v['ar_accuracy_change'])} points")
    lines.append(f"  RL stage: {d['rl']['why']}")
    if "H10" in r:
        i = r.get("intersection")
        if i:
            lines.append(f"  intersection ({', '.join(i['sources'])} each >= k): {i['intersection']} of {i['pool']}")
        lines.append(test_line(f"H10a pass@1 GRPO {d['rl']['x_dream']}-{d['rl']['x_ar']}", r["H10"]["H10a"]))
        lines.append(test_line(f"H10b pass@1 GRPO {d['rl']['x_dream']}-D", r["H10"]["H10b"]))
        lines.append("  recorded (unadjusted):")
        for k, v in r["recorded"].items():
            lines.append(test_line(k, v))
        for key in sorted(r.get("per_seed") or {}):
            for seed, v in sorted(r["per_seed"][key].items(), key=lambda x: int(x[0])):
                lines.append(f"    {key:<12} s{seed:<4} p@1 {fmt(v['pass@1'])}  AUC {fmt(v['auc'])}  "
                             f"appr {fmt(v['approaches'])}")
    return lines
