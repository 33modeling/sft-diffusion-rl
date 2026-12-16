"""sft-diffusion-v0.6: does the diversity that the diffusion generator supplies help RL (registered 2026-12-16 before
any v0.6 run; docs/DESIGN-v0.6-diversity-for-rl-2026-12-16.md, configs/prereg.json "v06", configs/v06.json). Nothing
of the main study, the Planned Diffusion follow-up, v0.3, v0.4 or v0.5 changes, and nothing new is generated: the
sources are the stored samples and the stored selection of the MATH pool. Task ids start with v06/; the tasks are
listed after the main study and the Planned Diffusion follow-up, before v0.4.

The main comparison (B against C') changes the generator and the diversity of the added solutions together. Two
contrasts separate them; both use study primary-diversity (the primary student, task and seeds, the main SFT, GRPO,
evaluation, judge after RL, snapshots and held-out tracking every 25 updates).

Diversity contrast (conditions B_HI and B_LO; the manuscript's B+ and B-). One generator, the diffusion source of B.
  v06/judge/math/g<gs>/shard<k>   the main judge groups all verified, deduplicated diffusion solutions of every
                                  problem of the main intersection (the candidates of the main selection)
  v06/select/contrast/math/g<gs>  wide: solutions taken from the groups in turn (groups by their earliest sample),
                                  so k solutions cover min(k, groups) approaches; narrow: solutions taken from the
                                  largest group first (ties: the earlier group), the fewest approaches k can cover.
                                  Problems where the two counts are equal get no added solutions in either condition.
B_LO is matched in updates to B_HI. H16: pass@1 after GRPO, B_HI > B_LO.

Supplement contrast (conditions M_D and M_A). On the main intersection, from_base AR' solutions (the first of the
main selection, the same ones in both conditions) are completed to k with the first selected solutions of the
diffusion source (M_D) or of the plain AR source (M_A); a solution equal to one already taken is passed over.
  v06/select/supplement/math/g<gs>
  v06/supplement/judge            manipulation check: the approach count of the k added solutions of both conditions
                                  on check_problems seeded problems of the intersection
M_A is matched in updates to M_D. H17: pass@1 after GRPO, M_D > M_A.

Family {H16, H17}: one-sided paired t over the seeds, Holm, alpha 0.05. Recorded without a decision: the RL gain
(pass@1 after GRPO minus before) of these and the primary conditions, pass@1 before RL, approach counts (registered
and common-subset form), equation sets, AUC, M_D and M_A against C' and B of the primary study (same problems), and
the problems of the pool that the diffusion source solves and an AR source does not (stored samples).
"""
from __future__ import annotations

V = "v06"
SOURCES = {"B_HI": "dream-wide", "B_LO": "dream-narrow", "M_D": "mix-dream", "M_A": "mix-ar"}
CONTRASTS = {"contrast": ("B_HI", "B_LO"), "supplement": ("M_D", "M_A")}   # (reference of the update match, other)
CONDITIONS = tuple(c for pair in CONTRASTS.values() for c in pair)
NOTE = "registered 2026-12-16 before any v0.6 run"


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled"))


def study(cfg):
    C = vcfg(cfg)
    main = next(x for x in cfg["studies"] if x["name"] == C.get("main_study", "primary"))
    return {**main, "name": C["study"], "optional": False}


# ---------------------------------------------------------------- the selection rules
def wide(groups, k):
    """k indices covering as many groups as possible: the groups in the order of their earliest member, one member of
    each in turn (members in sample order)."""
    order = sorted((sorted(g) for g in groups), key=lambda g: g[0])
    out, depth = [], 0
    while len(out) < k:
        row = [g[depth] for g in order if len(g) > depth]
        if not row:
            raise ValueError(f"{sum(map(len, groups))} solutions, {k} needed")
        out += row[:k - len(out)]
        depth += 1
    return out


def narrow(groups, k):
    """k indices covering as few groups as possible: the largest group first (ties: the earlier group), its members in
    sample order, then the next largest."""
    order = sorted((sorted(g) for g in groups), key=lambda g: (-len(g), g[0]))
    out = [i for g in order for i in g][:k]
    if len(out) < k:
        raise ValueError(f"{len(out)} solutions, {k} needed")
    return out


def covered(groups, chosen):
    """Number of groups that hold one of the chosen indices."""
    chosen = set(chosen)
    return sum(bool(chosen & set(g)) for g in groups)


def complete(base, others, n):
    """(base + the first n of `others` whose normalized text is not taken yet, number of repeats used). Repeats are
    used only when `others` has too few other texts."""
    from .diversity import norm_text
    out, seen, left = list(base), {norm_text(x) for x in base}, []
    for x in others:
        if len(out) == len(base) + n:
            break
        if norm_text(x) in seen:
            left.append(x)
        else:
            seen.add(norm_text(x))
            out.append(x)
    repeats = len(base) + n - len(out)
    out += left[:repeats]
    if len(out) != len(base) + n:
        raise ValueError(f"{len(others)} solutions, {n} needed")
    return out, repeats


# ---------------------------------------------------------------- tasks
def judge_parts(ctx):
    """The pool in slices; each judge shard takes the intersection problems of its slice (the queue is listed before
    the intersection is known)."""
    ids, _ = ctx.pool(vcfg(ctx.cfg)["task"])
    n = int(vcfg(ctx.cfg)["judge"]["shard_problems"])
    return [ids[s:s + n] for s in range(0, len(ids), n)]


def v06_tasks(ctx):
    from .grid import judge_hours, source_shards, student_tasks, task
    cfg = ctx.cfg
    if not enabled(cfg):
        return []
    C, e, J = vcfg(cfg), cfg["estimates_hours"], cfg["judge"]
    tn, gs, k = C["task"], cfg["generation"]["generation_seed"], int(C["k"])
    main_sel = f"select/{tn}/g{gs}"
    shards = source_shards(ctx, tn, gs)
    emb = [cfg["eval"]["embedding_model"]]
    common = dict(task=tn, gen_seed=gs)
    out, judges = [], []
    for kk, ids in enumerate(judge_parts(ctx)):
        tid = f"v06/judge/{tn}/g{gs}/shard{kk:02d}"
        out.append(task(tid, "v06-select", "v06_judge", deps=[main_sel],
                        hours=judge_hours(cfg, len(ids) * C["judge"]["pairs_per_problem"]), shard=kk, problems=len(ids),
                        models=[J["model"]], **common))
        judges.append(tid)
    sel = {name: f"v06/select/{name}/{tn}/g{gs}" for name in CONTRASTS}
    out.append(task(sel["contrast"], "v06-select", "v06_select_contrast", deps=judges + [main_sel],
                    hours=e["select_hours"], models=emb, **common))
    out.append(task(sel["supplement"], "v06-select", "v06_select_supplement",
                    deps=[main_sel] + [x for ids in shards.values() for x in ids], hours=e["select_hours"], models=emb,
                    **common))
    out.append(task("v06/supplement/judge", "v06-select", "v06_supplement_judge", deps=[sel["supplement"]],
                    hours=judge_hours(cfg, 2 * int(C["supplement"]["check_problems"]) * k * (k - 1) // 2),
                    models=[J["model"]], **common))
    st = study(cfg)
    for seed in st["seeds"]:
        for name, (ref, other) in CONTRASTS.items():
            for cond in (ref, other):
                out += student_tasks(ctx, st, cond, seed, gs, prefix="v06/", select=sel[name], block="v06-students",
                                     judge_after_rl=True, track=True,
                                     extra={"select": sel[name], "match": ref, "k": k, "track": True})
    return out


def rl_runs(cfg, ctx):
    """[(study, condition, seed, grpo id)] of the v0.6 GRPO runs (all tracked)."""
    from .grid import grpo_id
    if not enabled(cfg) or ctx is None:
        return []
    st = study(cfg)
    return [(st, cond, seed, "v06/" + grpo_id(st, cond, seed)) for seed in st["seeds"] for cond in CONDITIONS]


# ---------------------------------------------------------------- executors
def load_selection(ctx, p):
    from .grid import PAIR
    from .util import read_json
    return read_json(ctx.runs / PAIR / f"select/{p['task']}/g{p['gen_seed']}" / "selected.json")


def run_judge(ctx, t, out):
    """Approach groups of every verified, deduplicated diffusion solution of the shard's intersection problems."""
    from .diversity import dedupe
    from .grid import PAIR, make_judge, source_shards
    from .judge import PROMPT_VERSION, Cache, cluster_problems
    from .measure import read_rows
    from .util import sha256_file, write_json
    p, cfg = t["params"], ctx.cfg
    mine = set(judge_parts(ctx)[p["shard"]]) & set(load_selection(ctx, p)["intersection"])
    by = {}
    for sid in source_shards(ctx, p["task"], p["gen_seed"])["diffusion"]:
        for r in read_rows(ctx.runs / PAIR / sid / "samples.jsonl.gz"):
            if r["pid"] in mine and r["verified"]:
                by.setdefault(r["pid"], []).append(r)
    inputs = []
    for pid in sorted(by):
        problem = ctx.dataset.problem(pid)
        texts = [r["text"] for r in sorted(by[pid], key=lambda r: r["j"])]
        inputs.append({"id": pid, "problem": problem["question"],
                       "texts": [texts[i] for i in dedupe(texts, problem["solution"])]})
    clusters, judged, model = {}, 0, cfg["judge"]["model"]
    if inputs:
        judge = make_judge(ctx)
        model = getattr(judge, "name", model)
        cache = Cache(out / "judgments.jsonl")
        clusters = cluster_problems(inputs, judge, model=model, cache=cache, report=ctx.report)
        judged = len(cache.data)
    write_json(out / "groups.json", {x["id"]: {"texts": x["texts"], "groups": clusters[x["id"]]["groups"]}
                                     for x in inputs})
    return {"judge": model, "prompt_version": PROMPT_VERSION, "problems": len(inputs), "judged_pairs": judged,
            "groups_sha256": sha256_file(out / "groups.json")}


def source_stats(ctx, p, selected, ids, sources):
    """Per source the surface diversity and length of the added solutions (means over the problems)."""
    from .diversity import distinct_equation_sets, mean_cosine_distance, mean_pairwise
    from .util import mean
    emb = ctx.embedder()
    out = {}
    for src in sources:
        texts = [selected[i][src] for i in ids]
        out[src] = {"equation_sets": mean([distinct_equation_sets(x) for x in texts]),
                    "ngram_distance": mean([mean_pairwise(x, ctx.cfg["selection"]["ngram"]) for x in texts]),
                    "embedding_distance": mean([mean_cosine_distance(emb.encode(x)) for x in texts]),
                    "characters_per_solution": mean([len(s) for x in texts for s in x])}
    return out


def write_selection(ctx, p, out, ids, selected, sources, **extra):
    from .util import sha256_file, write_json
    if not ids:
        raise ValueError("no problem qualifies: nothing to train the two conditions on")
    k = int(vcfg(ctx.cfg)["k"])
    write_json(out / "selected.json", {"k": k, "intersection": ids, "selected": selected})
    from collections import Counter
    levels = Counter(str(ctx.dataset.problem(i).get("level")) for i in ids)
    return {"task": p["task"], "gen_seed": p["gen_seed"], "k": k, "problems": len(ids),
            "added": source_stats(ctx, p, selected, ids, sources), "level": dict(sorted(levels.items())), **extra,
            "selected_sha256": sha256_file(out / "selected.json")}


def run_select_contrast(ctx, t, out):
    from collections import Counter
    from .grid import PAIR
    from .util import mean, read_json
    p, k = t["params"], int(vcfg(ctx.cfg)["k"])
    groups = {}
    for dep in t["deps"]:
        if dep.startswith("v06/judge/"):
            groups.update(read_json(ctx.runs / PAIR / dep / "groups.json"))
    inter = load_selection(ctx, p)["intersection"]
    ids, selected, high, low, per_problem, few = [], {}, [], [], [], 0
    for pid in inter:
        g, texts = groups[pid]["groups"], groups[pid]["texts"]
        if len(texts) < k:
            few += 1            # cannot happen with the registered k (the intersection asks for as many)
            continue
        w, n = wide(g, k), narrow(g, k)
        a, b = covered(g, w), covered(g, n)
        per_problem.append(len(g))
        if a <= b:
            continue
        ids.append(pid)
        high.append(a)
        low.append(b)
        selected[pid] = {SOURCES["B_HI"]: [texts[i] for i in w], SOURCES["B_LO"]: [texts[i] for i in n]}
    return write_selection(ctx, p, out, ids, selected, (SOURCES["B_HI"], SOURCES["B_LO"]), main_intersection=len(inter),
                           fewer_than_k=few, approaches_available=mean(per_problem),
                           approaches={"B_HI": mean(high), "B_LO": mean(low)},
                           approach_pairs={f"{a} vs {b}": n for (a, b), n in sorted(Counter(zip(high, low)).items())})


def coverage(ctx, p):
    """What the diffusion source adds to the AR sources over the whole pool: problems with a verified solution per
    source, and per pair of sources (stored samples; both pairs of an AR' union have the same number of samples)."""
    from .grid import PAIR, source_shards
    from .measure import read_rows
    solved = {}
    for src, sids in source_shards(ctx, p["task"], p["gen_seed"]).items():
        solved[src] = {r["pid"] for sid in sids for r in read_rows(ctx.runs / PAIR / sid / "samples.jsonl.gz")
                       if r["verified"]}
    d, a, b = solved["diffusion"], solved["ar"], solved["ar-div"]
    return {"pool": len(ctx.pool(p["task"])[0]), "solved": {s: len(v) for s, v in solved.items()},
            "ar-div or diffusion": len(b | d), "ar-div or ar": len(b | a), "diffusion, not ar-div": len(d - b),
            "ar-div, not diffusion": len(b - d), "diffusion, neither AR source": len(d - a - b)}


def run_select_supplement(ctx, t, out):
    p, C = t["params"], vcfg(ctx.cfg)
    S, k = C["supplement"], int(C["k"])
    n = int(S["from_base"])
    main = load_selection(ctx, p)
    selected, repeats = {}, {"M_D": 0, "M_A": 0}
    for pid in main["intersection"]:
        x = main["selected"][pid]
        base = x[S["base"]][:n]
        selected[pid] = {}
        for cond, src in (("M_D", "diffusion"), ("M_A", "ar")):
            selected[pid][SOURCES[cond]], r = complete(base, x[src], k - n)
            repeats[cond] += r
    return write_selection(ctx, p, out, list(main["intersection"]), selected, (SOURCES["M_D"], SOURCES["M_A"]),
                           from_base=n, base=S["base"], repeated_solutions=repeats, coverage=coverage(ctx, p))


def run_supplement_judge(ctx, t, out):
    from .grid import PAIR, make_judge
    from .judge import PROMPT_VERSION, Cache, cluster_problems
    from .util import draw, mean, read_json, write_json
    p, C = t["params"], vcfg(ctx.cfg)
    data = read_json(ctx.runs / PAIR / t["deps"][0] / "selected.json")
    S = C["supplement"]
    ids = draw(data["intersection"], min(int(S["check_problems"]), len(data["intersection"])), S["check_seed"],
               "v06-supplement")
    inputs = [{"id": f"{cond}|{pid}", "problem": ctx.dataset.problem(pid)["question"],
               "texts": data["selected"][pid][SOURCES[cond]]} for pid in ids for cond in ("M_D", "M_A")]
    judge = make_judge(ctx)
    model = getattr(judge, "name", ctx.cfg["judge"]["model"])
    cache = Cache(out / "judgments.jsonl")
    c = cluster_problems(inputs, judge, model=model, cache=cache, report=ctx.report)
    counts = {cond: {pid: c[f"{cond}|{pid}"]["count"] for pid in ids} for cond in ("M_D", "M_A")}
    write_json(out / "counts.json", counts)
    return {"judge": model, "prompt_version": PROMPT_VERSION, "problems": len(ids), "judged_pairs": len(cache.data),
            "approaches": {cond: mean(list(v.values())) for cond, v in counts.items()}}


def run_error(ctx, t, out):
    raise RuntimeError(f"the v0.6 tasks could not be listed: {t['params']['error']} (fix the code or configs/v06.json; "
                       "the main study is not affected)")


EXECUTORS = {"v06_judge": run_judge, "v06_select_contrast": run_select_contrast,
             "v06_select_supplement": run_select_supplement, "v06_supplement_judge": run_supplement_judge,
             "v06_error": run_error}


# ---------------------------------------------------------------- analysis and report
def gains(values, name, seeds, conditions):
    """{condition: {seed: pass@1 after GRPO - pass@1 before, in points}} where both evaluations exist."""
    from .analysis import metric
    out = {}
    for cond in conditions:
        for seed in seeds:
            a, b = values.get((name, "grpo", cond, seed)), values.get((name, "sft", cond, seed))
            if a is None or b is None or metric(a, "pass@1") is None or metric(b, "pass@1") is None:
                continue
            out.setdefault(cond, {})[seed] = metric(a, "pass@1") - metric(b, "pass@1")
    return out


def gain_test(g, x, y, seeds, alpha):
    """Paired difference of the RL gains of two conditions (recorded; a missing seed leaves it without a test)."""
    from . import stats as S
    from .analysis import label
    from .util import mean
    used = [s for s in seeds if s in g.get(x, {}) and s in g.get(y, {})]
    diffs = [g[x][s] - g[y][s] for s in used]
    missing = [s for s in seeds if s not in used]
    if missing:
        r = {"n": len(diffs), "mean": mean(diffs) if diffs else None, "sd": None, "t": None, "p": None,
             "status": "incomplete", "missing_seeds": missing}
    else:
        r = {k: v for k, v in S.paired_t(diffs, "greater").items() if k != "values"}
    r.update(comparison=f"{label(x)} - {label(y)}", metric="pass@1 after GRPO - before", seeds=used, diffs=diffs,
             mde=S.mde(r.get("sd"), len(diffs), alpha=alpha) if len(diffs) >= 2 and r.get("sd") else None)
    return r


def analysis(ctx, values, alpha=0.05):
    from .analysis import holm_family, label, seed_row, supported, test
    from .grid import PAIR
    from .util import read_json
    from .v05 import problem_test
    cfg = ctx.cfg
    if not enabled(cfg):
        return None
    C = vcfg(cfg)
    alpha = float(C.get("alpha", alpha))
    tn, gs = C["task"], cfg["generation"]["generation_seed"]
    st = study(cfg)
    name, seeds, main = st["name"], st["seeds"], C.get("main_study", "primary")
    res = {"note": NOTE, "study": name,
           "contrast": ctx.complete(f"v06/select/contrast/{tn}/g{gs}"),
           "supplement": ctx.complete(f"v06/select/supplement/{tn}/g{gs}"),
           "tests": holm_family(values, name, {"H16": ("grpo", "pass@1", "B_HI", "B_LO"),
                                               "H17": ("grpo", "pass@1", "M_D", "M_A")}, seeds, alpha)}
    check = ctx.complete("v06/supplement/judge")
    res["supplement_check"] = None
    if check is not None:
        c = read_json(ctx.runs / PAIR / "v06/supplement/judge" / "counts.json")
        res["supplement_check"] = {**problem_test(c["M_D"], c["M_A"], alpha), "approaches": check["approaches"],
                                   "comparison": "M_D - M_A, approaches among the added solutions"}
    # the primary study's B and C' were trained on the same intersection: read next to the mixtures
    vals = dict(values)
    for (s_, phase, cond, seed), c in values.items():
        if s_ == main and cond in ("A", "B", "Cp"):
            vals[(name, phase, cond, seed)] = c
    rec = {}
    for x, y in CONTRASTS.values():
        for phase, m in (("sft", "pass@1"), ("sft", "approaches"), ("sft", "approaches_common"), ("sft", "equations"),
                         ("grpo", "auc"), ("grpo", "approaches"), ("grpo", "equations")):
            rec[f"{m} {phase.upper()} {x} > {y}"] = test(vals, name, phase, m, x, y, seeds=seeds)
    for x, y in (("M_D", "Cp"), ("M_A", "Cp"), ("M_D", "B"), ("B_HI", "A"), ("B_LO", "A")):
        rec[f"pass@1 GRPO {x} > {label(y)}"] = test(vals, name, "grpo", "pass@1", x, y, seeds=seeds)
    for v in rec.values():
        v["supported"] = supported(v, alpha)
    res["recorded"] = rec
    mine = gains(values, name, seeds, CONDITIONS)
    prim = gains(values, main, seeds, cfg["conditions"])
    tests = {f"{x} - {y}": gain_test(mine, x, y, seeds, alpha) for x, y in CONTRASTS.values()}
    tests.update({f"B - {label(y)} (primary)": gain_test(prim, "B", y, seeds, alpha) for y in ("Cp", "D", "A")})
    res["rl_gain"] = {"per_seed": {**{f"primary {label(c)}": {str(s): v for s, v in g.items()} for c, g in prim.items()},
                                   **{c: {str(s): v for s, v in g.items()} for c, g in mine.items()}}, "tests": tests}
    from .grid import sft_id
    res["sft_data"] = {}
    for cond in CONDITIONS:      # examples per epoch, updates and target tokens of the SFT runs (mean over seeds)
        done = [c for c in (ctx.complete("v06/" + sft_id(st, cond, s)) for s in seeds) if c is not None]
        res["sft_data"][cond] = {"runs": len(done), **{k: sum(c[k] for c in done) / len(done) if done else None
                                                       for k in ("examples_per_epoch", "updates", "target_tokens")}}
    table = {}
    for (s_, phase, cond, seed), c in values.items():
        if s_ == name:
            table.setdefault(f"{phase} {cond}", {})[str(seed)] = seed_row(c)
    res["per_seed"] = table
    return res


def text(r):
    from .analysis import fmt, test_line
    from .util import mean
    from .v05 import fmt_test
    lines = ["\n== sft-diffusion-v0.6: does the diversity of the diffusion solutions help RL "
             "(docs/DESIGN-v0.6-diversity-for-rl-2026-12-16.md; registered 2026-12-16)"]
    if r is None:
        return lines + ["  disabled (v06.enabled false)"]

    def added(x):
        return [f"    {src:<13} equation sets {fmt(v['equation_sets'])}  3-gram distance {fmt(v['ngram_distance'], 3)}  "
                f"embedding distance {fmt(v['embedding_distance'], 3)}  characters {fmt(v['characters_per_solution'], 0)}"
                for src, v in x["added"].items()]
    c, s = r["contrast"], r["supplement"]
    lines.append("  -- diversity contrast: same diffusion source, B_HI many and B_LO few approaches per problem")
    if c is None:
        lines.append("  added solutions not selected yet (v06/select/contrast)")
    else:
        lines.append(f"  problems where the counts differ: {c['problems']} of {c['main_intersection']}; approaches among "
                     f"the {c['k']} added: B_HI {fmt(c['approaches']['B_HI'])}, B_LO {fmt(c['approaches']['B_LO'])} "
                     f"(available {fmt(c['approaches_available'])}); {c['approach_pairs']}")
        lines += added(c)
    lines.append(test_line("H16 pass@1 GRPO B_HI-B_LO", r["tests"]["H16"]))
    lines.append("  -- supplement contrast: AR' solutions completed with diffusion (M_D) or plain AR (M_A)")
    if s is None:
        lines.append("  added solutions not selected yet (v06/select/supplement)")
    else:
        v = s["coverage"]
        lines.append(f"  problems {s['problems']}; repeated solutions {s['repeated_solutions']}")
        lines += added(s)
        lines.append("  pool problems with a verified solution: " + ", ".join(f"{k} {n}" for k, n in v["solved"].items())
                     + "; " + ", ".join(f"{k}: {n}" for k, n in v.items() if k not in ("solved", "pool"))
                     + f"; pool {v['pool']}")
    if r["supplement_check"]:
        lines.append(fmt_test("check: approaches added", r["supplement_check"]))
    lines.append(test_line("H17 pass@1 GRPO M_D-M_A", r["tests"]["H17"]))
    lines.append("  SFT data (mean over the finished runs):")
    for cond, v in r["sft_data"].items():
        lines.append(f"    {cond:<5} runs {v['runs']}  examples per epoch {fmt(v['examples_per_epoch'], 0)}  updates "
                     f"{fmt(v['updates'], 0)}  target tokens {fmt(v['target_tokens'], 0)}")
    lines.append("  recorded (unadjusted):")
    for k, v in r["recorded"].items():
        lines.append(test_line(k, v))
    lines.append("  RL gain, pass@1 after GRPO - before (points; recorded):")
    for k, v in r["rl_gain"]["per_seed"].items():
        lines.append(f"    {k:<12} n {len(v)}  mean {fmt(mean(list(v.values())))}")
    for k, v in r["rl_gain"]["tests"].items():
        lines.append(test_line(f"gain {k}", v))
    for key in sorted(r["per_seed"]):
        for seed, v in sorted(r["per_seed"][key].items(), key=lambda x: int(x[0])):
            lines.append(f"    {key:<12} s{seed:<4} p@1 {fmt(v['pass@1'])}  AUC {fmt(v['auc'])}  "
                         f"appr {fmt(v['approaches'])}")
    return lines
