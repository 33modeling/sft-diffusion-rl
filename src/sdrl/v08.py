"""sft-diffusion-v0.8: how many distinct solutions per problem does the student need before RL, and how the number of
distinct approaches grows with the number of samples (registered 2026-12-17 before any v0.8 run;
docs/DESIGN-v0.8-solution-paths-2026-12-17.md, configs/prereg.json "v08", configs/v08.json). Nothing of the main
study, the Planned Diffusion follow-up, v0.3, v0.4, v0.5, v0.6 or v0.7 changes, and nothing new is generated. Task
ids start with v08/; the tasks are listed last.

Motivation. Generative Recursive Reasoning (GRAM, arXiv 2605.19376) describes deterministic recursive models as
following one latent trajectory per input and gains accuracy and solution coverage from the number of stochastic
trajectories sampled in parallel. The manuscript places the same resource in the SFT data: the student sees several
solutions of a problem before RL. The primary condition B adds k distinct diffusion solutions per problem and D adds
k copies of the reference; nothing in between is trained, so the main study cannot tell whether the student needs
several solutions per problem or one new solution is enough.

Path-count conditions (study primary-paths: the primary student, task and seeds, the main SFT, GRPO, evaluation,
judge after RL and held-out tracking). On every problem of the main intersection the k added examples are
  P1   the first selected diffusion solution, k times
  P2   the first two selected diffusion solutions, k/2 times each
  (B   the k selected diffusion solutions: the primary study's condition, not trained again)
The selected solutions are those of the main selection in its order, so P1 is a subset of P2 and P2 of B. The number
of added examples per problem is k in all three; P1 and P2 are trained for the update count of the primary study's B
run of the same seed (grid.build_sft_plan, match B, match_study).
  v08/select/paths/math/g<gs>    writes the P1 and P2 lists next to a copy of B's (for the update match)

Family {H20, H21}: one-sided paired t over the seeds, Holm, alpha 0.05, pass@1 after GRPO.
  H20   B (k distinct solutions) > P1 (one solution k times); B is the primary study's run of the same seed.
  H21   P2 (two solutions) > P1.
Recorded without a decision: P1 against D of the primary study (one new solution against the reference repeated), B
against P2, pass@1 before RL, approach counts and equation sets before and after RL, AUC, the RL gain.

Coverage at N (recorded, no task, no model call). For every finished judge task of the first judge, from the stored
pairwise judgments: the grouping rule of judge.py applied to the correct solutions among the first N samples of a
problem, N = 1..judge.samples; the number of groups, averaged over all judged problems (a problem without a correct
sample counts as zero; a problem with a pair that has no stored judgment is left out and counted). A model that
repeats one approach has a curve that stays below one.
"""
from __future__ import annotations

V = "v08"
SOURCES = {"P1": "dream-one", "P2": "dream-two"}
CONDITIONS = tuple(SOURCES)
NOTE = "registered 2026-12-17 before any v0.8 run"


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled"))


def study(cfg):
    C = vcfg(cfg)
    main = next(x for x in cfg["studies"] if x["name"] == C.get("main_study", "primary"))
    return {**main, "name": C["study"], "optional": False}


def select_id(cfg):
    return f"v08/select/paths/{vcfg(cfg)['task']}/g{cfg['generation']['generation_seed']}"


def repeated(texts, n, k):
    """k examples from the first n texts: text 0, 1, .., n-1, 0, 1, .. (each text k / n times; n divides k)."""
    if n < 1 or k % n or len(texts) < n:
        raise ValueError(f"{len(texts)} solutions, {n} distinct needed for {k} examples")
    return [texts[i % n] for i in range(k)]


# ---------------------------------------------------------------- tasks
def v08_tasks(ctx):
    from .grid import student_tasks, task
    cfg = ctx.cfg
    if not enabled(cfg):
        return []
    C, e = vcfg(cfg), cfg["estimates_hours"]
    tn, gs, k = C["task"], cfg["generation"]["generation_seed"], int(C["k"])
    if k != int(cfg["selection"]["k"]):
        raise ValueError(f"v08.k {k} differs from selection.k {cfg['selection']['k']}: B would not be the same data")
    for cond, n in C["distinct"].items():
        if cond not in SOURCES or k % int(n):
            raise ValueError(f"v08.distinct {cond}: {n} must divide k = {k}")
    sel = select_id(cfg)
    out = [task(sel, "v08-select", "v08_select", deps=[f"select/{tn}/g{gs}"], hours=e["select_hours"],
                models=[cfg["eval"]["embedding_model"]], task=tn, gen_seed=gs)]
    st = study(cfg)
    for seed in st["seeds"]:
        for cond in CONDITIONS:
            out += student_tasks(ctx, st, cond, seed, gs, prefix="v08/", select=sel, block="v08-students",
                                 judge_after_rl=True, track=True,
                                 extra={"select": sel, "match": "B", "match_study": C.get("main_study", "primary"), "k": k,
                                        "track": True})
    return out


def rl_runs(cfg, ctx):
    """[(study, condition, seed, grpo id)] of the v0.8 GRPO runs (all tracked)."""
    from .grid import grpo_id
    if not enabled(cfg) or ctx is None:
        return []
    st = study(cfg)
    return [(st, cond, seed, "v08/" + grpo_id(st, cond, seed)) for seed in st["seeds"] for cond in CONDITIONS]


# ---------------------------------------------------------------- executors
def run_select(ctx, t, out):
    from .diversity import norm_text
    from .util import mean
    from .v06 import load_selection, write_selection
    p, C = t["params"], vcfg(ctx.cfg)
    k = int(C["k"])
    main = load_selection(ctx, p)
    selected, distinct = {}, {c: [] for c in CONDITIONS}
    for pid in main["intersection"]:
        texts = main["selected"][pid]["diffusion"]
        if len(texts) != k:
            raise ValueError(f"{pid}: {len(texts)} selected diffusion solutions, expected {k}")
        selected[pid] = {"diffusion": list(texts)}          # B's data, kept for the update match
        for cond, n in C["distinct"].items():
            selected[pid][SOURCES[cond]] = repeated(texts, int(n), k)
            distinct[cond].append(len({norm_text(x) for x in selected[pid][SOURCES[cond]]}))
    return write_selection(ctx, p, out, list(main["intersection"]), selected,
                           ("diffusion",) + tuple(SOURCES[c] for c in CONDITIONS),
                           distinct_texts={**{c: mean(v) for c, v in distinct.items()}, "B": float(k)})


def run_error(ctx, t, out):
    raise RuntimeError(f"the v0.8 tasks could not be listed: {t['params']['error']} (fix the code or configs/v08.json; "
                       "the main study is not affected)")


EXECUTORS = {"v08_select": run_select, "v08_error": run_error}


# ---------------------------------------------------------------- coverage at N (stored judgments only)
def coverage_curve(samples, problem, model, data, n_max):
    """[number of approach groups among the correct solutions in the first N samples, N = 1..n_max], or None when a
    pair has no stored judgment. samples: [(sample index j, text)] of the correct solutions."""
    from .judge import group, norm, pair_key
    samples = sorted(samples)
    texts = [x for _, x in samples]
    same = {}
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if norm(texts[i]) == norm(texts[j]):
                same[(i, j)] = True
                continue
            row = data.get(pair_key(model, problem, texts[i], texts[j]))
            if row is None:
                return None
            same[(i, j)] = row["same"]
    out = []
    for n in range(1, n_max + 1):
        m = sum(j < n for j, _ in samples)              # the correct solutions among the first n samples: a prefix
        out.append(len(group(m, same)))
    return out


def set_coverage(rows, ids, question, key, field, model, data, n_max):
    """{"coverage": [mean over the problems, N = 1..n_max], "problems", "left_out"} of one judged set."""
    from .util import mean
    by = {}
    for r in rows:
        if r["j"] < n_max and r[field]:
            by.setdefault(r[key], []).append((r["j"], r["text"]))
    curves, left = [], 0
    for i in ids:
        c = coverage_curve(by.get(i, []), question(i), model, data, n_max)
        if c is None:
            left += 1
        else:
            curves.append(c)
    return {"coverage": [mean([c[n] for c in curves]) for n in range(n_max)] if curves else None,
            "problems": len(curves), "left_out": left}


def coverage(ctx, tasks=None):
    """Coverage at N for every finished judge task of the first judge: {"settings": {key: ...}, "runs": {study:
    {phase: {condition: {seed: ...}}}}, "tracking": {run id: {set: ...}}, "errors": [...]}."""
    from .grid import build_queue, judge_sets
    from .postreg import judgments
    n_max = int(ctx.cfg["judge"]["samples"])
    out = {"samples": n_max, "settings": {}, "runs": {}, "tracking": {}, "errors": []}
    for t in tasks if tasks is not None else build_queue(ctx):
        if t["kind"] != "judge" or t["params"].get("on") == "calibration" or t["params"].get("judge_model"):
            continue
        done = ctx.complete(t["id"])
        if done is None:
            continue
        p = t["params"]
        try:
            data = judgments(ctx, t)
            res = {name: set_coverage(rows, ids, question, key, field, done["judge"], data, n_max)
                   for name, (rows, ids, question, key, field) in judge_sets(ctx, p).items()}
        except Exception as e:   # a missing or unreadable file must never break the report
            out["errors"].append(f"{t['id']}: {type(e).__name__}: {e}"[:300])
            continue
        if p["on"] == "eval":
            out["runs"].setdefault(p["study"], {}).setdefault(p["phase"], {}).setdefault(p["condition"], {})[
                str(p["seed"])] = res["final"]
        elif p["on"] == "track":
            out["tracking"][t["id"]] = res
        else:
            out["settings"][p["key"]] = next(iter(res.values()))
    return out


def coverage_means(cov):
    """{study: {phase: {condition: {"coverage": mean curve over the seeds, "seeds": n}}}}."""
    from .util import mean
    out = {}
    for st, phases in cov["runs"].items():
        for phase, conds in phases.items():
            for cond, seeds in conds.items():
                curves = [s["coverage"] for s in seeds.values() if s["coverage"]]
                if curves:
                    out.setdefault(st, {}).setdefault(phase, {})[cond] = {
                        "coverage": [mean([c[n] for c in curves]) for n in range(len(curves[0]))], "seeds": len(curves)}
    return out


# ---------------------------------------------------------------- analysis and report
def analysis(ctx, values, alpha=0.05):
    from .analysis import label, seed_row, supported, test
    from . import stats as S
    from .grid import sft_id
    from .v06 import gain_test, gains
    cfg = ctx.cfg
    if not enabled(cfg):
        return None
    C = vcfg(cfg)
    alpha = float(C.get("alpha", alpha))
    st = study(cfg)
    name, seeds, main = st["name"], st["seeds"], C.get("main_study", "primary")
    # the primary study's A, B and D were trained on the same pool and intersection with the same seeds
    vals = dict(values)
    for (s_, phase, cond, seed), c in values.items():
        if s_ == main and cond in ("A", "B", "D"):
            vals[(name, phase, cond, seed)] = c
    tests = {"H20": test(vals, name, "grpo", "pass@1", "B", "P1", seeds=seeds),
             "H21": test(vals, name, "grpo", "pass@1", "P2", "P1", seeds=seeds)}
    full = all(v["p"] is not None for v in tests.values())
    adjusted = S.holm({h: v["p"] for h, v in tests.items()}) if full else {}
    for h, v in tests.items():
        v["p_holm"] = adjusted.get(h)
        v["supported"] = supported(v, alpha, "p_holm")
    res = {"note": NOTE, "study": name, "selection": ctx.complete(select_id(cfg)), "tests": tests}
    rec = {}
    for x, y in (("P1", "D"), ("B", "P2"), ("P2", "D")):
        rec[f"pass@1 GRPO {x} > {label(y)}"] = test(vals, name, "grpo", "pass@1", x, y, seeds=seeds)
    for x, y in (("B", "P1"), ("P2", "P1")):
        for phase, m in (("sft", "pass@1"), ("sft", "approaches"), ("sft", "equations"), ("grpo", "auc"),
                         ("grpo", "approaches"), ("grpo", "equations")):
            rec[f"{m} {phase.upper()} {x} > {y}"] = test(vals, name, phase, m, x, y, seeds=seeds)
    for v in rec.values():
        v["supported"] = supported(v, alpha)
    res["recorded"] = rec
    g = {**gains(values, main, seeds, ("B", "D")), **gains(values, name, seeds, CONDITIONS)}
    res["rl_gain"] = {"per_seed": {c: {str(s): v for s, v in x.items()} for c, x in g.items()},
                      "tests": {f"{x} - {y}": gain_test(g, x, y, seeds, alpha) for x, y in (("B", "P1"), ("P2", "P1"))}}
    res["sft_data"] = {}
    for cond in CONDITIONS:
        done = [c for c in (ctx.complete("v08/" + sft_id(st, cond, s)) for s in seeds) if c is not None]
        res["sft_data"][cond] = {"runs": len(done), **{k: sum(c[k] for c in done) / len(done) if done else None
                                                       for k in ("examples_per_epoch", "updates", "target_tokens")}}
    table = {}
    for (s_, phase, cond, seed), c in values.items():
        if s_ == name:
            table.setdefault(f"{phase} {cond}", {})[str(seed)] = seed_row(c)
    res["per_seed"] = table
    try:
        cov = coverage(ctx)
        res["coverage"] = {**cov, "means": coverage_means(cov)}
    except Exception as e:   # never breaks the section
        res["coverage"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return res


def text(r):
    from .analysis import fmt, test_line
    from .util import mean
    lines = ["\n== sft-diffusion-v0.8: number of distinct solutions per problem before RL, and coverage at N samples "
             "(docs/DESIGN-v0.8-solution-paths-2026-12-17.md; registered 2026-12-17)"]
    if r is None:
        return lines + ["  disabled (v08.enabled false)"]
    s = r["selection"]
    lines.append("  -- path count: P1 one diffusion solution k times, P2 two solutions k/2 times each, B k distinct "
                 "(primary study)")
    if s is None:
        lines.append("  added solutions not written yet (v08/select/paths)")
    else:
        lines.append(f"  problems {s['problems']}; distinct texts among the {s['k']} added: "
                     + ", ".join(f"{c} {fmt(v)}" for c, v in s["distinct_texts"].items()))
        lines += [f"    {src:<10} equation sets {fmt(v['equation_sets'])}  3-gram distance {fmt(v['ngram_distance'], 3)}  "
                  f"characters {fmt(v['characters_per_solution'], 0)}" for src, v in s["added"].items()]
    lines.append(test_line("H20 pass@1 GRPO B-P1", r["tests"]["H20"]))
    lines.append(test_line("H21 pass@1 GRPO P2-P1", r["tests"]["H21"]))
    lines.append("  SFT data (mean over the finished runs):")
    for cond, v in r["sft_data"].items():
        lines.append(f"    {cond:<3} runs {v['runs']}  examples per epoch {fmt(v['examples_per_epoch'], 0)}  updates "
                     f"{fmt(v['updates'], 0)}  target tokens {fmt(v['target_tokens'], 0)}")
    lines.append("  recorded (unadjusted):")
    for k, v in r["recorded"].items():
        lines.append(test_line(k, v))
    lines.append("  RL gain, pass@1 after GRPO - before (points; recorded):")
    for k, v in r["rl_gain"]["per_seed"].items():
        lines.append(f"    {k:<4} n {len(v)}  mean {fmt(mean(list(v.values())))}")
    for k, v in r["rl_gain"]["tests"].items():
        lines.append(test_line(f"gain {k}", v))
    for key in sorted(r["per_seed"]):
        for seed, v in sorted(r["per_seed"][key].items(), key=lambda x: int(x[0])):
            lines.append(f"    {key:<10} s{seed:<4} p@1 {fmt(v['pass@1'])}  AUC {fmt(v['auc'])}  appr {fmt(v['approaches'])}")
    c = r.get("coverage") or {}
    lines.append("  -- coverage at N: approach groups among the correct solutions in the first N samples, mean over all "
                 "judged problems (stored judgments; recorded, no test)")
    if c.get("error"):
        return lines + [f"  not available: {c['error']}"]
    at = [n for n in (1, 2, 4, 8, 16, 32, 64) if n <= c.get("samples", 0)]
    head = "  ".join(f"N={n:<3}" for n in at)

    def row(name, v):
        if not v or not v.get("coverage"):
            return f"    {name:<44} -"
        return f"    {name:<44} " + "  ".join(f"{v['coverage'][n - 1]:5.2f}" for n in at)
    lines.append(f"    {'':<44} {head}")
    for key, v in (c.get("settings") or {}).items():
        lines.append(row(f"setting {key}", v) + (f"  left out {v['left_out']}" if v.get("left_out") else ""))
    for st, phases in (c.get("means") or {}).items():
        for phase, conds in phases.items():
            for cond, v in conds.items():
                lines.append(row(f"{st} {phase} {cond} ({v['seeds']} seeds)", v))
    if c.get("tracking"):
        lines.append(f"    tracking snapshots: {len(c['tracking'])} runs (analysis.json, v08.coverage.tracking)")
    if c.get("errors"):
        lines.append(f"    {len(c['errors'])} task(s) could not be read: " + "; ".join(c["errors"][:3]))
    if not (c.get("settings") or c.get("runs")):
        lines.append("    (no finished judge task yet)")
    return lines
