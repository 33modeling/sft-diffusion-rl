"""sft-diffusion-v0.7: where in the denoising trajectory does added noise produce distinct correct approaches?
(registered 2026-12-17 before any v0.7 run; docs/DESIGN-v0.7-noise-placement-2026-12-17.md, configs/prereg.json
"v07", configs/v07.json). Nothing of the main study, the Planned Diffusion follow-up, v0.3, v0.4, v0.5 or v0.6
changes; the v0.7 tasks have ids under v07/ and are listed last.

Motivation. The manuscript's argument for perturbed diffusion decoding is that noise in the FIRST denoising steps
changes which tokens are decided first, and that the rest of the sample is completed around them. v0.4 tests the early
window against the unperturbed setting and against the same knob in AR order, but never moves the window. Generative
Recursive Reasoning (GRAM, arXiv 2605.19376) reports for a recursive latent model that the place of the injected
noise decides the outcome: noise at the high-level transition gives accuracy and solution coverage, noise at every
low-level step gives 0% accuracy (its ablation table). The analogous control for a masked diffusion sampler is to keep
the amount of noise and move it.

Settings (block v07-pilot). The main pilot's 200 MATH problems x 16 samples, the fine-tuned Dream generator of the
main study, the chosen Dream setting of pilot/decide as base, the same judge. A window of `fraction` x steps denoising
steps is drawn at token temperature T_e; the other steps are the base setting's.
  early   the window starts at step 0: the v0.4 setting dream-early-f<f>-t<T_e> (not generated again)
  mid     dream-window-mid-f<f>-t<T_e>: the window is centred
  late    dream-window-late-f<f>-t<T_e>: the window ends at the last step
  all     dream-window-all-t<T_e>: every step at T_e (the window is the whole trajectory; more noise in total)
  v07/pilot/gen/<key>/shard<kk>, v07/pilot/judge/<key>, v07/pilot/test

Hypotheses, family {H18, H19}, Holm, alpha 0.05, one-sided paired t over problems; a problem's value is its mean over
the temperatures T_e for which it qualifies.
  H18 (placement)   approach count, early minus late > 0, over the problems with >= min_correct judged solutions in
                    both settings.
  H19 (every step)  accuracy (verified share of the 16 samples), early minus all > 0, over all pilot problems.
Recorded without a decision: accuracy and approach count of every setting and of the base; mid against early and
late; early minus all in approach count; approach count per verified solution.
No RL stage: v0.7 decides nothing about the SFT data of any study.
"""
from __future__ import annotations

from .pilot import fmt_num

V = "v07"
PLACES = ("early", "mid", "late", "all")
NOTE = "registered 2026-12-17 before any v0.7 run"


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled"))


def early_key(cfg, temperature):
    """The v0.4 key of the early window with the same length and temperature."""
    return f"dream-early-f{fmt_num(vcfg(cfg)['fraction'])}-t{fmt_num(temperature)}"


def settings(cfg):
    """Ordered v0.7 settings (the early window is v0.4's and is not listed)."""
    C = vcfg(cfg)
    f = float(C["fraction"])
    out = []
    for t in C["temperatures"]:
        for place in ("mid", "late"):
            start = {"mid": (1. - f) / 2., "late": 1. - f}[place]
            out.append({"key": f"dream-window-{place}-f{fmt_num(f)}-t{fmt_num(t)}", "generator": "diffusion",
                        "place": place, "early_fraction": f, "early_temperature": float(t),
                        "early_start_fraction": start})
        out.append({"key": f"dream-window-all-t{fmt_num(t)}", "generator": "diffusion", "place": "all",
                    "early_fraction": 1.0, "early_temperature": float(t)})
    return out


def keys_by_place(cfg, temperature):
    t = fmt_num(temperature)
    f = fmt_num(vcfg(cfg)["fraction"])
    return {"early": early_key(cfg, temperature), "mid": f"dream-window-mid-f{f}-t{t}",
            "late": f"dream-window-late-f{f}-t{t}", "all": f"dream-window-all-t{t}"}


def setting_by_key(cfg, key):
    for s in settings(cfg):
        if s["key"] == key:
            return s
    raise KeyError(key)


def resolve(cfg, key, decision):
    """Sampler settings of a v0.7 key on the chosen Dream setting of the first pilot decision."""
    from . import pilot
    s = dict(setting_by_key(cfg, key))
    s.pop("place")
    chosen = decision["diffusion"]["chosen"]
    b = dict(pilot.setting_by_key(cfg, chosen))
    b.pop("key")
    return {**b, **s, "base_key": chosen}


def prefix_of(key):
    return "v07/pilot" if key.startswith("dream-window-") else "v04/pilot" if key.startswith("dream-early-") else "pilot"


# ---------------------------------------------------------------- tasks
def v07_tasks(ctx):
    from . import v04
    from .grid import judge_hours, pilot_ids, pilot_shards, task
    cfg = ctx.cfg
    if not enabled(cfg):
        return []
    C = vcfg(cfg)
    known = {s["key"] for s in v04.settings(cfg)} if v04.enabled(cfg) else set()
    missing = [early_key(cfg, t) for t in C["temperatures"] if early_key(cfg, t) not in known]
    if missing:
        raise ValueError(f"v0.7 needs the v0.4 early settings {missing} (configs/main.json v04.dream_early)")
    e, G, Pi, J = cfg["estimates_hours"], cfg["generators"], cfg["pilot"], cfg["judge"]
    pt = Pi["task"]
    parts = pilot_shards(ctx)
    per = e[f"{G['diffusion']['kind']}_per_1000_samples"][pt]
    out, judges = [], []
    for s in settings(cfg):
        for kk, ids in enumerate(parts):
            out.append(task(f"v07/pilot/gen/{s['key']}/shard{kk:02d}", "v07-pilot", "v07_pilot_gen",
                            deps=[f"gen-sft/diffusion/{pt}", "pilot/decide"],
                            hours=per * len(ids) * Pi["samples"] / 1000, generator="diffusion", task=pt, key=s["key"],
                            shard=kk, problems=len(ids), models=[G["diffusion"]["model"]]))
        jid = f"v07/pilot/judge/{s['key']}"
        out.append(task(jid, "v07-pilot", "judge", deps=[f"v07/pilot/gen/{s['key']}/shard{kk:02d}"
                                                         for kk in range(len(parts))],
                        hours=judge_hours(cfg, len(pilot_ids(ctx)) * e["judge_pairs_per_problem"]["pilot"]),
                        on="v07-pilot", key=s["key"], task=pt, models=[J["model"]]))
        judges.append(jid)
    early = [f"v04/pilot/judge/{early_key(cfg, t)}" for t in C["temperatures"]]
    out.append(task("v07/pilot/test", "v07-pilot", "v07_test", deps=judges + early + ["pilot/decide"],
                    hours=e["select_hours"], task=pt, models=[]))
    return out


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
    problems = [ctx.dataset.problem(i) for i in pilot_shards(ctx)[p["shard"]]]
    rows, engine, seconds, settings_ = sample_source(ctx, t, out, generator=g, task_name=p["task"], problems=problems,
                                                     settings=s, seed_name=f"pilot:{p['key']}",
                                                     n=cfg["pilot"]["samples"], gen_seed=cfg["pilot"]["seed"])
    return shard_result(rows, engine, seconds, settings_, gen_length(cfg, p["task"]), out, key=p["key"], generator=g,
                        problems=len(problems))


def key_values(ctx, key):
    """({problem: verified share of its samples}, {problem: approach count, problems with >= min_correct judged
    solutions}, verified solutions) of one setting, from its stored samples and judge groups."""
    from .grid import PAIR, pilot_shards
    from .judge import problem_counts
    from .measure import read_rows
    from .util import read_json
    pre = prefix_of(key)
    rows = []
    for kk in range(len(pilot_shards(ctx))):
        rows += read_rows(ctx.runs / PAIR / f"{pre}/gen/{key}/shard{kk:02d}" / "samples.jsonl.gz")
    by = {}
    for r in rows:
        by.setdefault(r["pid"], []).append(int(r["correct"]))
    accuracy = {pid: sum(v) / len(v) for pid, v in by.items()}
    counts = problem_counts(read_json(ctx.runs / PAIR / f"{pre}/judge/{key}" / "clusters.json").get("pilot", {}),
                            ctx.cfg["judge"]["min_correct"])
    return accuracy, counts, sum(int(r.get("verified", r["correct"])) for r in rows)


def over_temperatures(per_t):
    """{problem: mean over the temperatures that have a value for it} from [{problem: value}, ...]."""
    out = {}
    for d in per_t:
        for pid, v in d.items():
            out.setdefault(pid, []).append(v)
    return {pid: sum(v) / len(v) for pid, v in out.items()}


def paired(a_minus_b, alternative="greater"):
    from . import stats as S
    ids = sorted(a_minus_b)
    t = S.paired_t([a_minus_b[i] for i in ids], alternative)
    return {**{k: v for k, v in t.items() if k != "values"}, "problems": len(ids)}


def placement(ctx, alpha=0.05):
    """H18, H19 and the recorded values (module docstring)."""
    from . import stats as S
    from .util import mean
    cfg = ctx.cfg
    C = vcfg(cfg)
    base = decision_of(ctx)["diffusion"]["chosen"]
    table, values = {}, {}
    for key in [base] + [k for t in C["temperatures"] for k in keys_by_place(cfg, t).values()]:
        acc, counts, verified = key_values(ctx, key)
        values[key] = (acc, counts)
        table[key] = {"accuracy": mean(list(acc.values())), "approaches": mean(list(counts.values())),
                      "problems_with_enough_correct": len(counts), "verified_solutions": verified,
                      "approaches_per_verified_solution": (sum(counts.values()) / verified) if verified else None}

    def diff(metric, a, b):
        per_t = []
        for t in C["temperatures"]:
            k = keys_by_place(cfg, t)
            x, y = values[k[a]][metric], values[k[b]][metric]
            per_t.append({pid: x[pid] - y[pid] for pid in x if pid in y})
        return over_temperatures(per_t)

    tests = {"H18": {**paired(diff(1, "early", "late")), "comparison": "approach count, early - late"},
             "H19": {**paired(diff(0, "early", "all")), "comparison": "accuracy, early - all steps"}}
    adjusted = S.holm({n: r["p"] for n, r in tests.items()})
    for n, r in tests.items():
        r["p_holm"] = adjusted.get(n)
        r["supported"] = None if r["p_holm"] is None else bool(r["p_holm"] < alpha)
    recorded = {"approach count, early - mid": paired(diff(1, "early", "mid"), "two-sided"),
                "approach count, mid - late": paired(diff(1, "mid", "late"), "two-sided"),
                "approach count, early - all steps": paired(diff(1, "early", "all"), "two-sided"),
                "accuracy, early - late": paired(diff(0, "early", "late"), "two-sided")}
    return {"base": base, "fraction": C["fraction"], "temperatures": list(C["temperatures"]), "alpha": alpha,
            "keys": {fmt_num(t): keys_by_place(cfg, t) for t in C["temperatures"]}, "settings": table, "tests": tests,
            "recorded": recorded, "note": NOTE}


def run_test(ctx, t, out):
    return placement(ctx, float(vcfg(ctx.cfg).get("alpha", 0.05)))


def run_error(ctx, t, out):
    raise RuntimeError(f"the v0.7 tasks could not be listed: {t['params']['error']} (fix the code or configs/v07.json; "
                       "the other studies are not affected)")


EXECUTORS = {"v07_pilot_gen": run_pilot_gen, "v07_test": run_test, "v07_error": run_error}


# ---------------------------------------------------------------- analysis and report
def analysis(ctx, values=None, alpha=0.05):
    if not enabled(ctx.cfg):
        return None
    return {"test": ctx.complete("v07/pilot/test")}


def text(r):
    def num(v, digits=3):
        return "-" if v is None else f"{v:.{digits}f}"
    lines = ["\n== sft-diffusion-v0.7: where the decoding noise is placed "
             "(docs/DESIGN-v0.7-noise-placement-2026-12-17.md; registered 2026-12-17)"]
    if r is None:
        return lines + ["  disabled (v07.enabled false)"]
    d = r.get("test")
    if d is None:
        return lines + ["  not finished yet (v07/pilot/test)"]
    lines.append(f"  base setting {d['base']}; window {num(d['fraction'], 2)} of the steps; pilot problems x samples as "
                 "in the main pilot")
    lines.append(f"  {'setting':<34} {'accuracy':>9} {'approaches':>11} {'problems':>9} {'per solution':>13}")
    order = [d["base"]] + [k for t in d["keys"].values() for k in (t[p] for p in PLACES)]
    for key in order:
        s = d["settings"][key]
        lines.append(f"  {key:<34} {num(s['accuracy']):>9} {num(s['approaches']):>11} "
                     f"{s['problems_with_enough_correct']:>9} {num(s['approaches_per_verified_solution']):>13}")
    for name, t in d["tests"].items():
        verdict = "no p-value" if t["supported"] is None else "supported" if t["supported"] else "not supported"
        lines.append(f"  {name} {t['comparison']}: mean {num(t['mean'])} over {t['problems']} problems, "
                     f"p {num(t['p'], 4)}, Holm p {num(t['p_holm'], 4)}: {verdict}")
    lines.append("  recorded without a decision (two-sided p):")
    for name, t in d["recorded"].items():
        lines.append(f"    {name}: mean {num(t['mean'])} over {t['problems']} problems, p {num(t['p'], 4)}")
    return lines
