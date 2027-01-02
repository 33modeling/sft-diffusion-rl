"""sft-diffusion-v1.3: controls for the explanations a reviewer can still give for the v1.0 result (registered 2027-01-02
before any v1.3 task ran, without reading a v1.0 result; docs/DESIGN-v1.3-reviewer-controls-2027-01-02.md, configs/prereg-v13.json,
configs/v13.json). Nothing of the earlier versions changes and no sample is generated. Task ids start with v13/; the
tasks are listed last, and only when the v1.0 gate has passed.

R1  v13/pilot/same-rule     H1 again with the second AR stream chosen as the diffusion setting was chosen: the temperature
                            whose samples solve the most choosing-half problems that A1 does not (recorded)
R2  v13/select              the added solutions of five new conditions, from the stored pool samples
R3  v13/{sft,grpo}/...      study v10-primary, trained as AA (same updates, seeds, evaluation, tracking):
      AL    A1 pair + the two A2 solutions whose total length is closest to that of the D pair in AD
      DW    AD + D solutions on the problems that no A1 sample solves
      AW    AA + A2 solutions on the problems that no A1 sample solves
      AP    eight more seeds, so that AD against AP has 16
      AD2, AA2   AD and AA built from the last samples of every source instead of the first: a second draw
R4  v13/audit/j1, j2        is the reasoning of a verified solution valid? One A1, A2 and D solution per problem, with the
                            reference and a reference with one altered number as controls (recorded)
R5  v13/approaches/...      approach groups of the students' correct answers before and after RL: AA, AD, HI, LO

Family {H24, H25, H26}: one-sided paired t over 16 seeds, Holm, alpha 0.05, pass@1 after GRPO.
  H24  AD > AL   the gain is not the shorter text of the diffusion solutions.
  H25  DW > AW   solutions of the problems only reached by the diffusion mode help the student.
  H26  AD > AP   the gain is not reached by asking the AR mode for another method.

Fixed here: lengths are generator tokens of the stored rows; ties go to the earlier samples; a problem with fewer than two
free A2 solutions keeps the AA pair; a source with fewer than k solutions on an added problem is cycled to k; the altered
number is an integer before the final answer, raised by 1 to 3.
"""
from __future__ import annotations

import re
from itertools import combinations

from . import v10

V = "v13"
SOURCES = {"AL": "v13-al", "DW": "v13-dw", "AW": "v13-aw", "AD2": "v13-ad2", "AA2": "v13-aa2"}
NOTE = "registered 2027-01-02 before any v1.3 run"
TITLE = ("\n== sft-diffusion-v1.3: length, coverage, prompting and second-draw controls "
         "(docs/DESIGN-v1.3-reviewer-controls-2027-01-02.md; registered 2027-01-02)")
FAMILY = {"H24": ("AD", "AL"), "H25": ("DW", "AW"), "H26": ("AD", "AP")}
RECORDED = (("AD2", "AA2"), ("AL", "AA"), ("DW", "AD"), ("AW", "AA"))
AUDITED = ("A1", "A2", "D", "reference", "altered")


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled")) and v10.enabled(cfg)


def ready(ctx):
    """The v1.0 gate has passed (every v1.3 question needs the diffusion pool)."""
    if ctx is None or not enabled(ctx.cfg) or v10.blocked(ctx):
        return False
    d = ctx.complete("v10/pilot/decide")
    return bool(d and d["gate"]["passed"])


def cond_seeds(cfg, cond):
    lo, hi = vcfg(cfg)["conditions"][cond]
    return list(v10.studies(cfg)[0]["seeds"])[int(lo):int(hi)]


def student_runs(cfg, ctx):
    """[(study, condition, seed, sft id, grpo id)] of the v1.3 students."""
    from .grid import grpo_id, sft_id
    if not ready(ctx):
        return []
    st = v10.studies(cfg)[0]
    return [(st, cond, seed, f"{V}/" + sft_id(st, cond, seed), f"{V}/" + grpo_id(st, cond, seed))
            for cond in vcfg(cfg)["conditions"] for seed in cond_seeds(cfg, cond)]


def rl_runs(cfg, ctx):
    return [(st, cond, seed, rid) for st, cond, seed, _, rid in student_runs(cfg, ctx)]


def judged_runs(cfg, ctx):
    """[(condition, seed, phase, evaluation id, judge id)]: v1.0 students whose approaches are counted."""
    A = vcfg(cfg)["approaches"]
    out = []
    for st, cond, seed, sid, rid in v10.runs(cfg, ctx) if ready(ctx) else []:
        if st["name"] != v10.studies(cfg)[0]["name"] or cond not in A["conditions"] or seed not in st["seeds"][:int(A["seeds"])]:
            continue
        for phase, run in (("sft", sid), ("grpo", rid)):
            out.append((cond, seed, phase, f"{run}/eval", f"{V}/approaches/" + run.split("/", 1)[1]))
    return out


# ================================================================ tasks
def validate(cfg):
    C = vcfg(cfg)
    n = len(v10.studies(cfg)[0]["seeds"])
    for cond, (lo, hi) in C["conditions"].items():
        if cond not in SOURCES and cond != "AP":
            raise ValueError(f"v13.conditions: unknown condition {cond}")
        if not 0 <= int(lo) < int(hi) <= n:
            raise ValueError(f"v13.conditions {cond}: seeds {lo} to {hi} of {n}")
    if "AP" in C["conditions"] and int(C["conditions"]["AP"][0]) != int(v10.vcfg(cfg)["conditions"]["AP"]):
        raise ValueError("v13.conditions AP must start after the v1.0 seeds of AP")


def v13_tasks(ctx):
    from .grid import judge_hours, judge_ids, size_factor, task, track_ids
    cfg = ctx.cfg
    if not ready(ctx):
        return []
    validate(cfg)
    C, T, e, E = vcfg(cfg), v10.vcfg(cfg), cfg["estimates_hours"], cfg["eval"]
    tn, k, updates = T["task"], int(T["selection"]["k"]), int(T["updates"])
    pool_n = len(ctx.pool(tn)[0])
    out = [task("v13/pilot/same-rule", "v13-select", "v13_same_rule", deps=["v10/pilot/decide"], hours=e["data_hours"], task=tn, models=[])]
    gens = [x for src in ("A1", "A2", "D") for x in v10.shards_over(ctx, src, 0, pool_n)]
    out.append(task("v13/select", "v13-select", "v13_select", deps=["v10/select"] + gens, hours=e["select_hours"], task=tn, models=[]))
    eval_set = cfg["tasks"][tn]["eval_set"]
    items = len(ctx.dataset.eval_set(eval_set, E.get("limit")))
    for st, cond, seed, sid, rid in student_runs(cfg, ctx):
        f = size_factor(cfg, st["student"])
        per = e["eval_per_1000_responses"][eval_set] / 1000 * f
        tokens = pool_n * (1 + 0.8 * k) * cfg["student_sft"]["epochs"] * e["target_tokens_per_example"][tn]
        common = dict(study=st["name"], student=st["student"], task=tn, condition=cond, seed=seed,
                      gen_seed=int(T["generation"]["seed"]), optional=False, models=[st["student"]], select="v13/select",
                      match=T["match"], k=k, track=True)
        both = {**common, "models": [st["student"], E["embedding_model"]]}
        B = "v13-students"
        out += [task(sid, B, "sft", deps=[f"data/{tn}", "v13/select"], hours=e["student_sft_per_million_target_tokens"] * tokens / 1e6 * f, **common),
                task(f"{sid}/eval", B, "eval", deps=[sid], hours=per * items * E["samples_sft"], adapter=sid, phase="sft", **both),
                task(rid, B, "grpo", deps=[sid], hours=e["grpo_per_update"][tn] * updates * f, start=sid, updates=updates, **common),
                task(f"{rid}/eval", B, "eval", deps=[rid], hours=per * items * E["samples_grpo"], adapter=rid, phase="grpo", **both),
                task(f"{rid}/track", B, "track", deps=[rid, f"{rid}/eval"], phase="track",
                     hours=per * len(track_ids(ctx, eval_set)) * cfg["track"]["samples"] * (len(v10.steps(cfg)) - 1), **both)]
    for name, model in v10.judges(cfg).items():
        out.append(task(f"v13/audit/{name}", "v13-record", "v13_audit", deps=["v13/select"], judge=name, task=tn, models=[model],
                        hours=judge_hours(cfg, int(C["audit"]["problems"]) * len(AUDITED))))
    st = v10.studies(cfg)[0]
    pairs = len(judge_ids(ctx, eval_set)) * e["judge_pairs_per_problem"][tn]
    for cond, seed, phase, of, tid in judged_runs(cfg, ctx):
        out.append(task(tid, "v13-record", "judge", deps=[of], hours=judge_hours(cfg, pairs), on="eval", of=of, phase=phase,
                        study=st["name"], student=st["student"], task=tn, condition=cond, seed=seed, models=[cfg["judge"]["model"]]))
    return out


# ================================================================ R1
def run_same_rule(ctx, t, out):
    cfg = ctx.cfg
    c = ctx.complete("v10/pilot/choose")
    first, second = (set(x) for x in v10.split(ctx))
    a1 = v10.solved(v10.pilot_rows(ctx, f"a1-t{v10.fnum(c['a']['temperature'])}")[0])
    stats, solved = {}, {}
    for temp in v10.vcfg(cfg)["pilot"]["ar_temperature"]:
        key = f"a2-t{v10.fnum(temp)}"
        rows, stops = v10.pilot_rows(ctx, key)
        solved[key] = v10.solved(rows)
        acc = v10.accuracy(rows, first)
        stats[key] = {"temperature": float(temp), "accuracy": acc, "new_problems": len((solved[key] - a1) & first),
                      "usable": not stops and acc is not None and acc >= c["floor"] - 1e-12}
    keys = list(stats)
    ok = [k for k in keys if stats[k]["usable"]] or [f"a2-t{v10.fnum(c['a']['temperature'])}"]
    best = max(ok, key=lambda k: (stats[k]["new_problems"], stats[k]["accuracy"] or 0., -keys.index(k)))
    d = v10.solved(v10.pilot_rows(ctx, "d-test")[0])
    hard = second - a1
    row = lambda a2: v10.sign_test(len(hard & d - a2), len(hard & a2 - d))   # noqa: E731
    return {"problems": len(second), "a1_unsolved": len(hard), "chosen": best, "stats": stats,
            "h1_setting": f"a2-t{v10.fnum(c['a']['temperature'])}", "test": row(solved[best]),
            "every_temperature": {k: row(solved[k]) for k in keys}}


# ================================================================ R2
def closest_pair(texts, tokens, target, n=2):
    """The n of `texts` (in sample order) whose total token count is closest to target; ties: the earliest."""
    return min(combinations(range(len(texts)), n), key=lambda x: (abs(sum(tokens[texts[i]] for i in x) - target), x))


def run_select(ctx, t, out):
    from .diversity import norm_text
    from .grid import PAIR
    from .util import mean, read_json, sha256_file, write_json
    from .v06 import complete
    cfg = ctx.cfg
    T = v10.vcfg(cfg)
    k, per = int(T["selection"]["k"]), int(T["selection"]["per_source"])
    base = read_json(ctx.runs / PAIR / "v10/select" / "selected.json")
    ids, pool = base["intersection"], ctx.pool(T["task"])[0]
    rows = {s: v10.rows_of(ctx, v10.shards_over(ctx, s, 0, len(pool))) for s in ("A1", "A2", "D")}
    cands = {s: v10.candidates(ctx, r) for s, r in rows.items()}
    tokens = {s: {} for s in rows}
    for s, r in rows.items():
        for x in r:
            tokens[s].setdefault(x["pid"], {}).setdefault(x["text"], x["tokens"])
    selected, length, kept, shared, repeats = {}, {"AD": [], "AA": [], "AL": []}, 0, {"AD2": [], "AA2": []}, 0
    for pid in ids:
        row = dict(base["selected"][pid])
        a1, a2, d = (cands[s][pid] for s in ("A1", "A2", "D"))
        first, ad, aa = a1[:per], row[v10.SOURCES["AD"]], row[v10.SOURCES["AA"]]
        taken = {norm_text(x) for x in first}
        free = [x for x in a2 if norm_text(x) not in taken]
        target = sum(tokens["D"][pid][x] for x in ad[per:])
        if len(free) >= k - per:
            row[SOURCES["AL"]] = first + [free[i] for i in closest_pair(free, tokens["A2"][pid], target, k - per)]
        else:
            row[SOURCES["AL"]], kept = list(aa), kept + 1
        for cond, src in (("AD", "D"), ("AA", "A2"), ("AL", "A2")):
            text = row[SOURCES["AL"]] if cond == "AL" else ad if cond == "AD" else aa
            length[cond].append(sum(tokens[src][pid][x] for x in text[per:]) / (k - per))
        for cond, src, old in (("AD2", d, ad), ("AA2", a2, aa)):
            row[SOURCES[cond]], r = complete(a1[::-1][:per], src[::-1], k - per)
            repeats += r
            shared[cond].append(len(set(row[SOURCES[cond]]) & set(old)) / k)
        row[SOURCES["DW"]], row[SOURCES["AW"]] = list(ad), list(aa)
        selected[pid] = row
    solved = v10.solved(rows["A1"])
    more = {}
    for cond, src in (("DW", "D"), ("AW", "A2")):
        more[SOURCES[cond]] = [i for i in pool if i not in solved and cands[src].get(i)]
        for pid in more[SOURCES[cond]]:
            selected.setdefault(pid, {})[SOURCES[cond]] = v10.cycled(cands[src][pid][:k], k)
    write_json(out / "selected.json", {"k": k, "intersection": ids, "selected": selected, "more": more})
    return {"problems": len(ids), "a1_unsolved": len(pool) - len(solved), "added_problems": {c: len(more[SOURCES[c]]) for c in ("DW", "AW")},
            "added_by_both": len(set(more[SOURCES["DW"]]) & set(more[SOURCES["AW"]])),
            "mean_tokens_of_the_second_pair": {c: mean(v) for c, v in length.items()}, "al_kept_aa_pair": kept,
            "shared_with_first_draw": {c: mean(v) for c, v in shared.items()}, "repeated_solutions": repeats,
            "selected_sha256": sha256_file(out / "selected.json")}


# ================================================================ R4
def altered(text, seed):
    """The text with one integer before the final answer raised by 1 to 3, None when there is none."""
    import numpy as np
    end = text.rfind("\\boxed")
    spots = list(re.finditer(r"(?<![\d.\\])\d{1,6}(?![\d.]*\d)", text[:end if end >= 0 else len(text) // 2]))
    if not spots:
        return None
    rng = np.random.default_rng(seed)
    m = spots[int(rng.integers(len(spots)))]
    return text[:m.start()] + str(int(m.group()) + int(rng.integers(1, 4))) + text[m.end():]


def audit_messages(problem, solution):
    return [{"role": "user", "content": (
        "Check the reasoning of a solution to a math problem. Judge the steps, not only the final answer.\n\n"
        f"Problem:\n{problem}\n\nSolution:\n{solution}\n\n"
        "A: every step is correct and follows from the problem or from earlier steps.\n"
        "B: at least one step is wrong, or the answer does not follow from the steps.\n\n"
        "Answer with one letter, A or B.")}]


def sound(judge, items):
    """[P(valid)] of (problem, solution) pairs: the judge's next-token choice between A and B."""
    if hasattr(judge, "sound"):                  # a test stand-in
        return judge.sound(items)
    import torch
    prompts = [judge.rt.chat_ids(audit_messages(q, judge.cut(s))) for q, s in items]
    logits = judge.rt.choice_logits(prompts, judge.choices, micro_batch=judge.micro)
    return [float(x) for x in torch.softmax(logits.float(), -1)[:, 0]]


def audit_items(ctx):
    """[{"pid", "source", "text", "new"}]. new: no A1 solution of the problem has the same set of equations."""
    from .diversity import equations
    from .grid import PAIR
    from .util import draw, read_json, stable_seed
    cfg = ctx.cfg
    A = vcfg(cfg)["audit"]
    ids = read_json(ctx.runs / PAIR / "v10/select" / "selected.json")["intersection"]
    ids = sorted(draw(ids, min(int(A["problems"]), len(ids)), A["seed"], "v13-audit"))
    pool = {i: k for k, i in enumerate(ctx.pool(v10.vcfg(cfg)["task"])[0])}
    cands = {}
    for s in ("A1", "A2", "D"):
        size = v10.shard_size(cfg, s)
        cands[s] = v10.candidates(ctx, v10.rows_of(ctx, [f"v10/gen/{s}/shard{k:03d}" for k in sorted({pool[i] // size for i in ids})]))
    out = []
    for pid in ids:
        known = {equations(x) for x in cands["A1"][pid]}
        reference = ctx.dataset.problem(pid)["solution"]
        texts = {s: cands[s][pid][0] for s in ("A1", "A2", "D")}
        texts.update(reference=reference, altered=altered(reference, stable_seed(A["seed"], pid)))
        out += [{"pid": pid, "source": s, "text": x, "new": s in ("A2", "D") and equations(x) not in known}
                for s, x in texts.items() if x is not None]
    return out


def run_audit(ctx, t, out):
    from .resume import append, read_lines
    from .util import mean
    path = out / "audit.jsonl"
    judge = v10.make_judge(ctx, t["params"]["judge"])
    model = getattr(judge, "name", v10.judges(ctx.cfg)[t["params"]["judge"]])
    done = {(r["pid"], r["source"]): r for r in read_lines(path)}
    todo, items = [], audit_items(ctx)
    todo = [x for x in items if (x["pid"], x["source"]) not in done]
    for s in range(0, len(todo), 128):
        part = todo[s:s + 128]
        ps = sound(judge, [(ctx.dataset.problem(x["pid"])["question"], x["text"]) for x in part])
        rows = [{"pid": x["pid"], "source": x["source"], "new": x["new"], "p_valid": p, "valid": p >= 0.5} for x, p in zip(part, ps)]
        append(path, rows)
        done.update({(r["pid"], r["source"]): r for r in rows})
        ctx.report(stage="judging", done=s + len(part), total=len(todo))
    rows = [done[(x["pid"], x["source"])] for x in items]
    share = lambda keep: mean([r["valid"] for r in rows if keep(r)])   # noqa: E731
    by = {s: {r["pid"]: r["valid"] for r in rows if r["source"] == s} for s in AUDITED}
    both = [i for i in by["D"] if i in by["A2"]]
    ref, bad = share(lambda r: r["source"] == "reference"), share(lambda r: r["source"] == "altered")
    return {"judge": model, "problems": len({r["pid"] for r in rows}), "valid": {s: share(lambda r, s=s: r["source"] == s) for s in AUDITED},
            "counts": {s: len(by[s]) for s in AUDITED}, "valid_new": {s: share(lambda r, s=s: r["source"] == s and r["new"]) for s in ("A2", "D")},
            "new": {s: sum(r["new"] for r in rows if r["source"] == s) for s in ("A2", "D")},
            "control_agreement": None if ref is None or bad is None else (ref + 1 - bad) / 2,
            "only_d_valid": sum(by["D"][i] and not by["A2"][i] for i in both), "only_a2_valid": sum(by["A2"][i] and not by["D"][i] for i in both)}


def run_error(ctx, t, out):
    raise RuntimeError(f"the v1.3 tasks could not be listed: {t['params']['error']} (the other studies are not affected)")


EXECUTORS = {"v13_same_rule": run_same_rule, "v13_select": run_select, "v13_audit": run_audit, "v13_error": run_error}


# ================================================================ report
def approaches(ctx, x, y, phase):
    """Paired difference of the students' approach counts, x - y, over the registered seeds."""
    cfg = ctx.cfg
    got = {(c, s): ctx.complete(tid) for c, s, ph, _, tid in judged_runs(cfg, ctx) if ph == phase}
    seeds = [s for c, s in got if c == x and (y, s) in got]
    value = lambda c, s: (got[(c, s)] or {}).get("approaches")   # noqa: E731
    diffs = [value(x, s) - value(y, s) for s in seeds if value(x, s) is not None and value(y, s) is not None]
    row = {"comparison": f"{x} - {y}", "n": len(diffs), "seeds_registered": len(seeds), "mean": sum(diffs) / len(diffs) if diffs else None}
    return {**row, **(v10.interval(diffs) if diffs and len(diffs) == len(seeds) else {"status": "incomplete"})}


def analysis(ctx, values):
    from .analysis import seed_row, test
    cfg = ctx.cfg
    if not enabled(cfg):
        return None
    if not ready(ctx):
        return {"note": NOTE, "waiting": True}
    st = v10.studies(cfg)[0]
    name, C = st["name"], vcfg(cfg)["conditions"]
    first = {c: list(st["seeds"])[:int(n)] for c, n in v10.vcfg(cfg)["conditions"].items()}
    seeds = {**first, **{c: first.get(c, []) + cond_seeds(cfg, c) for c in C}}
    common = lambda x, y: [s for s in seeds[x] if s in seeds[y]]   # noqa: E731
    tests = {h: test(values, name, "grpo", "pass@1", x, y, seeds=common(x, y)) for h, (x, y) in FAMILY.items()}
    if all(v["p"] is not None for v in tests.values()):        # the family is decided once, when all three are complete
        v10.holm_open(tests, float(vcfg(cfg)["alpha"]))
    table = {}
    for (s_, phase, cond, seed), c in values.items():
        if s_ == name and cond in C:
            table.setdefault(f"{phase} {cond}", {})[str(seed)] = seed_row(c)
    return {"note": NOTE, "same_rule": ctx.complete("v13/pilot/same-rule"), "selection": ctx.complete("v13/select"), "tests": tests,
            "recorded": {f"{x} - {y}": v10.two_sided(values, name, x, y, common(x, y)) for x, y in RECORDED},
            "before_rl": {f"{x} - {y}": v10.two_sided(values, name, x, y, common(x, y), phase="sft") for x, y in (*FAMILY.values(), *RECORDED)},
            "audit": {j: ctx.complete(f"v13/audit/{j}") for j in v10.judges(cfg)},
            "approaches": {f"{phase} {x} - {y}": approaches(ctx, x, y, phase) for phase in ("sft", "grpo") for x, y in (("AD", "AA"), ("HI", "LO"))},
            "per_seed": table}


def two_line(name, r):
    from .analysis import fmt
    ci = r.get("ci95")
    return (f"    {name:<16} n {r['n']}  mean {fmt(r['mean'])}  95% interval " + (f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci else "-")
            + (f"  p two-sided {fmt(r['p_two_sided'], 4)}" if r.get("p_two_sided") is not None else f"  ({r.get('status', 'incomplete')})"))


def text(r):
    from .analysis import fmt, test_line
    lines = [TITLE]
    if r is None:
        return lines + ["  disabled (v13.enabled false)"]
    if r.get("waiting"):
        return lines + ["  not listed: waits for a passed v1.0 gate (v10/pilot/decide)"]
    s = r["selection"]
    lines.append("  AL = AR pair with the length of the diffusion pair; DW / AW = AD / AA + solutions of problems A1 never solves; AD2, AA2 = second draw")
    if s:
        lines.append("  tokens per added solution (second pair): " + ", ".join(f"{k} {fmt(v, 1)}" for k, v in s["mean_tokens_of_the_second_pair"].items())
                     + f"; added problems DW {s['added_problems']['DW']}, AW {s['added_problems']['AW']} (both {s['added_by_both']}) of {s['a1_unsolved']}; "
                     + "shared with the first draw " + ", ".join(f"{k} {fmt(v)}" for k, v in s["shared_with_first_draw"].items()))
    for h, (x, y) in FAMILY.items():
        v = r["tests"][h]
        lines.append(test_line(f"{h} pass@1 GRPO {x}-{y}", {**v, "supported": v.get("supported", False)}))
        if "supported" not in v:
            lines.append("      (open until H24, H25 and H26 all have a p-value)")
    lines.append("  recorded, pass@1 after GRPO:")
    lines += [two_line(k, v) for k, v in r["recorded"].items()]
    lines.append("  recorded, pass@1 before RL:")
    lines += [two_line(k, v) for k, v in r["before_rl"].items()]
    lines.append("  approaches in the students' correct answers (first judge):")
    lines += [two_line(k, v) for k, v in r["approaches"].items()]
    q = r["same_rule"]
    if q:
        x = q["test"]
        lines.append(f"  second AR stream chosen by newly solved problems ({q['chosen']}; H1 used {q['h1_setting']}), {q['a1_unsolved']} problems without a verified A1 "
                     f"sample: D only {x['b']}, AR only {x['c']}, one-sided p {fmt(x['p'], 4)}")
    for j, a in r["audit"].items():
        if a:
            lines.append(f"  reasoning judged valid by {a['judge']} ({a['problems']} problems): " + ", ".join(f"{k} {fmt(v)}" for k, v in a["valid"].items())
                         + f"; new equation sets only: A2 {fmt(a['valid_new']['A2'])} (n {a['new']['A2']}), D {fmt(a['valid_new']['D'])} (n {a['new']['D']}); "
                         f"agreement with the controls {fmt(a['control_agreement'])}"
                         + ("" if (a["control_agreement"] or 0) >= 0.8 else " (below 0.80: this judge cannot decide the question)"))
    return lines
