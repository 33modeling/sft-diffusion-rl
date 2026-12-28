"""sft-diffusion-v1.1: the AR mode at the GPU time of the diffusion mode, and other test sets (registered 2026-12-29;
docs/DESIGN-v1.1-equal-compute-other-tests-2026-12-29.md, configs/prereg-v11.json, configs/v11.json). Nothing of v1.0 changes;
the tasks start with v11/ and are listed after v10/ once the v1.0 gate has been decided.

E6  v11/budget                     N = the AR samples per problem that take the GPU time of the diffusion samples of v1.0
                                   (seconds per sample of both modes from the model calls of the pilot shards)
    v11/pilot/shard<k>             N - 16 more AR samples per test-half problem; with the 16 of A2 this is stream L
    v11/pilot/coverage             H5: problems without a verified A1 sample that D solves and L does not
E7  v11/gen/shard<k>               stream L on the training problems of v10/select (only when the gate passed)
    v11/judge/shard<k>             joint groups of the A1 and L candidates (when v1.0 uses judge groups)
    v11/select                     condition HA: chosen as HI is, with L in place of D
    v11/{sft,grpo}/...             HA in study v10-primary (H6: HI against HA)
E8  v11/tests/<run>                final adapters of study v10-primary on AMC 2023, AIME 2024 and AIME 2025 (recorded)

Rules fixed here before any run:
  - L = the A2 samples, then the new samples, in sample order. N is a multiple of 16, at least 16, at most max_samples.
  - candidates of L: the first `candidates` solutions with pairwise different equation sets, then other distinct
    solutions, in sample order. In E7 a problem is not sampled further once it has that many different equation sets:
    later samples cannot change its candidates. E6 always draws N.
  - HA: two A1 and two L candidates that cover the most groups (v10.extreme, the rule of HI).
"""
from __future__ import annotations

import math

from . import v10

V = "v11"
SOURCE = "v11-ha"
NOTE = "registered 2026-12-29 before any v1.1 run"
TITLE = ("\n== sft-diffusion-v1.1: AR mode at equal GPU time, other test sets "
         "(docs/DESIGN-v1.1-equal-compute-other-tests-2026-12-29.md; registered 2026-12-29)")


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled")) and v10.enabled(cfg)


def base_samples(cfg):
    return int(v10.vcfg(cfg)["pilot"]["samples"])


def gen_parts(ctx, ids):
    size = int(vcfg(ctx.cfg)["shard_problems"])
    return [ids[k:k + size] for k in range(0, len(ids), size)]


def selected_ids(ctx):
    """The training problems of v10/select."""
    from .grid import PAIR
    from .util import read_json
    cache = ctx.__dict__.setdefault("_v11", {})
    if "ids" not in cache:
        cache["ids"] = read_json(ctx.runs / PAIR / "v10/select" / "selected.json")["intersection"]
    return cache["ids"]


def ha_runs(cfg, ctx):
    """[(study, condition, seed, sft id, grpo id)] of condition HA; empty before v10/select and without the gate."""
    from .grid import grpo_id, sft_id
    if ctx is None or not enabled(cfg) or v10.blocked(ctx) or ctx.complete("v10/select") is None:
        return []
    if not ctx.complete("v10/pilot/decide")["gate"]["passed"]:
        return []
    st, cond = v10.studies(cfg)[0], vcfg(cfg)["condition"]
    return [(st, cond, seed, f"{V}/" + sft_id(st, cond, seed), f"{V}/" + grpo_id(st, cond, seed))
            for seed in st["seeds"][:int(vcfg(cfg)["seeds"])]]


def rl_runs(cfg, ctx):
    return [(st, cond, seed, rid) for st, cond, seed, _, rid in ha_runs(cfg, ctx)]


def tested_runs(cfg, ctx):
    """The GRPO runs of study v10-primary, HA included."""
    name = v10.studies(cfg)[0]["name"]
    return [r for r in v10.rl_runs(cfg, ctx) + rl_runs(cfg, ctx) if r[0]["name"] == name]


# ================================================================ tasks
def v11_tasks(ctx):
    from .grid import size_factor, task, track_ids
    cfg = ctx.cfg
    if not enabled(cfg) or v10.blocked(ctx) or ctx.complete("v10/pilot/decide") is None:
        return []
    C, T = vcfg(cfg), v10.vcfg(cfg)
    H, tn, model, e = C["estimates_hours"], T["task"], T["generator"]["model"], cfg["estimates_hours"]
    d = ctx.complete("v10/pilot/decide")
    out = [task("v11/budget", "v11-pilot", "v11_budget", deps=["v10/pilot/decide"], hours=e["data_hours"], task=tn, models=[])]
    b = ctx.complete("v11/budget")
    n = b["samples"] if b else min(int(C["budget"]["max_samples"]), int(H["ratio"]) * base_samples(cfg))
    extra = n - base_samples(cfg)
    pilot = []
    for kk, ids in enumerate(v10.pilot_parts(ctx, "test")):
        pilot.append(f"v11/pilot/shard{kk:02d}")
        out.append(task(pilot[-1], "v11-pilot", "v11_generate", deps=["v11/budget"],
                        hours=v10.gen_hours(cfg, "a", len(ids) * extra), part="pilot", shard=kk, problems=len(ids), task=tn, models=[model]))
    out.append(task("v11/pilot/coverage", "v11-pilot", "v11_coverage", deps=pilot, hours=e["data_hours"], task=tn, models=[]))
    runs = ha_runs(cfg, ctx)
    if runs:
        out += pool_tasks(ctx, d, extra)
    E, k, updates = cfg["eval"], int(T["selection"]["k"]), int(T["updates"])
    eval_set = cfg["tasks"][tn]["eval_set"]
    items, pool_n = len(ctx.dataset.eval_set(eval_set, E.get("limit"))), len(ctx.pool(tn)[0])
    for st, cond, seed, sid, rid in runs:
        f = size_factor(cfg, st["student"])
        per = e["eval_per_1000_responses"][eval_set] / 1000 * f
        tokens = pool_n * (1 + 0.8 * k) * cfg["student_sft"]["epochs"] * e["target_tokens_per_example"][tn]
        common = dict(study=st["name"], student=st["student"], task=tn, condition=cond, seed=seed,
                      gen_seed=int(T["generation"]["seed"]), optional=False, models=[st["student"]], select="v11/select",
                      match=T["match"], k=k, track=True)
        both = {**common, "models": [st["student"], E["embedding_model"]]}
        B = "v11-students"
        out += [task(sid, B, "sft", deps=[f"data/{tn}", "v11/select"], hours=e["student_sft_per_million_target_tokens"] * tokens / 1e6 * f, **common),
                task(f"{sid}/eval", B, "eval", deps=[sid], hours=per * items * E["samples_sft"], adapter=sid, phase="sft", **both),
                task(rid, B, "grpo", deps=[sid], hours=e["grpo_per_update"][tn] * updates * f, start=sid, updates=updates, **common),
                task(f"{rid}/eval", B, "eval", deps=[rid], hours=per * items * E["samples_grpo"], adapter=rid, phase="grpo", **both),
                task(f"{rid}/track", B, "track", deps=[rid, f"{rid}/eval"], phase="track",
                     hours=per * len(track_ids(ctx, eval_set)) * cfg["track"]["samples"] * (len(v10.steps(cfg)) - 1), **both)]
    count = sum(len(v) for v in test_sets(ctx).values())
    for st, cond, seed, rid in tested_runs(cfg, ctx):
        out.append(task(test_id(rid), "v11-tests", "v11_tests", deps=[rid], study=st["name"], student=st["student"], task=tn,
                        condition=cond, seed=seed, adapter=rid, models=[st["student"]],
                        hours=e["eval_per_1000_responses"][eval_set] / 1000 * size_factor(cfg, st["student"]) * count * int(C["tests"]["samples"])))
    return out


def pool_tasks(ctx, d, extra):
    from .grid import judge_hours, task
    cfg = ctx.cfg
    T, H = v10.vcfg(cfg), vcfg(cfg)["estimates_hours"]
    out, last = [], []
    for kk, ids in enumerate(gen_parts(ctx, selected_ids(ctx))):
        gen = f"v11/gen/shard{kk:03d}"
        out.append(task(gen, "v11-generate", "v11_generate", deps=["v11/budget", "v10/select"], part="pool", shard=kk, problems=len(ids),
                        hours=v10.gen_hours(cfg, "a", len(ids) * extra * float(H["used_share"])), task=T["task"], models=[T["generator"]["model"]]))
        last.append(gen)
    if v10.judged(d):
        gens, last = last, []
        for kk, ids in enumerate(judge_groups(ctx)):
            last.append(f"v11/judge/shard{kk:02d}")
            lo = kk * judge_width(cfg)
            out.append(task(last[-1], "v11-generate", "v11_judge", deps=gens[lo:lo + judge_width(cfg)], shard=kk, problems=len(ids),
                            hours=judge_hours(cfg, len(ids) * H["judge_pairs_per_problem"]), task=T["task"], models=[v10.judges(cfg)["j1"]]))
        last = gens + last
    out.append(task("v11/select", "v11-generate", "v11_select", deps=last, hours=cfg["estimates_hours"]["select_hours"], task=T["task"], models=[]))
    return out


def judge_width(cfg):
    """Generation shards per judge shard."""
    return max(1, int(v10.vcfg(cfg)["selection"]["judge_shard_problems"]) // int(vcfg(cfg)["shard_problems"]))


def judge_groups(ctx):
    ids, size = selected_ids(ctx), judge_width(ctx.cfg) * int(vcfg(ctx.cfg)["shard_problems"])
    return [ids[k:k + size] for k in range(0, len(ids), size)]


# ================================================================ E6
def run_budget(ctx, t, out):
    cfg = ctx.cfg
    c, n0 = ctx.complete("v10/pilot/choose"), base_samples(cfg)
    temp = v10.fnum(c["a"]["temperature"])
    parts = range(len(v10.pilot_parts(ctx, "test")))
    keys = {"A": [f"v10/pilot/gen/{s}-t{temp}/shard{k:02d}" for s in ("a1", "a2") for k in range(len(v10.pilot_parts(ctx, "all")))],
            "D": [f"v10/pilot/gen/d-test/shard{k:02d}" for k in parts]}
    speed = {}
    for mode, ids in keys.items():
        calls = [ctx.complete(i)["decode"] for i in ids]
        rows = sum(x["rows"] for x in calls)
        speed[mode] = {"samples": rows, "seconds": sum(x["seconds"] for x in calls), "model_evaluations": sum(x["nfe"] for x in calls),
                       "seconds_per_sample": sum(x["seconds"] for x in calls) / rows if rows else None}
    a, d = speed["A"]["seconds_per_sample"], speed["D"]["seconds_per_sample"]
    if not a or not d:
        raise ValueError(f"no measured seconds per sample (AR {a}, diffusion {d})")
    most = int(vcfg(cfg)["budget"]["max_samples"])
    want = n0 * max(1, math.ceil(d / a))
    return {"samples": min(want, most // n0 * n0), "wanted": want, "capped": want > most // n0 * n0, "ratio": d / a, "speed": speed, "setting": c["a"]["chosen"]}


def equation_sets(texts):
    return len(v10.equation_groups(texts))


def run_generate(ctx, t, out):
    """The new samples of stream L, in rounds. Every round is a shard of its own folder, so a restart continues it."""
    p, cfg = t["params"], ctx.cfg
    C, T = vcfg(cfg), v10.vcfg(cfg)
    pilot = p["part"] == "pilot"
    ids = v10.pilot_parts(ctx, "test")[p["shard"]] if pilot else gen_parts(ctx, selected_ids(ctx))[p["shard"]]
    n0, total = base_samples(cfg), ctx.complete("v11/budget")["samples"]
    s = v10.chosen_setting(ctx, "A2")
    stream = {i: [] for i in ids}
    for r in a2_rows(ctx, pilot, ids):
        stream[r["pid"]].append(r)
    new, calls, j, k = [], [], n0, 0
    while j < total:
        left = [i for i in ids if pilot or equation_sets(v10.candidates(ctx, stream[i]).get(i, [])) < int(C["candidates"])]
        if not left:
            break
        size = min(int(C["budget"]["round_samples"]), total - j)
        folder = out / f"round{k:02d}"
        folder.mkdir(exist_ok=True)
        rows, name, _, settings, _ = v10.sample_shard(ctx, folder, s, [ctx.dataset.problem(i) for i in left],
                                                      seed_name=f"v11:{p['part']}:{k}", n=size, strict=None,
                                                      gen_seed=int(T["pilot"]["seed"] if pilot else T["generation"]["seed"]))
        calls.append(v10.call_stats(folder / "calls.jsonl"))
        for r in rows:
            r = {**r, "j": j + r["j"]}
            stream[r["pid"]].append(r)
            new.append(r)
        j, k = j + size, k + 1
    from .measure import write_rows
    from .util import sha256_file
    write_rows(out / "samples.jsonl.gz", new)
    return {"part": p["part"], "problems": len(ids), "samples": len(new), "rounds": k, "setting": s["key"], "budget": total,
            "verified": sum(r["verified"] for r in new), "correct": sum(r["correct"] for r in new),
            "seconds": sum(c["seconds"] for c in calls), "timed_samples": sum(c["rows"] for c in calls),
            "samples_per_problem": n0 + len(new) / len(ids), "rows_sha256": sha256_file(out / "samples.jsonl.gz")}


def a2_rows(ctx, pilot, ids):
    if pilot:
        c = ctx.complete("v10/pilot/choose")
        rows = v10.pilot_rows(ctx, f"a2-t{v10.fnum(c['a']['temperature'])}")[0]
    else:
        pool = {i: k for k, i in enumerate(ctx.pool(v10.vcfg(ctx.cfg)["task"])[0])}
        size = v10.shard_size(ctx.cfg, "A2")
        rows = v10.rows_of(ctx, [f"v10/gen/A2/shard{k:03d}" for k in sorted({pool[i] // size for i in ids})])
    want = set(ids)
    return [r for r in rows if r["pid"] in want]


def long_rows(ctx, pilot, shards, ids):
    kind = "v11/pilot/shard{:02d}" if pilot else "v11/gen/shard{:03d}"
    return a2_rows(ctx, pilot, ids) + v10.rows_of(ctx, [kind.format(k) for k in shards])


def run_coverage(ctx, t, out):
    """H5 and the coverage of L at every sample count up to N."""
    from .util import mean, write_json
    cfg = ctx.cfg
    second = v10.split(ctx)[1]
    b = ctx.complete("v11/budget")
    temp = v10.fnum(ctx.complete("v10/pilot/choose")["a"]["temperature"])
    ids = set(second)
    a1 = v10.solved(v10.pilot_rows(ctx, f"a1-t{temp}")[0]) & ids
    drows = v10.pilot_rows(ctx, "d-test")[0]
    d = v10.solved(drows) & ids
    long = long_rows(ctx, True, range(len(v10.pilot_parts(ctx, "test"))), second)
    first = {}
    for r in long:
        if r["verified"]:
            first[r["pid"]] = min(first.get(r["pid"], r["j"]), r["j"])
    hard = [i for i in second if i not in a1]
    x, y = [i for i in hard if i in d and i not in first], [i for i in hard if i in first and i not in d]
    counts = [n for n in (2 ** k * base_samples(cfg) for k in range(20)) if n < b["samples"]] + [b["samples"]]
    share = lambda who: len(who) / len(hard) if hard else None   # noqa: E731

    def sets(rows):
        got = v10.candidates(ctx, rows)
        return mean([equation_sets(got.get(i, [])) for i in second])
    res = {"problems": len(second), "a1_unsolved": len(hard), "H5": {**v10.sign_test(len(x), len(y)), "comparison": "D solves, L does not, against the reverse"},
           "share_d": share([i for i in hard if i in d]), "share_long": share([i for i in hard if i in first]),
           "solved": {"D": len(d), "L": len(first), "A1 or D": len(a1 | d), "A1 or L": len(a1 | set(first))},
           "curve": [{"samples": n, "solved": sum(v < n for v in first.values()), "hard_solved": sum(first.get(i, n) < n for i in hard),
                      "equation_sets": sets([r for r in long if r["j"] < n])} for n in counts],
           "equation_sets": {"D": sets(drows), "L": sets(long)}, "budget": b}
    write_json(out / "coverage.json", {**res, "d_only": x, "long_only": y})
    return res


# ================================================================ E7
def spread(texts, cap):
    """The first texts with pairwise different equation sets, then the others, in order; at most `cap`."""
    first = sorted(g[0] for g in v10.equation_groups(texts))[:cap]
    rest = [i for i in range(len(texts)) if i not in set(first)][:cap - len(first)]
    return [texts[i] for i in first + rest]


def joint(ctx, ids, shards):
    """{problem: (texts, sides)}: the A1 candidates of v1.0 (side 1) and the L candidates (side 2)."""
    cfg = ctx.cfg
    T = v10.vcfg(cfg)
    pool = {i: k for k, i in enumerate(ctx.pool(T["task"])[0])}
    size, want = v10.shard_size(cfg, "A1"), set(ids)
    rows = v10.rows_of(ctx, [f"v10/gen/A1/shard{k:03d}" for k in sorted({pool[i] // size for i in ids})])
    a1 = v10.candidates(ctx, [r for r in rows if r["pid"] in want], int(T["selection"]["candidates"]))
    more = v10.candidates(ctx, long_rows(ctx, False, shards, ids))
    return {i: v10.mixed([[], a1[i], spread(more[i], int(vcfg(cfg)["candidates"]))], first=k % 2) for k, i in enumerate(ids)}


def run_judge(ctx, t, out):
    from .judge import PROMPT_VERSION, Cache, cluster_problems
    from .util import write_json
    k, w = t["params"]["shard"], judge_width(ctx.cfg)
    ids = judge_groups(ctx)[k]
    inputs = joint(ctx, ids, range(k * w, k * w + math.ceil(len(ids) / int(vcfg(ctx.cfg)["shard_problems"]))))
    judge = v10.make_judge(ctx, "j1")
    model = getattr(judge, "name", v10.judges(ctx.cfg)["j1"])
    cache = Cache(out / "judgments.jsonl")
    c = cluster_problems([{"id": i, "problem": ctx.dataset.problem(i)["question"], "texts": x} for i, (x, _) in inputs.items()],
                         judge, model=model, cache=cache, report=ctx.report)
    write_json(out / "groups.json", {i: {"texts": x, "sides": s, "groups": c[i]["groups"]} for i, (x, s) in inputs.items()})
    return {"judge": model, "prompt_version": PROMPT_VERSION, "problems": len(ids), "judged_pairs": len(cache.data)}


def run_select(ctx, t, out):
    from .diversity import distinct_equation_sets
    from .grid import PAIR
    from .util import mean, read_json, sha256_file, write_json
    cfg = ctx.cfg
    base = read_json(ctx.runs / PAIR / "v10/select" / "selected.json")
    ids, per = base["intersection"], int(v10.vcfg(cfg)["selection"]["per_source"])
    groups = {}
    for dep in t["deps"]:
        if dep.startswith("v11/judge/"):
            groups.update(read_json(ctx.runs / PAIR / dep / "groups.json"))
    if not groups:
        groups = {i: {"texts": x, "sides": s, "groups": v10.equation_groups(x)}
                  for i, (x, s) in joint(ctx, ids, range(len(gen_parts(ctx, ids)))).items()}
        source = "equation sets"
    else:
        source = "judge"
    selected, cover = {}, []
    for i in ids:
        g = groups[i]
        pick, n = v10.extreme(g["groups"], g["sides"], per, True)
        selected[i] = {**base["selected"][i], SOURCE: [g["texts"][x] for x in pick]}
        cover.append(n)
    write_json(out / "selected.json", {"k": base["k"], "intersection": ids, "selected": selected})
    shards = [ctx.complete(x) for x in t["deps"] if x.startswith("v11/gen/")]
    return {"problems": len(ids), "groups_from": source, "groups_covered": mean(cover),
            "equation_sets": {"HA": mean([distinct_equation_sets(selected[i][SOURCE]) for i in ids]),
                              "HI": mean([distinct_equation_sets(selected[i]["v10-hi"]) for i in ids])},
            "new_samples": sum(s["samples"] for s in shards), "gpu_hours": sum(s["seconds"] for s in shards) / 3600,
            "selected_sha256": sha256_file(out / "selected.json")}


# ================================================================ E8
def test_sets(ctx):
    """{set: problems} of the additional test sets, without any question of the training pool."""
    from .util import read_json
    C = vcfg(ctx.cfg)["tests"]
    cache = ctx.__dict__.setdefault("_v11", {})
    if "sets" not in cache:
        rows = read_json(ctx.root / C["file"])["problems"]
        cache["sets"] = {name: [r for r in rows if r["set"] == name] for name in C["sets"]}
    return cache["sets"]


def test_id(rid):
    return "v11/tests/" + rid.split("/", 1)[1]


def run_tests(ctx, t, out):
    from .grid import student_runtime
    from .measure import evaluate
    from .train import load_adapter
    p, cfg = t["params"], ctx.cfg
    E = cfg["eval"]
    rt = student_runtime(ctx, p["student"], p["task"], p["seed"])
    done = ctx.complete(p["adapter"])
    load_adapter(done["adapter"], rt, sha256=done["adapter_sha256"])
    sets, right, n = {}, 0., 0
    for name, problems in test_sets(ctx).items():
        s = evaluate(rt, problems, eval_seed=E["eval_seed"], set_name=name, samples=int(vcfg(cfg)["tests"]["samples"]),
                     pass1_samples=E["pass1_samples"], temperature=E["temperature"], top_p=E["top_p"],
                     max_new=cfg["tasks"][p["task"]]["student_length"], out_dir=out, batch_seqs=E["sample_batch"], auc_k=0,
                     meta={"adapter_task": p["adapter"], "policy_hash": done["final_policy_hash"]},
                     rows_name=f"{name}.rows.jsonl.gz", summary_name=f"{name}.json")
        rate = correct_rate(out / f"{name}.rows.jsonl.gz")
        sets[name] = {"problems": len(problems), "correct": rate, "pass@k": s.get("pass@k")}
        right, n = right + rate * len(problems), n + len(problems)
    return {"study": p["study"], "condition": p["condition"], "seed": p["seed"], "sets": sets, "all": right / n, "problems": n}


def correct_rate(path):
    """Share of correct responses over all samples (every problem has the same number)."""
    from .measure import read_rows
    from .util import mean
    return mean([r["correct"] for r in read_rows(path)])


def run_error(ctx, t, out):
    raise RuntimeError(f"the v1.1 tasks could not be listed: {t['params']['error']} (the other studies are not affected)")


EXECUTORS = {"v11_budget": run_budget, "v11_generate": run_generate, "v11_coverage": run_coverage, "v11_judge": run_judge,
             "v11_select": run_select, "v11_tests": run_tests, "v11_error": run_error}

PAIRS = (("AD", "AA"), ("HI", "LO"), ("HI", "HA"), ("AD", "AX"))


# ================================================================ report
def analysis(ctx, values):
    from .analysis import test
    cfg = ctx.cfg
    if not enabled(cfg):
        return None
    alpha = float(vcfg(cfg)["alpha"])
    res = {"note": NOTE, "budget": ctx.complete("v11/budget"), "coverage": ctx.complete("v11/pilot/coverage"),
           "selection": ctx.complete("v11/select")}
    runs = ha_runs(cfg, ctx)
    d = ctx.complete("v10/pilot/decide")
    tests = {}
    if res["coverage"]:
        tests["H5"] = dict(res["coverage"]["H5"])
    st = v10.studies(cfg)[0]
    if runs:
        seeds = [s for s in v10.condition_seeds(st, "HI", d) if s in {r[2] for r in runs}]
        tests["H6"] = test(values, st["name"], "grpo", "pass@1", "HI", vcfg(cfg)["condition"], seeds=seeds)
    # the family is H5 and H6; without diffusion conditions (gate not passed) H6 is not tested and H5 stands alone
    whole = {"H5", "H6"} if d and d["gate"]["passed"] else {"H5"}
    if {k for k, v in tests.items() if v.get("p") is not None} == whole:
        v10.holm_open(tests, alpha)
    res["tests"] = tests
    got = {}
    for s, cond, seed, rid in tested_runs(cfg, ctx) if d else []:
        c = ctx.complete(test_id(rid))
        if c:
            for name, x in {**{k: v["correct"] for k, v in c["sets"].items()}, "all": c["all"]}.items():
                got.setdefault(name, {}).setdefault(cond, {})[seed] = 100 * x
    want = {}
    for s, cond, seed, rid in tested_runs(cfg, ctx) if d else []:
        want.setdefault(cond, []).append(seed)
    res["other_tests"] = {name: {"means": {c: {"mean": sum(v.values()) / len(v), "seeds": len(v)} for c, v in conds.items()},
                                 "pairs": {f"{x} - {y}": pair(conds, want, x, y) for x, y in PAIRS if x in want and y in want}}
                          for name, conds in got.items()}
    return res


def pair(conds, want, x, y):
    seeds = [s for s in want[x] if s in want[y]]
    diffs = [conds[x][s] - conds[y][s] for s in seeds if s in conds.get(x, {}) and s in conds.get(y, {})]
    row = {"n": len(diffs), "seeds_registered": len(seeds), "mean": sum(diffs) / len(diffs) if diffs else None}
    return {**row, **(v10.interval(diffs) if len(diffs) == len(seeds) else {"status": "incomplete"})}


def text(r):
    from .analysis import fmt, test_line
    lines = [TITLE]
    if r is None:
        return lines + ["  disabled"]
    b = r["budget"]
    if b is None:
        return lines + ["  not started (waits for v10/pilot/decide)"]
    lines.append(f"  E6 equal GPU time: diffusion {fmt(b['speed']['D']['seconds_per_sample'])} s, AR {fmt(b['speed']['A']['seconds_per_sample'])} s per sample, "
                 f"ratio {fmt(b['ratio'])}; AR samples per problem N = {b['samples']}" + (f" (CAPPED, {b['wanted']} wanted: less than equal time)" if b["capped"] else ""))
    c, h5 = r["coverage"], r["tests"].get("H5")
    if c is None:
        lines.append("  coverage not finished yet (v11/pilot/coverage)")
    else:
        lines.append(f"  H5 on the {c['a1_unsolved']} of {c['problems']} test-half problems without a verified A1 sample: D solves, L does not {h5['b']} against the reverse "
                     f"{h5['c']}  p {fmt(h5['p'], 4)}  p_holm {fmt(h5.get('p_holm'), 4)} -> {outcome(h5)}")
        lines.append("  solved: " + ", ".join(f"{k} {v}" for k, v in c["solved"].items()) + "; equation sets per problem: "
                     + ", ".join(f"{k} {fmt(v)}" for k, v in c["equation_sets"].items()))
        lines += [f"    AR samples {x['samples']:>4}: solved {x['solved']}, of the hard problems {x['hard_solved']}, equation sets {fmt(x['equation_sets'])}" for x in c["curve"]]
    s = r["selection"]
    lines.append("  E7 condition HA (chosen as HI, AR stream L in place of D): " + (
        "selection not finished yet (only when the v1.0 gate passed)" if s is None else
        f"{s['problems']} problems, groups from {s['groups_from']}, covered {fmt(s['groups_covered'])}, {s['new_samples']} new samples, {fmt(s['gpu_hours'])} GPU-h"))
    if "H6" in r["tests"]:
        lines.append(test_line("H6 pass@1 GRPO HI-HA", {**r["tests"]["H6"], "supported": r["tests"]["H6"].get("supported", False)}))
        if "supported" not in r["tests"]["H6"]:
            lines.append("      (open until H5 and H6 both have a p-value)")
    lines.append("  E8 other test sets, share of correct responses after GRPO (recorded, no test)")
    if not r["other_tests"]:
        lines.append("  no run evaluated yet")
    for name, x in r["other_tests"].items():
        lines.append(f"    {name:<7} " + "  ".join(f"{c} {fmt(v['mean'])} (n {v['seeds']})" for c, v in x["means"].items()))
        for k, v in x["pairs"].items():
            ci = v.get("ci95")
            lines.append(f"            {k:<8} n {v['n']} of {v['seeds_registered']}  mean {fmt(v['mean'])}  95% interval "
                         f"{'[' + fmt(ci[0]) + ', ' + fmt(ci[1]) + ']' if ci else '-'}")
    return lines


def outcome(t):
    return "open until H5 and H6 both have a p-value" if "supported" not in t else "supported" if t["supported"] else "not supported"
