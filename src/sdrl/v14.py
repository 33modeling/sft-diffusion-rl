"""sft-diffusion-v1.4: the v1.0 comparison on a task that is not mathematics (registered 2027-01-02 before any v1.4 task
ran, without reading a v1.0 result; docs/DESIGN-v1.4-logic-puzzles-2027-01-02.md, configs/prereg-v14.json, configs/v14.json).
Nothing of the earlier versions changes. Task ids start with v14/; the tasks are listed last, and only when the v1.0
gate has passed.

Task: knights-and-knaves puzzles with 4 and 5 people (src/sdrl/knights.py), 1,536 for training and 500 for the test.
The generator, its instruction, the verifier, the chosen AR temperature and the chosen diffusion setting are those of
v1.0; nothing is tuned on the puzzles.

P1  v14/gen/<A1|A2|D>/shard<k>   16 samples per training puzzle. The shards of the first gate.problems puzzles come first
    v14/gate                     on those puzzles: the share with two distinct verified solutions from each of A1, A2 and
                                 D. Below the minimum the remaining shards and the students are not listed
P2  v14/select                   AA = two A1 + two A2 solutions, AD = two A1 + two D solutions (the rule of v1.0)
P3  v14/{sft,grpo}/...           study v14-puzzles: AA, AD and R trained as in v1.0 (updates of AA, 600 GRPO updates,
                                 snapshots and held-out tracking every 25 updates)

Family {H27, H28}, Holm, alpha 0.05, decided when both are complete:
  H27  AD > AA, pass@1 on the 500 test puzzles after GRPO, one-sided paired t over 16 seeds.
  H28  on the training puzzles where no A1 sample is verified, D solves the puzzle and A2 does not more often than the
       reverse: exact one-sided sign test on the discordant puzzles (the rule of H1).
A failed gate is a result: H27 and H28 stay open and the report prints the share."""
from __future__ import annotations

from . import v10

V = "v14"
SOURCES = ("A1", "A2", "D")
NOTE = "registered 2027-01-02 before any v1.4 run"
TITLE = ("\n== sft-diffusion-v1.4: the same comparison on logic puzzles "
         "(docs/DESIGN-v1.4-logic-puzzles-2027-01-02.md; registered 2027-01-02)")


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled")) and v10.enabled(cfg)


def ready(ctx):
    """The v1.0 gate has passed (the diffusion setting comes from its pilot)."""
    if ctx is None or not enabled(ctx.cfg) or v10.blocked(ctx):
        return False
    d = ctx.complete("v10/pilot/decide")
    return bool(d and d["gate"]["passed"])


def study(cfg):
    C = vcfg(cfg)
    return {"name": C["study"]["name"], "student": C["study"]["student"], "task": C["task"], "seeds": list(C["study"]["seeds"]),
            "optional": False, "conditions": dict(C["conditions"])}


def student_runs(cfg, ctx):
    """[(study, condition, seed, sft id, grpo id)], [] until the puzzle gate has passed."""
    from .grid import grpo_id, sft_id
    g = ctx.complete("v14/gate") if ready(ctx) else None
    if not g or not g["passed"]:
        return []
    st = study(cfg)
    return [(st, cond, seed, f"{V}/" + sft_id(st, cond, seed), f"{V}/" + grpo_id(st, cond, seed))
            for cond, n in st["conditions"].items() for seed in st["seeds"][:int(n)]]


def rl_runs(cfg, ctx):
    return [(st, cond, seed, rid) for st, cond, seed, _, rid in student_runs(cfg, ctx)]


# ================================================================ tasks
def validate(cfg):
    C, S = vcfg(cfg), v10.vcfg(cfg)["generation"]["shard_problems"]
    for cond, n in C["conditions"].items():
        if cond not in ("AA", "AD", v10.REPEAT):
            raise ValueError(f"v14.conditions: unknown condition {cond}")
        if not 0 < int(n) <= len(C["study"]["seeds"]):
            raise ValueError(f"v14.conditions {cond}: {n} of {len(C['study']['seeds'])} seeds")
    if any(int(C["gate"]["problems"]) % int(S[s]) for s in SOURCES):
        raise ValueError("v14.gate.problems must be a multiple of the shard sizes")


def parts(ctx, src):
    """[(shard id, puzzle ids)] of a source."""
    ids, size = ctx.pool(vcfg(ctx.cfg)["task"])[0], v10.shard_size(ctx.cfg, src)
    return [(f"v14/gen/{src}/shard{k // size:03d}", ids[k:k + size]) for k in range(0, len(ids), size)]


def gate_ids(ctx):
    return ctx.pool(vcfg(ctx.cfg)["task"])[0][:int(vcfg(ctx.cfg)["gate"]["problems"])]


def v14_tasks(ctx):
    from .grid import size_factor, task, track_ids
    cfg = ctx.cfg
    if not ready(ctx):
        return []
    validate(cfg)
    C, T, e, E = vcfg(cfg), v10.vcfg(cfg), cfg["estimates_hours"], cfg["eval"]
    tn, k, updates, n = C["task"], int(T["selection"]["k"]), int(T["updates"]), int(T["generation"]["samples"])
    first, pool_n = set(gate_ids(ctx)), len(ctx.pool(tn)[0])
    early, late = [], []
    for src in SOURCES:
        for kk, (tid, ids) in enumerate(parts(ctx, src)):
            mine = set(ids) <= first
            (early if mine else late).append(task(
                tid, "v14-generate", "v14_generate", deps=["v10/pilot/decide"] if mine else ["v14/gate"],
                hours=v10.gen_hours(cfg, "d" if src == "D" else "a", len(ids) * n), source=src, shard=kk, problems=len(ids), task=tn,
                gen_seed=int(T["generation"]["seed"]), models=[T["generator"]["model"]]))
    out = early + [task("v14/gate", "v14-generate", "v14_gate", deps=[t["id"] for t in early], hours=e["data_hours"], task=tn, models=[])]
    g = ctx.complete("v14/gate")
    if g is None or not g["passed"]:
        return out
    out += late + [task("v14/select", "v14-generate", "v14_select", deps=[t["id"] for t in early + late], hours=e["select_hours"],
                        task=tn, models=[])]
    eval_set, H = cfg["tasks"][tn]["eval_set"], C["estimates_hours"]
    items = len(ctx.dataset.eval_set(eval_set, E.get("limit")))
    for st, cond, seed, sid, rid in student_runs(cfg, ctx):
        f = size_factor(cfg, st["student"])
        per = H["eval_per_1000_responses"] / 1000 * f
        tokens = pool_n * (1 + 0.8 * k) * cfg["student_sft"]["epochs"] * H["target_tokens_per_example"]
        common = dict(study=st["name"], student=st["student"], task=tn, condition=cond, seed=seed,
                      gen_seed=int(T["generation"]["seed"]), optional=False, models=[st["student"]], select="v14/select",
                      match="AA", k=k, track=True)
        both = {**common, "models": [st["student"], E["embedding_model"]]}
        B = "v14-students"
        out += [task(sid, B, "sft", deps=["v14/select"], hours=e["student_sft_per_million_target_tokens"] * tokens / 1e6 * f, **common),
                task(f"{sid}/eval", B, "eval", deps=[sid], hours=per * items * E["samples_sft"], adapter=sid, phase="sft", **both),
                task(rid, B, "grpo", deps=[sid], hours=H["grpo_per_update"] * updates * f, start=sid, updates=updates, **common),
                task(f"{rid}/eval", B, "eval", deps=[rid], hours=per * items * E["samples_grpo"], adapter=rid, phase="grpo", **both),
                task(f"{rid}/track", B, "track", deps=[rid, f"{rid}/eval"], phase="track",
                     hours=per * len(track_ids(ctx, eval_set)) * cfg["track"]["samples"] * (len(v10.steps(cfg)) - 1), **both)]
    return out


# ================================================================ executors
def run_generate(ctx, t, out):
    p = t["params"]
    s = dict(v10.chosen_setting(ctx, p["source"]))
    ids = parts(ctx, p["source"])[p["shard"]][1]
    rows, name, seconds, settings, stop = v10.sample_shard(
        ctx, out, s, [ctx.dataset.problem(i) for i in ids], seed_name=f"v14:{p['source']}",
        n=int(v10.vcfg(ctx.cfg)["generation"]["samples"]), gen_seed=p["gen_seed"], strict=None)
    return v10.shard_done(ctx, out, rows, name, seconds, settings, stop, source=p["source"], setting=s["key"], problems=len(ids))


def stored(ctx, ids):
    """({source: rows}, {source: candidates}) of the puzzles `ids`."""
    keep = set(ids)
    rows = {s: v10.rows_of(ctx, [tid for tid, part in parts(ctx, s) if keep & set(part)]) for s in SOURCES}
    return rows, {s: v10.candidates(ctx, r) for s, r in rows.items()}


def describe(ctx, rows, cands, ids):
    from .util import mean
    level = {i: str(ctx.dataset.problem(i)["level"]) for i in ids}
    return {s: {"samples": len(rows[s]), "accuracy": mean([r["correct"] for r in rows[s]]),
                "accuracy_by_people": {lv: mean([r["correct"] for r in rows[s] if level[r["pid"]] == lv]) for lv in sorted(set(level.values()))},
                "solved": len(v10.solved(rows[s])), "distinct_per_problem": mean([len(cands[s].get(i, [])) for i in ids])} for s in SOURCES}


def run_gate(ctx, t, out):
    ids, C = gate_ids(ctx), vcfg(ctx.cfg)["gate"]
    rows, cands = stored(ctx, ids)
    usable = v10.eligible(cands, ids, SOURCES, int(v10.vcfg(ctx.cfg)["selection"]["min_distinct"]))
    share = len(usable) / len(ids)
    return {"problems": len(ids), "usable": len(usable), "share": share, "minimum": float(C["min_share"]),
            "passed": share >= float(C["min_share"]), "sources": describe(ctx, rows, cands, ids)}


def run_select(ctx, t, out):
    from .util import sha256_file, write_json
    from .v06 import complete
    S = v10.vcfg(ctx.cfg)["selection"]
    k, per = int(S["k"]), int(S["per_source"])
    pool = ctx.pool(vcfg(ctx.cfg)["task"])[0]
    rows, cands = stored(ctx, pool)
    ids = v10.eligible(cands, pool, SOURCES, int(S["min_distinct"]))
    selected, repeats = {}, {"AA": 0, "AD": 0}
    for pid in ids:
        selected[pid] = {}
        for cond, src in (("AA", "A2"), ("AD", "D")):
            selected[pid][v10.SOURCES[cond]], r = complete(cands["A1"][pid][:per], cands[src][pid], k - per)
            repeats[cond] += r
    write_json(out / "selected.json", {"k": k, "intersection": ids, "selected": selected})
    a1, a2, d = (v10.solved(rows[s]) for s in SOURCES)
    hard = set(pool) - a1
    return {"pool": len(pool), "problems": len(ids), "sources": describe(ctx, rows, cands, pool), "a1_unsolved": len(hard),
            "h28": v10.sign_test(len(hard & d - a2), len(hard & a2 - d)), "repeated_solutions": repeats,
            "selected_sha256": sha256_file(out / "selected.json")}


def run_error(ctx, t, out):
    raise RuntimeError(f"the v1.4 tasks could not be listed: {t['params']['error']} (the other studies are not affected)")


EXECUTORS = {"v14_generate": run_generate, "v14_gate": run_gate, "v14_select": run_select, "v14_error": run_error}


# ================================================================ report
def analysis(ctx, values):
    from .analysis import seed_row, test
    cfg = ctx.cfg
    if not enabled(cfg):
        return None
    if not ready(ctx):
        return {"note": NOTE, "waiting": True}
    st, C = study(cfg), vcfg(cfg)["conditions"]
    name = st["name"]
    common = lambda x, y: st["seeds"][:min(int(C[x]), int(C[y]))]   # noqa: E731
    selection = ctx.complete("v14/select")
    tests = {"H27": test(values, name, "grpo", "pass@1", "AD", "AA", seeds=common("AD", "AA")),
             "H28": dict(selection["h28"]) if selection else {"p": None}}
    if tests["H27"]["p"] is not None and selection:      # no discordant puzzle: H28 is not supported
        v10.holm_open(tests, float(vcfg(cfg)["alpha"]))
    pairs = [("AD", "AA")] + [(x, v10.REPEAT) for x in ("AD", "AA") if v10.REPEAT in C]
    table = {}
    for (s_, phase, cond, seed), c in values.items():
        if s_ == name:
            table.setdefault(f"{phase} {cond}", {})[str(seed)] = seed_row(c)
    return {"note": NOTE, "gate": ctx.complete("v14/gate"), "selection": selection, "tests": tests,
            "recorded": {f"{phase} {x} - {y}": v10.two_sided(values, name, x, y, common(x, y), phase=phase)
                         for phase in ("sft", "grpo") for x, y in pairs}, "per_seed": table}


def text(r):
    from .analysis import fmt, test_line
    from .v13 import two_line
    lines = [TITLE]
    if r is None:
        return lines + ["  disabled (v14.enabled false)"]
    if r.get("waiting"):
        return lines + ["  not listed: waits for a passed v1.0 gate (v10/pilot/decide)"]
    sources = lambda s: "; ".join(f"{k} accuracy {fmt(v['accuracy'])} (" + ", ".join(f"{n} people {fmt(a)}" for n, a in v["accuracy_by_people"].items())   # noqa: E731
                                  + f"), solved {v['solved']}" for k, v in s.items())
    g, s = r["gate"], r["selection"]
    if not g:
        return lines + ["  generating the solutions of the gate puzzles"]
    lines.append(f"  gate {'passed' if g['passed'] else 'FAILED'}: {g['usable']} of {g['problems']} puzzles have two distinct verified solutions from every source "
                 f"(share {fmt(g['share'])}, minimum {fmt(g['minimum'])}); {sources(g['sources'])}")
    if not g["passed"]:
        return lines + ["  no student is trained; H27 and H28 stay open"]
    if s:
        lines.append(f"  training puzzles used {s['problems']} of {s['pool']}; {sources(s['sources'])}")
    h = r["tests"]["H27"]
    lines.append(test_line("H27 pass@1 GRPO AD-AA", {**h, "supported": h.get("supported", False)}))
    x = r["tests"]["H28"]
    if x["p"] is not None:
        lines.append(f"  H28 puzzles without a verified A1 sample ({s['a1_unsolved']}): D only {x['b']}, A2 only {x['c']}, one-sided p {fmt(x['p'], 4)}"
                     + (f"  {'supported' if x['supported'] else 'not supported'}" if "supported" in x else ""))
    if "supported" not in h:
        lines.append("      (open until H27 and H28 both have a p-value)")
    lines.append("  recorded, pass@1:")
    return lines + [two_line(k, v) for k, v in r["recorded"].items()]
