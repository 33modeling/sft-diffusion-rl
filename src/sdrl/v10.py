"""sft-diffusion-v1.0: one set of weights decoded in AR mode and in diffusion mode (registered 2026-12-22 before any
v1.0 run; docs/DESIGN-v1.0-same-weights-decoding-2026-12-22.md, configs/prereg.json "v10", configs/v10.json). Nothing
of the main study or of v0.3 to v0.8 changes. Task ids start with v10/; the tasks are listed last.

Generators (no fine-tuning, one instruction for all): A = nvidia/Nemotron-Labs-Diffusion-8B in AR mode
(ar_generate), D = the same weights in diffusion mode (generate), X = Qwen/Qwen3-8B. src/sdrl/nemotron.py holds what
the model's functions take and the wrapper around them.

E0  v10/check/v<n>                    the generator loads under this environment and both modes return text on two
                                      pilot problems; X can be fetched. A model that cannot be used is recorded as
                                      blocked (runs/sdrl/v10/blocked.json): the v1.0 tasks leave the queue, status
                                      and the report print the reason, everything else goes on.
E1  v10/pilot/gen/<key>/shard<k>      16 samples per problem. a1-t<T>, a2-t<T> (AR mode, two seed streams) and x on
                                      all 200 pilot problems; d-t<T>-b<block>-th<threshold> on the choosing half
    v10/calibration/j1, j2            the two judge models on the labelled approaches (pair agreement)
    v10/pilot/judge/a1-t<T>           approach groups of the A1 samples (choosing half, first judge)
    v10/pilot/choose                  the A temperature and the D setting, chosen on the choosing half
    v10/pilot/gen/d-test/shard<k>     the chosen D setting on the test half
    v10/pilot/judge/h2/j1, j2         joint groups of A1, D, A2 and X solutions on the test half
    v10/pilot/decide                  H1, H2, the gate (runs/sdrl/v10/decision.json)
E2  v10/gen/<A1|A2|X|AP|D>/shard<k>   16 samples per pool problem; D only when the gate passed. AP: the AR mode shown
                                      the first `ap_window` A1 samples of the problem and asked for another method
    v10/judge/shard<k>                joint groups of the A1 and D candidates (for HI and LO), as generation shards
                                      finish; not listed when the equation-set measure is in use
    v10/select                        the problem set and the four added solutions of every condition
E3  v10/{sft,grpo}/...                study v10-primary: SFT, evaluation, GRPO for `updates` (600) updates with
                                      snapshots and held-out tracking every track.every (25) updates
E4  v10/unsolved                      the training problems an SFT-only AA student never solves in 16 samples
E5  study v10-rep                     AA, AD, R with the second student

Rules that are not in the design text, fixed here before any run:
  - "solved" = a verified sample (correct, finished, in the task's format: scoring.verified).
  - pilot problems: `pilot.problems` of the pool, the same number per level, none of the v0.x pilot problems; the
    choosing half is a seeded draw of half of them.
  - A choice: among the temperatures whose A1 accuracy is at least A1(T = reference) minus floor_points, the one
    with the most approaches per problem (equation sets when the first judge's pair agreement is below the minimum).
    D choice: among the settings with that accuracy, the one with the most choosing-half problems that it solves
    and A1 at the chosen temperature does not. Ties: higher accuracy, then the listed order.
  - H1: over the test-half problems where no A1 sample is verified, D solves the problem and A2 does not against
    the reverse; exact one-sided sign test on the discordant problems.
  - H2: per test-half problem where D and A2 both have two or more distinct verified solutions, the number of
    groups with a D solution and no A1 solution minus the number with an A2 solution and no A1 solution; one-sided
    paired t over the problems under the first judge. Supported only when the second judge's mean difference is
    positive too. When a judge's pair agreement is below the minimum, groups are equation sets and this is said.
  - Holm over {H1, H2}; the gate passes when one of them is supported.
  - early stop (rule 2, 2026-12-25): a searched pilot setting whose share of well-formed samples (finished, with the
    answer marker) cannot reach the minimum is recorded as unusable and its remaining samples are not drawn. The unit
    is the problem (16 samples of one problem are not 16 observations; rule 1 counted them so and judged after 7
    problems). An A temperature is unusable when either of its two streams (A1, A2) stopped early: A2 is the baseline
    of H1 and H2 at the chosen temperature. Reference settings and the pool generation never stop for a low share:
    they draw every sample and record the share (under rule 1 one shard with hard problems first failed its task at
    the same rows on every try, and everything after it waited). A reference shard fails only when not one sample of
    min_problems problems is well-formed: the generator is broken. Shards that rule 1 stopped are continued from their
    saved rows as long as the choice (d-test: the decision) that reads them is not made (`reopened`).
  - added solutions: the first two distinct verified solutions of a source in sample order; a text already taken is
    passed over. DD: the first four D solutions, cycled when D has fewer. HI / LO: two A1 and two D candidates (the
    first `candidates` of each) that cover the most / the fewest groups, ties by sample order.
  - every condition is trained for the update count of AA (grid.build_sft_plan, match AA).
"""
from __future__ import annotations

import math

V = "v10"
SOURCES = {"AA": "v10-aa", "AD": "v10-ad", "HI": "v10-hi", "LO": "v10-lo", "AX": "v10-ax", "AP": "v10-ap",
           "DD": "v10-dd"}
REPEAT = "R"                                  # reference repeats (grid.condition_examples)
D_CONDITIONS = ("AD", "HI", "LO", "DD")       # built only when the gate passed
ALWAYS = ("A1", "A2", "X", "AP")              # pool sources that do not need the gate
NOTE = "registered 2026-12-22 before any v1.0 run"
TITLE = ("\n== sft-diffusion-v1.0: one set of weights in AR mode and in diffusion mode "
         "(docs/DESIGN-v1.0-same-weights-decoding-2026-12-22.md; registered 2026-12-22)")


STOP_RULE = 2      # rules in the module docstring; written into every generation shard


class EarlyStop(RuntimeError):
    """A generation shard that is not sampled further; the message has the reasons."""


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled"))


def check_id(cfg):
    return f"v10/check/v{int(vcfg(cfg).get('check_version', 1))}"


def fnum(x):
    return f"{float(x):g}"


def judges(cfg):
    """{"j1": first judge model, "j2": second judge model}."""
    return {"j1": cfg["judge"]["model"], "j2": vcfg(cfg)["judge2"]["model"]}


# ================================================================ problems
def pilot_ids(ctx):
    """pilot.problems pool problems, the same number per level (levels in sorted order; what does not divide goes
    to the first levels), without the v0.x pilot problems."""
    from .grid import pilot_ids as main_pilot
    from .util import draw
    cache = ctx.__dict__.setdefault("_v10", {})
    if "pilot" not in cache:
        cfg = ctx.cfg
        C, P = vcfg(cfg), vcfg(cfg)["pilot"]
        ids, _ = ctx.pool(C["task"])
        gone = set(main_pilot(ctx)) if P.get("exclude_main_pilot", True) and cfg["pilot"]["task"] == C["task"] else set()
        by = {}
        for i in ids:
            if i not in gone:
                by.setdefault(str(ctx.dataset.problem(i).get("level")), []).append(i)
        levels = sorted(by)
        n = min(int(P["problems"]), sum(map(len, by.values())))
        want = {lv: n // len(levels) + (k < n % len(levels)) for k, lv in enumerate(levels)}
        out, short = [], 0
        for lv in levels:
            take = min(want[lv], len(by[lv]))
            short += want[lv] - take
            out += draw(by[lv], take, P["seed"], "v10-pilot", lv)
        if short:      # a level with too few problems: the rest from the other levels
            left = [i for lv in levels for i in by[lv] if i not in set(out)]
            out += draw(left, min(short, len(left)), P["seed"], "v10-pilot", "rest")
        cache["pilot"] = sorted(out)
    return cache["pilot"]


def split(ctx):
    """(choosing half, test half) of the pilot problems."""
    from .util import draw
    ids = pilot_ids(ctx)
    first = draw(ids, len(ids) // 2, vcfg(ctx.cfg)["pilot"]["split_seed"], "v10-split")
    return first, sorted(set(ids) - set(first))


def pilot_parts(ctx, half):
    first, second = split(ctx)
    ids = {"all": first + second, "choose": first, "test": second}[half]
    size = int(vcfg(ctx.cfg)["pilot"]["shard_problems"])
    return [ids[k:k + size] for k in range(0, len(ids), size)]


def pilot_settings(cfg):
    """Ordered pilot settings: {"key", "source" ("a1" | "a2" | "x" | "d"), "half", sampler fields}."""
    C = vcfg(cfg)
    P, G = C["pilot"], C["generator"]
    out = []
    for t in P["ar_temperature"]:
        for stream in ("a1", "a2"):
            out.append({"key": f"{stream}-t{fnum(t)}", "source": stream, "half": "all", "mode": "ar",
                        "temperature": float(t), "rows": int(G["ar_rows"])})
    out.append({"key": "x", "source": "x", "half": "all", "temperature": float(C["x"]["temperature"]),
                "top_p": float(C["x"].get("top_p", 1.0))})
    for t in P["d_temperature"]:
        for b in P["block_length"]:
            for th in P["threshold"]:
                out.append({"key": f"d-t{fnum(t)}-b{int(b)}-th{fnum(th)}", "source": "d", "half": "choose",
                            "mode": "diffusion", "temperature": float(t), "block_length": int(b),
                            "threshold": float(th)})
    return out


def setting_by_key(cfg, key):
    for s in pilot_settings(cfg):
        if s["key"] == key:
            return s
    raise KeyError(key)


def ref_key(cfg, stream="a1"):
    return f"{stream}-t{fnum(vcfg(cfg)['pilot']['reference_temperature'])}"


def shard_size(cfg, src):
    S = vcfg(cfg)["generation"]["shard_problems"]
    return int(S["A1" if src == "AP" else src])     # AP reads the A1 shard of the same slice


def gen_parts(ctx, src):
    ids, _ = ctx.pool(vcfg(ctx.cfg)["task"])
    size = shard_size(ctx.cfg, src)
    return [ids[k:k + size] for k in range(0, len(ids), size)]


def judge_parts(ctx):
    ids, _ = ctx.pool(vcfg(ctx.cfg)["task"])
    size = int(vcfg(ctx.cfg)["selection"]["judge_shard_problems"])
    return [ids[k:k + size] for k in range(0, len(ids), size)]


def shards_over(ctx, src, lo, hi):
    """Ids of the `src` generation shards that hold pool positions lo..hi-1."""
    size = shard_size(ctx.cfg, src)
    return [f"v10/gen/{src}/shard{kk:03d}" for kk in range(lo // size, (hi - 1) // size + 1)] if hi > lo else []


# ================================================================ studies and conditions
def studies(cfg, ctx=None):
    C = vcfg(cfg)
    out = [{"name": C["study"]["name"], "student": C["study"]["student"], "task": C["task"],
            "seeds": list(C["study"]["seeds"]), "optional": False, "conditions": dict(C["conditions"])}]
    R = C.get("replication") or {}
    if R.get("enabled", True) and R.get("student"):
        st = {"name": R["name"], "student": R["student"], "task": C["task"], "seeds": list(R["seeds"]),
              "optional": bool(R.get("optional", True)), "conditions": {c: len(R["seeds"]) for c in R["conditions"]}}
        if not (ctx is not None and st["optional"] and ctx.unavailable(st["student"])):
            out.append(st)
    return out


def condition_seeds(st, cond, decision):
    """Seeds of a condition (the first n of the study's), [] when the gate left the condition out."""
    if cond in D_CONDITIONS and not decision["gate"]["passed"]:
        return []
    return list(st["seeds"])[:int(st["conditions"][cond])]


def runs(cfg, ctx):
    """[(study, condition, seed, sft id, grpo id)] of every v1.0 student run in the queue."""
    from .grid import grpo_id, sft_id
    d = ctx.complete("v10/pilot/decide") if ctx is not None else None
    if not enabled(cfg) or d is None or blocked(ctx):
        return []
    return [(st, cond, seed, "v10/" + sft_id(st, cond, seed), "v10/" + grpo_id(st, cond, seed))
            for st in studies(cfg, ctx) for cond in st["conditions"] for seed in condition_seeds(st, cond, d)]


def rl_runs(cfg, ctx):
    """[(study, condition, seed, grpo id)] of the v1.0 GRPO runs (all tracked)."""
    return [(st, cond, seed, rid) for st, cond, seed, _, rid in runs(cfg, ctx)]


def steps(cfg):
    """Updates with a held-out tracking evaluation: every track.every updates and the last update."""
    every, n = int(cfg["track"]["every"]), int(vcfg(cfg)["updates"])
    return list(range(every, n, every)) + [n]


def blocked(ctx):
    rec = ctx.complete(check_id(ctx.cfg))
    return rec if rec is not None and rec.get("blocked") else None


# ================================================================ tasks
def v10_tasks(ctx):
    from .grid import task
    cfg = ctx.cfg
    if not enabled(cfg):
        return []
    C = vcfg(cfg)
    validate(cfg)
    tn = C["task"]
    chk = check_id(cfg)
    out = [task(chk, "v10-check", "v10_check", deps=[f"data/{tn}"], hours=C["estimates_hours"]["check"], task=tn,
                models=[C["generator"]["model"], C["x"]["model"]])]
    if blocked(ctx):
        return out
    out += pilot_tasks(ctx, chk)
    d = ctx.complete("v10/pilot/decide")
    if d is not None:
        out += pool_tasks(ctx, d) + student_tasks(ctx, d)
    return out


def validate(cfg):
    C = vcfg(cfg)
    G, P = C["generator"], C["pilot"]
    for b in P["block_length"]:
        if int(G["max_new"]) % int(b):
            raise ValueError(f"v10.generator.max_new {G['max_new']} is not a multiple of block_length {b}")
    if ref_key(cfg) not in {s["key"] for s in pilot_settings(cfg)}:
        raise ValueError(f"v10.pilot.reference_temperature {P['reference_temperature']} is not in ar_temperature")
    k, per = int(C["selection"]["k"]), int(C["selection"]["per_source"])
    if k != 2 * per or int(C["selection"]["min_distinct"]) < per:
        raise ValueError("v10.selection: k must be 2 x per_source and min_distinct at least per_source")
    st = C["study"]
    for cond, n in C["conditions"].items():
        if cond not in SOURCES and cond != REPEAT:
            raise ValueError(f"v10.conditions: unknown condition {cond}")
        if int(n) > len(st["seeds"]):
            raise ValueError(f"v10.conditions {cond}: {n} seeds asked, the study lists {len(st['seeds'])}")
    if C["match"] not in C["conditions"]:
        raise ValueError(f"v10.match {C['match']} is not a condition")
    S = C["generation"]["shard_problems"]
    if int(C["selection"]["judge_shard_problems"]) % int(S["A1"]) or int(C["selection"]["judge_shard_problems"]) % int(S["D"]):
        raise ValueError("v10.selection.judge_shard_problems must be a multiple of the A1 and D shard sizes")


def gen_hours(cfg, source, samples):
    E = vcfg(cfg)["estimates_hours"]
    per = {"x": E["x_per_1000_samples"], "d": E["nemotron_diffusion_per_1000_samples"]}.get(
        source, E["nemotron_ar_per_1000_samples"])
    return per * samples / 1000


def source_model(cfg, source):
    C = vcfg(cfg)
    return C["x"]["model"] if source in ("x", "X") else C["generator"]["model"]


def pilot_tasks(ctx, chk):
    from .grid import judge_hours, task
    cfg = ctx.cfg
    C = vcfg(cfg)
    P, E, tn = C["pilot"], C["estimates_hours"], C["task"]
    n = int(P["samples"])
    first, second = split(ctx)
    out, gens = [], {}
    for s in pilot_settings(cfg):
        for kk, ids in enumerate(pilot_parts(ctx, s["half"])):
            tid = f"v10/pilot/gen/{s['key']}/shard{kk:02d}"
            out.append(task(tid, "v10-pilot", "v10_pilot_gen", deps=[chk], hours=gen_hours(cfg, s["source"], len(ids) * n),
                            key=s["key"], shard=kk, problems=len(ids), task=tn, models=[source_model(cfg, s["source"])]))
            gens.setdefault(s["key"], []).append(tid)
    cal = len(calibration_items(ctx)) * 6
    for name, model in judges(cfg).items():
        out.append(task(f"v10/calibration/{name}", "v10-pilot", "v10_calibration", deps=[chk],
                        hours=judge_hours(cfg, cal), judge=name, task=tn, models=[model]))
    a1 = [s["key"] for s in pilot_settings(cfg) if s["source"] == "a1"]
    for key in a1:
        out.append(task(f"v10/pilot/judge/{key}", "v10-pilot", "v10_pilot_judge", deps=gens[key],
                        hours=judge_hours(cfg, len(first) * E["pilot_judge_pairs_per_problem"]), key=key, judge="j1",
                        task=tn, models=[judges(cfg)["j1"]]))
    out.append(task("v10/pilot/choose", "v10-pilot", "v10_choose",
                    deps=[x for ids in gens.values() for x in ids] + [f"v10/pilot/judge/{k}" for k in a1]
                    + ["v10/calibration/j1"], hours=cfg["estimates_hours"]["data_hours"], task=tn, models=[]))
    test = []
    for kk, ids in enumerate(pilot_parts(ctx, "test")):
        tid = f"v10/pilot/gen/d-test/shard{kk:02d}"
        out.append(task(tid, "v10-pilot", "v10_pilot_gen", deps=["v10/pilot/choose"],
                        hours=gen_hours(cfg, "d", len(ids) * n), key="d-test", shard=kk, problems=len(ids), task=tn,
                        models=[C["generator"]["model"]]))
        test.append(tid)
    h2 = []
    for name, model in judges(cfg).items():
        tid = f"v10/pilot/judge/h2/{name}"
        out.append(task(tid, "v10-pilot", "v10_h2_judge", deps=["v10/pilot/choose"] + test,
                        hours=judge_hours(cfg, len(second) * E["h2_pairs_per_problem"]), judge=name, task=tn,
                        models=[model]))
        h2.append(tid)
    out.append(task("v10/pilot/decide", "v10-pilot", "v10_decide",
                    deps=h2 + test + [f"v10/calibration/{name}" for name in judges(cfg)],
                    hours=cfg["estimates_hours"]["data_hours"], task=tn, models=[]))
    return out


def pool_sources(decision):
    return list(ALWAYS) + (["D"] if decision["gate"]["passed"] else [])


def judged(decision):
    """HI and LO are built from judge groups (else from equation sets, without a judge task)."""
    return bool(decision["gate"]["passed"]) and decision["measure"] == "judge"


def pool_tasks(ctx, decision):
    from .grid import judge_hours, task
    cfg = ctx.cfg
    C = vcfg(cfg)
    E, tn, N, gs = C["estimates_hours"], C["task"], int(C["generation"]["samples"]), int(C["generation"]["seed"])
    out, gens = [], []
    for src in pool_sources(decision):
        for kk, ids in enumerate(gen_parts(ctx, src)):
            deps = ["v10/pilot/decide"] + ([f"v10/gen/A1/shard{kk:03d}"] if src == "AP" else [])
            tid = f"v10/gen/{src}/shard{kk:03d}"
            out.append(task(tid, "v10-generate", "v10_generate", deps=deps,
                            hours=gen_hours(cfg, {"X": "x", "D": "d"}.get(src, "a"), len(ids) * N), source=src,
                            shard=kk, problems=len(ids), task=tn, gen_seed=gs, models=[source_model(cfg, src)]))
            gens.append(tid)
    groups = []
    if judged(decision):
        size = int(C["selection"]["judge_shard_problems"])
        for kk, ids in enumerate(judge_parts(ctx)):
            lo = kk * size
            deps = [x for src in pool_sources(decision) for x in shards_over(ctx, src, lo, lo + len(ids))]
            tid = f"v10/judge/shard{kk:02d}"
            out.append(task(tid, "v10-select", "v10_judge", deps=deps,
                            hours=judge_hours(cfg, len(ids) * E["select_judge_pairs_per_problem"]), shard=kk,
                            problems=len(ids), task=tn, gen_seed=gs, models=[judges(cfg)["j1"]]))
            groups.append(tid)
    out.append(task("v10/select", "v10-select", "v10_select", deps=gens + groups,
                    hours=cfg["estimates_hours"]["select_hours"], task=tn, gen_seed=gs,
                    models=[cfg["eval"]["embedding_model"]]))
    return out


def student_tasks(ctx, decision):
    from .grid import size_factor, sft_id, task, track_ids
    cfg = ctx.cfg
    C = vcfg(cfg)
    e, E, T = cfg["estimates_hours"], cfg["eval"], cfg["track"]
    tn, k, n = C["task"], int(C["selection"]["k"]), int(C["updates"])
    gs = int(C["generation"]["seed"])
    eval_set = cfg["tasks"][tn]["eval_set"]
    items = len(ctx.dataset.eval_set(eval_set, E.get("limit")))
    pool_n = len(ctx.pool(tn)[0])
    out = []
    for st, cond, seed, sid, rid in runs(cfg, ctx):
        student = st["student"]
        f = size_factor(cfg, student)
        per_resp = e["eval_per_1000_responses"][eval_set] / 1000 * f
        tokens = pool_n * (1 + 0.8 * k) * cfg["student_sft"]["epochs"] * e["target_tokens_per_example"][tn]
        common = dict(study=st["name"], student=student, task=tn, condition=cond, seed=seed, gen_seed=gs,
                      optional=bool(st.get("optional")), models=[student], select="v10/select", match=C["match"], k=k,
                      track=True)
        both = {**common, "models": [student, E["embedding_model"]]}
        out.append(task(sid, "v10-students", "sft", deps=[f"data/{tn}", "v10/select"],
                        hours=e["student_sft_per_million_target_tokens"] * tokens / 1e6 * f, **common))
        out.append(task(f"{sid}/eval", "v10-students", "eval", deps=[sid], hours=per_resp * items * E["samples_sft"],
                        adapter=sid, phase="sft", **both))
        out.append(task(rid, "v10-students", "grpo", deps=[sid], hours=e["grpo_per_update"][tn] * n * f, start=sid,
                        updates=n, **common))
        out.append(task(f"{rid}/eval", "v10-students", "eval", deps=[rid], hours=per_resp * items * E["samples_grpo"],
                        adapter=rid, phase="grpo", **both))
        out.append(task(f"{rid}/track", "v10-students", "track", deps=[rid, f"{rid}/eval"],
                        hours=per_resp * len(track_ids(ctx, eval_set)) * T["samples"] * (len(steps(cfg)) - 1),
                        phase="track", **both))
    U = C.get("unsolved") or {}
    if U.get("enabled", True):
        st = studies(cfg)[0]
        seed = st["seeds"][0]
        sid = "v10/" + sft_id(st, C["match"], seed)
        count = int(U.get("problems") or pool_n)
        gens = [x for src in pool_sources(decision) if src in ("A1", "A2", "D")
                for x in shards_over(ctx, src, 0, pool_n)]
        out.append(task("v10/unsolved", "v10-record", "v10_unsolved", deps=[sid] + gens,
                        hours=C["estimates_hours"]["unsolved_per_1000_responses"] * count * int(U["samples"]) / 1000,
                        study=st["name"], student=st["student"], task=tn, condition=C["match"], seed=seed, adapter=sid,
                        models=[st["student"]]))
    return out


# ================================================================ runtimes
def nemotron(ctx):
    """The generator runtime (one per process, like Context.runtime). ctx.nemotron_factory: a test stand-in."""
    cfg = ctx.cfg
    G = vcfg(cfg)["generator"]
    key = ("nemotron", G["model"])
    if key not in ctx._runtime:
        factory = getattr(ctx, "nemotron_factory", None)
        if factory is not None:
            rt = factory()
        else:
            from . import models
            from .nemotron import NemotronRuntime
            ctx._runtime.clear()
            ctx._gc()
            rev = ctx.revision(G["model"])
            ctx.report(stage="loading")
            rt = NemotronRuntime(models.where(G["model"]), {**cfg["runtime"], **(G.get("runtime") or {})},
                                 revision=rev, task=vcfg(cfg)["task"])
        ctx._runtime[key] = rt
    return ctx._runtime[key]


def x_runtime(ctx):
    C = vcfg(ctx.cfg)
    return ctx.runtime("ar", C["x"]["model"], task_name=C["task"], chat=True, lora_cfg=None, adapter_seed=0)


def make_judge(ctx, name):
    from .grid import make_judge as build
    return build(ctx) if name == "j1" else build(ctx, judges(ctx.cfg)["j2"])


class Shown:
    """AP: the sampler with a prompt that shows fixed earlier solutions of the problem and asks for another method
    (prompts.generator_messages with `earlier`)."""

    def __init__(self, rt, earlier):
        self.__dict__["rt"] = rt
        self.__dict__["earlier"] = earlier

    def __getattr__(self, name):
        return getattr(self.__dict__["rt"], name)

    def __setattr__(self, name, value):
        setattr(self.__dict__["rt"], name, value)

    def prompt_ids(self, problem, earlier=None, strategy=None):
        return self.__dict__["rt"].prompt_ids(problem, self.__dict__["earlier"].get(problem["id"]) or None)


# ================================================================ generation
def shape(row, task):
    """Why a sample is not well-formed, or None. Wrong answers are well-formed: the gate is about the format."""
    from .scoring import has_task_marker
    text = str(row.get("text") or "")
    if not text.strip():
        return "empty"
    if not row.get("finished"):
        return "no end token"
    if not has_task_marker(text, task):
        return "no answer marker"
    return None


def shapes(rows, task):
    """(number of well-formed rows, {reason: rows that are not}, most frequent first)."""
    bad = {}
    for r in rows:
        why = shape(r, task)
        if why:
            bad[why] = bad.get(why, 0) + 1
    return len(rows) - sum(bad.values()), dict(sorted(bad.items(), key=lambda kv: -kv[1]))


def early_stop(rows, task, min_share, min_rows, min_problems, broken_only=False):
    """Message when the rows so far (at least min_rows rows of min_problems problems) show that sampling on is
    useless, else None: the upper 95% Wilson bound of the well-formed share is below min_share, counted over problems
    (the mean of the shares per problem, n = problems). broken_only: only when no row at all is well-formed."""
    from .grid import wilson_upper
    n = len(rows)
    by = {}
    for r in rows:
        by.setdefault(r["pid"], []).append(shape(r, task) is None)
    k = len(by)
    if n < min_rows or k < min_problems:
        return None
    ok, bad = shapes(rows, task)
    bound = wilson_upper(sum(sum(v) / len(v) for v in by.values()), k)
    if ok if broken_only else bound >= min_share:
        return None
    top = ", ".join(f"{x} {v}" for x, v in bad.items())
    limit = ("the generator's output is broken" if broken_only else
             f"upper 95% bound over problems {100 * bound:.1f}%, below the minimum {100 * min_share:.0f}%")
    return (f"stopped early: {ok} of the first {n} samples ({k} problems) are well-formed ({100 * ok / n:.1f}%), "
            f"{limit}; not well-formed: {top}. The texts are in partial.jsonl of this task")


def reopened(ctx, id):
    """A finished pilot task that rule 1 cut short and that is made again: a generation shard stopped by rule 1, or a
    judge task that read such a shard before it was continued. Nothing is reopened once the task that reads the rows
    (v10/pilot/choose; d-test: v10/pilot/decide) is finished."""
    parts = str(id).split("/")
    if parts[:2] != ["v10", "pilot"] or len(parts) < 4 or parts[2] not in ("gen", "judge"):
        return False
    from .grid import PAIR
    from .util import read_json
    base = ctx.runs / PAIR / "v10" / "pilot"
    key = "d-test" if parts[3] in ("d-test", "h2") else parts[3]
    if (base / ("decide" if key == "d-test" else "choose") / "COMPLETE.json").exists():
        return False

    def record(path):
        try:
            return read_json(path) or {}
        except (OSError, ValueError):
            return {}

    def cut(rec):
        return bool(rec.get("stopped_early")) and rec.get("stop_rule") != STOP_RULE
    mine = record(ctx.runs / PAIR / id / "COMPLETE.json")
    if parts[2] == "gen":
        return cut(mine)
    shards = [record(p) for p in sorted((base / "gen" / key).glob("shard*/COMPLETE.json"))]
    return any(cut(r) for r in shards) or (mine.get("stop_rule") != STOP_RULE
                                           and any(r.get("continued_after_stop") for r in shards))


def read_partial(path):
    from .resume import read_lines
    by = {}
    for r in read_lines(path):
        if "pid" in r and "j" in r:
            by[(r["pid"], r["j"])] = r
    return list(by.values())


def call_stats(path):
    """Totals of the model calls recorded next to a shard (calls.jsonl; one line per call, a repeated call once)."""
    from .resume import read_lines
    by = {}
    for r in read_lines(path):
        if "seed" in r:
            by[(r.get("mode"), r["seed"], r.get("rows"))] = r
    rows = list(by.values())
    n = sum(r["rows"] for r in rows)
    repairs = {}
    for r in rows:
        for k, v in (r.get("repairs") or {}).items():
            repairs[k] = repairs.get(k, 0) + v
    seconds = sum(r["seconds"] for r in rows)
    return {"calls": len(rows), "rows": n, "seconds": seconds, "nfe": sum(r["nfe"] for r in rows),
            "seconds_per_sample": seconds / n if n else None, "repairs": repairs}


def sample_shard(ctx, out, s, problems, *, seed_name, n, gen_seed, strict, earlier=None):
    """n samples per problem under setting s -> (rows, engine name, seconds, stored settings, stop message). strict:
    True = a reference setting (fails only on broken output), None = the pool (never stops), False = a searched
    setting (stops when it is unusable)."""
    from .measure import generate_shard, generation_time, read_rows
    from .resume import append
    cfg = ctx.cfg
    C = vcfg(cfg)
    G, tn = C["generator"], C["task"]
    max_new = int(G["max_new"])
    if s["source"] in ("x", "X"):
        rt = x_runtime(ctx)
        settings = {"kind": "ar", "batch": int(C["x"]["batch"]), "temperature": s["temperature"],
                    "top_p": s.get("top_p", 1.0)}
        engine, block, name = None, None, "hf"
    else:
        rt = nemotron(ctx)
        rt.calls = []
        settings = {"kind": "nemotron", **{k: s[k] for k in ("mode", "temperature", "rows", "block_length", "threshold")
                                           if k in s}}
        engine, name = rt.engine(settings, max_new), "nemotron"
        block = int(G["save_problems"][s["mode"]])
    gate = C["early_stop"]
    partial, calls = out / "partial.jsonl", out / "calls.jsonl"

    def report(**info):
        if getattr(rt, "calls", None):
            append(calls, rt.calls)
            rt.calls = []
        ctx.report(**info)
        message = None if strict is None else early_stop(
            read_partial(partial), tn, float(gate["min_wellformed"]), int(gate["min_rows"]), int(gate["min_problems"]),
            broken_only=strict)
        if message:
            raise EarlyStop(message)
    sampler = rt if earlier is None else Shown(rt, earlier)
    stop = None
    if not partial.exists() and (out / "samples.jsonl.gz").exists():     # a shard cut by rule 1: its rows are kept
        append(partial, list(read_rows(out / "samples.jsonl.gz")))
    saved = len(read_partial(partial))
    if saved:   # the line a monitor looks for after a restart (AGENTS.md 8.3)
        print(f"sampling continues: {saved} of {len(problems) * n} responses were saved before the restart", flush=True)
    try:
        rows, seconds = generate_shard(sampler, problems, generator=seed_name, task=tn, gen_seed=gen_seed, n=n,
                                       max_new=max_new, settings=settings, out_dir=out, report=report, block=block,
                                       engine=engine)
    except EarlyStop as error:
        if strict:
            raise
        stop = str(error)
        order = {p["id"]: k for k, p in enumerate(problems)}
        rows = sorted(read_partial(partial), key=lambda r: (order[r["pid"]], r["j"]))
        seconds = generation_time(out)[0]
    finally:
        if getattr(rt, "calls", None):
            append(calls, rt.calls)
            rt.calls = []
    return rows, name, seconds, settings, stop


def shard_done(ctx, out, rows, name, seconds, settings, stop, **extra):
    from .grid import shard_result
    from .util import read_json
    old = read_json(out / "COMPLETE.json") if (out / "COMPLETE.json").exists() else {}
    res = shard_result(rows, name, seconds, settings, int(vcfg(ctx.cfg)["generator"]["max_new"]), out, **extra)
    if name == "nemotron":
        res["decode"] = call_stats(out / "calls.jsonl")
    ok, bad = shapes(rows, vcfg(ctx.cfg)["task"])
    res.update(wellformed=ok, not_wellformed=bad, stop_rule=STOP_RULE)
    if old.get("stopped_early") or old.get("continued_after_stop"):
        res["continued_after_stop"] = old.get("continued_after_stop") or old["stopped_early"]
    if stop:
        res["stopped_early"] = stop
    return res


def strict_keys(cfg):
    return {ref_key(cfg, "a1"), ref_key(cfg, "a2"), "x"}


def chosen_setting(ctx, source):
    """The sampler setting of a pool source or of d-test, from the choice (v10/pilot/choose)."""
    from .grid import NotReady
    cfg = ctx.cfg
    c = ctx.complete("v10/pilot/choose")
    if c is None:
        raise NotReady("the v1.0 pilot choice is not written yet")
    if source in ("X", "x"):
        return setting_by_key(cfg, "x")
    if source in ("D", "d-test"):
        return setting_by_key(cfg, c["d"]["chosen"])
    return setting_by_key(cfg, f"a1-t{fnum(c['a']['temperature'])}")


def run_pilot_gen(ctx, t, out):
    p, cfg = t["params"], ctx.cfg
    P = vcfg(cfg)["pilot"]
    key = p["key"]
    if key == "d-test":
        s = chosen_setting(ctx, "d-test")
        half = "test"
    else:
        s = setting_by_key(cfg, key)
        half = s["half"]
    problems = [ctx.dataset.problem(i) for i in pilot_parts(ctx, half)[p["shard"]]]
    rows, name, seconds, settings, stop = sample_shard(ctx, out, s, problems, seed_name=f"v10:pilot:{s['key']}",
                                                      n=int(P["samples"]), gen_seed=int(P["seed"]),
                                                      strict=s["key"] in strict_keys(cfg) and key != "d-test")
    return shard_done(ctx, out, rows, name, seconds, settings, stop, key=key, setting=s["key"], source=s["source"],
                      half=half, problems=len(problems))


def run_generate(ctx, t, out):
    from .grid import PAIR
    from .measure import read_rows
    p, cfg = t["params"], ctx.cfg
    C = vcfg(cfg)
    src = p["source"]
    s = dict(chosen_setting(ctx, src))
    problems = [ctx.dataset.problem(i) for i in gen_parts(ctx, src)[p["shard"]]]
    earlier = None
    if src == "AP":
        w = int(C["generation"]["ap_window"])
        earlier = {}
        for r in read_rows(ctx.runs / PAIR / f"v10/gen/A1/shard{p['shard']:03d}" / "samples.jsonl.gz"):
            if r["j"] < w:
                earlier.setdefault(r["pid"], {})[r["j"]] = r["text"]
        earlier = {pid: [v[j] for j in sorted(v)] for pid, v in earlier.items()}
    rows, name, seconds, settings, stop = sample_shard(ctx, out, s, problems, seed_name=f"v10:{src}",
                                                      n=int(C["generation"]["samples"]), gen_seed=p["gen_seed"],
                                                      strict=None, earlier=earlier)
    if src == "AP":
        settings = {**settings, "prompt": "different from the first A1 samples", "window": int(C["generation"]["ap_window"])}
    return shard_done(ctx, out, rows, name, seconds, settings, stop, source=src, setting=s["key"],
                      problems=len(problems))


# ================================================================ stored samples
def rows_of(ctx, ids):
    from .grid import PAIR
    from .measure import read_rows
    out = []
    for tid in ids:
        out += read_rows(ctx.runs / PAIR / tid / "samples.jsonl.gz")
    return out


def pilot_rows(ctx, key, half="all"):
    """(rows, stop messages) of a pilot setting over the shards of `half` ("d-test": the chosen D on the test half)."""
    n = len(pilot_parts(ctx, "test" if key == "d-test" else setting_by_key(ctx.cfg, key)["half"]))
    ids = [f"v10/pilot/gen/{key}/shard{kk:02d}" for kk in range(n)]
    stops = [c["stopped_early"] for c in (ctx.complete(i) for i in ids) if c and c.get("stopped_early")]
    return rows_of(ctx, ids), stops


def candidates(ctx, rows, cap=None):
    """{problem: the distinct verified solutions in sample order, without texts equal to the reference}."""
    from .diversity import dedupe
    by = {}
    for r in rows:
        if r["verified"]:
            by.setdefault(r["pid"], []).append(r)
    out = {}
    for pid, v in by.items():
        texts = [r["text"] for r in sorted(v, key=lambda r: r["j"])]
        keep = [texts[i] for i in dedupe(texts, ctx.dataset.problem(pid)["solution"])]
        out[pid] = keep[:cap] if cap else keep
    return out


def solved(rows):
    return {r["pid"] for r in rows if r["verified"]}


def accuracy(rows, ids):
    from .util import mean
    ids = set(ids)
    return mean([r["correct"] for r in rows if r["pid"] in ids])


def equation_groups(texts):
    """Groups of indices with one equation set (the measure used when a judge's pair agreement is too low)."""
    from .diversity import equations
    by = {}
    for i, x in enumerate(texts):
        by.setdefault(equations(x), []).append(i)
    return sorted(by.values(), key=lambda g: g[0])


def mixed(lists, first=0):
    """(texts, sides): lists[0] first (A1), then the other lists in turn, list 1 + `first` opening."""
    texts = list(lists[0])
    sides = [0] * len(texts)
    rest = list(range(1, len(lists)))
    if rest and first:
        rest = rest[first % len(rest):] + rest[:first % len(rest)]
    for k in range(max([len(lists[i]) for i in rest], default=0)):
        for i in rest:
            if k < len(lists[i]):
                texts.append(lists[i][k])
                sides.append(i)
    return texts, sides


def new_groups(groups, sides, side):
    """Groups with a solution of `side` and none of side 0 (A1)."""
    return sum(1 for g in groups if any(sides[i] == side for i in g) and not any(sides[i] == 0 for i in g))


# ================================================================ judging
def calibration_items(ctx):
    from .util import read_json
    path = ctx.root / ctx.cfg["judge"]["calibration_file"]
    if not path.exists():
        return []
    return read_json(path)["items"][:ctx.cfg["judge"].get("calibration_limit") or None]


def pair_agreement(items, inputs, model, data):
    """Agreement of the pair judgments with the labels of the calibration file. The labels give the number of
    distinct approaches per problem, not which pairs are the same, so two parts can be checked:
      different: over the problems whose listed approaches are all distinct, the share of pairs judged different;
      same:      over the problems with fewer distinct approaches than listed, the share where the judge calls at
                 least one pair the same.
    "pair_agreement" is the mean of the two (a judge that answers one letter always gets 0.5)."""
    from .judge import norm, pair_key
    diff_ok = diff_n = same_ok = same_n = 0
    for x, inp in zip(items, inputs):
        texts = inp["texts"]
        marks = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if norm(texts[i]) == norm(texts[j]):
                    marks.append(True)
                    continue
                row = data.get(pair_key(model, inp["problem"], texts[i], texts[j]))
                if row is not None:
                    marks.append(bool(row["same"]))
        if int(x["distinct"]) >= len(texts):
            diff_n += len(marks)
            diff_ok += sum(not m for m in marks)
        else:
            same_n += 1
            same_ok += int(any(marks))
    a = diff_ok / diff_n if diff_n else None
    b = same_ok / same_n if same_n else None
    both = [v for v in (a, b) if v is not None]
    return {"different_pairs": diff_n, "different_agreement": a, "same_problems": same_n, "same_agreement": b,
            "pair_agreement": sum(both) / len(both) if both else None}


def run_calibration(ctx, t, out):
    from .grid import calibration_inputs
    from .judge import PROMPT_VERSION, Cache, cluster_problems
    from .util import write_json
    p = t["params"]
    if not calibration_items(ctx):
        return {"judge": judges(ctx.cfg)[p["judge"]], "available": False, "pair_agreement": None,
                "reason": f"{ctx.cfg['judge']['calibration_file']} not found"}
    _, items, inputs = calibration_inputs(ctx)
    judge = make_judge(ctx, p["judge"])
    model = getattr(judge, "name", judges(ctx.cfg)[p["judge"]])
    cache = Cache(out / "judgments.jsonl")
    c = cluster_problems(inputs, judge, model=model, cache=cache, report=ctx.report)
    write_json(out / "clusters.json", {"calibration": c})
    counts = [(c[x["id"]]["count"], int(x["distinct"])) for x in items]
    return {"judge": model, "prompt_version": PROMPT_VERSION, "available": True, "problems": len(items),
            "exact_count_agreement": sum(a == b for a, b in counts) / len(counts),
            **pair_agreement(items, inputs, model, cache.data), "judged_pairs": len(cache.data),
            "labels": "arXiv 2606.29985 (data/calibration/approaches.json); HARP solution pairs are not in the "
                      "repository and are not used"}


def measure_of(ctx, names=("j1", "j2")):
    """("judge" | "equations", {judge: pair agreement}): equation sets when a judge is below the minimum."""
    need = float(vcfg(ctx.cfg)["calibration"]["min_pair_agreement"])
    got = {n: (ctx.complete(f"v10/calibration/{n}") or {}).get("pair_agreement") for n in names}
    ok = all(v is not None and v >= need for v in got.values())
    return ("judge" if ok else "equations"), got


def run_pilot_judge(ctx, t, out):
    """Approach groups of the A1 samples of one temperature on the choosing half (first judge)."""
    from .judge import PROMPT_VERSION, Cache, approach_count, cluster_problems
    from .util import write_json
    p, cfg = t["params"], ctx.cfg
    first, _ = split(ctx)
    rows, _ = pilot_rows(ctx, p["key"])
    cand = candidates(ctx, rows)
    inputs = [{"id": i, "problem": ctx.dataset.problem(i)["question"], "texts": cand.get(i, [])} for i in first]
    judge = make_judge(ctx, p["judge"])
    model = getattr(judge, "name", judges(cfg)[p["judge"]])
    cache = Cache(out / "judgments.jsonl")
    c = cluster_problems(inputs, judge, model=model, cache=cache, report=ctx.report)
    write_json(out / "clusters.json", {"pilot": c})
    return {"judge": model, "prompt_version": PROMPT_VERSION, "key": p["key"], "stop_rule": STOP_RULE,
            **approach_count(c, cfg["judge"]["min_correct"]), "judged_pairs": len(cache.data)}


def h2_inputs(ctx):
    """({problem: (texts, sides)}, chosen keys) of the test-half problems where D and A2 both have two or more
    distinct verified solutions. Sides: 0 A1, 1 D, 2 A2, 3 X."""
    cfg = ctx.cfg
    P = vcfg(cfg)["pilot"]
    c = ctx.complete("v10/pilot/choose")
    t = fnum(c["a"]["temperature"])
    cap = int(P["judge_samples"])
    cand = {name: candidates(ctx, pilot_rows(ctx, key)[0], cap)
            for name, key in (("a1", f"a1-t{t}"), ("d", "d-test"), ("a2", f"a2-t{t}"), ("x", "x"))}
    _, second = split(ctx)
    need = int(cfg["judge"]["min_correct"])
    out = {}
    for k, pid in enumerate(second):
        if len(cand["d"].get(pid, [])) >= need and len(cand["a2"].get(pid, [])) >= need:
            out[pid] = mixed([cand[s].get(pid, []) for s in ("a1", "d", "a2", "x")], first=k % 2)
    return out


def run_h2_judge(ctx, t, out):
    from .judge import PROMPT_VERSION, Cache, cluster_problems
    from .util import mean, write_json
    p, cfg = t["params"], ctx.cfg
    inputs = h2_inputs(ctx)
    per, pairs, model = {}, 0, judges(cfg)[p["judge"]]
    if inputs:
        judge = make_judge(ctx, p["judge"])
        model = getattr(judge, "name", model)
        cache = Cache(out / "judgments.jsonl")
        c = cluster_problems([{"id": pid, "problem": ctx.dataset.problem(pid)["question"], "texts": texts}
                              for pid, (texts, _) in inputs.items()], judge, model=model, cache=cache,
                             report=ctx.report)
        pairs = len(cache.data)
        for pid, (texts, sides) in inputs.items():
            g = c[pid]["groups"]
            per[pid] = {"groups": len(g), "d_new": new_groups(g, sides, 1), "a2_new": new_groups(g, sides, 2),
                        "x_new": new_groups(g, sides, 3), "solutions": [sides.count(s) for s in range(4)]}
    write_json(out / "h2.json", per)
    return {"judge": model, "prompt_version": PROMPT_VERSION, "stop_rule": STOP_RULE, "problems": len(per),
            "judged_pairs": pairs,
            **{k: mean([v[k] for v in per.values()]) for k in ("d_new", "a2_new", "x_new")}}


# ================================================================ pilot choice and decision
def run_choose(ctx, t, out):
    from .diversity import distinct_equation_sets
    from .util import mean, write_json
    cfg = ctx.cfg
    P = vcfg(cfg)["pilot"]
    first, _ = split(ctx)
    ids = set(first)
    need = int(cfg["judge"]["min_correct"])
    stats, solved_by = {}, {}
    for s in pilot_settings(cfg):
        if s["source"] == "a2":
            continue
        rows, stops = pilot_rows(ctx, s["key"])
        rows = [r for r in rows if r["pid"] in ids]
        cand = candidates(ctx, rows)
        solved_by[s["key"]] = solved(rows)
        j = ctx.complete(f"v10/pilot/judge/{s['key']}") if s["source"] == "a1" else None
        ok, bad = shapes(rows, vcfg(cfg)["task"])
        stats[s["key"]] = {"source": s["source"], "samples": len(rows), "wellformed": ok / len(rows) if rows else None,
                           "not_wellformed": bad, "accuracy": accuracy(rows, ids),
                           "verified": mean([r["verified"] for r in rows]), "solved": len(solved_by[s["key"]]),
                           "approaches": (j or {}).get("approaches"),
                           "equation_sets": mean([distinct_equation_sets(v) for v in cand.values() if len(v) >= need]),
                           "unusable": stops[0] if stops else None}
    measure, agreement = measure_of(ctx, ("j1",))
    field = "approaches" if measure == "judge" else "equation_sets"
    ref = stats[ref_key(cfg)]
    floor = ref["accuracy"] - float(P["floor_points"]) / 100

    def usable(key):
        v = stats[key]
        return not v["unusable"] and v["accuracy"] is not None and v["accuracy"] >= floor - 1e-12

    a_keys = [s["key"] for s in pilot_settings(cfg) if s["source"] == "a1"]
    d_keys = [s["key"] for s in pilot_settings(cfg) if s["source"] == "d"]
    # A2 is the baseline of H1 and H2 at the chosen temperature: a temperature whose A2 stream stopped early has
    # fewer than 16 A2 samples per problem and cannot be chosen
    for k in a_keys:
        twin = pilot_rows(ctx, "a2" + k[2:])[1]
        stats[k]["a2_unusable"] = twin[0] if twin else None
        if twin and not stats[k]["unusable"]:
            stats[k]["unusable"] = "the A2 stream of this temperature " + twin[0]
    a_ok = [k for k in a_keys if usable(k) and stats[k][field] is not None]
    a = max(a_ok, key=lambda k: (stats[k][field], stats[k]["accuracy"], -a_keys.index(k))) if a_ok else ref_key(cfg)
    only = {k: len(solved_by[k] - solved_by[a]) for k in d_keys}
    for k in d_keys:
        stats[k]["only_d"] = only[k]
    d_ok = [k for k in d_keys if usable(k)]
    below = not d_ok
    pool = d_ok or [k for k in d_keys if stats[k]["accuracy"] is not None]
    if not pool:
        raise ValueError("no diffusion setting has samples: nothing to choose")
    d = max(pool, key=(lambda k: (only[k], stats[k]["accuracy"], -d_keys.index(k))) if d_ok else
            (lambda k: (stats[k]["accuracy"], only[k], -d_keys.index(k))))
    record = {"problems": len(first), "floor": floor, "reference": ref_key(cfg), "measure": measure,
              "pair_agreement": agreement,
              "a": {"chosen": a, "temperature": setting_by_key(cfg, a)["temperature"], "eligible": a_ok,
                    "by": field, "fallback": not a_ok},
              "d": {"chosen": d, "eligible": d_ok, "below_floor": below, "only_d": only[d],
                    **{k: setting_by_key(cfg, d)[k] for k in ("temperature", "block_length", "threshold")}},
              "stats": stats}
    write_json(out / "choose.json", record)
    return record


def sign_test(b, c):
    """Exact one-sided sign test on b against c discordant problems: P(Binomial(b + c, 1/2) >= b)."""
    n = b + c
    if n == 0:
        return {"n": 0, "b": 0, "c": 0, "p": None, "status": "no discordant problem"}
    return {"n": n, "b": b, "c": c, "p": sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n}


def h1_tests(ctx):
    """H1 and the recorded pairs over the test-half problems where no A1 sample is verified."""
    c = ctx.complete("v10/pilot/choose")
    t = fnum(c["a"]["temperature"])
    _, second = split(ctx)
    ids = set(second)
    by = {name: solved(pilot_rows(ctx, key)[0]) & ids
          for name, key in (("a1", f"a1-t{t}"), ("d", "d-test"), ("a2", f"a2-t{t}"), ("x", "x"))}
    unsolved = [i for i in second if i not in by["a1"]]
    out = {"problems": len(second), "a1_unsolved": len(unsolved),
           "solved": {s: len(by[s]) for s in by},
           "union": {"A1 or A2": len(by["a1"] | by["a2"]), "A1 or D": len(by["a1"] | by["d"]),
                     "A1 or X": len(by["a1"] | by["x"])}}
    for name, (x, y) in {"H1": ("d", "a2"), "X against A2": ("x", "a2"), "D against X": ("d", "x")}.items():
        b = sum(i in by[x] and i not in by[y] for i in unsolved)
        cc = sum(i in by[y] and i not in by[x] for i in unsolved)
        res = sign_test(b, cc)
        res.update({"comparison": f"{x.upper()} solves, {y.upper()} does not, against the reverse",
                    "share_x": sum(i in by[x] for i in unsolved) / len(unsolved) if unsolved else None,
                    "share_y": sum(i in by[y] for i in unsolved) / len(unsolved) if unsolved else None})
        if not unsolved:
            res["status"] = "no problem where every A1 sample is wrong"
        out[name] = res
    return out


def h2_tests(ctx, alpha):
    """H2 under each judge and under equation sets, and the recorded pairs."""
    from .grid import PAIR
    from .util import read_json
    out = {}
    for name in ("j1", "j2"):
        per = read_json(ctx.runs / PAIR / f"v10/pilot/judge/h2/{name}" / "h2.json")
        out[name] = pair_tests(per, alpha)
    per = {}
    for pid, (texts, sides) in h2_inputs(ctx).items():
        g = equation_groups(texts)
        per[pid] = {"d_new": new_groups(g, sides, 1), "a2_new": new_groups(g, sides, 2), "x_new": new_groups(g, sides, 3)}
    out["equations"] = pair_tests(per, alpha)
    return out


def pair_tests(per, alpha):
    from .v05 import problem_test
    get = lambda k: {i: v[k] for i, v in per.items()}   # noqa: E731
    out = {}
    for name, (x, y) in {"H2": ("d_new", "a2_new"), "X against A2": ("x_new", "a2_new"),
                         "D against X": ("d_new", "x_new")}.items():
        out[name] = {**problem_test(get(x), get(y), alpha), "comparison": f"{x} - {y} (groups without an A1 solution)"}
    return out


def holm_open(tests, alpha):
    """Holm over the members that have a p-value; a member without one is not supported."""
    from . import stats as S
    live = {k: v["p"] for k, v in tests.items() if v.get("p") is not None}
    adjusted = S.holm(live) if live else {}
    for k, v in tests.items():
        v["p_holm"] = adjusted.get(k)
        v["supported"] = bool(v["p_holm"] is not None and v["p_holm"] < alpha)
    return tests


def decide(ctx):
    cfg = ctx.cfg
    C = vcfg(cfg)
    alpha = float(C.get("alpha", 0.05))
    measure, agreement = measure_of(ctx)
    h1 = h1_tests(ctx)
    h2 = h2_tests(ctx, alpha)
    main = h2["j1"]["H2"] if measure == "judge" else h2["equations"]["H2"]
    family = holm_open({"H1": dict(h1["H1"]), "H2": dict(main)}, alpha)
    second = h2["j2"]["H2"].get("mean")
    if measure == "judge":
        family["H2"]["second_judge_mean"] = second
        family["H2"]["second_judge_agrees"] = bool(second is not None and second > 0)
        family["H2"]["supported"] = bool(family["H2"]["supported"] and family["H2"]["second_judge_agrees"])
    family["H2"]["measure"] = measure
    passed = bool(family["H1"]["supported"] or family["H2"]["supported"])
    choose = ctx.complete("v10/pilot/choose")
    stops = pilot_rows(ctx, "d-test")[1]
    return {"note": NOTE, "alpha": alpha, "measure": measure, "pair_agreement": agreement,
            "min_pair_agreement": float(C["calibration"]["min_pair_agreement"]),
            "chosen": {"a": choose["a"]["chosen"], "a_temperature": choose["a"]["temperature"],
                       "d": choose["d"]["chosen"], "d_below_floor": choose["d"]["below_floor"]},
            # a test-half D shard that stopped early has fewer D samples: counted as they are (against D), and said
            "d_test_stopped_early": stops,
            "tests": family, "h1": h1, "h2": h2,
            "gate": {"passed": passed, "rule": "H1 or H2 supported after Holm over the pair",
                     "negative": not passed},
            "sources": pool_sources({"gate": {"passed": passed}}),
            "conditions": [c for c in C["conditions"] if passed or c not in D_CONDITIONS]}


def run_decide(ctx, t, out):
    from .grid import PAIR
    from .util import write_json
    record = decide(ctx)
    write_json(ctx.runs / PAIR / V / "decision.json", record)
    return record


# ================================================================ E0 check
def run_check(ctx, t, out):
    from .grid import PAIR, LeaseLost, LowDisk, device_error
    from .models import ModelMissing, ModelWait
    from .nemotron import Blocked
    from .util import now, write_json
    cfg = ctx.cfg
    C = vcfg(cfg)
    tries = out / "tries"
    try:
        info = check_models(ctx, out)
    except (ModelWait, LeaseLost, LowDisk, KeyboardInterrupt):
        raise
    except Exception as error:  # noqa: BLE001 - recorded as blocked below, never left as a crash of the queue
        fatal = isinstance(error, (Blocked, ModelMissing))
        if not fatal and (device_error(error) or "out of memory" in str(error).lower()):
            raise                                   # this GPU, not the model: the queue's own retry rule
        count = (int(tries.read_text() or 0) if tries.exists() else 0) + 1
        tries.write_text(str(count))
        if not fatal and count < int(C.get("check_tries", 2)):
            raise
        record = {"blocked": True, "model": C["generator"]["model"], "tries": count,
                  "reason": f"{type(error).__name__}: {error}"[:800], "time": now(),
                  "next": "the fallback order of the design, section 3 (a person decides; each fallback needs its own "
                          "adapter): " + ", ".join(C["generator"].get("fallbacks") or []),
                  "retry": "after a fix, raise v10.check_version in configs/v10.json: the check runs again"}
        write_json(ctx.runs / PAIR / V / "blocked.json", record)
        return record
    (ctx.runs / PAIR / V / "blocked.json").unlink(missing_ok=True)
    return {"blocked": False, **info}


def check_models(ctx, out):
    """Load the generator, sample two pilot problems in both modes, make sure X can be fetched. Texts are saved."""
    import torch
    import transformers
    from .measure import sample_row
    from .nemotron import ADAPTER, Blocked
    from .util import stable_seed, write_json
    cfg = ctx.cfg
    C = vcfg(cfg)
    G, P, tn = C["generator"], C["pilot"], C["task"]
    rt = nemotron(ctx)
    rt.calls = []
    max_new = int(G["max_new"])
    problems = [ctx.dataset.problem(i) for i in pilot_ids(ctx)[:int(C.get("check_problems", 2))]]
    d = {"mode": "diffusion", "temperature": float(P["reference_temperature"]), "block_length": int(P["block_length"][-1]),
         "threshold": float(P["threshold"][0])}
    rows = {"ar": [], "diffusion": []}
    for p in problems:
        prompt = rt.prompt_ids(p)
        seeds = [stable_seed(P["seed"], "v10-check", p["id"], j) for j in range(2)]
        ctx.report(stage="sampling", done=len(rows["ar"]) + len(rows["diffusion"]), total=4 * len(problems))
        for j, o in enumerate(rt.ar(prompt, seeds, max_new=max_new, temperature=float(P["reference_temperature"]))):
            rows["ar"].append(sample_row(rt, p, j, o, tn))
        for j, seed in enumerate(seeds):
            o = rt.diffusion(prompt, seed, max_new=max_new, temperature=d["temperature"],
                             block_length=d["block_length"], threshold=d["threshold"])
            rows["diffusion"].append(sample_row(rt, p, j, o, tn))
    calls, rt.calls = rt.calls, []
    write_json(out / "check.json", {"rows": rows, "calls": calls, "diffusion_setting": d})
    for mode, part in rows.items():
        if not any(r["text"].strip() for r in part):
            raise Blocked(f"{mode} mode returned no text on {len(part)} samples (see check.json of this task)")
    x = ctx.revision(C["x"]["model"])

    def speed(mode):
        mine = [c for c in calls if c["mode"] == mode]
        n = sum(c["rows"] for c in mine)
        return {"samples": n, "seconds_per_sample": sum(c["seconds"] for c in mine) / n if n else None,
                "calls": len(mine), "nfe": sum(c["nfe"] for c in mine),
                "wellformed": sum(shape(r, tn) is None for r in rows[mode]),
                "verified": sum(r["verified"] for r in rows[mode]),
                "repairs": {k: sum((c.get("repairs") or {}).get(k, 0) for c in mine)
                            for k in sorted({k for c in mine for k in (c.get("repairs") or {})})}}
    return {"model": G["model"], "revision": (cfg.get("model_revisions") or {}).get(G["model"]), "adapter": ADAPTER,
            "transformers": transformers.__version__, "torch": torch.__version__, "problems": len(problems),
            "ar": speed("ar"), "diffusion": speed("diffusion"), "x": C["x"]["model"], "x_revision": x,
            "license": "not checked by code: a person reads the licence text (design section 3, E0 item 1)"}


# ================================================================ E2 selection
def eligible(cands, pids, sources, need):
    return [i for i in pids if all(len(cands[s].get(i, [])) >= need for s in sources)]


def pool_candidates(ctx, sources, lo=None, hi=None):
    """{source: {problem: candidates}} from the finished generation shards (positions lo..hi-1, default all)."""
    n = len(ctx.pool(vcfg(ctx.cfg)["task"])[0])
    lo, hi = (0, n) if lo is None else (lo, hi)
    return {src: candidates(ctx, rows_of(ctx, shards_over(ctx, src, lo, hi))) for src in sources}


def run_judge(ctx, t, out):
    """Joint approach groups of the A1 and D candidates of the shard's eligible problems (HI and LO)."""
    from .judge import PROMPT_VERSION, Cache, cluster_problems
    from .util import sha256_file, write_json
    p, cfg = t["params"], ctx.cfg
    S = vcfg(cfg)["selection"]
    d = ctx.complete("v10/pilot/decide")
    size = int(S["judge_shard_problems"])
    part = judge_parts(ctx)[p["shard"]]
    lo = p["shard"] * size
    cands = pool_candidates(ctx, pool_sources(d), lo, lo + len(part))
    cap = int(S["candidates"])
    inputs, sides = [], {}
    for k, pid in enumerate(eligible(cands, part, pool_sources(d), int(S["min_distinct"]))):
        texts, sides[pid] = mixed([[], cands["A1"][pid][:cap], cands["D"][pid][:cap]], first=k % 2)
        inputs.append({"id": pid, "problem": ctx.dataset.problem(pid)["question"], "texts": texts})
    clusters, pairs, model = {}, 0, judges(cfg)["j1"]
    if inputs:
        judge = make_judge(ctx, "j1")
        model = getattr(judge, "name", model)
        cache = Cache(out / "judgments.jsonl")
        clusters = cluster_problems(inputs, judge, model=model, cache=cache, report=ctx.report)
        pairs = len(cache.data)
    write_json(out / "groups.json", {x["id"]: {"texts": x["texts"], "sides": sides[x["id"]],
                                               "groups": clusters[x["id"]]["groups"]} for x in inputs})
    return {"judge": model, "prompt_version": PROMPT_VERSION, "problems": len(inputs), "judged_pairs": pairs,
            "groups_sha256": sha256_file(out / "groups.json")}


def covered(groups, chosen):
    chosen = set(chosen)
    return sum(bool(chosen & set(g)) for g in groups)


def extreme(groups, sides, per, most):
    """`per` indices of side 1 (A1) and `per` of side 2 (D) covering the most / the fewest groups; ties: the
    earliest indices in each side's own order."""
    from itertools import combinations
    a = [i for i, s in enumerate(sides) if s == 1]
    d = [i for i, s in enumerate(sides) if s == 2]
    best = None
    for x in combinations(a, per):
        for y in combinations(d, per):
            n = covered(groups, x + y)
            key = (-n if most else n, x, y)
            if best is None or key < best[0]:
                best = (key, x + y, n)
    if best is None:
        raise ValueError(f"{len(a)} A1 and {len(d)} D candidates, {per} of each needed")
    return list(best[1]), best[2]


def cycled(texts, k):
    if not texts:
        raise ValueError("no solution to repeat")
    return [texts[i % len(texts)] for i in range(k)]


def run_select(ctx, t, out):
    from collections import Counter
    from .diversity import distinct_equation_sets, norm_text
    from .grid import PAIR
    from .util import mean, read_json, sha256_file, write_json
    from .v06 import complete, source_stats
    p, cfg = t["params"], ctx.cfg
    C = vcfg(cfg)
    S = C["selection"]
    d = ctx.complete("v10/pilot/decide")
    sources = pool_sources(d)
    passed = bool(d["gate"]["passed"])
    k, per, cap = int(S["k"]), int(S["per_source"]), int(S["candidates"])
    pool, _ = ctx.pool(C["task"])
    rows = {src: rows_of(ctx, shards_over(ctx, src, 0, len(pool))) for src in sources}
    cands = {src: candidates(ctx, rows[src]) for src in sources}
    ids = eligible(cands, pool, sources, int(S["min_distinct"]))
    if not ids:
        raise ValueError("no problem has two distinct verified solutions from every source: nothing to train on")
    groups = {}
    if judged(d):
        for dep in t["deps"]:
            if dep.startswith("v10/judge/"):
                groups.update(read_json(ctx.runs / PAIR / dep / "groups.json"))
    selected, repeats, cover = {}, Counter(), {c: [] for c in ("AD", "HI", "LO")}
    differ = 0
    for pid in ids:
        a1 = cands["A1"][pid]
        base = a1[:per]
        row = {}
        for cond, src in (("AA", "A2"), ("AX", "X"), ("AP", "AP")) + ((("AD", "D"),) if passed else ()):
            row[SOURCES[cond]], r = complete(base, cands[src][pid], k - per)
            repeats[cond] += r
        if passed:
            dd = cands["D"][pid]
            row[SOURCES["DD"]] = cycled(dd[:k], k)
            repeats["DD"] += k - len({norm_text(x) for x in row[SOURCES["DD"]]})
            if pid in groups:
                texts, sides, g = groups[pid]["texts"], groups[pid]["sides"], groups[pid]["groups"]
            else:
                texts, sides = mixed([[], a1[:cap], dd[:cap]])
                g = equation_groups(texts)
            hi, n_hi = extreme(g, sides, per, True)
            lo, n_lo = extreme(g, sides, per, False)
            row[SOURCES["HI"]] = [texts[i] for i in hi]
            row[SOURCES["LO"]] = [texts[i] for i in lo]
            ad = [texts.index(x) for x in row[SOURCES["AD"]] if x in texts]
            cover["AD"].append(covered(g, ad))
            cover["HI"].append(n_hi)
            cover["LO"].append(n_lo)
            differ += n_hi > n_lo
        selected[pid] = row
    conds = [c for c in SOURCES if passed or c not in D_CONDITIONS]
    write_json(out / "selected.json", {"k": k, "intersection": ids, "selected": selected})
    solved_by = {src: solved(rows[src]) for src in sources}
    union = {"A1 or A2": len(solved_by["A1"] | solved_by["A2"]), "A1 or X": len(solved_by["A1"] | solved_by["X"]),
             "A1 or AP": len(solved_by["A1"] | solved_by["AP"])}
    if passed:
        union["A1 or D"] = len(solved_by["A1"] | solved_by["D"])
        union["D, not A1 or A2"] = len(solved_by["D"] - solved_by["A1"] - solved_by["A2"])
        union["A2, not A1 or D"] = len(solved_by["A2"] - solved_by["A1"] - solved_by["D"])
    hours, timed = {}, {}
    for src in sources:
        done = [ctx.complete(x) or {} for x in shards_over(ctx, src, 0, len(pool))]
        hours[src] = sum(c.get("generation_seconds") or 0. for c in done) / 3600
        timed[src] = sum(c.get("generation_timed_samples") or 0 for c in done)
    levels = Counter(str(ctx.dataset.problem(i).get("level")) for i in ids)
    return {"task": p["task"], "gen_seed": p["gen_seed"], "k": k, "pool": len(pool), "problems": len(ids),
            "sources": {src: {"samples": len(rows[src]), "accuracy": mean([r["correct"] for r in rows[src]]),
                              "verified": mean([r["verified"] for r in rows[src]]), "solved": len(solved_by[src]),
                              "with_min_distinct": sum(len(v) >= int(S["min_distinct"]) for v in cands[src].values()),
                              "distinct_per_problem": mean([len(cands[src].get(i, [])) for i in pool]),
                              "generation_gpu_hours_measured": hours[src], "timed_samples": timed[src]} for src in sources},
            "solved_union": union, "conditions": conds, "measure": d["measure"] if passed else None,
            "groups_from": "judge" if groups else ("equation sets" if passed else None),
            "added": source_stats(ctx, p, selected, ids, [SOURCES[c] for c in conds]),
            "equation_sets": {c: mean([distinct_equation_sets(selected[i][SOURCES[c]]) for i in ids]) for c in conds},
            "groups_covered": {c: mean(v) for c, v in cover.items()} if passed else None,
            "hi_above_lo_problems": differ if passed else None, "repeated_solutions": dict(repeats),
            "level": dict(sorted(levels.items())), "selected_sha256": sha256_file(out / "selected.json")}


# ================================================================ E4
def run_unsolved(ctx, t, out):
    """Training problems the SFT-only student of the matched condition never solves in `samples` samples, and how
    many of them have a verified solution in A1 or A2 / in A1 or D."""
    from .grid import student_runtime
    from .measure import evaluate, read_rows
    from .train import load_adapter
    from .util import write_json
    p, cfg = t["params"], ctx.cfg
    C = vcfg(cfg)
    U, E = C["unsolved"], cfg["eval"]
    pool, _ = ctx.pool(p["task"])
    ids = pool[:int(U.get("problems") or len(pool))]
    rt = student_runtime(ctx, p["student"], p["task"], p["seed"])
    done = ctx.complete(p["adapter"])
    load_adapter(done["adapter"], rt, sha256=done["adapter_sha256"])
    problems = [ctx.dataset.problem(i) for i in ids]
    evaluate(rt, problems, eval_seed=E["eval_seed"], set_name="v10-train", samples=int(U["samples"]),
             pass1_samples=E["pass1_samples"], temperature=E["temperature"], top_p=E["top_p"],
             max_new=cfg["tasks"][p["task"]]["student_length"], out_dir=out, batch_seqs=E["sample_batch"], auc_k=0,
             meta={"adapter_task": p["adapter"], "policy_hash": done["final_policy_hash"]},
             rows_name="unsolved.rows.jsonl.gz", summary_name="unsolved.json")
    right = {r["id"] for r in read_rows(out / "unsolved.rows.jsonl.gz") if r["correct"]}
    never = [i for i in ids if i not in right]
    d = ctx.complete("v10/pilot/decide")
    by = {src: solved(rows_of(ctx, shards_over(ctx, src, 0, len(pool)))) for src in pool_sources(d)
          if src in ("A1", "A2", "D")}
    have = {"A1 or A2": sum(i in by["A1"] or i in by["A2"] for i in never)}
    if "D" in by:
        have["A1 or D"] = sum(i in by["A1"] or i in by["D"] for i in never)
        have["D only (not A1, not A2)"] = sum(i in by["D"] and i not in by["A1"] and i not in by["A2"] for i in never)
    write_json(out / "unsolved.ids.json", never)
    return {"study": p["study"], "condition": p["condition"], "seed": p["seed"], "problems": len(ids),
            "samples": int(U["samples"]), "never_solved": len(never), "with_solution": have}


def run_error(ctx, t, out):
    raise RuntimeError(f"the v1.0 tasks could not be listed: {t['params']['error']} (fix the code or configs/v10.json; "
                       "the main study is not affected)")


EXECUTORS = {"v10_check": run_check, "v10_pilot_gen": run_pilot_gen, "v10_calibration": run_calibration,
             "v10_pilot_judge": run_pilot_judge, "v10_choose": run_choose, "v10_h2_judge": run_h2_judge,
             "v10_decide": run_decide, "v10_generate": run_generate, "v10_judge": run_judge,
             "v10_select": run_select, "v10_unsolved": run_unsolved, "v10_error": run_error}


# ================================================================ analysis and report
def two_sided(values, study, x, y, seeds, phase="grpo", name="pass@1"):
    """Paired difference x - y with the two-sided p and the 95% interval (recorded comparisons)."""
    from .analysis import paired
    diffs, used, missing, _ = paired(values, study, phase, name, x, y, seeds)
    out = {"comparison": f"{x} - {y}", "seeds": used, "n": len(diffs), "mean": sum(diffs) / len(diffs) if diffs else None,
           "p_two_sided": None, "ci95": None}
    if missing:
        out["status"] = "incomplete"
        out["missing_seeds"] = missing
        return out
    return {**out, **interval(diffs)}


def interval(diffs):
    from . import stats as S
    r = S.paired_t(diffs, "two-sided")
    if r.get("p") is None or not r.get("se"):
        return {"p_two_sided": None, "ci95": None, "status": r.get("status") or "fewer than 2 seeds"}
    half = S.t_ppf(0.975, r["df"]) * r["se"]
    return {"p_two_sided": r["p"], "sd": r["sd"], "t": r["t"], "ci95": [r["mean"] - half, r["mean"] + half]}


def at_update(ctx, cfg, step):
    """{(study, condition, seed): held-out pass@1 (points) of the tracking subset at `step`}."""
    out = {}
    for st, cond, seed, rid in rl_runs(cfg, ctx):
        tr = ctx.complete(f"{rid}/track")
        for snap in (tr or {}).get("snapshots", []):
            if snap["step"] == step:
                out[(st["name"], cond, seed)] = 100 * snap["pass@1"]
    return out


def all_wrong(ctx, cfg):
    """{study: {condition: {last update of the window: share of training groups with no correct response, mean over
    the runs that reached it}}} from run/updates.jsonl (training-batch rewards; not a held-out value)."""
    from .grid import PAIR
    from .util import mean, read_jsonl
    g, every = int(cfg["grpo"]["group"]), int(cfg["track"]["every"])
    out = {}
    for st, cond, seed, rid in rl_runs(cfg, ctx):
        path = ctx.runs / PAIR / rid / "run" / "updates.jsonl"
        if not path.exists():
            continue
        rows = read_jsonl(path)
        for s in range(0, len(rows) - len(rows) % every, every):
            shares = []
            for r in rows[s:s + every]:
                groups = [r["rewards"][k:k + g] for k in range(0, len(r["rewards"]), g)]
                shares.append(sum(not any(x) for x in groups) / len(groups))
            out.setdefault(st["name"], {}).setdefault(cond, {}).setdefault(s + every, []).append(mean(shares))
    return {st: {c: {str(u): {"share": mean(v), "runs": len(v)} for u, v in sorted(w.items())}
                 for c, w in conds.items()} for st, conds in out.items()}


BANDS = (("levels 1-2", (1, 2)), ("level 3", (3,)), ("levels 4-5", (4, 5)))


def by_level(ctx, cfg, study):
    """{condition: {band: mean pass@1 (points) after GRPO over the finished seeds}} on the evaluation set."""
    from .grid import PAIR
    from .measure import read_rows
    from .util import mean
    tn = vcfg(cfg)["task"]
    level = {}
    for r in ctx.dataset.eval_set(cfg["tasks"][tn]["eval_set"], cfg["eval"].get("limit")):
        digits = "".join(ch for ch in str(r.get("level") or "") if ch.isdigit())
        level[r["id"]] = int(digits) if digits else None
    out = {}
    for st, cond, seed, rid in rl_runs(cfg, ctx):
        path = ctx.runs / PAIR / f"{rid}/eval" / "eval.rows.jsonl.gz"
        if st["name"] != study or ctx.complete(f"{rid}/eval") is None or not path.exists():
            continue
        hits = {}
        for r in read_rows(path):
            hits.setdefault(level.get(r["id"]), []).append(r["correct"])
        for band, members in BANDS:
            vals = [x for lv in members for x in hits.get(lv, [])]
            if vals:
                out.setdefault(cond, {}).setdefault(band, []).append(100 * mean(vals))
    return {c: {b: {"pass@1": mean(v), "seeds": len(v)} for b, v in bands.items()} for c, bands in out.items()}


def analysis(ctx, values, alpha=0.05):
    from .analysis import holm_family, seed_row, supported, test
    cfg = ctx.cfg
    if not enabled(cfg):
        return None
    C = vcfg(cfg)
    alpha = float(C.get("alpha", alpha))
    res = {"note": NOTE, "check": ctx.complete(check_id(cfg)), "choose": ctx.complete("v10/pilot/choose"),
           "decision": ctx.complete("v10/pilot/decide"), "selection": ctx.complete("v10/select"),
           "calibration": {n: ctx.complete(f"v10/calibration/{n}") for n in judges(cfg)},
           "unsolved": ctx.complete("v10/unsolved"), "updates": int(C["updates"]), "record_at": int(C["record_at"]),
           "every": int(cfg["track"]["every"])}
    d = res["decision"]
    if d is None or (res["check"] or {}).get("blocked"):
        return res
    st = studies(cfg, ctx)[0]
    name = st["name"]
    full = {c: condition_seeds(st, c, d) for c in st["conditions"]}

    def common(x, y):
        return [s for s in full.get(x, []) if s in full.get(y, [])]
    if d["gate"]["passed"]:
        res["tests"] = holm_family(values, name, {"H3": ("grpo", "pass@1", "AD", "AA"),
                                                  "H4": ("grpo", "pass@1", "HI", "LO")}, common("AD", "AA"), alpha)
    else:
        res["tests"] = None
    rec, two = {}, {}
    pairs = [("AD", "AX"), ("AD", "AP"), ("AD", REPEAT), ("DD", "AA"), ("AA", REPEAT), ("AX", "AA"), ("AP", "AA")]
    for x, y in pairs:
        if not common(x, y):
            continue
        if (x, y) in (("AD", "AX"), ("AD", "AP")):
            two[f"{x} - {y}"] = two_sided(values, name, x, y, common(x, y))
        else:
            r = test(values, name, "grpo", "pass@1", x, y, seeds=common(x, y))
            r["supported"] = supported(r, alpha)
            rec[f"pass@1 GRPO {x} > {y}"] = r
    for x, y in (("AD", "AA"), ("HI", "LO")):
        if common(x, y):
            for phase, m in (("sft", "pass@1"), ("grpo", "pass@16"), ("grpo", "auc")):
                r = test(values, name, phase, m, x, y, seeds=common(x, y))
                r["supported"] = supported(r, alpha)
                rec[f"{m} {phase.upper()} {x} > {y}"] = r
    res["recorded"], res["two_sided"] = rec, two
    held = at_update(ctx, cfg, int(C["record_at"]))
    early = {}
    for x, y in [("AD", "AA"), ("HI", "LO")] + pairs:
        seeds = common(x, y)
        if not seeds:
            continue
        diffs = [held[(name, x, s)] - held[(name, y, s)] for s in seeds if (name, x, s) in held and (name, y, s) in held]
        row = {"comparison": f"{x} - {y}", "n": len(diffs), "seeds_registered": len(seeds),
               "mean": sum(diffs) / len(diffs) if diffs else None}
        early[f"{x} - {y}"] = {**row, **(interval(diffs) if len(diffs) == len(seeds) else {"status": "incomplete"})}
    res["at_record_update"] = early
    res["all_wrong_groups"] = all_wrong(ctx, cfg)
    res["by_level"] = by_level(ctx, cfg, name)
    table = {}
    for (s_, phase, cond, seed), c in values.items():
        if s_ == name:
            table.setdefault(f"{phase} {cond}", {})[str(seed)] = seed_row(c)
    res["per_seed"] = table
    reps = {}
    for rep in studies(cfg, ctx)[1:]:
        seeds = rep["seeds"]
        tests = {}
        for x, y in (("AD", "AA"), ("AD", REPEAT), ("AA", REPEAT)):
            if x in rep["conditions"] and y in rep["conditions"] and condition_seeds(rep, x, d) and condition_seeds(rep, y, d):
                r = test(values, rep["name"], "grpo", "pass@1", x, y, seeds=seeds)
                r["supported"] = supported(r, alpha)
                tests[f"pass@1 GRPO {x} > {y}"] = r
        reps[rep["name"]] = {"student": rep["student"], "tests": tests}
    res["replication"] = reps
    return res


def status_lines(runs):
    """Lines for the status screen: a blocked generator and the outcome of the gate (read from the two files)."""
    from pathlib import Path
    from .grid import PAIR
    from .util import read_json
    out = []
    base = Path(runs) / PAIR / V
    try:
        if (base / "blocked.json").exists():
            b = read_json(base / "blocked.json")
            out.append(f"v1.0 blocked: {b.get('model')} cannot be used ({str(b.get('reason'))[:160]}); its tasks left "
                       "the queue, everything else goes on")
        if (base / "decision.json").exists():
            d = read_json(base / "decision.json")
            if not d["gate"]["passed"]:
                out.append("v1.0 gate not passed (H1 and H2 not supported): no diffusion-mode generation, no AD, HI, "
                           "LO, DD runs; recorded as negative")
    except (OSError, ValueError, KeyError):
        pass
    return out


def text(r):
    from .analysis import fmt, test_line
    from .util import mean
    from .v05 import fmt_test
    lines = [TITLE]
    if r is None:
        return lines + ["  disabled (v10.enabled false)"]
    c = r.get("check")
    if c is None:
        return lines + ["  not started (v10/check has not run)"]
    if c.get("blocked"):
        return lines + [f"  BLOCKED: {c.get('model')} cannot be used: {c.get('reason')}",
                        f"  next: {c.get('next')}", f"  {c.get('retry')}"]
    lines.append(f"  E0 check: {c['model']} at {str(c.get('revision'))[:12]}, transformers {c['transformers']}, torch "
                 f"{c['torch']}; licence: {c['license']}")
    for mode in ("ar", "diffusion"):
        v = c[mode]
        lines.append(f"    {mode:<10} {v['samples']} samples  {fmt(v['seconds_per_sample'])} s per sample  model calls "
                     f"{v['calls']}  well-formed {v['wellformed']}  verified {v['verified']}  repairs {v['repairs'] or '-'}")
    for n, cal in (r.get("calibration") or {}).items():
        if cal is None:
            lines.append(f"  judge calibration {n}: not finished yet")
        elif not cal.get("available"):
            lines.append(f"  judge calibration {n} ({cal['judge']}): not available ({cal.get('reason')})")
        else:
            lines.append(f"  judge calibration {n} ({cal['judge']}): pair agreement {fmt(cal['pair_agreement'], 3)} "
                         f"(different {fmt(cal['different_agreement'], 3)} over {cal['different_pairs']} pairs, same "
                         f"{fmt(cal['same_agreement'], 3)} over {cal['same_problems']} problems), exact count "
                         f"{fmt(cal['exact_count_agreement'], 3)}")
    ch = r.get("choose")
    lines.append("  -- E1 pilot")
    if ch is None:
        return lines + ["  choice not finished yet (v10/pilot/choose)"]
    lines.append(f"  choosing half {ch['problems']} problems; accuracy floor {fmt(100 * ch['floor'])}; A by {ch['a']['by']}"
                 f" -> {ch['a']['chosen']}{' (fallback: no setting above the floor)' if ch['a']['fallback'] else ''}; D "
                 f"-> {ch['d']['chosen']} ({ch['d']['only_d']} problems only D solves)"
                 f"{' BELOW THE FLOOR (no setting above it)' if ch['d']['below_floor'] else ''}")
    for key, v in ch["stats"].items():
        lines.append(f"    {key:<20} accuracy {fmt(100 * v['accuracy']) if v['accuracy'] is not None else '-':>6}  solved "
                     f"{v['solved']:>4}  approaches {fmt(v.get('approaches')):>5}  equation sets "
                     f"{fmt(v.get('equation_sets')):>5}  only D {v.get('only_d', '-')}"
                     + (f"  well-formed {100 * v['wellformed']:.1f}%" if v.get("wellformed") is not None else "")
                     + (" (" + ", ".join(f"{k} {n}" for k, n in v["not_wellformed"].items()) + ")"
                        if v.get("not_wellformed") else "")
                     + (f"  UNUSABLE: {v['unusable'][:90]}" if v.get("unusable") else ""))
    d = r.get("decision")
    if d is None:
        return lines + ["  decision not finished yet (v10/pilot/decide)"]
    h1 = d["h1"]
    lines.append(f"  test half {h1['problems']} problems; no A1 sample verified on {h1['a1_unsolved']}; solved "
                 + ", ".join(f"{k.upper()} {v}" for k, v in h1["solved"].items()) + "; "
                 + ", ".join(f"{k} {v}" for k, v in h1["union"].items()))
    t1 = d["tests"]["H1"]
    lines.append(f"  H1  D solves, A2 does not {t1.get('b')} against the reverse {t1.get('c')} (shares "
                 f"{fmt(t1.get('share_x'), 3)} and {fmt(t1.get('share_y'), 3)})  p {fmt(t1.get('p'), 4)}  p_holm "
                 f"{fmt(t1.get('p_holm'), 4)} -> {'supported' if t1['supported'] else 'not supported'}"
                 + (f" ({t1['status']})" if t1.get("status") else ""))
    t2 = d["tests"]["H2"]
    lines.append(fmt_test("H2", {**t2, "supported": t2["supported"]}))
    lines.append(f"      measure: {d['measure']} (pair agreement " + ", ".join(
        f"{k} {fmt(v, 3)}" for k, v in d["pair_agreement"].items()) + f", minimum {fmt(d['min_pair_agreement'])})"
        + (f"; second judge mean {fmt(t2.get('second_judge_mean'))}" if d["measure"] == "judge" else
           "; a judge is below the minimum: groups are equation sets"))
    lines.append("  recorded (no decision):")
    for name in ("X against A2", "D against X"):
        v = h1[name]
        lines.append(f"    solved, {name}: {v.get('b')} against {v.get('c')}  p {fmt(v.get('p'), 4)}")
    for src in ("j1", "j2", "equations"):
        for name, v in d["h2"][src].items():
            lines.append(fmt_test(f"  {src} {name}", {k: x for k, x in v.items() if k != "supported"}))
    if d.get("d_test_stopped_early"):
        lines.append(f"  NOTE: {len(d['d_test_stopped_early'])} test-half D shard(s) stopped early (fewer D samples, counted "
                     f"as they are): {d['d_test_stopped_early'][0][:120]}")
    g = d["gate"]
    lines.append(f"  gate: {'passed' if g['passed'] else 'NOT passed (negative result recorded)'}; pool sources "
                 f"{', '.join(d['sources'])}; conditions {', '.join(d['conditions'])}")
    s = r.get("selection")
    lines.append("  -- E2 pool generation and selection")
    if s is None:
        lines.append("  selection not finished yet (v10/select)")
    else:
        lines.append(f"  pool {s['pool']}; problems with two distinct verified solutions from every source {s['problems']}"
                     f"; groups from {s['groups_from'] or '-'}; levels {s['level']}")
        for src, v in s["sources"].items():
            lines.append(f"    {src:<3} accuracy {fmt(100 * v['accuracy'])}  solved {v['solved']}  with two distinct "
                         f"{v['with_min_distinct']}  distinct per problem {fmt(v['distinct_per_problem'])}  measured "
                         f"GPU-h {fmt(v['generation_gpu_hours_measured'])}"
                         + (f" (covers {v['timed_samples']} of {v['samples']} samples: the others were saved before the "
                            "time was kept across restarts)" if v.get("timed_samples", v["samples"]) < v["samples"] else ""))
        lines.append("    solved by the union: " + ", ".join(f"{k} {v}" for k, v in s["solved_union"].items()))
        if s.get("groups_covered"):
            lines.append("    groups covered by the four added solutions: "
                         + ", ".join(f"{k} {fmt(v)}" for k, v in s["groups_covered"].items())
                         + f"; HI above LO on {s['hi_above_lo_problems']} problems")
        lines.append("    equation sets of the four added: " + ", ".join(f"{k} {fmt(v)}" for k, v in s["equation_sets"].items())
                     + f"; repeated solutions {s['repeated_solutions'] or '-'}")
    lines.append(f"  -- E3 students: pass@1 after {r['updates']} GRPO updates")
    if r.get("tests"):
        lines.append(test_line("H3 pass@1 GRPO AD-AA", r["tests"]["H3"]))
        lines.append(test_line("H4 pass@1 GRPO HI-LO", r["tests"]["H4"]))
    elif "tests" in r:
        lines.append("  H3, H4: not tested (the gate did not pass: no AD, HI, LO runs)")
    for k, v in (r.get("two_sided") or {}).items():
        ci = v.get("ci95")
        lines.append(f"  recorded {k}: n {v['n']}  mean {fmt(v['mean'])}  two-sided p {fmt(v.get('p_two_sided'), 4)}  95% "
                     f"interval {'[' + fmt(ci[0]) + ', ' + fmt(ci[1]) + ']' if ci else '-'}"
                     + (f"  ({v['status']})" if v.get("status") else ""))
    if r.get("recorded"):
        lines.append("  recorded (unadjusted):")
        for k, v in r["recorded"].items():
            lines.append(test_line(k, v))
    if r.get("at_record_update"):
        lines.append(f"  recorded at {r['record_at']} updates (held-out tracking subset, pass@1 points, two-sided):")
        for k, v in r["at_record_update"].items():
            ci = v.get("ci95")
            lines.append(f"    {k:<8} n {v['n']} of {v['seeds_registered']}  mean {fmt(v['mean'])}  p "
                         f"{fmt(v.get('p_two_sided'), 4)}  95% interval "
                         f"{'[' + fmt(ci[0]) + ', ' + fmt(ci[1]) + ']' if ci else '-'}"
                         + (f"  ({v['status']})" if v.get("status") else ""))
    lines.append("  -- E4 problems the student cannot solve (recorded)")
    u = r.get("unsolved")
    if u is None:
        lines.append("  not finished yet (v10/unsolved)")
    else:
        lines.append(f"  SFT-only {u['condition']} student (seed {u['seed']}): {u['never_solved']} of {u['problems']} "
                     f"training problems without a correct response in {u['samples']} samples; of these with a verified "
                     "solution: " + ", ".join(f"{k} {v}" for k, v in u["with_solution"].items()))
    for st, conds in (r.get("all_wrong_groups") or {}).items():
        lines.append(f"  share of training groups with no correct response per window of {r.get('every')} updates "
                     f"({st}; training batches, not held-out):")
        for cond, w in conds.items():
            keys = [k for k in w if int(k) % 100 == 0 or k == list(w)[-1] or k == list(w)[0]]
            lines.append(f"    {cond:<3} " + "  ".join(f"u{k} {fmt(w[k]['share'], 3)}" for k in keys)
                         + f"  (runs {max(v['runs'] for v in w.values())})")
    if r.get("by_level"):
        lines.append("  pass@1 after GRPO by level of the evaluation problems (mean over the finished seeds):")
        for cond, bands in r["by_level"].items():
            lines.append(f"    {cond:<3} " + "  ".join(f"{b} {fmt(v['pass@1'])} (n {v['seeds']})" for b, v in bands.items()))
    for name, rep in (r.get("replication") or {}).items():
        lines.append(f"  -- E5 {name} ({rep['student']}; recorded, outside the primary family)")
        for k, v in rep["tests"].items():
            lines.append(test_line(k, v))
    for key in sorted(r.get("per_seed") or {}):
        vals = [v["pass@1"] for v in r["per_seed"][key].values() if v["pass@1"] is not None]
        lines.append(f"    {key:<10} seeds {len(vals)}  mean pass@1 {fmt(mean(vals))}")
    return lines
