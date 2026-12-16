"""sft-diffusion-v0.5: controls and baselines the comparison of perturbed Dream decoding with AR sampling still
lacked (registered 2026-12-16 before any v0.5 run; docs/DESIGN-v0.5-additions-2026-12-16.md, configs/prereg.json
"v05", configs/v05.json). Nothing of the main study, the Planned Diffusion follow-up, v0.3 or v0.4 changes: every one
of their tasks keeps its id, dependencies, parameters and estimate, and configs/main.json is untouched (the v0.5
settings live in configs/v05.json, which grid.load_config reads right after it). The v0.5 tasks have ids under v05/
and are the last of the queue.

Part X, cross-generator novelty (block v05-cross, judge only, stored outputs). Does Dream produce approaches that the
AR sampler does not produce for the same problem? One task, v05/cross/judge, reads the stored generation shards and
the stored selection of the MATH pool. Problems outside the pilot's 200 (the settings were chosen on those).
  samples   cross.problems pool problems with >= 2 verified solutions from every compared source in the first 16
            samples; from each source the first m verified solutions, m = min over the two sources, at most
            cross.samples (the same number from both, so a more accurate source cannot show more approaches for
            that reason).
  selected  cross.problems problems of the main intersection; the k selected solutions of each source (the SFT data).
The two sets of a problem are judged as one set (every pair once, the main judge and grouping rule; the sources
alternate in the list and the source that opens it alternates by problem). A group with solutions of one source only
is an approach the other source did not produce. H11a (samples) and H11b (selected): per problem, the number of
Dream-only groups minus the number of AR'-only groups is > 0 (one-sided paired t over problems, Holm over the two).
The same against plain AR is recorded.

Part P, decoding or weights at the generator level (block v05-pilot). The main pilot's problems, samples, generators
and judge. New settings:
  dream-l2r-t<T>       the fine-tuned Dream decoded left to right (LeftToRight below): the same weights as every
                       Dream setting, the order of an AR model. T in the pilot's three token temperatures.
  ar-rationale-t<T>    the fine-tuned AR generator told the final answer (RATIONALE_INSTRUCTION): answer-conditioned
                       rationalization (STaR, arXiv 2203.14465; the baseline of arXiv 2605.08472), the AR counterpart
                       of Dream's answer-conditioned infilling.
  ar-approach-t<T>     the base AR model (adapter off) lists ar_approach.approaches approaches to the problem with
                       probabilities (PLAN_INSTRUCTION; verbalized sampling applied to approaches, arXiv 2609.31571);
                       sample j is then written by the fine-tuned generator with approach j mod n as its instruction
                       (the strategy line of v0.4, the approach taken from the model's own list instead of the fixed
                       list of eight).
v05/pilot/decide uses the split of v0.4 (selection half, test half) and the rule and floor of pilot.choose on the
selection half.
  H12a  any-order Dream choice (main pilot's 21 settings) > left-to-right Dream choice (3 settings)
  H12b  any-order Dream choice > the unperturbed Dream setting (plain_key: confidence order, order temperature 0,
        lowest token temperature); not tested when the rule chooses that setting itself
        (approach count per problem on the test half, problems where both have >= 2 verified solutions; one-sided
        paired t over problems; Holm over the pair)
  H13   Dream choice > AR choice when the AR family also holds the four new AR settings (and, when v0.4 is enabled,
        the families of v0.4): the frontier test of H9 with a stronger AR family
Recorded: left-to-right Dream minus AR at the same temperature and standard prompt, on all pilot problems (weights
with the order held fixed; two-sided).

Part O, the OLMo student on MATH (block v05-olmo). Study rep-olmo-math: the main study's MATH selection and data,
conditions A, B, C', D, five seeds, 200 updates, snapshots and held-out tracking every 25 updates. The tests are those
of the other replications (H1-H4 outside the primary family).

Part S, student-level controls (blocks v05-generate, v05-students), listed only when v05/pilot/decide is complete and
the trigger holds: H2 of the primary study is supported after Holm (stage.trigger "h2"; a control of a difference
that was not found is not run). Problems: the main intersection, at most stage.problems of it by a seeded draw. New
sources over those problems, 16 samples each: plain-dream (plain_key; left out when the main study already uses it),
rationale-ar and approach-ar (the setting of each kind chosen by the rule on the selection half). The intersection
over the main sources and the new ones and the main selection rule give study primary-control: B, C', B_U
(plain-dream), S_R (rationale-ar), S_V (approach-ar), the primary seeds, C', B_U, S_R, S_V matched in updates to B.
  H14   pass@1 after GRPO, B > B_U (what the perturbation adds with the weights held fixed)
  H15a  B > S_R, H15b  B > S_V (Holm over the pair)
Recorded: B_U against C', B against C' on these problems, AUC and approach counts.

Part W, power (analysis only): for every seed-level test of pass@1 after GRPO that has a standard deviation, the
minimum detectable effect and the number of seeds a list of effect sizes would need (power 0.8, the test's alpha).
"""
from __future__ import annotations

from contextlib import contextmanager
import re

from .pilot import fmt_num

V = "v05"
PLAIN_SOURCE, RATIONALE_SOURCE, APPROACH_SOURCE = "plain-dream", "rationale-ar", "approach-ar"
STAGE_CONDITION = {PLAIN_SOURCE: "B_U", RATIONALE_SOURCE: "S_R", APPROACH_SOURCE: "S_V"}
NOTE = "registered 2026-12-16 before any v0.5 run"

# Prompt texts of v0.5 (fixed before any v0.5 run; prompts.py is registered with v0.4 and is not changed)
RATIONALE_INSTRUCTION = ("The final answer to this problem is {answer}. Write the step-by-step solution that arrives "
                         "at this answer. Do not say that the answer was given.")
PLAN_INSTRUCTION = ("List {n} different approaches to solving this problem (different strategies or key ideas, not "
                    "different wording). Write one line per approach in the form \"<number>. <the approach in one "
                    "sentence> (probability: <a number between 0 and 1>)\", where the probability is how likely you "
                    "would be to use that approach. Do not solve the problem.")
PLAN_LINE = re.compile(r"^\s*(?:\d+\s*[.):]|[-*])\s*(.+?)\s*$")
PROBABILITY_TAIL = re.compile(r"\s*[\(\[]?\s*probability\s*[:=]?\s*[0-9.]+\s*%?\s*[\)\]]?\s*\.?\s*$", re.I)


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled"))


# ---------------------------------------------------------------- prompts
def rationale_messages(problem, task):
    from .prompts import INSTRUCTIONS
    return [{"role": "user", "content": f"{problem['question']}\n\n{INSTRUCTIONS[task]}\n"
                                        + RATIONALE_INSTRUCTION.format(answer=problem["gold"])}]


def plan_messages(problem, n):
    return [{"role": "user", "content": f"{problem['question']}\n\n" + PLAN_INSTRUCTION.format(n=n)}]


def parse_plan(text, n):
    """The approaches of a plan text: its numbered or bulleted lines without the number and the probability, at most
    n, no repeats, each cut to 300 characters."""
    out = []
    for line in str(text).splitlines():
        m = PLAN_LINE.match(line)
        if not m:
            continue
        s = " ".join(PROBABILITY_TAIL.sub("", m.group(1)).strip().strip("*").split())[:300]
        if len(s) >= 8 and s.lower() not in {x.lower() for x in out}:
            out.append(s)
        if len(out) == n:
            break
    return out


def all_prompts():
    example = {"question": "<question>", "gold": "<gold>"}
    from .prompts import INSTRUCTIONS, generator_messages
    return {"rationale": {t: rationale_messages(example, t) for t in INSTRUCTIONS}, "plan": plan_messages(example, 8),
            "approach": {t: generator_messages(example, t, strategy="<approach j mod n of the plan>")
                         for t in INSTRUCTIONS}}


# ---------------------------------------------------------------- samplers (wrappers around a loaded generator)
class Proxy:
    """A generator runtime with one method replaced; everything else is the runtime's own."""

    def __init__(self, rt):
        object.__setattr__(self, "_rt", rt)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_rt"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_rt"), name, value)


class RationalePrompt(Proxy):
    """Every prompt states the gold answer (answer-conditioned rationalization)."""

    def prompt_ids(self, problem, earlier=None, strategy=None):
        return self._rt.chat_ids(rationale_messages(problem, self._rt.task))


class ApproachPrompt(Proxy):
    """Sample j of a problem gets approach j mod n of the problem's own plan. measure.generate_shard asks for
    prompts.STRATEGIES[j mod 8] (its strategy mode); the position in that list gives j mod 8. A problem without a
    usable plan (fewer than 2 approaches) gets the plain prompt."""

    def __init__(self, rt, plans):
        super().__init__(rt)
        object.__setattr__(self, "_plans", plans)

    def prompt_ids(self, problem, earlier=None, strategy=None):
        from .prompts import STRATEGIES
        approaches = object.__getattribute__(self, "_plans").get(problem["id"]) or []
        if strategy is None or len(approaches) < 2:
            return self._rt.prompt_ids(problem)
        return self._rt.prompt_ids(problem, strategy=approaches[STRATEGIES.index(strategy) % len(approaches)])


def plan_approaches(ctx, rt, problems, out, *, task, seed_name, gen_seed, report=None):
    """{problem id: [approaches]} of a shard, from one plan call per problem by the base model (adapter off, so the
    fine-tune on solutions does not turn the list into a solution); written to approaches.json before any sample is
    drawn and read again by a restarted task."""
    from .runtime import no_adapter
    from .util import read_json, stable_seed, write_json
    A = vcfg(ctx.cfg)["ar_approach"]
    path = out / "approaches.json"
    done = read_json(path) if path.exists() else {}
    todo = [p for p in problems if p["id"] not in done]
    if todo:
        prompts = [rt.chat_ids(plan_messages(p, int(A["approaches"]))) for p in todo]
        seeds = [stable_seed(gen_seed, seed_name, task, p["id"], "plan") for p in todo]
        with no_adapter(rt):
            outs = rt.sample(prompts, seeds, max_new=int(A["plan_max_new"]), temperature=float(A["plan_temperature"]),
                             top_p=1.0, batch_seqs=int(ctx.cfg["generators"]["ar"].get("batch", 32)))
        for p, o in zip(todo, outs):
            text = rt.decode(o["response_ids"])
            done[p["id"]] = {"text": text, "approaches": parse_plan(text, int(A["approaches"]))}
        write_json(path, done)
    return {p["id"]: done[p["id"]]["approaches"] for p in problems}


@contextmanager
def left_to_right(model, mask_id, *, temperature, top_p, limit=2):
    """Dream decoded left to right through its two public hooks (generation_logits_hook_func before a step's draw,
    generation_tokens_hook_func after its commit); Dream's sampler, its step schedule and its number of committed
    positions per step are unchanged. After each step the positions Dream committed are masked again and the same
    number of leftmost masked positions is committed instead, each with a token drawn from that step's logits at
    that position by the sampler Dream itself uses here (dream_compat.float64_sample_tokens: float64, the setting's
    temperature and top-p; the mask token's logit is -inf, so the count of committed positions is exact). With
    steps = length Dream commits one position per step (none at the first step, two at
    the last), so every token but the last two is drawn given all tokens to its left, as in an AR model. More than
    `limit` positions in one step is an error, not a silently parallel decode. Yields a dict with the positions
    committed per step ("steps")."""
    import torch
    from .dream_compat import float64_sample_tokens
    state = {"before": None, "first": None, "steps": [], "calls": 0}
    original = model.diffusion_generate
    own = "diffusion_generate" in vars(model)

    def logits_hook(step, x, logits):
        state["before"] = (x == mask_id)
        if state["first"] is None:
            state["first"] = int(state["before"].sum(1)[0])
        logits[..., mask_id] = float("-inf")          # no draw of this step, Dream's or ours, is the mask token
        return logits

    def tokens_hook(step, x, logits):
        if step is None:
            return x
        before = state["before"]
        committed = before & (x != mask_id)
        n = committed.sum(1)
        if bool((n != n[0]).any()):
            raise RuntimeError(f"left-to-right decoding: rows committed different numbers of positions {n.tolist()}")
        n = int(n[0])
        if n > limit:
            raise RuntimeError(f"left-to-right decoding: {n} positions committed in step {step} (limit {limit}); "
                               "use at least as many steps as the generation length")
        state["steps"].append(n)
        if n == 0:
            return x
        x = torch.where(committed, torch.full_like(x, mask_id), x)
        rank = before.long().cumsum(1) - 1
        take = before & (rank < n)                    # the n leftmost masked positions of every row
        _, tokens = float64_sample_tokens(logits[take], temperature=float(temperature), top_p=top_p)
        x[take] = tokens.to(x.dtype)
        return x

    def generate(inputs, **kwargs):
        if "generation_logits_hook_func" in kwargs or "generation_tokens_hook_func" in kwargs:
            raise ValueError("left-to-right decoding cannot be combined with an early phase or infilling")
        state.update(before=None, first=None, steps=[])
        result = original(inputs, generation_logits_hook_func=logits_hook, generation_tokens_hook_func=tokens_hook,
                          **kwargs)
        if state["first"] is None or sum(state["steps"]) != state["first"]:
            raise RuntimeError(f"left-to-right decoding: the sampler committed {sum(state['steps'])} of "
                               f"{state['first']} positions through the per-step hook (a sampler that does not call "
                               "generation_tokens_hook_func after every step cannot be decoded left to right here)")
        state["calls"] += 1
        return result
    model.diffusion_generate = generate
    try:
        yield state
    finally:
        if own:
            model.diffusion_generate = original
        else:
            del model.diffusion_generate          # back to the class's method


class LeftToRight(Proxy):
    """The Dream runtime with its sampler's order replaced (left_to_right)."""

    def __init__(self, rt, limit=2):
        super().__init__(rt)
        object.__setattr__(self, "_limit", int(limit))

    def sample(self, prompts, seeds, *, max_new, steps, temperature, top_p, alg=None, alg_temp=None, batch_seqs=32,
               suffixes=None, **early):
        if suffixes is not None or any(v for v in early.values()):
            raise ValueError("left-to-right decoding takes no infilling suffix and no early phase")
        rt = self._rt
        with left_to_right(rt.model, rt.mask_id, temperature=temperature, top_p=top_p,
                           limit=object.__getattribute__(self, "_limit")):
            return rt.sample(prompts, seeds, max_new=max_new, steps=steps, temperature=temperature, top_p=top_p,
                             alg="maskgit_plus", alg_temp=0.0, batch_seqs=batch_seqs)


# ---------------------------------------------------------------- settings
def settings(cfg):
    """Ordered v0.5 pilot settings."""
    C = vcfg(cfg)
    out = []
    for t in C["l2r"]["temperature"]:
        out.append({"key": f"dream-l2r-t{fmt_num(t)}", "generator": "diffusion", "alg": "maskgit_plus", "alg_temp": 0.0,
                    "temperature": float(t), "top_p": C["l2r"]["top_p"], "order": "left-to-right"})
    for kind in ("rationale", "approach"):
        A = C[f"ar_{kind}"]
        for t in A["temperature"]:
            out.append({"key": f"ar-{kind}-t{fmt_num(t)}", "generator": "ar", "temperature": float(t),
                        "top_p": A["top_p"], "prompt": kind})
    return out


def is_v05_key(key):
    return key.startswith(("dream-l2r-", "ar-rationale-", "ar-approach-"))


def setting_by_key(cfg, key):
    """Sampler settings of a v0.5 key or of a main pilot key."""
    from . import pilot
    if not is_v05_key(key):
        return dict(pilot.setting_by_key(cfg, key))
    for s in settings(cfg):
        if s["key"] == key:
            return dict(s)
    raise KeyError(key)


def prefix_of(cfg, key):
    from . import v04
    return "v05/pilot" if is_v05_key(key) else "v04/pilot" if v04.is_v04_key(key) else "pilot"


def families(cfg):
    """Setting keys by role. any_order / l2r / plain: H12; dream / ar: H13 (with v0.4's settings when it is enabled);
    rationale / approach: the candidates of the two new AR sources."""
    from . import pilot, v04
    main = pilot.settings(cfg)
    mine = settings(cfg)
    any_order = [s["key"] for s in main if s["generator"] == "diffusion"]
    ar = [s["key"] for s in main if s["generator"] == "ar"]
    dream = list(any_order)
    if v04.enabled(cfg):
        extra = v04.family_keys(cfg)
        dream = list(extra["diffusion"])
        ar = list(extra["ar"])
    return {"any_order": any_order, "l2r": [s["key"] for s in mine if s.get("order")],
            "rationale": [s["key"] for s in mine if s.get("prompt") == "rationale"],
            "approach": [s["key"] for s in mine if s.get("prompt") == "approach"],
            "dream": dream, "ar": ar + [s["key"] for s in mine if s["generator"] == "ar"]}


def stage_study(cfg):
    S = vcfg(cfg)["stage"]
    main = next(x for x in cfg["studies"] if x["name"] == S.get("main_study", "primary"))
    return {**main, "name": S["study"], "optional": False}


def olmo_study(cfg):
    O = vcfg(cfg).get("olmo_math") or {}
    if not O.get("student"):
        return None
    return {"name": O["name"], "student": O["student"], "task": O["task"], "seeds": list(O["seeds"]),
            "optional": bool(O.get("optional"))}


# ---------------------------------------------------------------- tasks
def pilot_tasks(ctx):
    from . import pilot, v04
    from .grid import judge_hours, pilot_ids, pilot_shards, task
    cfg = ctx.cfg
    e, G, Pi, J = cfg["estimates_hours"], cfg["generators"], cfg["pilot"], cfg["judge"]
    ve = vcfg(cfg)["estimates_hours"]
    pt = Pi["task"]
    parts = pilot_shards(ctx)
    out, judges = [], []
    for s in settings(cfg):
        g = s["generator"]
        per = e[f"{G[g]['kind']}_per_1000_samples"][pt] * float(ve.get(f"{s.get('prompt')}_factor", 1.))
        for kk, ids in enumerate(parts):
            hours = per * len(ids) * Pi["samples"] / 1000
            if s.get("prompt") == "approach":
                hours += ve["plan_per_1000_problems"] * len(ids) / 1000
            out.append(task(f"v05/pilot/gen/{s['key']}/shard{kk:02d}", "v05-pilot", "v05_pilot_gen",
                            deps=[f"gen-sft/{g}/{pt}"], hours=hours, generator=g, task=pt, key=s["key"], shard=kk,
                            problems=len(ids), models=[G[g]["model"]]))
        jid = f"v05/pilot/judge/{s['key']}"
        out.append(task(jid, "v05-pilot", "judge", deps=[f"v05/pilot/gen/{s['key']}/shard{kk:02d}"
                                                         for kk in range(len(parts))],
                        hours=judge_hours(cfg, len(pilot_ids(ctx)) * e["judge_pairs_per_problem"]["pilot"]),
                        on="v05-pilot", key=s["key"], task=pt, models=[J["model"]]))
        judges.append(jid)
    others = [f"pilot/judge/{s['key']}" for s in pilot.settings(cfg)]
    if v04.enabled(cfg):
        others += [f"v04/pilot/judge/{s['key']}" for s in v04.settings(cfg)]
    out.append(task("v05/pilot/decide", "v05-pilot", "v05_decide", deps=judges + others + ["pilot/final"],
                    hours=e["select_hours"], task=pt, models=[]))
    return out


def cross_tasks(ctx):
    from .grid import judge_hours, task
    cfg = ctx.cfg
    C = vcfg(cfg)["cross"]
    tn = vcfg(cfg)["task"]
    gs = cfg["generation"]["generation_seed"]
    k, m = int(cfg["selection"]["k"]), int(C["samples"])
    pairs = (2 * m * (2 * m - 1) // 2 + 2 * k * (2 * k - 1) // 2) * int(C["problems"]) * len(C["comparators"])
    return [task("v05/cross/judge", "v05-cross", "v05_cross", deps=[f"select/{tn}/g{gs}"],
                 hours=judge_hours(cfg, pairs), task=tn, gen_seed=gs, models=[cfg["judge"]["model"]])]


def olmo_tasks(ctx):
    from .grid import student_tasks
    cfg = ctx.cfg
    st = olmo_study(cfg)
    if st is None or (st["optional"] and ctx.unavailable(st["student"])):
        return []
    gs = cfg["generation"]["generation_seed"]
    out = []
    for seed in st["seeds"]:
        for cond in vcfg(cfg)["olmo_math"]["conditions"]:
            out += student_tasks(ctx, st, cond, seed, gs, prefix="v05/", block="v05-olmo", judge_after_rl=False,
                                 track=True, extra={"track": True})
    return out


def stage_trigger(ctx):
    """{"fired", ...}: the recorded trigger (v05/stage/trigger), else the rule now: stage.trigger "h2" = H2 of the
    primary study supported after Holm (the evaluation files the report reads); "always" is for tests."""
    from .grid import grpo_id, studies
    cfg = ctx.cfg
    S = vcfg(cfg)["stage"]
    rec = ctx.complete("v05/stage/trigger")
    if rec is not None:
        return {**rec, "fired": True, "recorded": True}
    rule = S.get("trigger", "h2")
    if rule == "always":
        return {"fired": True, "rule": rule, "state": "decided"}
    st = next((x for x in studies(cfg, ctx) if x["name"] == S.get("main_study", "primary")), None)
    if st is None:
        return {"fired": False, "rule": rule, "state": "no primary study"}
    values, missing = {}, 0
    for cond in ("B", "D", "Cp"):
        for seed in st["seeds"]:
            c = ctx.complete(grpo_id(st, cond, seed) + "/eval")
            if c is None:
                missing += 1
            else:
                values[(st["name"], "grpo", cond, seed)] = c
    if missing:
        return {"fired": False, "rule": rule,
                "state": f"{missing} of {3 * len(st['seeds'])} GRPO evaluations (B, D, C') not finished"}
    from .analysis import primary_family
    fam = primary_family(values, st["name"], st["seeds"])
    keep = ("mean", "t", "p", "p_holm", "supported", "status")
    return {"fired": fam["H2"].get("supported") is True, "rule": rule, "state": "decided",
            **{h: {k: fam[h].get(k) for k in keep} for h in ("H1", "H2")}}


def stage_sources(cfg, decision, final):
    """{source: setting key} of the stage's new sources. plain-dream is left out when the main study's Dream data
    already come from that setting in standard mode."""
    C = vcfg(cfg)
    out = {}
    if not (final["diffusion"] == C["plain_key"] and final["diffusion_mode"] == "standard"):
        out[PLAIN_SOURCE] = C["plain_key"]
    out[RATIONALE_SOURCE] = decision["choices"]["rationale"]["chosen"]
    out[APPROACH_SOURCE] = decision["choices"]["approach"]["chosen"]
    return out


def stage_parts(cfg, subset, source):
    size = int(vcfg(cfg)["stage"]["shard_problems_ar"]) if source != PLAIN_SOURCE else \
        int(cfg["generation"]["shard_problems"])
    return [subset[k:k + size] for k in range(0, len(subset), size)]


def stage_tasks(ctx, decision):
    from .grid import source_shards, student_tasks, task
    cfg = ctx.cfg
    e, G = cfg["estimates_hours"], cfg["generators"]
    ve = vcfg(cfg)["estimates_hours"]
    tn = vcfg(cfg)["task"]
    gs = cfg["generation"]["generation_seed"]
    N = cfg["generation"]["samples_per_problem"]
    out = [task("v05/stage/trigger", "v05-generate", "v05_trigger", deps=["v05/pilot/decide", f"select/{tn}/g{gs}"],
                hours=e["data_hours"], task=tn, gen_seed=gs, models=[])]
    rec = ctx.complete("v05/stage/trigger")
    if rec is None:
        return out
    gen_ids = []
    for src, key in rec["sources"].items():
        s = setting_by_key(cfg, key)
        g = s["generator"]
        per = e[f"{G[g]['kind']}_per_1000_samples"][tn] * float(ve.get(f"{s.get('prompt')}_factor", 1.))
        for kk, ids in enumerate(stage_parts(cfg, rec["subset"], src)):
            hours = per * len(ids) * N / 1000
            if s.get("prompt") == "approach":
                hours += ve["plan_per_1000_problems"] * len(ids) / 1000
            tid = f"v05/gen/{src}/{tn}/g{gs}/shard{kk:03d}"
            out.append(task(tid, "v05-generate", "v05_generate", deps=[f"gen-sft/{g}/{tn}", "v05/stage/trigger"],
                            hours=hours, generator=g, source=src, key=key, task=tn, gen_seed=gs, shard=kk,
                            problems=len(ids), models=[G[g]["model"]]))
            gen_ids.append(tid)
    main_shards = [sid for ids in source_shards(ctx, tn, gs).values() for sid in ids]
    sel = f"v05/select/{tn}/g{gs}"
    out.append(task(sel, "v05-generate", "v05_select", deps=gen_ids + main_shards, hours=e["select_hours"], task=tn,
                    gen_seed=gs, models=[cfg["eval"]["embedding_model"]]))
    st = stage_study(cfg)
    for seed in st["seeds"]:
        for cond in rec["conditions"]:
            out += student_tasks(ctx, st, cond, seed, gs, prefix="v05/", select=sel, block="v05-students",
                                 judge_after_rl=True, track=True, extra={"select": sel, "track": True})
    return out


def v05_tasks(ctx):
    if not enabled(ctx.cfg):
        return []
    out = cross_tasks(ctx) + pilot_tasks(ctx) + olmo_tasks(ctx)
    d = ctx.complete("v05/pilot/decide")
    if d is not None and stage_trigger(ctx)["fired"]:
        out += stage_tasks(ctx, d)
    return out


def rl_runs(cfg, ctx):
    """[(study, condition, seed, grpo id)] of the v0.5 GRPO runs in the queue (all tracked)."""
    from .grid import grpo_id
    if not enabled(cfg) or ctx is None:
        return []
    out = []
    st = olmo_study(cfg)
    if st is not None and not (st["optional"] and ctx.unavailable(st["student"])):
        out += [(st, cond, seed, "v05/" + grpo_id(st, cond, seed)) for seed in st["seeds"]
                for cond in vcfg(cfg)["olmo_math"]["conditions"]]
    rec = ctx.complete("v05/stage/trigger")
    if rec is not None:
        st = stage_study(cfg)
        out += [(st, cond, seed, "v05/" + grpo_id(st, cond, seed)) for seed in st["seeds"] for cond in rec["conditions"]]
    return out


# ---------------------------------------------------------------- executors
def sample(ctx, t, out, s, problems, *, seed_name, n, gen_seed, **extra):
    """One shard of a v0.5 setting or source (grid.sample_source with the setting's wrapper)."""
    from .grid import gen_length, sample_source, shard_result
    p, cfg = t["params"], ctx.cfg
    s = dict(s)
    g = s.pop("generator")
    s.pop("key", None)
    s.pop("infill", None)
    mode = s.get("order") or s.get("prompt")
    if g == "ar" and cfg["generators"]["ar"].get("engine", "hf") != "hf":
        raise ValueError("v0.5 AR settings need the hf AR engine (their prompts are built per sample)")
    run, notes, wrap = dict(s), {}, None
    if mode == "left-to-right":
        limit = int(vcfg(cfg)["l2r"].get("max_tokens_per_step", 2))

        def wrap(rt):
            return LeftToRight(rt, limit)
    elif mode == "rationale":
        wrap = RationalePrompt
    elif mode == "approach":
        run["prompt"] = "strategy"      # measure.generate_shard's per-sample prompt mode; ApproachPrompt fills it in

        def wrap(rt):
            plans = plan_approaches(ctx, rt, problems, out, task=p["task"], seed_name=seed_name, gen_seed=gen_seed)
            notes["problems_without_plan"] = sum(len(v) < 2 for v in plans.values())
            notes["approaches_per_problem"] = sum(len(v) for v in plans.values()) / max(1, len(plans))
            return ApproachPrompt(rt, plans)
    rows, engine, seconds, settings_ = sample_source(ctx, t, out, generator=g, task_name=p["task"], problems=problems,
                                                     settings=run, seed_name=seed_name, n=n, gen_seed=gen_seed,
                                                     wrap=wrap)
    if "prompt" in s:
        settings_ = {**settings_, "prompt": s["prompt"]}
    return shard_result(rows, engine, seconds, settings_, gen_length(cfg, p["task"]), out, generator=g,
                        problems=len(problems), **extra, **notes)


def run_pilot_gen(ctx, t, out):
    from .grid import pilot_shards
    p, cfg = t["params"], ctx.cfg
    problems = [ctx.dataset.problem(i) for i in pilot_shards(ctx)[p["shard"]]]
    return sample(ctx, t, out, setting_by_key(cfg, p["key"]), problems, seed_name=f"pilot:{p['key']}",
                  n=cfg["pilot"]["samples"], gen_seed=cfg["pilot"]["seed"], key=p["key"])


def split(ctx):
    """(selection ids, test ids): the split of v0.4 (v04.frontier) and of the post-registration check."""
    from .grid import pilot_ids
    from .util import draw
    ids = pilot_ids(ctx)
    sel = draw(ids, len(ids) // 2, vcfg(ctx.cfg)["split_seed"], "v04-split")
    return sel, sorted(set(ids) - set(sel))


def half_stats(ctx, keys, ids):
    """({key: accuracy, approaches, problems with 2 correct}, {key: {problem: approach count}}) over `ids`."""
    from .grid import PAIR, pilot_shards
    from .judge import problem_counts
    from .measure import read_rows
    from .util import mean, read_json
    J = ctx.cfg["judge"]
    ids = set(ids)
    out, counts = {}, {}
    for key in keys:
        pre = prefix_of(ctx.cfg, key)
        rows = []
        for kk in range(len(pilot_shards(ctx))):
            rows += read_rows(ctx.runs / PAIR / f"{pre}/gen/{key}/shard{kk:02d}" / "samples.jsonl.gz")
        c = problem_counts(read_json(ctx.runs / PAIR / f"{pre}/judge/{key}" / "clusters.json").get("pilot", {}),
                           J["min_correct"])
        counts[key] = {i: v for i, v in c.items() if i in ids}
        out[key] = {"accuracy": mean([r["correct"] for r in rows if r["pid"] in ids]),
                    "approaches": mean(list(counts[key].values())), "problems_with_2_correct": len(counts[key])}
    return out, counts


def problem_test(a, b, alpha, alternative="greater"):
    """Paired t over the problems both count dicts hold (a - b)."""
    from . import stats as S
    common = sorted(set(a) & set(b))
    diffs = [a[i] - b[i] for i in common]
    t = {k: v for k, v in S.paired_t(diffs, alternative).items() if k != "values"} if diffs else \
        {"n": 0, "mean": None, "sd": None, "t": None, "p": None}
    t["problems"] = len(common)
    t["mde"] = S.mde(t.get("sd"), len(diffs), alpha=alpha, alternative=alternative) if len(diffs) >= 2 and t.get("sd") \
        else None
    return t


def holm_pair(tests, alpha):
    """Holm over the members that have a p-value when every member that could be tested has one."""
    from . import stats as S
    live = {k: v for k, v in tests.items() if v is not None}
    full = bool(live) and all(v.get("p") is not None for v in live.values())
    adjusted = S.holm({k: v["p"] for k, v in live.items()}) if full else {}
    for k, v in live.items():
        v["p_holm"] = adjusted.get(k)
        v["supported"] = None if v["p_holm"] is None else bool(v["p_holm"] < alpha)
    return tests


def decide(ctx, alpha=0.05):
    """The generator-level record of v0.5: H12a, H12b, H13, the weights contrast and the choices of the stage."""
    from . import pilot
    cfg = ctx.cfg
    C = vcfg(cfg)
    fam = families(cfg)
    plain = C["plain_key"]
    keys = list(dict.fromkeys(fam["dream"] + fam["any_order"] + fam["l2r"] + fam["ar"]))
    sel_ids, test_ids = split(ctx)
    sel_stats, _ = half_stats(ctx, keys, sel_ids)
    test_stats, test_counts = half_stats(ctx, keys, test_ids)
    all_stats, all_counts = half_stats(ctx, keys, sel_ids + test_ids)
    ref = pilot.reference_key(cfg)
    floor = sel_stats[ref]["accuracy"] - cfg["pilot"]["floor_points"] / 100.
    choices = {name: pilot.choose(sel_stats, fam[name], floor)[1] for name in
               ("any_order", "l2r", "rationale", "approach", "dream", "ar")}
    a, l, d, r = (choices[n]["chosen"] for n in ("any_order", "l2r", "dream", "ar"))

    def named(x, y, **kw):
        t = problem_test(test_counts[x], test_counts[y], alpha, **kw)
        return {**t, "comparison": f"{x} - {y}", "test_accuracy": {x: test_stats[x]["accuracy"],
                                                                    y: test_stats[y]["accuracy"]}}
    h12 = {"H12a": named(a, l), "H12b": None if a == plain else named(a, plain)}
    holm_pair(h12, alpha)
    h13 = named(d, r)
    h13["supported"] = None if h13["p"] is None else bool(h13["p"] < alpha)
    weights = {}
    for key in fam["l2r"]:
        other = "ar-t" + key.rsplit("-t", 1)[1]
        if other in all_counts:
            t = problem_test(all_counts[key], all_counts[other], alpha, "two-sided")
            weights[key] = {**t, "comparison": f"{key} - {other}", "accuracy": {key: all_stats[key]["accuracy"],
                                                                                other: all_stats[other]["accuracy"]}}
    return {"note": NOTE, "split": {"seed": C["split_seed"], "label": "v04-split", "selection": len(sel_ids),
                                    "test": len(test_ids)},
            "reference": ref, "floor": floor, "test_floor": test_stats[ref]["accuracy"] - cfg["pilot"]["floor_points"] / 100.,
            "families": {k: len(v) for k, v in fam.items()}, "plain_key": plain, "choices": choices,
            "H12": h12, "H12b_note": "not tested: the rule chose the unperturbed setting itself" if a == plain else None,
            "H13": h13, "weights": weights, "selection_stats": {k: sel_stats[k] for k in keys if is_v05_key(k)},
            "all_stats": {k: all_stats[k] for k in keys if is_v05_key(k) or k in (a, d, r, plain, ref)}}


def run_decide(ctx, t, out):
    from .grid import PAIR
    from .util import write_json
    record = decide(ctx, float(vcfg(ctx.cfg).get("alpha", 0.05)))
    write_json(ctx.runs / PAIR / V / "decision.json", record)
    return record


def run_trigger(ctx, t, out):
    from .grid import NotReady, PAIR, pilot_ids
    from .util import draw, read_json, write_json
    cfg = ctx.cfg
    S = vcfg(cfg)["stage"]
    p = t["params"]
    trig = stage_trigger(ctx)
    if not trig["fired"]:
        raise NotReady("the v0.5 student stage is not triggered (listed by an older state of the queue)")
    d, final = ctx.complete("v05/pilot/decide"), ctx.complete("pilot/final")
    if d is None or final is None:
        raise NotReady("v05/pilot/decide or pilot/final is not written yet")
    sel = read_json(ctx.runs / PAIR / f"select/{p['task']}/g{p['gen_seed']}" / "selected.json")
    inter = list(sel["intersection"])
    n = min(int(S["problems"]), len(inter))
    chosen = set(draw(inter, n, S["seed"], "v05-stage"))
    order = {i: k for k, i in enumerate(ctx.pool(p["task"])[0])}
    subset = sorted(chosen, key=lambda i: order[i])       # pool order, as the main shards
    sources = stage_sources(cfg, d, final["final"])
    conditions = list(S["conditions"]) + [STAGE_CONDITION[s] for s in sources]
    rec = {**{k: v for k, v in trig.items() if k not in ("fired", "recorded")}, "main_intersection": len(inter),
           "subset": subset, "sources": sources, "conditions": conditions,
           "plain_note": None if PLAIN_SOURCE in sources else
           "the main study's Dream data already come from the unperturbed setting: no B_U condition",
           "pilot_problems_in_subset": len(chosen & set(pilot_ids(ctx))) if cfg["pilot"]["task"] == p["task"] else 0}
    write_json(ctx.runs / PAIR / V / "stage.json", rec)
    return rec


def run_generate(ctx, t, out):
    p, cfg = t["params"], ctx.cfg
    rec = ctx.complete("v05/stage/trigger")
    ids = stage_parts(cfg, rec["subset"], p["source"])[p["shard"]]
    problems = [ctx.dataset.problem(i) for i in ids]
    s = setting_by_key(cfg, p["key"])
    return sample(ctx, t, out, s, problems, seed_name=p["source"], n=cfg["generation"]["samples_per_problem"],
                  gen_seed=p["gen_seed"], source=p["source"], setting=p["key"])


def run_select(ctx, t, out):
    from .grid import select_from, source_shards
    p = t["params"]
    paths = dict(source_shards(ctx, p["task"], p["gen_seed"]))
    for src in STAGE_CONDITION:
        ids = [x for x in t["deps"] if x.startswith(f"v05/gen/{src}/")]
        if ids:
            paths[src] = ids
    return {**select_from(ctx, p, out, paths), "sources": list(paths)}


def interleave(a, b, first):
    """(texts, sides) with the two lists alternating, list `first` (0 or 1) opening."""
    lists = [(0, list(a)), (1, list(b))]
    if first:
        lists.reverse()
    texts, sides = [], []
    for k in range(max(len(a), len(b))):
        for side, items in lists:
            if k < len(items):
                texts.append(items[k])
                sides.append(side)
    return texts, sides


def group_sides(groups, sides):
    """Counts of a joint grouping: groups with solutions of side 0 only, of side 1 only, of both, and the share of
    each side's solutions that lie in a group of their own side only."""
    only = [0, 0]
    inside = [0, 0]
    shared = 0
    for g in groups:
        s = {sides[i] for i in g}
        if len(s) == 2:
            shared += 1
        else:
            side = s.pop()
            only[side] += 1
            inside[side] += len(g)
    n = [sides.count(0), sides.count(1)]
    return {"diffusion_only": only[0], "ar_only": only[1], "shared": shared, "solutions": n,
            "diffusion_share": inside[0] / n[0] if n[0] else None, "ar_share": inside[1] / n[1] if n[1] else None}


def run_cross(ctx, t, out):
    from .grid import PAIR, make_judge, pilot_ids, source_shards
    from .judge import PROMPT_VERSION, Cache, cluster_problems
    from .measure import read_rows
    from .util import draw, mean, read_json, sha256_file, write_json
    p, cfg = t["params"], ctx.cfg
    C, J = vcfg(cfg)["cross"], cfg["judge"]
    tn, gs = p["task"], p["gen_seed"]
    comparators = list(C["comparators"])
    paths = source_shards(ctx, tn, gs)
    verified = {}
    for src in ["diffusion"] + comparators:
        by = {}
        for sid in paths[src]:
            for r in read_rows(ctx.runs / PAIR / sid / "samples.jsonl.gz"):
                if r["j"] < J["samples"] and r["verified"]:
                    by.setdefault(r["pid"], []).append(r)
        verified[src] = {pid: [r["text"] for r in sorted(v, key=lambda r: r["j"])] for pid, v in by.items()}
    ids, _ = ctx.pool(tn)
    pilot = set(pilot_ids(ctx)) if cfg["pilot"]["task"] == tn else set()
    eligible = [i for i in ids if i not in pilot and all(len(verified[s].get(i, [])) >= J["min_correct"]
                                                         for s in verified)]
    sel = read_json(ctx.runs / PAIR / f"select/{tn}/g{gs}" / "selected.json")
    inter = [i for i in sel["intersection"] if i not in pilot]
    chosen = {"samples": draw(eligible, min(int(C["problems"]), len(eligible)), C["seed"], "v05-cross-samples"),
              "selected": draw(inter, min(int(C["problems"]), len(inter)), C["seed"], "v05-cross-selected")}
    inputs, sides = [], {}
    for comp in comparators:
        for level, pids in chosen.items():
            for idx, pid in enumerate(pids):
                if level == "samples":
                    m = min(len(verified["diffusion"][pid]), len(verified[comp][pid]), int(C["samples"]))
                    a, b = verified["diffusion"][pid][:m], verified[comp][pid][:m]
                else:
                    a, b = sel["selected"][pid]["diffusion"], sel["selected"][pid][comp]
                name = f"{level}|{comp}|{pid}"
                texts, sides[name] = interleave(a, b, idx % 2)
                inputs.append({"id": name, "problem": ctx.dataset.problem(pid)["question"], "texts": texts})
    judge = make_judge(ctx)
    model = getattr(judge, "name", J["model"])
    cache = Cache(out / "judgments.jsonl")
    clusters = cluster_problems(inputs, judge, model=model, cache=cache, report=ctx.report)
    per = {}
    for name, c in clusters.items():
        level, comp, pid = name.split("|", 2)
        per.setdefault(level, {}).setdefault(comp, {})[pid] = group_sides(c["groups"], sides[name])
    write_json(out / "cross.json", {"comparators": comparators, "per_problem": per})
    summary = {level: {comp: {k: mean([v[k] for v in rows.values()]) for k in
                              ("diffusion_only", "ar_only", "shared", "diffusion_share", "ar_share")}
                       | {"problems": len(rows)} for comp, rows in by.items()} for level, by in per.items()}
    return {"judge": model, "prompt_version": PROMPT_VERSION, "comparators": comparators,
            "eligible": {"samples": len(eligible), "selected": len(inter)}, "pilot_problems_left_out": len(pilot),
            "samples_per_source_max": int(C["samples"]), "summary": summary, "judged_pairs": len(cache.data),
            "cross_sha256": sha256_file(out / "cross.json")}


def run_error(ctx, t, out):
    raise RuntimeError(f"the v0.5 tasks could not be listed: {t['params']['error']} (fix the code or configs/v05.json; "
                       "the main study is not affected)")


EXECUTORS = {"v05_pilot_gen": run_pilot_gen, "v05_decide": run_decide, "v05_cross": run_cross,
             "v05_trigger": run_trigger, "v05_generate": run_generate, "v05_select": run_select,
             "v05_error": run_error}


# ---------------------------------------------------------------- analysis and report
def cross_analysis(ctx, alpha):
    """H11a / H11b from the stored cross.json (first comparator; Holm over the two), the others recorded."""
    from .grid import PAIR
    from .util import read_json
    done = ctx.complete("v05/cross/judge")
    path = ctx.runs / PAIR / "v05/cross/judge" / "cross.json"
    if done is None or not path.exists():
        return None
    data = read_json(path)
    per = data["per_problem"]
    main = data["comparators"][0]

    def one(level, comp):
        rows = per.get(level, {}).get(comp, {})
        t = problem_test({i: v["diffusion_only"] for i, v in rows.items()}, {i: v["ar_only"] for i, v in rows.items()},
                         alpha)
        return {**t, "comparison": f"Dream-only groups - {comp}-only groups ({level})"}
    h11 = holm_pair({"H11a": one("samples", main), "H11b": one("selected", main)}, alpha)
    recorded = {}
    for comp in data["comparators"][1:]:
        for level in ("samples", "selected"):
            r = one(level, comp)
            r["supported"] = None if r["p"] is None else bool(r["p"] < alpha)
            recorded[f"{level} vs {comp}"] = r
    return {"comparator": main, "H11": h11, "recorded": recorded, "summary": done["summary"],
            "eligible": done["eligible"], "judged_pairs": done["judged_pairs"]}


def replication(values, st, alpha):
    """H1-H4 of a replication study (analysis.analyze's tests for one study)."""
    from .analysis import label, primary_family, seed_row, supported, test
    name, seeds = st["name"], st["seeds"]
    r = {"student": st["student"], "task": st["task"], "seeds": seeds,
         "family": "replication (outside the primary family)"}
    r.update(primary_family(values, name, seeds, alpha))
    h3 = {f"approaches B-{label(y)}": test(values, name, "sft", "approaches", "B", y, seeds=seeds) for y in ("Cp", "A")}
    ps = [v["p"] for v in h3.values()]
    r["H3"] = {"tests": h3, "supported": None if any(p is None for p in ps) else all(p < alpha for p in ps)}
    r["H4"] = test(values, name, "grpo", "auc", "B", "A", margin=1.0, seeds=seeds)
    r["H4"]["supported"] = supported(r["H4"], alpha)
    table = {}
    for (s_, phase, cond, seed), c in values.items():
        if s_ == name:
            table.setdefault(f"{phase} {label(cond)}", {})[str(seed)] = seed_row(c)
    r["per_seed"] = table
    return r


def stage_analysis(ctx, values, alpha):
    from .analysis import holm_family, label, seed_row, supported, test
    cfg = ctx.cfg
    trig = stage_trigger(ctx)
    res = {"trigger": {k: v for k, v in trig.items() if k not in ("recorded", "subset")}}
    rec = ctx.complete("v05/stage/trigger")
    if rec is None:
        return res
    st = stage_study(cfg)
    name, seeds = st["name"], st["seeds"]
    conds = rec["conditions"]
    res["subset"] = len(rec["subset"])
    if "B_U" in conds:
        h14 = test(values, name, "grpo", "pass@1", "B", "B_U", seeds=seeds)
        h14["supported"] = supported(h14, alpha)
        res["H14"] = h14
    else:
        res["H14"] = None
        res["H14_note"] = rec.get("plain_note")
    res["H15"] = holm_family(values, name, {"H15a": ("grpo", "pass@1", "B", "S_R"),
                                            "H15b": ("grpo", "pass@1", "B", "S_V")}, seeds, alpha)
    rec_tests = {f"pass@1 GRPO B > {label('Cp')}": test(values, name, "grpo", "pass@1", "B", "Cp", seeds=seeds)}
    for x in [c for c in conds if c not in ("B", "Cp")]:
        rec_tests[f"pass@1 GRPO {x} > {label('Cp')}"] = test(values, name, "grpo", "pass@1", x, "Cp", seeds=seeds)
        rec_tests[f"AUC GRPO B > {x}"] = test(values, name, "grpo", "auc", "B", x, seeds=seeds)
        rec_tests[f"approaches SFT B > {x}"] = test(values, name, "sft", "approaches", "B", x, seeds=seeds)
    for v in rec_tests.values():
        v["supported"] = supported(v, alpha)
    res["recorded"] = rec_tests
    table = {}
    for (s_, phase, cond, seed), c in values.items():
        if s_ == name:
            table.setdefault(f"{phase} {label(cond)}", {})[str(seed)] = seed_row(c)
    res["per_seed"] = table
    tn = vcfg(cfg)["task"]
    sel = ctx.complete(f"v05/select/{tn}/g{cfg['generation']['generation_seed']}")
    res["intersection"] = None if sel is None else {k: sel.get(k) for k in ("pool", "intersection", "k", "sources")}
    return res


_UNIT = {}


def unit_mde(n, alpha, power):
    """Minimum detectable effect of the one-sided paired t in units of the pair SD (noncentral t)."""
    import math
    from . import stats as S
    key = (n, alpha, power)
    if key not in _UNIT:
        df = n - 1
        crit = S.t_ppf(1 - alpha, df)
        low, high = 0., 50.
        for _ in range(50):
            mid = (low + high) / 2
            if S.nct_sf(crit, df, mid * math.sqrt(n), points=2001) < power:
                low = mid
            else:
                high = mid
        _UNIT[key] = (low + high) / 2
    return _UNIT[key]


def seeds_needed(sd, effect, alpha=0.05, power=0.8, exact_to=60):
    """Smallest number of paired seeds whose one-sided paired t detects `effect` with `power` at pair SD `sd`: exact
    (noncentral t) up to `exact_to` seeds, the normal approximation with the t correction above."""
    import math
    from . import stats as S
    if not sd or not effect or effect <= 0:
        return None
    d = effect / sd

    def z(q):                       # normal quantile by bisection
        low, high = -10., 10.
        for _ in range(80):
            mid = (low + high) / 2
            low, high = (mid, high) if S.normal_cdf(mid) < q else (low, mid)
        return (low + high) / 2
    za, zb = z(1 - alpha), z(power)
    approx = (za + zb) ** 2 / d ** 2 + za ** 2 / 2
    if approx > exact_to:
        return int(math.ceil(approx))
    for n in range(2, exact_to + 1):
        if unit_mde(n, alpha, power) <= d:
            return n
    return int(math.ceil(approx))


def power_table(result, cfg):
    """Part W: every seed-level test of pass@1 after GRPO in the analysis that has an SD, with its minimum detectable
    effect and the seeds each listed effect would need. Reads the analysis record only."""
    P = vcfg(cfg).get("power") or {}
    effects = [float(x) for x in P.get("effects_points", [])]
    power = float(P.get("power", 0.8))
    alpha = float(result.get("alpha", 0.05))
    tests = []
    for name, r in (result.get("studies") or {}).items():
        tests += [(f"{name} {h}", r.get(h), 2) for h in ("H1", "H2")]
    mine = result.get("v05") or {}
    if mine.get("olmo_math"):
        tests += [(f"{mine['olmo_math']['name']} {h}", mine["olmo_math"]["tests"].get(h), 2) for h in ("H1", "H2")]
    stage = mine.get("stage") or {}
    tests += [("primary-control H14", stage.get("H14"), 1)]
    tests += [(f"primary-control {h}", (stage.get("H15") or {}).get(h), 2) for h in ("H15a", "H15b")]
    v4 = (result.get("v04") or {}).get("H10") or {}
    tests += [(f"primary-path {h}", v4.get(h), 2) for h in ("H10a", "H10b")]
    pd = (result.get("planned") or {}).get("H5") or {}
    tests += [(f"primary-pd {h}", pd.get(h), 2) for h in ("H5a", "H5b")]
    rows = []
    for label_, t, family in tests:
        if not t or not t.get("sd") or not t.get("n") or t["n"] < 2:
            continue
        strict = alpha / family        # the smaller p of a Holm family of this size is compared with alpha / size
        rows.append({"test": label_, "n": t["n"], "sd": t["sd"], "mean": t.get("mean"),
                     "mde": unit_mde(t["n"], alpha, power) * t["sd"],
                     "mde_holm_first": unit_mde(t["n"], strict, power) * t["sd"],
                     "seeds_needed": {str(e): seeds_needed(t["sd"], e, strict, power) for e in effects}})
    return {"effects_points": effects, "power": power, "alpha": alpha, "tests": rows,
            "unit": {str(n): {"alpha": unit_mde(n, alpha, power), "alpha_half": unit_mde(n, alpha / 2, power)}
                     for n in (5, 8)}}


def analysis(ctx, values, alpha=0.05):
    cfg = ctx.cfg
    if not enabled(cfg):
        return None
    alpha = float(vcfg(cfg).get("alpha", alpha))
    res = {"note": NOTE, "decision": ctx.complete("v05/pilot/decide"), "cross": cross_analysis(ctx, alpha)}
    st = olmo_study(cfg)
    if st is None:
        res["olmo_math"] = None
    elif st["optional"] and ctx.unavailable(st["student"]):
        res["olmo_math"] = {"name": st["name"], "not_run": f"{st['student']} could not be downloaded", "tests": {}}
    else:
        res["olmo_math"] = {"name": st["name"], "tests": replication(values, st, alpha)}
    res["stage"] = stage_analysis(ctx, values, alpha)
    return res


def fmt_test(label_, t):
    from .analysis import fmt
    if t is None:
        return f"  {label_:<30} not tested"
    status = "-> supported" if t.get("supported") else "-> not supported" if t.get("supported") is False else \
        f"-> no test ({t.get('status') or 'fewer than 2 common problems'})"
    return (f"  {label_:<30} {t.get('comparison', '')}: problems {t.get('problems')}  mean {fmt(t.get('mean'))}  "
            f"sd {fmt(t.get('sd'))}  t {fmt(t.get('t'))}  p {fmt(t.get('p'), 4)}"
            + (f"  p_holm {fmt(t.get('p_holm'), 4)}" if "p_holm" in t else "") + f"  MDE {fmt(t.get('mde'))} {status}")


def text(r, power=None):
    from .analysis import fmt, test_line
    lines = ["\n== sft-diffusion-v0.5: decoding or weights, stronger AR baselines, approaches the other generator does "
             "not produce (docs/DESIGN-v0.5-additions-2026-12-16.md; registered 2026-12-16)"]
    if r is None:
        return lines + ["  disabled (v05.enabled false)"]
    pct = lambda v: fmt(None if v is None else 100 * v, 1)   # noqa: E731
    c = r.get("cross")
    lines.append("  -- cross-generator novelty (stored solutions, problems outside the pilot)")
    if c is None:
        lines.append("  not judged yet (v05/cross/judge)")
    else:
        for level, by in c["summary"].items():
            for comp, v in by.items():
                lines.append(f"  {level:<9} Dream vs {comp:<7} problems {v['problems']}: groups Dream-only "
                             f"{fmt(v['diffusion_only'])}, {comp}-only {fmt(v['ar_only'])}, shared {fmt(v['shared'])}; "
                             f"share of solutions in own-only groups Dream {pct(v['diffusion_share'])}%, {comp} "
                             f"{pct(v['ar_share'])}%")
        lines.append(fmt_test("H11a samples", c["H11"]["H11a"]))
        lines.append(fmt_test("H11b selected", c["H11"]["H11b"]))
        for k, v in c["recorded"].items():
            lines.append(fmt_test(f"recorded {k}", v))
    d = r.get("decision")
    lines.append("  -- decoding or weights, AR baselines (pilot problems; choice on the selection half, test on the "
                 "other)")
    if d is None:
        lines.append("  not decided yet (v05/pilot/decide)")
    else:
        lines.append(f"  split {d['split']['selection']} / {d['split']['test']} (seed {d['split']['seed']}); floor "
                     f"{pct(d['floor'])}% ({d['reference']} - 5)")
        for k, v in d["all_stats"].items():
            lines.append(f"    {k:<28} accuracy {pct(v['accuracy'])}%  approaches {fmt(v['approaches'])}  (problems "
                         f"with >= 2 correct {v['problems_with_2_correct']})")
        ch = d["choices"]
        lines.append("  chosen on the selection half: any-order Dream " + ch["any_order"]["chosen"] + ", left-to-right "
                     "Dream " + ch["l2r"]["chosen"] + ", Dream family " + ch["dream"]["chosen"] + ", AR family "
                     + ch["ar"]["chosen"] + ", rationale " + ch["rationale"]["chosen"] + ", approach list "
                     + ch["approach"]["chosen"])
        lines.append(fmt_test("H12a any order > left to right", d["H12"]["H12a"]))
        lines.append(fmt_test("H12b any order > unperturbed", d["H12"]["H12b"]) if d["H12"]["H12b"] else
                     f"  H12b {d['H12b_note']}")
        lines.append(fmt_test("H13 Dream > extended AR", d["H13"]))
        for k, v in d["weights"].items():
            lines.append(fmt_test(f"recorded weights {k}", v) + f" two-sided p {fmt(v.get('p_two_sided'), 4)}")
    o = r.get("olmo_math")
    if o:
        lines.append(f"  -- {o['name']}: the OLMo student on MATH (replication, outside the primary family)")
        if o.get("not_run"):
            lines.append(f"  not run: {o['not_run']}")
        else:
            t = o["tests"]
            lines.append(test_line("H1 pass@1 GRPO B-D", t["H1"]))
            lines.append(test_line("H2 pass@1 GRPO B-C'", t["H2"]))
            for k, v in t["H3"]["tests"].items():
                lines.append(test_line(f"H3 SFT {k}", v))
            lines.append(test_line("H4 AUC GRPO B-A > -1", t["H4"]))
            for key in sorted(t.get("per_seed") or {}):
                for seed, v in sorted(t["per_seed"][key].items(), key=lambda x: int(x[0])):
                    lines.append(f"    {key:<12} s{seed:<4} p@1 {fmt(v['pass@1'])}  AUC {fmt(v['auc'])}  "
                                 f"appr {fmt(v['approaches'])}")
    s = r.get("stage") or {}
    lines.append("  -- student-level controls (study primary-control)")
    trig = s.get("trigger") or {}
    if "H15" not in s:
        lines.append(f"  not listed: trigger {trig.get('rule')} ({trig.get('state')}"
                     + (f"; H2 supported {trig['H2'].get('supported')}" if trig.get("H2") else "") + ")")
    else:
        i = s.get("intersection")
        lines.append(f"  triggered ({trig.get('rule')}); problems drawn {s.get('subset')}"
                     + (f"; intersection ({', '.join(i['sources'])} each >= k): {i['intersection']}" if i else ""))
        lines.append(test_line("H14 pass@1 GRPO B-B_U", s["H14"]) if s.get("H14") else f"  H14 {s.get('H14_note')}")
        lines.append(test_line("H15a pass@1 GRPO B-S_R", s["H15"]["H15a"]))
        lines.append(test_line("H15b pass@1 GRPO B-S_V", s["H15"]["H15b"]))
        lines.append("  recorded (unadjusted):")
        for k, v in s["recorded"].items():
            lines.append(test_line(k, v))
        for key in sorted(s.get("per_seed") or {}):
            for seed, v in sorted(s["per_seed"][key].items(), key=lambda x: int(x[0])):
                lines.append(f"    {key:<12} s{seed:<4} p@1 {fmt(v['pass@1'])}  AUC {fmt(v['auc'])}  "
                             f"appr {fmt(v['approaches'])}")
    if power:
        lines.append(f"  -- power of the seed-level tests of pass@1 after GRPO (power {power['power']}, one-sided; "
                     "seeds needed at the alpha of the smaller p of the test's Holm family)")
        u = power["unit"]
        lines.append("  minimum detectable effect in units of the pair SD: "
                     + "; ".join(f"n {n}: {fmt(v['alpha'])} (alpha), {fmt(v['alpha_half'])} (alpha / 2)"
                                 for n, v in u.items()))
        if not power["tests"]:
            lines.append("  no test has a measured SD yet")
        for row in power["tests"]:
            need = ", ".join(f"{e} pt: {n}" for e, n in row["seeds_needed"].items())
            lines.append(f"    {row['test']:<24} n {row['n']}  sd {fmt(row['sd'])}  MDE {fmt(row['mde'])} "
                         f"({fmt(row['mde_holm_first'])})  seeds needed {need}")
    return lines
