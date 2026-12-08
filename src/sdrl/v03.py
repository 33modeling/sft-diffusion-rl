"""sft-diffusion-v0.3: three additions to the main study (docs/DESIGN-v0.3.md, configs/main.json "v03",
configs/prereg.json "v03"), registered 2026-12-08 while the main study runs and before any student result existed.
Nothing of the main study changes: the tasks below have their own ids (v03/...), blocks (v03-*) and study names, and
they come last in the queue (a worker takes them only when no main-study or Planned Diffusion task is ready).

X1 long RL (block v03-rl, study "primary-long"): GRPO for long_rl.updates (600) updates from the same SFT checkpoints
   of the primary study (A, B, C', D x 8 seeds), the same problem order (the first 200 updates are the main run's
   schedule), the same hyperparameters, snapshots and held-out tracking every 25 updates (25 ... 600), the final
   evaluation with 64 samples (pass@1, pass@k AUC) and its approach judge.
     v03/grpo/<S>/<t>/<c>/s<seed>            GRPO, start = sft/<S>/<t>/<c>/s<seed> (the main study's SFT adapter)
     v03/grpo/<S>/<t>/<c>/s<seed>/eval       64 samples per MATH-500 problem
     v03/grpo/<S>/<t>/<c>/s<seed>/eval/judge approach count of those samples (judge subset)
     v03/grpo/<S>/<t>/<c>/s<seed>/track      held-out tracking subset at 25, 50, ..., 600
X2 second judge (block v03-judge): microsoft/phi-4 (another model family than the Qwen generators and the Qwen3
   judge) on exactly the inputs of the registered judge: the calibration set, the 25 first-stage pilot settings and
   the pre-RL evaluations of the primary study (6 conditions x 8 seeds). Each task also records its pairwise
   agreement with the Qwen3-14B judgments of the same pairs (raw agreement, Cohen's kappa).
     v03/judge2/calibration, v03/judge2/pilot/judge/<key>, v03/judge2/pilot/decide (the pilot rule re-run with the
     second judge's counts: same choices? same gate?), v03/judge2/<sft id>/eval/judge
X3 data fit (block v03-fit): per study, the base student's token log-likelihood of the SFT data of each source on the
   intersection problems (references, Dream, AR, AR'); descriptive, no test.
     v03/fit/<S>/<t>
"""
from __future__ import annotations

from .util import read_json, sha256_file, tag, write_json

V = "v03"


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled"))


# ================================================================ X1 long RL
def long_study(cfg, ctx=None):
    """The main study the long-RL runs start from (with its seeds), renamed; None when it is not in the queue."""
    from .grid import studies
    L = vcfg(cfg).get("long_rl") or {}
    if not L:
        return None
    st = next((x for x in studies(cfg, ctx) if x["name"] == L.get("study", "primary")), None)
    if st is None:
        return None
    return {**st, "name": L.get("name", "primary-long"), "main": st["name"], "optional": False}


def long_updates(cfg):
    return int(vcfg(cfg)["long_rl"]["updates"])


def long_steps(cfg):
    every = int(cfg["track"]["every"])
    n = long_updates(cfg)
    return list(range(every, n, every)) + [n]


def long_rid(st, cond, seed):
    from .grid import grpo_id
    return f"{V}/" + grpo_id(st, cond, seed)


def long_runs(cfg, ctx=None):
    """[(study, condition, seed, run id)] of the long-RL runs."""
    st = long_study(cfg, ctx)
    if st is None:
        return []
    return [(st, cond, seed, long_rid(st, cond, seed)) for cond in vcfg(cfg)["long_rl"]["conditions"]
            for seed in st["seeds"]]


def long_tasks(ctx):
    from .grid import judge_hours, judge_ids, size_factor, sft_id, task, track_ids
    cfg = ctx.cfg
    e, E, J, T = cfg["estimates_hours"], cfg["eval"], cfg["judge"], cfg["track"]
    out = []
    n = long_updates(cfg)
    for st, cond, seed, rid in long_runs(cfg, ctx):
        main = {**st, "name": st["main"]}
        tn, student = st["task"], st["student"]
        f = size_factor(cfg, student)
        eval_set = cfg["tasks"][tn]["eval_set"]
        items = len(ctx.dataset.eval_set(eval_set, E.get("limit")))
        per_resp = e["eval_per_1000_responses"][eval_set] / 1000 * f
        common = dict(study=st["name"], student=student, task=tn, condition=cond, seed=seed,
                      gen_seed=cfg["generation"]["generation_seed"], optional=False, models=[student])
        start = sft_id(main, cond, seed)
        out.append(task(rid, "v03-rl", "grpo", deps=[start], hours=e["grpo_per_update"][tn] * n * f, start=start,
                        updates=n, track=True, **common))
        out.append(task(f"{rid}/eval", "v03-rl", "eval", deps=[rid], hours=per_resp * items * E["samples_grpo"],
                        adapter=rid, phase="grpo", **{**common, "models": [student, E["embedding_model"]]}))
        if vcfg(cfg)["long_rl"].get("judge_final", True):
            pairs = len(judge_ids(ctx, eval_set)) * e["judge_pairs_per_problem"][tn]
            out.append(task(f"{rid}/eval/judge", "v03-rl", "judge", deps=[f"{rid}/eval"], hours=judge_hours(cfg, pairs),
                            on="eval", of=f"{rid}/eval", phase="grpo", **{**common, "models": [J["model"]]}))
        snaps = len(long_steps(cfg))
        out.append(task(f"{rid}/track", "v03-rl", "track", deps=[rid, f"{rid}/eval"],
                        hours=per_resp * len(track_ids(ctx, eval_set)) * T["samples"] * (snaps - 1), phase="track",
                        **{**common, "models": [student, E["embedding_model"]]}))
    return out


# ================================================================ X2 second judge
def judge2_model(cfg):
    return vcfg(cfg)["judge2"]["model"]


def judge2_tasks(ctx):
    from . import pilot
    from .grid import judge_hours, judge_ids, pilot_ids, sft_id, studies, task
    cfg = ctx.cfg
    e, J, J2 = cfg["estimates_hours"], cfg["judge"], vcfg(cfg)["judge2"]
    model = J2["model"]
    out = []
    if J2.get("calibration") and J.get("calibration"):
        out.append(task(f"{V}/judge2/calibration", "v03-judge", "judge2", deps=["judge/calibration"],
                        hours=judge_hours(cfg, e["judge_calibration_pairs"]), on="calibration", judge_model=model,
                        compare="judge/calibration", models=[model]))
    if J2.get("pilot"):
        judged = []
        for s in pilot.settings(cfg):
            jid = f"{V}/judge2/pilot/judge/{s['key']}"
            out.append(task(jid, "v03-judge", "judge2", deps=[f"pilot/judge/{s['key']}"],
                            hours=judge_hours(cfg, len(pilot_ids(ctx)) * e["judge_pairs_per_problem"]["pilot"]),
                            on="pilot", key=s["key"], task=cfg["pilot"]["task"], judge_model=model,
                            compare=f"pilot/judge/{s['key']}", models=[model]))
            judged.append(jid)
        out.append(task(f"{V}/judge2/pilot/decide", "v03-judge", "judge2_decide", deps=judged + ["pilot/decide"],
                        hours=e["select_hours"], task=cfg["pilot"]["task"], models=[]))
    for st in studies(cfg, ctx):
        if st["name"] not in J2.get("studies", []):
            continue
        eval_set = cfg["tasks"][st["task"]]["eval_set"]
        pairs = len(judge_ids(ctx, eval_set)) * e["judge_pairs_per_problem"][st["task"]]
        for cond in cfg["conditions"]:
            for seed in st["seeds"]:
                sid = sft_id(st, cond, seed)
                first = f"{sid}/eval/judge"
                out.append(task(f"{V}/judge2/{first}", "v03-judge", "judge2", deps=[f"{sid}/eval", first],
                                hours=judge_hours(cfg, pairs), on="eval", of=f"{sid}/eval", phase="sft",
                                judge_model=model, compare=first, judge2_study=st["name"], judge2_condition=cond,
                                judge2_seed=seed, task=st["task"], models=[model]))
    return out


def agreement(inputs, first, model1, second, model2):
    """Pairwise agreement of two judges on the same pairs (texts equal after normalization are left out: neither
    judge is called on them). first / second: judge.Cache of each judge; model1 / model2: the model names in their
    pair keys (COMPLETE "judge"). Returns counts, raw agreement, both 'same' rates and Cohen's kappa."""
    from .judge import norm, pair_key
    a = b = both = neither = missing = 0
    for p in inputs:
        texts = p["texts"]
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if norm(texts[i]) == norm(texts[j]):
                    continue
                r1 = first.data.get(pair_key(model1, p["problem"], texts[i], texts[j]))
                r2 = second.data.get(pair_key(model2, p["problem"], texts[i], texts[j]))
                if r1 is None or r2 is None:
                    missing += 1
                    continue
                s1, s2 = bool(r1["same"]), bool(r2["same"])
                both += s1 and s2
                neither += (not s1) and (not s2)
                a += s1
                b += s2
    n = both + neither + (a - both) + (b - both)
    if not n:
        return {"pairs": 0, "missing": missing, "agreement": None, "kappa": None, "same_rate_first": None,
                "same_rate_second": None}
    po = (both + neither) / n
    pa, pb = a / n, b / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return {"pairs": n, "missing": missing, "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None,
            "same_rate_first": pa, "same_rate_second": pb, "both_same": both, "both_different": neither}


def _where(model):
    try:
        from .models import where
        return str(where(model))
    except Exception:  # noqa: BLE001
        return None


def key_model(cache, inputs, candidates):
    """The model name a judge task used in its pair keys (the runtime's name: a hub id or a local copy's path; the
    calibration record does not store it): the candidate that finds the most pairs of `inputs` in `cache`."""
    from .judge import norm, pair_key
    best, hits = None, -1
    for m in dict.fromkeys(c for c in candidates if c):
        n = 0
        for p in inputs:
            texts = p["texts"]
            for i in range(len(texts)):
                for j in range(i + 1, len(texts)):
                    if norm(texts[i]) != norm(texts[j]) and pair_key(m, p["problem"], texts[i], texts[j]) in cache.data:
                        n += 1
        if n > hits:
            best, hits = m, n
    return best


def run_judge2(ctx, t, out):
    """The registered judge's task with the second judge model (run_judge with params judge_model), then the
    agreement with the registered judge's judgments of the same pairs (task params compare)."""
    from .grid import PAIR, calibration_inputs, judge_inputs, judge_sets, run_judge
    from .judge import Cache
    p, J = t["params"], ctx.cfg["judge"]
    result = run_judge(ctx, t, out)
    first = ctx.complete(p["compare"])
    if p["on"] == "calibration":
        if not result.get("available"):
            return result
        groups = {"calibration": calibration_inputs(ctx)[2]}
    else:
        groups = {name: judge_inputs(ctx, rows, ids, question, samples=J["samples"], key=key, field=field)
                  for name, (rows, ids, question, key, field) in judge_sets(ctx, p).items()}
    c1 = Cache(ctx.runs / PAIR / p["compare"] / "judgments.jsonl")
    c2 = Cache(out / "judgments.jsonl")
    every = [x for inputs in groups.values() for x in inputs]
    stand_in = [getattr(getattr(ctx, f, None), "name", None) for f in ("judge_factory", "judge2_factory")]   # tests
    m1 = key_model(c1, every, [first.get("judge"), J["model"], _where(J["model"])] + stand_in)
    m2 = key_model(c2, every, [result.get("judge"), p["judge_model"], _where(p["judge_model"])] + stand_in)
    agree = {name: agreement(inputs, c1, m1, c2, m2) for name, inputs in groups.items()}
    return {**result, "first_judge": m1, "second_judge": m2, "first_task": p["compare"],
            "first_approaches": first.get("approaches"), "agreement": agree,
            **{k: p[k] for k in ("judge2_study", "judge2_condition", "judge2_seed") if k in p}}


def run_judge2_decide(ctx, t, out):
    """The pilot rule and gate re-run with the second judge's approach counts (accuracy, floor and equation sets as
    in pilot/decide). Recorded only: the main study keeps the registered decision."""
    from . import pilot
    from .grid import pilot_counts
    first = ctx.complete("pilot/decide")
    keys = [s["key"] for s in pilot.settings(ctx.cfg)]
    stats = {}
    for k in keys:
        j = ctx.complete(f"{V}/judge2/pilot/judge/{k}")
        stats[k] = {**first["stats"][k], "approaches": j["approaches"], "problems_with_2_correct": j["problems"]}
    decision = pilot.decide(stats, ctx.cfg, pilot_counts(ctx, keys, prefix=f"{V}/judge2/pilot"))
    d1 = first["decision"]
    same = {"diffusion": decision["diffusion"]["chosen"] == d1["diffusion"]["chosen"],
            "ar_prime": decision["ar_prime"]["chosen"] == d1["ar_prime"]["chosen"],
            "gate": decision["gate"]["passed"] == d1["gate"]["passed"]}
    # rank agreement of the 25 settings' approach counts under the two judges
    from .analysis import spearman
    pairs = [(first["stats"][k]["approaches"], stats[k]["approaches"]) for k in keys
             if first["stats"][k]["approaches"] is not None and stats[k]["approaches"] is not None]
    rho = spearman(*zip(*pairs)) if len(pairs) >= 3 else None
    record = {"judge": judge2_model(ctx.cfg), "stats": stats, "decision": decision, "first_decision": d1,
              "same_as_first": same, "settings_spearman": rho, "settings": len(pairs)}
    write_json(out / "decision.json", record)
    return record


# ================================================================ X3 data fit
def fit_tasks(ctx):
    from .grid import size_factor, studies, task
    cfg = ctx.cfg
    e, F = cfg["estimates_hours"], vcfg(cfg)["fit"]
    gs = cfg["generation"]["generation_seed"]
    k = cfg["selection"]["k"]
    out = []
    for st in studies(cfg, ctx):
        if st["name"] not in F.get("studies", []):
            continue
        tn = st["task"]
        pool_n = len(ctx.pool(tn)[0])
        tokens = pool_n * 0.8 * (1 + 3 * k) * e["target_tokens_per_example"][tn]   # planning: |I| about 0.8 of the pool
        out.append(task(f"{V}/fit/{tag(st['student'])}/{tn}", "v03-fit", "fit",
                        deps=[f"data/{tn}", f"select/{tn}/g{gs}"],
                        hours=e["student_sft_per_million_target_tokens"] / 3 * tokens / 1e6 * size_factor(cfg, st["student"])
                        + 0.05, fit_study=st["name"], student=st["student"], task=tn, gen_seed=gs, models=[st["student"]]))
    return out


def run_fit(ctx, t, out):
    """Token log-likelihood of each source's SFT examples under the base student (the student's fresh LoRA adapter
    has B = 0, so it computes the base model): on the intersection problems, the reference and the k selected
    solutions of Dream, AR and AR' (the examples conditions D / B / C / C' add), in the student's SFT format (prompt =
    the student prompt, target = solution + end token). Per source: examples, mean target tokens, mean token NLL
    (summed NLL / summed tokens), mean per-example NLL per token, and the per-problem paired difference to the
    reference."""
    import torch
    from .grid import PAIR, SOURCES, student_runtime
    from .util import mean
    p = t["params"]
    rt = student_runtime(ctx, p["student"], p["task"], 0)
    rt.reset_adapter()   # the fresh adapter (B = 0): the base student
    sel = read_json(ctx.runs / PAIR / f"select/{p['task']}/g{p['gen_seed']}" / "selected.json")
    inter = sel["intersection"]
    batches = {"reference": [(pid, ctx.dataset.problem(pid)["solution"]) for pid in inter]}
    for src in SOURCES:
        batches[src] = [(pid, x) for pid in inter for x in sel["selected"][pid][src]]
    micro = int(vcfg(ctx.cfg)["fit"].get("micro_batch", 16))
    res, per_problem = {}, {}
    for src, items in batches.items():
        pairs = [(rt.prompt_ids(ctx.dataset.problem(pid)), rt.target_ids(text)) for pid, text in items]
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
        nll = [None] * len(pairs)
        with torch.no_grad():
            for s in range(0, len(order), 256):
                part = order[s:s + 256]
                lps = rt.token_logprobs([pairs[i] for i in part], micro_batch=micro)
                for i, lp in zip(part, lps):
                    nll[i] = (-float(lp.float().sum()), len(lp))
                ctx.report(stage=f"log-likelihood {src}", done=s + len(part), total=len(order))
        tok = sum(n for _, n in nll)
        res[src] = {"examples": len(items), "mean_target_tokens": tok / len(items) if items else None,
                    "token_nll": sum(v for v, _ in nll) / tok if tok else None,
                    "example_nll_per_token": mean([v / n for v, n in nll if n])}
        by = {}
        for (pid, _), (v, n) in zip(items, nll):
            by.setdefault(pid, []).append(v / n if n else 0.)
        per_problem[src] = {pid: mean(v) for pid, v in by.items()}
    paired = {}
    for src in SOURCES:
        d = [per_problem[src][pid] - per_problem["reference"][pid] for pid in inter
             if pid in per_problem[src] and pid in per_problem["reference"]]
        paired[f"{src} - reference"] = {"problems": len(d), "mean": mean(d) if d else None}
    write_json(out / "per_problem.json", per_problem)
    return {"study": p["fit_study"], "student": p["student"], "task": p["task"], "intersection": len(inter),
            "sources": res, "paired_per_problem": paired, "per_problem_sha256": sha256_file(out / "per_problem.json")}


# ================================================================ queue
def v03_tasks(ctx):
    if not enabled(ctx.cfg):
        return []
    C = vcfg(ctx.cfg)
    out = []
    if C.get("long_rl"):
        out += long_tasks(ctx)
    if C.get("judge2"):
        out += judge2_tasks(ctx)
    if C.get("fit"):
        out += fit_tasks(ctx)
    return out


class V03Stop(RuntimeError):
    """The v0.3 tasks cannot be listed or run as registered; retrying does not help."""


def run_error(ctx, t, out):
    raise V03Stop(f"the sft-diffusion-v0.3 tasks could not be listed: {t['params']['error']} (fix the code or "
                  "configs/main.json v03; the main study is not affected)")


EXECUTORS = {"judge2": run_judge2, "judge2_decide": run_judge2_decide, "fit": run_fit, "v03_error": run_error}


# ================================================================ analysis
def analysis(ctx, values, alpha=0.05):
    """Tests and records of v0.3 (configs/prereg.json "v03"). values: analysis.collect (evaluations keyed by study,
    phase, condition, seed; the long runs are study long_rl.name)."""
    from . import stats as st_
    from .analysis import holm_family, supported, test
    from .util import mean
    cfg = ctx.cfg
    if not enabled(cfg):
        return None
    out = {}
    lst = long_study(cfg, ctx)
    if lst is not None:
        name, seeds, main = lst["name"], lst["seeds"], lst["main"]
        vals = dict(values)
        r = holm_family(vals, name, {"H7a": ("grpo", "pass@1", "B", "D"), "H7b": ("grpo", "pass@1", "B", "Cp")},
                        seeds, alpha)
        auc = test(vals, name, "grpo", "auc", "B", "A", margin=1.0, seeds=seeds)
        auc["supported"] = supported(auc, alpha)
        r["AUC B-A>-1 at end"] = auc
        # budget control (recorded): B after the main run's updates against A after the long run's updates
        for (s_, phase, cond, seed), c in values.items():
            if s_ == main and phase == "grpo" and cond == "B":
                vals[("budget", "grpo", "B200", seed)] = c
            if s_ == name and phase == "grpo" and cond == "A":
                vals[("budget", "grpo", "Along", seed)] = c
        budget = test(vals, "budget", "grpo", "pass@1", "B200", "Along", seeds=seeds)
        budget["supported"] = supported(budget, alpha)
        budget["comparison"] = f"B after {cfg['grpo']['updates']} - A after {long_updates(cfg)} updates"
        budget_ni = test(vals, "budget", "grpo", "pass@1", "B200", "Along", seeds=seeds, margin=1.0)
        budget_ni["supported"] = supported(budget_ni, alpha)
        r["budget B(main) - A(long)"] = budget
        r["budget B(main) - A(long) > -1"] = budget_ni
        # change from the main run's end to the long run's end, per condition (descriptive)
        change = {}
        for cond in vcfg(cfg)["long_rl"]["conditions"]:
            d = [100 * (values[(name, "grpo", cond, s)]["pass@1"] - values[(main, "grpo", cond, s)]["pass@1"])
                 for s in seeds if (name, "grpo", cond, s) in values and (main, "grpo", cond, s) in values]
            change[cond] = {"n": len(d), "mean": mean(d) if d else None,
                            "sd": st_.paired_t(d)["sd"] if len(d) >= 2 else None}
        r["pass@1 long - main"] = change
        # held-out tracking curves (mean over seeds) and training-batch reward per 25-update window, kept apart
        curves = {}
        for st, cond, seed, rid in long_runs(cfg, ctx):
            tr = ctx.complete(f"{rid}/track") or {}
            g = ctx.complete(rid) or {}
            row = curves.setdefault(cond, {})
            for snap in tr.get("snapshots", []):
                q = row.setdefault(snap["step"], {"heldout_pass@1": [], "heldout_pass@16": [], "train_reward": []})
                q["heldout_pass@1"].append(100 * snap["pass@1"])
                pk = snap.get("pass@k") or []
                if len(pk) >= 16:
                    q["heldout_pass@16"].append(100 * pk[15])
            for w in g.get("curve") or []:
                q = row.setdefault(w["updates"][1], {"heldout_pass@1": [], "heldout_pass@16": [], "train_reward": []})
                q["train_reward"].append(w["reward"])
        r["curves"] = {c: {str(s): {k: (mean(v) if v else None) for k, v in q.items()} | {"n": len(q["heldout_pass@1"])}
                           for s, q in sorted(steps.items())} for c, steps in curves.items()}
        out["long_rl"] = r
    if vcfg(cfg).get("judge2"):
        J2 = {"model": judge2_model(cfg), "calibration": ctx.complete(f"{V}/judge2/calibration"),
              "pilot": ctx.complete(f"{V}/judge2/pilot/decide")}
        j2vals, pooled = {}, {"pairs": 0, "agree": 0., "kappa": []}
        for t in judge2_tasks(ctx):
            c = ctx.complete(t["id"])
            if c is None or t["kind"] != "judge2":
                continue
            for a in (c.get("agreement") or {}).values():
                if a.get("pairs"):
                    pooled["pairs"] += a["pairs"]
                    pooled["agree"] += a["agreement"] * a["pairs"]
                    if a.get("kappa") is not None:
                        pooled["kappa"].append(a["kappa"])
            if "judge2_study" in c:
                j2vals[(c["judge2_study"], "sft", c["judge2_condition"], c["judge2_seed"])] = {"approaches": c["approaches"]}
        J2["agreement_pooled"] = {"pairs": pooled["pairs"],
                                  "agreement": pooled["agree"] / pooled["pairs"] if pooled["pairs"] else None,
                                  "mean_task_kappa": mean(pooled["kappa"]) if pooled["kappa"] else None,
                                  "tasks_with_kappa": len(pooled["kappa"])}
        h8 = {}
        from .grid import studies
        for st in studies(cfg, ctx):
            if st["name"] not in vcfg(cfg)["judge2"].get("studies", []):
                continue
            tests = {f"approaches(judge 2) B-{y}": test(j2vals, st["name"], "sft", "approaches", "B", y, seeds=st["seeds"])
                     for y in ("Cp", "A")}
            ps = [v["p"] for v in tests.values()]
            h8[st["name"]] = {"tests": tests,
                              "supported": None if any(x is None for x in ps) else all(x < alpha for x in ps)}
        J2["H8"] = h8
        out["judge2"] = J2
    if vcfg(cfg).get("fit"):
        out["fit"] = {t["params"]["fit_study"]: ctx.complete(t["id"]) for t in fit_tasks(ctx)}
    return out


def text(r):
    from .analysis import fmt, test_line
    lines = ["\n== sft-diffusion-v0.3 additions (docs/DESIGN-v0.3.md; registered 2026-12-08)"]
    if not r:
        return lines + ["  disabled (v03.enabled false)"]
    L = r.get("long_rl")
    if L:
        lines.append("  X1 long RL (same SFT checkpoints, same schedule continued; held-out tracking every 25 updates):")
        lines.append(test_line("H7a pass@1 end B-D", L["H7a"]))
        lines.append(test_line("H7b pass@1 end B-C'", L["H7b"]))
        lines.append(test_line("AUC end B-A>-1", L["AUC B-A>-1 at end"]))
        lines.append(test_line("budget B(main)-A(long)", L["budget B(main) - A(long)"]))
        lines.append(test_line("budget B(main)-A(long)>-1", L["budget B(main) - A(long) > -1"]))
        for cond, v in L["pass@1 long - main"].items():
            lines.append(f"    pass@1 long - main {cond:<3} mean {fmt(v['mean'])} sd {fmt(v['sd'])} n {v['n']}")
        for cond, steps in L["curves"].items():
            for step, v in steps.items():
                lines.append(f"    {cond:<3} u{step:<4} held-out p@1 {fmt(v['heldout_pass@1'])}  p@16 "
                             f"{fmt(v['heldout_pass@16'])}  training-batch reward {fmt(v['train_reward'], 3)}")
    J = r.get("judge2")
    if J:
        lines.append(f"  X2 second judge {J['model']}:")
        cal = J.get("calibration")
        if cal and cal.get("available"):
            lines.append(f"    calibration: exact {fmt(cal['exact_count_agreement'], 3)}, within one "
                         f"{fmt(cal['within_one'], 3)}, all-distinct kappa {fmt(cal['all_distinct_kappa'], 3)}")
        a = J["agreement_pooled"]
        lines.append(f"    pairwise agreement with Qwen3-14B: {a['pairs']} pairs, agreement {fmt(a['agreement'], 3)}, "
                     f"mean task kappa {fmt(a['mean_task_kappa'], 3)} ({a['tasks_with_kappa']} tasks)")
        p = J.get("pilot")
        if p:
            lines.append(f"    pilot rule with judge 2: Dream {p['decision']['diffusion']['chosen']}, AR' "
                         f"{p['decision']['ar_prime']['chosen']}, gate {'passed' if p['decision']['gate']['passed'] else 'failed'};"
                         f" same as registered judge: {p['same_as_first']}; settings Spearman {fmt(p['settings_spearman'], 3)}")
        for name, h in J["H8"].items():
            for k, v in h["tests"].items():
                lines.append(test_line(f"H8 {name} {k}", v))
            lines.append(f"    H8 {name} both reject: {h['supported']}")
    F = r.get("fit")
    if F:
        lines.append("  X3 base-student log-likelihood of the SFT data on the intersection (token NLL, nats):")
        for name, c in F.items():
            if not c:
                lines.append(f"    {name}: not measured yet")
                continue
            parts = "  ".join(f"{s} {fmt(v['token_nll'], 3)} ({fmt(v['mean_target_tokens'], 0)} tok)"
                              for s, v in c["sources"].items())
            lines.append(f"    {name} (|I| {c['intersection']}): {parts}")
    return lines
