"""Stage 0 generator pilot (design v0.2.0 "0단계"; manuscript eb69f37 Sec. 3.2), fixed before any run.

Problems: `pilot.problems` (200) drawn with a fixed seed from the MATH training pool; `pilot.samples` (16) samples per
problem and setting, from the generators fine-tuned on the MATH references (gen-sft/<g>/math). The settings chosen
here are used for both tasks (GSM8K and MATH) of the main study.
Grid (widened for diversity 2026-12-03, before any run): Dream alg in {origin, entropy, maskgit_plus} x alg_temp in
{0, 0.5, 1.0} x temperature in {0.6, 1.0, 1.2}, origin only at alg_temp 0 (it ignores alg_temp), so 3 + 2 x 3 x 3 = 21
settings; top-p 0.95, steps = generation length, float64 token draws. The added settings (temperature 1.2, as for AR,
and the more random unmasking order alg_temp 1.0) give the rule more diverse candidates; the accuracy floor is
unchanged. AR temperature in {0.6, 1.0, 1.2} with the
standard prompt and temperature 1.0 with the "different method" prompt (prompts.py), top-p 0.95.
Per setting: accuracy = share of correct samples (answer rule; for infilling: verified body), approach count
(judge.py: mean over problems with >= 2 verified solutions of the number of approach groups), distinct equation sets
(mean over the same problems), unfinished share. Recorded next to the gate, without deciding anything: the two
settings' approach counts on the problems where both have >= 2 verified solutions (judge.common_subset).

Selection rule: a = accuracy of AR at temperature 1.0 with the standard prompt; floor = a - 5 points. Separately for
the 21 Dream settings and the 4 AR settings, the setting with the largest approach count among those with accuracy
>= floor (ties: higher accuracy, then grid order); if no setting reaches the floor, the most accurate one (recorded).
The AR setting chosen is AR' (condition C'); condition C always uses AR at temperature 1.0, standard prompt.
Gate: passed when the approach count of the chosen Dream setting is larger than that of AR' (both satisfy the floor,
or are recorded as not satisfying it). If it fails, the same pilot (same problems, same 21 Dream settings) is run once
with answer-conditioned infilling and the same rule and gate are applied (floor and AR' unchanged). Main study:
gate passed -> Dream at its chosen setting; else infilling passed -> Dream with infilling at the infilling choice;
else Dream at the first chosen setting, the premise recorded as not supported (negative result) and training the
student as a diffusion model registered as a follow-up. The main study runs in every case.
"""
from __future__ import annotations

from .util import draw


def fmt_num(x):
    return f"{float(x):g}"


def settings(cfg, *, infill=False):
    """Ordered list of pilot settings: {"key", "generator", ...sampler fields}."""
    P = cfg["pilot"]
    out = []
    if not infill:
        A = P["ar"]
        for t in A["temperature"]:
            out.append({"key": f"ar-t{fmt_num(t)}", "generator": "ar", "temperature": float(t), "top_p": A["top_p"],
                        "prompt": "standard"})
        I = A["instructed"]
        out.append({"key": f"ar-different-t{fmt_num(I['temperature'])}", "generator": "ar",
                    "temperature": float(I["temperature"]), "top_p": A["top_p"], "prompt": "different",
                    "window": int(I["window"])})
    D = P["diffusion"]
    for alg in D["alg"]:
        for at in D["alg_temp"]:
            if alg == "origin" and at != D["alg_temp"][0]:
                continue   # origin ignores alg_temp: one alg_temp only, no duplicate sampler
            for t in D["temperature"]:
                out.append({"key": f"dream{'-infill' if infill else ''}-{alg}-at{fmt_num(at)}-t{fmt_num(t)}",
                            "generator": "diffusion", "alg": alg, "alg_temp": float(at), "temperature": float(t),
                            "top_p": D["top_p"], "infill": bool(infill)})
    return out


def reference_key(cfg):
    return f"ar-t{fmt_num(cfg['pilot']['reference_temperature'])}"


def problems(cfg, pool_ids):
    P = cfg["pilot"]
    n = min(int(P["problems"]), len(pool_ids))
    return draw(pool_ids, n, P["seed"], "pilot", P["task"])


def choose(stats, keys, floor):
    """The rule above over `keys`; returns (key, record of the choice)."""
    eligible = [k for k in keys if stats[k]["accuracy"] is not None and stats[k]["accuracy"] >= floor - 1e-12]
    fallback = not eligible
    if fallback:
        eligible = [max(keys, key=lambda k: (stats[k]["accuracy"] or 0., -keys.index(k)))]

    def rank(k):
        a = stats[k]["approaches"]
        return (a if a is not None else float("-inf"), stats[k]["accuracy"] or 0., -keys.index(k))
    best = max(eligible, key=rank)
    return best, {"chosen": best, "eligible": eligible, "no_setting_reached_floor": fallback,
                  "approaches": stats[best]["approaches"], "accuracy": stats[best]["accuracy"]}


def decide(stats, cfg, counts=None):
    """First decision (standard sampling): {"reference", "floor", "diffusion", "ar_prime", "gate"}. counts: optional
    {setting key: {problem id: approach count}} (judge.problem_counts) for the secondary common-subset comparison."""
    ref = reference_key(cfg)
    floor = stats[ref]["accuracy"] - cfg["pilot"]["floor_points"] / 100.
    all_settings = settings(cfg)
    dream_keys = [s["key"] for s in all_settings if s["generator"] == "diffusion"]
    ar_keys = [s["key"] for s in all_settings if s["generator"] == "ar"]
    d, drec = choose(stats, dream_keys, floor)
    a, arec = choose(stats, ar_keys, floor)
    return {"reference": ref, "reference_accuracy": stats[ref]["accuracy"], "floor": floor,
            "diffusion": drec, "ar_prime": arec, "gate": gate(stats, d, a, counts)}


def gate(stats, dream_key, ar_key, counts=None):
    d, a = stats[dream_key]["approaches"], stats[ar_key]["approaches"]
    passed = d is not None and a is not None and d > a
    out = {"passed": bool(passed), "diffusion": dream_key, "ar_prime": ar_key, "diffusion_approaches": d,
           "ar_prime_approaches": a, "difference": None if d is None or a is None else d - a}
    if counts is not None and dream_key in counts and ar_key in counts:
        # secondary, recorded only (the gate above decides): both settings on the problems where each has >= 2
        from .judge import common_subset
        ids, (cd, ca) = common_subset([counts[dream_key], counts[ar_key]])
        out["common_subset"] = {"problems": len(ids), "diffusion_approaches": cd, "ar_prime_approaches": ca,
                                "difference": None if cd is None or ca is None else cd - ca}
    return out


def decide_infill(stats, cfg, first, counts=None):
    keys = [s["key"] for s in settings(cfg, infill=True)]
    k, rec = choose(stats, keys, first["floor"])
    return {"diffusion": rec, "gate": gate(stats, k, first["ar_prime"]["chosen"], counts)}


def final(first, infill=None):
    """The settings the main study uses, from the first decision and (when run) the infilling decision."""
    if first["gate"]["passed"]:
        diffusion, mode, outcome = first["diffusion"]["chosen"], "standard", "gate passed"
    elif infill is not None and infill["gate"]["passed"]:
        diffusion, mode, outcome = infill["diffusion"]["chosen"], "infill", "gate failed; passed with infilling"
    else:
        diffusion, mode = first["diffusion"]["chosen"], "standard"
        outcome = ("gate failed twice (standard and infilling): premise not supported; main study run unchanged and "
                   "reported as a negative result; student-as-diffusion registered as follow-up")
    return {"diffusion": diffusion, "diffusion_mode": mode, "ar": first["reference"],
            "ar_prime": first["ar_prime"]["chosen"], "outcome": outcome,
            "negative": not first["gate"]["passed"] and not (infill is not None and infill["gate"]["passed"])}


def setting_by_key(cfg, key):
    for s in settings(cfg) + settings(cfg, infill=True):
        if s["key"] == key:
            return s
    raise KeyError(key)
