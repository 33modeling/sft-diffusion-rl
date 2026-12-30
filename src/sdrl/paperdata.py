"""Values the manuscript still lacked after the report of 2026-12-20 (code 75b3ba2), printed by `run.sh report` in the
section "== manuscript values". Analysis only: every value is read from files the finished tasks stored; nothing is
sampled, trained or judged here, no task is added and nothing decides anything. A part whose files are absent prints
"not stored" with the path it looked for; an error in one part never breaks the others or the report.

Every data line starts with the tag of its part, so the section can be read by a script:
  AUC      pass@k curve per study, phase (sft = before RL, k = 1..16; grpo = after RL, k = 1..64) and condition:
           mean, lowest and highest seed, in points (eval COMPLETE "pass@k")
  INTER    pass@1 per MATH level of the primary study: mean accuracy over all samples of the problems of that level
           (eval.rows.jsonl.gz of every run), then mean / sd / min / max over seeds
  TRACK    held-out tracking values every 25 updates with the range over seeds (track task; approaches from
           track/judge), the training-batch reward and identical-reward groups of every update (GRPO COMPLETE
           "train_rewards"), and the share of different pairs at the tracked updates (postreg.pair_shares)
  GEN      SFT examples, updates and target tokens per condition (SFT COMPLETE), and the examples and target tokens
           of one epoch by source (sft-data.jsonl of one seed: the data file is the same for every seed)
  EX       candidate worked examples from the sampler-selection problems: problem, reference, and per source (chosen
           Dream setting, AR, AR') the judge's groups with one solution per group
  RLGAIN   the held-out tracking values of the contrast conditions (v0.6 study)
  LONGRL   pass@1 and AUC on the full evaluation after the long RL run, per condition and seed
  FIT      per-problem paired difference of the token NLL to the reference (v03/fit per_problem.json)
  COMPUTE  measured GPU hours per study and condition (runs/queue-logs; finished tasks only)
  ZERO     pilot-type settings with accuracy below 1%: length and answer statistics of their stored samples and a
           few raw generations with the verifier's verdict (the chosen Dream setting is printed next to them)
Texts are JSON strings on one line (newlines as \\n); "chars" is the full length when a text is cut.
"""
from __future__ import annotations

import gzip
import json
from statistics import median, stdev

from .util import mean, read_json

TITLE = "\n== manuscript values (read from stored outputs; analysis only, decides nothing; src/sdrl/paperdata.py)"
ZERO_BELOW = 0.01          # a setting is listed under ZERO when its sample accuracy is below this
EX_CANDIDATES = 6
EX_TEXT = 1200             # characters of a solution printed in EX
RAW_HEAD, RAW_TAIL = 260, 140
PILOT_PREFIXES = ("pilot", "v04/pilot", "v05/pilot", "v07/pilot", "planned/pilot")


def spread(values, scale=1.0):
    v = [float(x) * scale for x in values if x is not None]
    if not v:
        return {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
    return {"mean": mean(v), "sd": stdev(v) if len(v) >= 2 else None, "min": min(v), "max": max(v), "n": len(v)}


def quantile(sorted_values, q):
    if not sorted_values:
        return None
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def cut(text, limit):
    text = str(text)
    return text if len(text) <= limit else text[:limit]


def quote(text):
    return json.dumps(text, ensure_ascii=False)


def rows_of(path):
    """Rows of a .jsonl.gz file, one at a time (an evaluation file holds 32,000 responses)."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def part(fn, *args):
    try:
        return fn(*args)
    except Exception as e:   # one part never breaks the others or the report
        return {"error": f"{type(e).__name__}: {e}"[:300]}


# ---------------------------------------------------------------- AUC
def passk(result):
    """{study: {"<phase> <condition>": {"k", "n", "mean", "min", "max"}}} in points, from the per-seed lists."""
    out = {}
    for name, r in (result.get("studies") or {}).items():
        for key, seeds in sorted((r.get("per_seed") or {}).items()):
            curves = [v["pass@k"] for v in seeds.values() if v.get("pass@k")]
            if not curves:
                continue
            k = min(map(len, curves))
            cols = [[100 * c[i] for c in curves] for i in range(k)]
            out.setdefault(name, {})[key] = {"k": k, "n": len(curves), "mean": [mean(c) for c in cols],
                                             "min": [min(c) for c in cols], "max": [max(c) for c in cols]}
    return out


# ---------------------------------------------------------------- INTER
def levels(ctx, study_name="primary"):
    """Per-level pass@1 of the primary study from the stored evaluation rows; None when the evaluation set has no
    level (GSM8K)."""
    from .grid import PAIR, grpo_id, label, sft_id, studies
    cfg = ctx.cfg
    st = next((s for s in studies(cfg, ctx) if s["name"] == study_name), None)
    if st is None:
        return None
    set_name = cfg["tasks"][st["task"]]["eval_set"]
    level = {r["id"]: r.get("level") for r in ctx.dataset.eval_set(set_name, cfg["eval"].get("limit"))}
    if not any(v is not None for v in level.values()):
        return None
    count = {}
    for v in level.values():
        count[str(v)] = count.get(str(v), 0) + 1
    out = {"study": study_name, "set": set_name, "problems": dict(sorted(count.items())), "phases": {}, "missing": []}
    for phase, rid_of in (("sft", sft_id), ("grpo", grpo_id)):
        for cond in cfg["conditions"]:
            per_seed = {}
            for seed in st["seeds"]:
                tid = rid_of(st, cond, seed) + "/eval"
                path = ctx.runs / PAIR / tid / "eval.rows.jsonl.gz"
                if ctx.complete(tid) is None or not path.exists():
                    out["missing"].append(tid)
                    continue
                acc = {}
                for r in rows_of(path):
                    a = acc.setdefault(str(level.get(r["id"])), [0, 0])
                    a[0] += int(r["correct"])
                    a[1] += 1
                per_seed[str(seed)] = {lv: 100 * c / n for lv, (c, n) in acc.items() if n}
            if per_seed:
                out["phases"].setdefault(phase, {})[label(cond)] = {
                    lv: {**spread([v.get(lv) for v in per_seed.values()]),
                         "per_seed": {s: v.get(lv) for s, v in per_seed.items()}} for lv in sorted(count)}
    return out


# ---------------------------------------------------------------- TRACK, RLGAIN
def heldout(records):
    """{study: {condition: {update: {"pass@1", "pass@16", "approaches": spread}}}} from the intermediate records."""
    from .analysis import HELDOUT_SERIES
    raw = {}
    for r in records or []:
        for p in (r.get(HELDOUT_SERIES) or {}).get("points") or []:
            row = raw.setdefault(r["study"], {}).setdefault(r["condition"], {}).setdefault(
                int(p["update"]), {"pass@1": [], "pass@16": [], "approaches": []})
            row["pass@1"].append(p.get("pass@1"))
            row["pass@16"].append(p.get("pass@16"))
            row["approaches"].append(p.get("approaches"))
    return {study: {cond: {u: {"pass@1": spread(v["pass@1"], 100), "pass@16": spread(v["pass@16"], 100),
                               "approaches": spread(v["approaches"])} for u, v in sorted(steps.items())}
                    for cond, steps in conds.items()} for study, conds in raw.items()}


def train_series(records, study_name="primary"):
    """{condition: {"updates", "n", "reward": {mean, min, max: [per update]}, "identical_groups": ...}} of one study:
    the training-batch values of every update, over the seeds that have that update."""
    from .analysis import TRAIN_SERIES
    raw = {}
    for r in records or []:
        if r["study"] != study_name:
            continue
        for p in (r.get(TRAIN_SERIES) or {}).get("points") or []:
            row = raw.setdefault(r["condition"], {}).setdefault(int(p["update"]), {"reward": [], "identical_groups": []})
            row["reward"].append(p.get("reward_mean"))
            row["identical_groups"].append(p.get("identical_groups"))
    out = {}
    for cond, steps in raw.items():
        updates = sorted(steps)
        entry = {"updates": updates, "n": [len([x for x in steps[u]["reward"] if x is not None]) for u in updates]}
        for name in ("reward", "identical_groups"):
            cols = [spread(steps[u][name]) for u in updates]
            entry[name] = {k: [c[k] for c in cols] for k in ("mean", "min", "max")}
        out[cond] = entry
    return out


def tracking_shares(ctx, result):
    """{study: {condition: {update: spread of the share of different pairs over seeds}}} at the tracked updates."""
    from .grid import build_queue, label
    stored = (((result.get("postreg") or {}).get("different_share") or {}).get("tracking")) or {}
    if not stored:
        return {}
    params = {t["id"]: t["params"] for t in build_queue(ctx) if t["kind"] == "judge" and t["id"] in stored}
    raw = {}
    for tid, sets in stored.items():
        p = params.get(tid)
        if p is None:
            continue
        for name, s in sets.items():
            if not name.startswith("u") or not name[1:].isdigit():
                continue
            raw.setdefault(p["study"], {}).setdefault(label(p["condition"]), {}).setdefault(int(name[1:]), []).append(
                s.get("different_share"))
    return {study: {cond: {u: spread(v) for u, v in sorted(steps.items())} for cond, steps in conds.items()}
            for study, conds in raw.items()}


# ---------------------------------------------------------------- GEN
def sft_data(ctx):
    """Per study and condition: the SFT runs' examples per epoch, updates and target tokens (mean over the finished
    runs), and one epoch's examples and target tokens by source from the stored data file of one seed."""
    from .grid import PAIR, label, sft_id, studies
    cfg = ctx.cfg
    out = {}
    for st in studies(cfg, ctx):
        for cond in cfg["conditions"]:
            done = {s: ctx.complete(sft_id(st, cond, s)) for s in st["seeds"]}
            done = {s: c for s, c in done.items() if c is not None}
            entry = {"runs": len(done)}
            for k in ("examples_per_epoch", "updates", "target_tokens"):
                vals = [c[k] for c in done.values() if c.get(k) is not None]
                entry[k] = mean(vals) if vals else None
            entry["epoch"], entry["epoch_from"] = None, None
            for s in done:
                path = ctx.runs / PAIR / sft_id(st, cond, s) / "sft-data.jsonl"
                if not path.exists():
                    continue
                by = {}
                with open(path) as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        a = by.setdefault(r["source"], [0, 0])
                        a[0] += 1
                        a[1] += len(r["target_ids"])
                entry["epoch"] = {src: {"examples": n, "target_tokens": tok} for src, (n, tok) in sorted(by.items())}
                entry["epoch_from"] = f"s{s}"
                break
            out.setdefault(st["name"], {"task": st["task"], "student": st["student"], "conditions": {}})[
                "conditions"][label(cond)] = entry
    return out


# ---------------------------------------------------------------- EX
def pilot_rows(ctx, prefix, key):
    from .grid import PAIR
    rows = []
    for path in sorted((ctx.runs / PAIR / prefix / "gen" / key).glob("shard*/samples.jsonl.gz")):
        rows += list(rows_of(path))
    return rows


def examples(ctx, result, limit=EX_CANDIDATES):
    """Candidate worked examples: sampler-selection problems where the chosen Dream setting, AR and AR' each have at
    least judge.min_correct verified solutions among the first judge.samples samples, with the judge's stored groups.
    Order: problems where Dream has two or more groups first, then the shortest texts (so few are cut)."""
    from .diversity import distinct_equation_sets, equations
    from .grid import PAIR
    final = ((result.get("pilot") or {}).get("final")) or {}
    roles = [("Dream", final.get("diffusion")), ("AR", final.get("ar")), ("AR'", final.get("ar_prime"))]
    if not all(k for _, k in roles):
        return {"note": "the pilot's final choice is not written yet"}
    J = ctx.cfg["judge"]
    data = {}
    for role, key in roles:
        cpath = ctx.runs / PAIR / "pilot" / "judge" / key / "clusters.json"
        rows = pilot_rows(ctx, "pilot", key)
        if not rows or not cpath.exists():
            return {"note": f"not stored: samples or judge groups of {key} ({cpath})"}
        clusters = read_json(cpath).get("pilot", {})
        by = {}
        for r in rows:
            if r["verified"] and r["j"] < J["samples"]:
                by.setdefault(r["pid"], []).append(r)
        data[role] = (key, {pid: sorted(v, key=lambda r: r["j"]) for pid, v in by.items()}, clusters)
    common = None
    for role, (key, by, clusters) in data.items():
        ok = {pid for pid, v in by.items() if len(v) >= J["min_correct"] and pid in clusters
              and sum(len(g) for g in clusters[pid]["groups"]) == len(v)}
        common = ok if common is None else common & ok
    cands = []
    for pid in sorted(common or ()):
        p = ctx.dataset.problem(pid)
        sources, size = [], len(p["question"]) + len(p.get("solution") or "")
        for role, (key, by, clusters) in data.items():
            texts = [r["text"] for r in by[pid]]
            groups = []
            for g in clusters[pid]["groups"]:
                first = by[pid][g[0]]
                size += len(first["text"])
                groups.append({"samples": [by[pid][i]["j"] for i in g], "chars": len(first["text"]),
                               "equations": len(equations(first["text"])), "text": cut(first["text"], EX_TEXT)})
            sources.append({"role": role, "setting": key, "verified": len(texts), "groups": groups,
                            "equation_sets": distinct_equation_sets(texts)})
        cands.append({"problem": pid, "level": p.get("level"), "subject": p.get("subject"), "question": p["question"],
                      "reference": cut(p.get("solution") or "", 2 * EX_TEXT),
                      "reference_chars": len(p.get("solution") or ""), "gold": p.get("gold"), "sources": sources,
                      "_dream_groups": len(sources[0]["groups"]), "_size": size})
    cands.sort(key=lambda c: (c["_dream_groups"] < 2, c["_size"]))
    return {"problems_with_all_three": len(cands), "settings": {r: k for r, k in roles},
            "candidates": [{k: v for k, v in c.items() if not k.startswith("_")} for c in cands[:limit]]}


# ---------------------------------------------------------------- LONGRL
def long_rl(ctx, values):
    from . import v03
    from .analysis import metric
    from .grid import label
    cfg = ctx.cfg
    st = v03.long_study(cfg, ctx) if v03.enabled(cfg) else None
    if st is None:
        return None
    out = {"study": st["name"], "updates": v03.long_updates(cfg), "conditions": {}}
    for cond in v03.vcfg(cfg)["long_rl"]["conditions"]:
        per = {}
        for seed in st["seeds"]:
            c = values.get((st["name"], "grpo", cond, seed))
            if c is not None:
                per[str(seed)] = {"pass@1": metric(c, "pass@1"), "auc": metric(c, "auc"),
                                  "pass@16": metric(c, "pass@16")}
        out["conditions"][label(cond)] = {"pass@1": spread([v["pass@1"] for v in per.values()]),
                                          "auc": spread([v["auc"] for v in per.values()]),
                                          "pass@16": spread([v["pass@16"] for v in per.values()]), "per_seed": per}
    return out


# ---------------------------------------------------------------- FIT
def fit(ctx):
    """Per study and source: the distribution over intersection problems of (mean NLL per token of the source's
    solutions) - (NLL per token of the reference), from the stored per-problem values."""
    from . import v03
    from .grid import PAIR
    cfg = ctx.cfg
    if not (v03.enabled(cfg) and v03.vcfg(cfg).get("fit")):
        return None
    out = {}
    for t in v03.fit_tasks(ctx):
        name = t["params"]["fit_study"]
        path = ctx.runs / PAIR / t["id"] / "per_problem.json"
        if ctx.complete(t["id"]) is None or not path.exists():
            out[name] = {"note": f"not stored: {path}"}
            continue
        per = read_json(path)
        ref = per.get("reference") or {}
        entry = {}
        for src, vals in per.items():
            if src == "reference":
                continue
            d = sorted(vals[pid] - ref[pid] for pid in vals if pid in ref)
            if not d:
                continue
            sd = stdev(d) if len(d) >= 2 else None
            entry[src] = {"problems": len(d), "mean": mean(d), "sd": sd,
                          "se": sd / len(d) ** 0.5 if sd is not None else None, "median": median(d),
                          "q05": quantile(d, 0.05), "q25": quantile(d, 0.25), "q75": quantile(d, 0.75),
                          "q95": quantile(d, 0.95), "min": d[0], "max": d[-1],
                          "share_above_reference": sum(x > 0 for x in d) / len(d)}
        out[name] = {"sources": entry}
    return out


# ---------------------------------------------------------------- COMPUTE
def compute(ctx):
    """Measured GPU hours of the finished tasks (runs/queue-logs) per study and condition, split by task kind; tasks
    without a condition (data, generators, pilot, generation, selection, shared judges) are summed per block."""
    from .grid import build_queue, label
    by_id = {t["id"]: t for t in build_queue(ctx)}
    runs, shared, unknown = {}, {}, 0
    for log in sorted((ctx.runs / "queue-logs").glob("*.jsonl")):
        for line in log.read_text().splitlines():
            try:
                m = json.loads(line)
                hours = float(m["hours"]) * m.get("gpus", 1)
            except (ValueError, KeyError, TypeError):
                continue
            t = by_id.get(m.get("task"))
            p = (t or {}).get("params") or {}
            if t is not None and p.get("study") and p.get("condition"):
                e = runs.setdefault(p["study"], {}).setdefault(label(p["condition"]),
                                                               {"tasks": 0, "gpu_hours": 0., "seeds": set(), "kinds": {}})
                kind = t["kind"] if t["kind"] != "eval" else f"eval-{p.get('phase')}"
                kind = f"judge-{p.get('on')}" if t["kind"] == "judge" else kind
                e["tasks"] += 1
                e["gpu_hours"] += hours
                e["seeds"].add(p.get("seed"))
                e["kinds"][kind] = e["kinds"].get(kind, 0.) + hours
            else:
                if t is None:
                    unknown += 1
                b = shared.setdefault(t["block"] if t else m.get("block", "?"),
                                      {"tasks": 0, "runs": 0, "gpu_hours": 0., "_ids": set()})
                b["runs"] += 1
                b["gpu_hours"] += hours
                key = m.get("task") or (log.name, len(b["_ids"]))
                if key not in b["_ids"]:   # a task finished again (e.g. a redone annotate shard) is one task
                    b["_ids"].add(key)
                    b["tasks"] += 1
    for conds in runs.values():
        for e in conds.values():
            e["seeds"] = len(e["seeds"])
    for b in shared.values():
        b.pop("_ids")
    from .operations import measured_share
    return {"runs": runs, "shared": shared, "tasks_not_in_queue": unknown, "share": measured_share(ctx)}


# ---------------------------------------------------------------- ZERO
def setting_keys(ctx):
    """[(prefix, key)] of every pilot-type setting that has stored samples."""
    from .grid import PAIR
    out = []
    for prefix in PILOT_PREFIXES:
        base = ctx.runs / PAIR / prefix / "gen"
        if base.is_dir():
            out += [(prefix, d.name) for d in sorted(base.iterdir()) if d.is_dir()]
    return out


def setting_stats(ctx, rows, length):
    from .scoring import has_task_marker, score
    task = ctx.cfg["pilot"]["task"]
    tokens = sorted(int(r["tokens"]) for r in rows if r.get("tokens") is not None)
    texts = [str(r.get("text") or "") for r in rows]
    answered = marker = 0
    for r, text in zip(rows, texts):
        marker += bool(has_task_marker(text, task))
        answered += score(text, ctx.dataset.problem(r["pid"])["gold"])["answer"] is not None
    n = len(rows)
    return {"samples": n, "correct": sum(int(r["correct"]) for r in rows),
            "verified": sum(int(r.get("verified", 0)) for r in rows),
            "finished": sum(bool(r.get("finished")) for r in rows) / n,
            "tokens": {"mean": mean(tokens) if tokens else None, "median": median(tokens) if tokens else None,
                       "q10": quantile(tokens, 0.1), "q90": quantile(tokens, 0.9),
                       "max": tokens[-1] if tokens else None,
                       "share_at_most_8": sum(t <= 8 for t in tokens) / len(tokens) if tokens else None,
                       "share_at_length": sum(t >= length for t in tokens) / len(tokens) if tokens else None},
            "characters_mean": mean([len(x) for x in texts]), "empty_text": sum(not x.strip() for x in texts) / n,
            "answer_format": marker / n, "answer_read": answered / n, "distinct_texts": len(set(texts)) / n}


def raw_samples(ctx, rows, count=4):
    """The first sample of the first problems (and the second sample of the first problem), cut to head and tail."""
    from .scoring import score
    by = {}
    for r in rows:
        by.setdefault(r["pid"], {})[r["j"]] = r
    pids = list(by)[:count - 1]
    picks = [by[p][0] for p in pids if 0 in by[p]] + ([by[pids[0]][1]] if pids and 1 in by[pids[0]] else [])
    out = []
    for r in picks[:count]:
        text = str(r.get("text") or "")
        gold = ctx.dataset.problem(r["pid"])["gold"]
        s = score(text, gold)
        whole = len(text) <= RAW_HEAD + RAW_TAIL
        out.append({"problem": r["pid"], "j": r["j"], "tokens": r.get("tokens"), "finished": bool(r.get("finished")),
                    "correct": int(r["correct"]), "verified": int(r.get("verified", 0)), "answer_read": s["answer"],
                    "gold": gold, "chars": len(text), "head": text if whole else text[:RAW_HEAD],
                    "tail": None if whole else text[-RAW_TAIL:]})
    return out


def zero_settings(ctx, result):
    from .grid import gen_length
    length = gen_length(ctx.cfg, ctx.cfg["pilot"]["task"])
    chosen = (((result.get("pilot") or {}).get("decision") or {}).get("diffusion") or {}).get("chosen")
    out = {"below": ZERO_BELOW, "generation_length": length, "settings": {}, "checked": 0, "unreadable": []}
    for prefix, key in setting_keys(ctx):
        try:   # one setting with unreadable rows does not hide the others
            rows = pilot_rows(ctx, prefix, key)
            if not rows:
                continue
            out["checked"] += 1
            accuracy = sum(int(r["correct"]) for r in rows) / len(rows)
            if accuracy >= ZERO_BELOW and not (prefix == "pilot" and key == chosen):
                continue
            out["settings"][f"{prefix}/{key}"] = {"accuracy": accuracy, "reference": accuracy >= ZERO_BELOW,
                                                  **setting_stats(ctx, rows, length), "raw": raw_samples(ctx, rows)}
        except Exception as e:
            out["unreadable"].append(f"{prefix}/{key}: {type(e).__name__}: {e}"[:200])
    return out


# ---------------------------------------------------------------- all parts, text
def analysis(ctx, values, result):
    from . import v06
    records = result.get("intermediate") or []
    try:
        contrast = v06.study(ctx.cfg)["name"] if v06.enabled(ctx.cfg) else None
    except Exception:
        contrast = None
    return {"passk": part(passk, result), "levels": part(levels, ctx), "heldout": part(heldout, records),
            "train": part(train_series, records), "tracking_shares": part(tracking_shares, ctx, result),
            "sft_data": part(sft_data, ctx), "examples": part(examples, ctx, result),
            "contrast_study": contrast, "long_rl": part(long_rl, ctx, values), "fit": part(fit, ctx),
            "compute": part(compute, ctx), "zero": part(zero_settings, ctx, result)}


def num(v, digits=2):
    return "-" if v is None else f"{v:.{digits}f}"


def series(values, digits=2):
    return " ".join(num(v, digits) for v in values)


def stat(s, digits=2):
    return f"mean {num(s['mean'], digits)} min {num(s['min'], digits)} max {num(s['max'], digits)} n {s['n']}"


def failed(lines, tag, value):
    """True (and one line) when the part has no values."""
    if value is None:
        lines.append(f"{tag} not available (the study or the addition is not in this queue)")
        return True
    if isinstance(value, dict) and value.get("error"):
        lines.append(f"{tag} error: {value['error']}")
        return True
    return False


def heldout_lines(tag, table, studies):
    lines = []
    for study in studies:
        for cond, steps in (table.get(study) or {}).items():
            for u, v in steps.items():
                lines.append(f"{tag} heldout {study} {cond} u{u} p@1 {stat(v['pass@1'])} | p@16 {stat(v['pass@16'])}"
                             f" | appr {stat(v['approaches'], 3)}")
    return lines or [f"{tag} heldout: no tracked value stored for {', '.join(map(str, studies)) or 'any study'}"]


def text(r):
    lines = [TITLE]
    if not r:
        return lines + ["  (not computed)"]
    if r.get("error"):
        return lines + [f"  error: {r['error']}"]

    lines.append("-- AUC: pass@k in points, k = 1..K; mean, lowest and highest seed (sft = before RL, grpo = after RL)")
    v = r.get("passk")
    if not failed(lines, "AUC", v):
        if not v:
            lines.append("AUC no evaluation with a pass@k list is finished")
        for study, keys in v.items():
            for key, c in keys.items():
                phase, cond = key.split(" ", 1)
                head = f"AUC {study} {phase} {cond}"
                lines.append(f"{head} n {c['n']} K {c['k']}")
                for name in ("mean", "min", "max"):
                    lines.append(f"{head} {name} {series(c[name])}")

    lines.append("-- INTER: pass@1 in points per MATH level (mean accuracy over all samples of the level's problems), "
                 "over seeds")
    v = r.get("levels")
    if not failed(lines, "INTER", v):
        lines.append(f"INTER {v['study']} {v['set']} problems per level {json.dumps(v['problems'])}; evaluations "
                     f"without stored rows: {len(v['missing'])}")
        for phase, conds in v["phases"].items():
            for cond, per in conds.items():
                for lv, s in per.items():
                    lines.append(f"INTER {v['study']} {phase} {cond} level {lv} mean {num(s['mean'])} sd {num(s['sd'])} "
                                 f"min {num(s['min'])} max {num(s['max'])} n {s['n']}")

    contrast = r.get("contrast_study")
    table = r.get("heldout")
    lines.append("-- TRACK: held-out tracking subset every 25 updates (p@1, p@16 in points; approaches), mean and range "
                 "over seeds")
    if not failed(lines, "TRACK", table):
        lines += heldout_lines("TRACK", table, [s for s in table if s != contrast])
    lines.append("-- TRACK: training-batch values of every update of the primary study, updates 1..U in order "
                 "(reward = mean 0/1 reward of the update's rollouts; identical = share of groups with one reward)")
    v = r.get("train")
    if not failed(lines, "TRACK train", v):
        if not v:
            lines.append("TRACK train: no training series stored")
        for cond, c in v.items():
            u = c["updates"]
            head = f"TRACK train primary {cond}"
            lines.append(f"{head} updates {u[0]}..{u[-1]} ({len(u)} values) seeds min {min(c['n'])} max {max(c['n'])}")
            for name in ("reward", "identical_groups"):
                for k in ("mean", "min", "max"):
                    lines.append(f"{head} {name} {k} {series(c[name][k], 3)}")
    lines.append("-- TRACK: share of pairs of correct solutions judged different at the tracked updates, over seeds")
    v = r.get("tracking_shares")
    if not failed(lines, "TRACK different", v):
        if not v:
            lines.append("TRACK different: no stored value (no finished track/judge task)")
        for study, conds in v.items():
            for cond, steps in conds.items():
                for u, s in steps.items():
                    lines.append(f"TRACK different {study} {cond} u{u} {stat(s, 3)}")

    lines.append("-- GEN: SFT data per condition (runs: mean over the finished runs; epoch: one epoch by source, from "
                 "the stored data file of the named seed; tokens = target tokens of the student's tokenizer)")
    v = r.get("sft_data")
    if not failed(lines, "GEN", v):
        for study, s in v.items():
            for cond, c in s["conditions"].items():
                head = f"GEN {study} {s['task']} {cond}"
                lines.append(f"{head} runs {c['runs']} examples_per_epoch {num(c['examples_per_epoch'], 0)} updates "
                             f"{num(c['updates'], 1)} target_tokens {num(c['target_tokens'], 0)}")
                if c["epoch"] is None:
                    if c["runs"]:
                        lines.append(f"{head} epoch: not stored (no sft-data.jsonl in the run folders)")
                    continue
                for src, e in c["epoch"].items():
                    lines.append(f"{head} epoch {c['epoch_from']} source {src} examples {e['examples']} target_tokens "
                                 f"{e['target_tokens']}")

    lines.append(f"-- EX: candidate worked examples (sampler-selection problems; one solution per judge group, at most "
                 f"{EX_TEXT} characters; samples = sample numbers j of the group)")
    v = r.get("examples")
    if not failed(lines, "EX", v):
        if v.get("note"):
            lines.append(f"EX {v['note']}")
        else:
            lines.append(f"EX problems with >= 2 verified solutions in all three: {v['problems_with_all_three']}; "
                         f"settings {json.dumps(v['settings'], ensure_ascii=False)}")
            for n, c in enumerate(v["candidates"], 1):
                head = f"EX {n}"
                lines.append(f"{head} problem {c['problem']} level {c['level']} subject {c['subject']} gold "
                             f"{quote(c['gold'])}")
                lines.append(f"{head} question {quote(c['question'])}")
                lines.append(f"{head} reference chars {c['reference_chars']} {quote(c['reference'])}")
                for s in c["sources"]:
                    lines.append(f"{head} {s['role']} setting {s['setting']} verified {s['verified']} groups "
                                 f"{len(s['groups'])} equation_sets {s['equation_sets']}")
                    for g, grp in enumerate(s["groups"], 1):
                        lines.append(f"{head} {s['role']} group {g} samples {','.join(map(str, grp['samples']))} "
                                     f"equations {grp['equations']} chars {grp['chars']} {quote(grp['text'])}")

    lines.append("-- RLGAIN: held-out tracking values of the contrast conditions every 25 updates, mean and range over "
                 "seeds")
    if not failed(lines, "RLGAIN", table):
        lines += heldout_lines("RLGAIN", table, [contrast] if contrast else [])

    lines.append("-- LONGRL: full evaluation after the long RL run (pass@1, AUC and pass@16 in points)")
    v = r.get("long_rl")
    if not failed(lines, "LONGRL", v):
        for cond, c in v["conditions"].items():
            head = f"LONGRL {v['study']} u{v['updates']} {cond}"
            lines.append(f"{head} p@1 mean {num(c['pass@1']['mean'])} sd {num(c['pass@1']['sd'])} n {c['pass@1']['n']}"
                         f" | AUC mean {num(c['auc']['mean'])} sd {num(c['auc']['sd'])} n {c['auc']['n']}"
                         f" | p@16 mean {num(c['pass@16']['mean'])} sd {num(c['pass@16']['sd'])}")
            for seed, s in sorted(c["per_seed"].items(), key=lambda x: int(x[0])):
                lines.append(f"{head} s{seed} p@1 {num(s['pass@1'])} AUC {num(s['auc'])} p@16 {num(s['pass@16'])}")

    lines.append("-- FIT: per intersection problem, NLL per token of the source's solutions minus that of the "
                 "reference (nats; base student)")
    v = r.get("fit")
    if not failed(lines, "FIT", v):
        for study, f in v.items():
            if f.get("note"):
                lines.append(f"FIT {study} {f['note']}")
                continue
            for src, s in f["sources"].items():
                lines.append(f"FIT {study} {src} - reference problems {s['problems']} mean {num(s['mean'], 4)} sd "
                             f"{num(s['sd'], 4)} se {num(s['se'], 4)} median {num(s['median'], 4)} q05 "
                             f"{num(s['q05'], 4)} q25 {num(s['q25'], 4)} q75 {num(s['q75'], 4)} q95 {num(s['q95'], 4)} "
                             f"min {num(s['min'], 4)} max {num(s['max'], 4)} share>0 "
                             f"{num(s['share_above_reference'], 3)}")

    lines.append("-- COMPUTE: measured GPU hours of the finished tasks per study and condition (all seeds together; "
                 "a task counts with the attempt that finished it)")
    v = r.get("compute")
    if not failed(lines, "COMPUTE", v):
        if not v["runs"] and not v["shared"]:
            lines.append("COMPUTE no finished task is logged in runs/queue-logs")
        for study, conds in sorted(v["runs"].items()):
            for cond, e in sorted(conds.items()):
                kinds = " ".join(f"{k} {h:.1f}" for k, h in sorted(e["kinds"].items()))
                lines.append(f"COMPUTE {study} {cond} gpu_hours {e['gpu_hours']:.1f} tasks {e['tasks']} seeds "
                             f"{e['seeds']} per_seed {e['gpu_hours'] / max(1, e['seeds']):.2f} | {kinds}")
        for block, e in sorted(v["shared"].items()):
            again = e.get("runs", e["tasks"]) - e["tasks"]
            lines.append(f"COMPUTE shared {block} gpu_hours {e['gpu_hours']:.1f} tasks {e['tasks']}"
                         + (f" runs {e['runs']} (repeated {again}; hours include them)" if again else ""))
        if v["runs"] or v["shared"]:
            from .operations import share_text
            lines.append("COMPUTE " + share_text(v.get("share")))
        if v["tasks_not_in_queue"]:
            lines.append(f"COMPUTE log rows of tasks that are not in the queue now: {v['tasks_not_in_queue']} (counted "
                         "under their block)")

    lines.append(f"-- ZERO: pilot-type settings with accuracy below {100 * ZERO_BELOW:.0f}% (stored samples; the chosen "
                 "Dream setting is printed as the reference)")
    v = r.get("zero")
    if not failed(lines, "ZERO", v):
        lines.append(f"ZERO settings with stored samples {v['checked']}; generation length {v['generation_length']} "
                     f"tokens; listed {sum(not s['reference'] for s in v['settings'].values())}")
        for note in v.get("unreadable") or []:
            lines.append(f"ZERO unreadable {note}")
        for key, s in v["settings"].items():
            head = f"ZERO {key}"
            t = s["tokens"]
            lines.append(f"{head}{' (reference)' if s['reference'] else ''} accuracy {100 * s['accuracy']:.2f}% samples "
                         f"{s['samples']} correct {s['correct']} verified {s['verified']} finished "
                         f"{num(s['finished'], 3)}")
            lines.append(f"{head} tokens mean {num(t['mean'], 1)} median {num(t['median'], 1)} q10 {num(t['q10'], 1)} "
                         f"q90 {num(t['q90'], 1)} max {t['max'] if t['max'] is not None else '-'} share<=8 "
                         f"{num(t['share_at_most_8'], 3)} share_at_length {num(t['share_at_length'], 3)} | characters "
                         f"mean {num(s['characters_mean'], 1)} empty {num(s['empty_text'], 3)} answer_format "
                         f"{num(s['answer_format'], 3)} answer_read {num(s['answer_read'], 3)} distinct_texts "
                         f"{num(s['distinct_texts'], 3)}")
            for raw in s["raw"]:
                lines.append(f"{head} raw {raw['problem']} j{raw['j']} tokens {raw['tokens']} finished "
                             f"{int(raw['finished'])} correct {raw['correct']} verified {raw['verified']} answer_read "
                             f"{quote(raw['answer_read'])} gold {quote(raw['gold'])} chars {raw['chars']} head "
                             f"{quote(raw['head'])}" + (f" tail {quote(raw['tail'])}" if raw["tail"] is not None else ""))
    return lines
