"""Records of sft-diffusion-v1.0 that the plan of 2026-12-27 asks for next to the registered report part (v10.text).
Analysis only: every value is read from files that finished tasks stored. Nothing is sampled, trained or judged, no
task is added, and nothing here changes a choice, the gate or a registered test.

Written by `bash scripts/run.sh report` into runs/analysis/v10/ and printed as the report part "== sft-diffusion-v1.0
records":
  pilot.csv             one row per pilot problem: half, level, samples, verified, distinct and solved per source, its
                        class in H1 and its group counts in H2, or why it is not in the test
  pilot_settings.csv    every pilot setting on the choosing half and whether it could be chosen (manuscript table 7)
  gate.json             the decision with both denominators, the four H1 counts, the reason of a changed grouping
                        measure, and the conditions left out with the reason
  solutions.jsonl.gz    every distinct verified solution: id, source, problem, sample number, group, conditions that
                        train on it (the texts stay in samples.jsonl.gz of the task named in the row)
  pairs.jsonl.gz        every pair judgment with the two solution ids
  selection.csv         one row per pool problem: distinct solutions per source, eligible or the sources it lacks, and
                        groups covered and characters of AD, HI and LO
  student_metrics.csv   one row per registered run: values, "pending", or "left out" with the reason (never 0)
  costs.csv             per stage: registered estimate, finished tasks, measured hours, remaining hours as planned and
                        as measured speeds give them (manuscript table 8)
  tab-*.txt, fig-track.csv, fig-track.txt   manuscript tables 3, 4, 7 and 8 and figure 2
A part whose inputs are not there yet prints "not finished yet"; an error in one part never stops the others.
"""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import hashlib
import json

from .grid import PAIR
from .operations import measured_share, share_text
from .util import mean, read_json, write_json
from .v10 import (D_CONDITIONS, REPEAT, SOURCES, blocked, candidates, check_id, condition_seeds, enabled,
                  equation_groups, fnum, gen_parts, h2_inputs, judges, new_groups, pilot_parts, pilot_rows,
                  pilot_settings, pool_sources, shape, split, studies, vcfg)

TITLE = ("\n== sft-diffusion-v1.0 records (files in runs/analysis/v10; read from stored outputs, decides nothing; "
         "src/sdrl/v10_records.py)")
PENDING = "pending"
PAIRS = (("AD", "AA"), ("HI", "LO"), ("AD", "AX"), ("AD", "AP"), ("DD", "AA"), ("AD", REPEAT), ("AA", REPEAT),
         ("AX", "AA"), ("AP", "AA"))
STAGES = (("check", "Generator check", ("v10-check",)), ("pilot", "Pilot (sampling and judging)", ("v10-pilot",)),
          ("generation", "Sampling the training set", ("v10-generate",)),
          ("selection", "Judging and selection", ("v10-select",)),
          ("students", "Students (SFT, GRPO, evaluation, tracking)", ("v10-students",)),
          ("unsolved", "Unsolved-problem record", ("v10-record",)))


def level(ctx, pid):
    return str(ctx.dataset.problem(pid).get("level"))


def solution_id(pid, text):
    """The same text of one problem has one id in every source and file."""
    from .diversity import norm_text
    return hashlib.sha256(f"{pid}\n{norm_text(text)}".encode()).hexdigest()[:16]


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields, restval="", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def no_equations(lists):
    """How often solutions without any equation fall into one equation group. lists: the solutions of each problem."""
    from .diversity import equations
    sizes = [(sum(not equations(x) for x in v), len(v)) for v in lists if v]
    total = sum(n for _, n in sizes)
    return {"problems": len(sizes), "solutions": total,
            "share_without_equation": sum(k for k, _ in sizes) / total if total else None,
            "problems_with_such_a_group": sum(k >= 2 for k, _ in sizes),
            "problems_all_in_that_group": sum(k == n and n >= 2 for k, n in sizes)}


# ================================================================ E0: are the two modes two modes
def modes(ctx):
    """Per mode over the texts and calls of the check task: end token, answer marker, tokens, calls, seconds. The
    modes are told apart by the function that was called and by model evaluations per produced token (AR mode: one per
    step and row; diffusion mode: other values). `same_texts`: diffusion texts equal to an AR text of the problem."""
    from .scoring import has_task_marker
    path = ctx.runs / PAIR / check_id(ctx.cfg) / "check.json"
    done = ctx.complete(check_id(ctx.cfg))
    if not path.exists() or done is None:
        return None
    rec, tn, out = read_json(path), vcfg(ctx.cfg)["task"], {}
    for mode, rows in rec["rows"].items():
        calls = [c for c in rec["calls"] if c["mode"] == mode]
        n = sum(c["rows"] for c in calls)
        out[mode] = {"samples": len(rows), "calls": len(calls), "nfe": sum(c["nfe"] for c in calls),
                     "ended": sum(bool(r["finished"]) for r in rows),
                     "answer_marker": sum(bool(has_task_marker(r["text"], tn)) for r in rows),
                     "well_formed": sum(shape(r, tn) is None for r in rows),
                     "tokens_per_sample": mean([r["tokens"] for r in rows]),
                     "nfe_per_call": sum(c["nfe"] for c in calls) / len(calls) if calls else None,
                     "seconds_per_sample": sum(c["seconds"] for c in calls) / n if n else None}
    ar = {(r["pid"], r["text"]) for r in rec["rows"]["ar"]}
    same = sum((r["pid"], r["text"]) in ar for r in rec["rows"]["diffusion"])
    distinct = out["ar"]["calls"] > 0 and out["diffusion"]["calls"] > 0 and same < len(rec["rows"]["diffusion"])
    return {"modes": out, "same_texts": same, "distinct": bool(distinct), "diffusion_setting": rec["diffusion_setting"],
            **{k: done.get(k) for k in ("model", "revision", "adapter", "transformers", "torch")}}


# ================================================================ E1: pilot
def problems(ctx):
    """The two halves: ids with their hash and level counts."""
    out = {}
    for half, ids in zip(("choosing", "test"), split(ctx)):
        out[half] = {"problems": len(ids), "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                     "levels": dict(sorted(Counter(level(ctx, i) for i in ids).items()))}
    want = [v["levels"] for v in out.values()]
    out["same_levels_in_both_halves"] = want[0] == want[1]
    return out


def pilot_table(ctx):
    """(rows of pilot.csv, counts) once the decision is there. The test half is opened only here."""
    d, c = ctx.complete("v10/pilot/decide"), ctx.complete("v10/pilot/choose")
    if d is None or c is None:
        return None
    t = fnum(c["a"]["temperature"])
    first, second = split(ctx)
    need = int(ctx.cfg["judge"]["min_correct"])
    n = int(vcfg(ctx.cfg)["pilot"]["samples"])
    keys = {"a1": f"a1-t{t}", "a2": f"a2-t{t}", "x": "x"}
    rows = {s: pilot_rows(ctx, k)[0] for s, k in keys.items()}
    rows["d"] = pilot_rows(ctx, c["d"]["chosen"])[0] + pilot_rows(ctx, "d-test")[0]
    cand = {s: candidates(ctx, v) for s, v in rows.items()}
    drawn = {s: Counter(r["pid"] for r in v) for s, v in rows.items()}
    right = {s: Counter(r["pid"] for r in v if r["verified"]) for s, v in rows.items()}
    joint = h2_inputs(ctx)
    per = {j: read_json(ctx.runs / PAIR / f"v10/pilot/judge/h2/{j}" / "h2.json") for j in ("j1", "j2")}
    per["equations"] = {}
    for pid, (texts, sides) in joint.items():
        g = equation_groups(texts)
        per["equations"][pid] = {"d_new": new_groups(g, sides, 1), "a2_new": new_groups(g, sides, 2),
                                 "x_new": new_groups(g, sides, 3)}
    out, h1 = [], Counter()
    for half, ids in (("choosing", first), ("test", second)):
        for pid in ids:
            row = {"problem": pid, "half": half, "level": level(ctx, pid)}
            for s in ("a1", "a2", "d", "x"):
                row.update({f"{s}_samples": drawn[s][pid], f"{s}_verified": right[s][pid],
                            f"{s}_distinct": len(cand[s].get(pid, []))})
            if half == "choosing":
                row["h1"] = row["h2"] = "not tested (choosing half)"
            else:
                if right["a1"][pid]:
                    row["h1"] = "not tested (A1 solved it)"
                else:
                    row["h1"] = {(1, 0): "D only", (0, 1): "A2 only", (1, 1): "both", (0, 0): "neither"}[
                        (int(right["d"][pid] > 0), int(right["a2"][pid] > 0))]
                    h1[row["h1"]] += 1
                short = [s.upper() for s in ("d", "a2") if len(cand[s].get(pid, [])) < need]
                row["h2"] = f"not tested (fewer than {need} distinct verified solutions from {' and '.join(short)})" \
                    if short else "tested"
                for j, v in per.items():
                    for k in ("d_new", "a2_new", "x_new"):
                        row[f"{j}_{k}"] = v.get(pid, {}).get(k, "")
            out.append(row)
    counts = {k: h1[k] for k in ("D only", "A2 only", "both", "neither")}
    by = {}
    for r in out:
        if r["half"] == "test":
            b = by.setdefault(r["level"], {"problems": 0, "D only": 0, "A2 only": 0, "both": 0, "neither": 0, "h2": 0,
                                           "h2_d_minus_a2": 0})
            b["problems"] += 1
            if r["h1"] in counts:
                b[r["h1"]] += 1
            if r["h2"] == "tested":
                b["h2"] += 1
                src = "j1" if d["measure"] == "judge" else "equations"
                b["h2_d_minus_a2"] += r[f"{src}_d_new"] - r[f"{src}_a2_new"]
    return out, {"h1": counts, "h1_problems": sum(counts.values()), "h2_problems": len(joint), "samples": n,
                 "test_half_by_level": dict(sorted(by.items())),
                 "fewer_samples_than_planned": {s: sum(drawn[s][i] < n for i in first + second) for s in drawn},
                 "no_equations_in_the_joint_solutions": no_equations([x for x, _ in joint.values()])}


PILOT_FIELDS = ["problem", "half", "level"] + [f"{s}_{k}" for s in ("a1", "a2", "d", "x")
                                               for k in ("samples", "verified", "distinct")] + ["h1", "h2"] + \
    [f"{j}_{k}" for j in ("j1", "j2", "equations") for k in ("d_new", "a2_new", "x_new")]


def setting_rows(ctx):
    c = ctx.complete("v10/pilot/choose")
    if c is None:
        return None
    out = []
    for s in pilot_settings(ctx.cfg):
        v = c["stats"].get(s["key"])
        if v is None:
            continue
        kind = "d" if s["source"] == "d" else "a" if s["source"] == "a1" else None
        if kind is None:
            state = "reference, not chosen among"
        elif s["key"] == c[kind]["chosen"]:
            state = "chosen" + (" (below the floor)" if kind == "d" and c["d"]["below_floor"] else "")
        elif v.get("unusable"):
            state = "unusable: " + v["unusable"]
        elif s["key"] not in c[kind]["eligible"]:
            state = "below the accuracy floor"
        else:
            state = "eligible"
        out.append({"setting": s["key"], "source": s["source"].upper(), "temperature": s["temperature"],
                    "block_length": s.get("block_length", ""), "threshold": s.get("threshold", ""), "state": state,
                    **{k: v.get(k) for k in ("samples", "wellformed", "accuracy", "verified", "solved", "approaches",
                                             "equation_sets", "only_d")}})
    return out


SETTING_FIELDS = ["setting", "source", "temperature", "block_length", "threshold", "samples", "wellformed", "accuracy",
                  "verified", "solved", "approaches", "equation_sets", "only_d", "state"]


def left_out(ctx, d):
    """{condition: reason} of the registered conditions that do not run."""
    if d is None or d["gate"]["passed"]:
        return {}
    return {c: "gate not passed: neither H1 nor H2 is supported" for c in vcfg(ctx.cfg)["conditions"]
            if c in D_CONDITIONS}


def gate(ctx, table):
    d = ctx.complete("v10/pilot/decide")
    if d is None:
        return None
    need = d["min_pair_agreement"]
    low = {k: v for k, v in d["pair_agreement"].items() if v is None or v < need}
    return {"passed": d["gate"]["passed"], "alpha": d["alpha"], "chosen": d["chosen"], "tests": d["tests"],
            "h1_denominators": {"test_half": d["h1"]["problems"], "no_verified_a1": d["h1"]["a1_unsolved"],
                                **(table[1]["h1"] if table else {})},
            "h2_denominator": table[1]["h2_problems"] if table else None,
            "measure": d["measure"], "pair_agreement": d["pair_agreement"], "min_pair_agreement": need,
            "measure_reason": "both judges reach the minimum pair agreement" if not low else
            "equation sets replace the judges: " + ", ".join(
                f"{k} ({judges(ctx.cfg)[k]}) {'has no value' if v is None else format(v, '.3f')}" for k, v in low.items())
            + f", minimum {need}",
            "h2_under_each_measure": {k: v["H2"] for k, v in d["h2"].items()},
            "recorded_x_against_a2": {"h1": d["h1"]["X against A2"], "h2": {k: v["X against A2"] for k, v in d["h2"].items()}},
            "recorded_d_against_x": {"h1": d["h1"]["D against X"], "h2": {k: v["D against X"] for k, v in d["h2"].items()}},
            "problems": problems(ctx), "sources": d["sources"], "conditions": d["conditions"],
            "left_out": left_out(ctx, d), "d_test_stopped_early": d.get("d_test_stopped_early")}


# ================================================================ E2: solutions, pairs, selection
def shard_rows(ctx, tid):
    from .measure import read_rows
    return read_rows(ctx.runs / PAIR / tid / "samples.jsonl.gz")


def distinct_rows(ctx, rows):
    """[(row, 1-based place among the distinct verified solutions of its problem)] in sample order: the same rule as
    v10.candidates, with the rows kept."""
    from .diversity import dedupe
    by = {}
    for r in rows:
        if r["verified"]:
            by.setdefault(r["pid"], []).append(r)
    out = []
    for pid, v in by.items():
        v = sorted(v, key=lambda r: r["j"])
        keep = dedupe([r["text"] for r in v], ctx.dataset.problem(pid)["solution"])
        out += [(v[i], k + 1) for k, i in enumerate(keep)]
    return out


def sources_of(ctx):
    """[(stage, source name, task id)] of every finished generation shard that a stored result reads."""
    out = []
    c = ctx.complete("v10/pilot/choose")
    if c is not None:
        for s in pilot_settings(ctx.cfg):
            for kk in range(len(pilot_parts(ctx, s["half"]))):
                out.append(("pilot", s["key"], f"v10/pilot/gen/{s['key']}/shard{kk:02d}"))
        out += [("pilot", "d-test", f"v10/pilot/gen/d-test/shard{kk:02d}") for kk in range(len(pilot_parts(ctx, "test")))]
    d = ctx.complete("v10/pilot/decide")
    if d is not None:
        out += [("pool", src, f"v10/gen/{src}/shard{kk:03d}") for src in pool_sources(d)
                for kk in range(len(gen_parts(ctx, src)))]
    return [x for x in out if ctx.complete(x[2]) is not None]


def group_index(ctx):
    """{(task id of the grouping, problem, solution id): group number} from every stored grouping, and the inputs of
    each grouping for the pair file: [(task id, judge model, problem, texts)]."""
    index, inputs = {}, []

    def add(name, model, pid, texts, groups):
        inputs.append((name, model, pid, texts))
        for g, members in enumerate(groups):
            for i in members:
                index[(name, pid, solution_id(pid, texts[i]))] = g
    first, _ = split(ctx)
    for s in pilot_settings(ctx.cfg):
        name = f"v10/pilot/judge/{s['key']}"
        done = ctx.complete(name) if s["source"] == "a1" else None
        if done is not None:
            cand = candidates(ctx, pilot_rows(ctx, s["key"])[0])
            clusters = read_json(ctx.runs / PAIR / name / "clusters.json")["pilot"]
            for pid in first:
                add(name, done["judge"], pid, cand.get(pid, []), clusters[pid]["groups"])
    for j in judges(ctx.cfg):
        name = f"v10/pilot/judge/h2/{j}"
        done = ctx.complete(name)
        if done is not None:
            from .judge import Cache, group, norm, pair_key
            data = Cache(ctx.runs / PAIR / name / "judgments.jsonl").data
            for pid, (texts, _) in h2_inputs(ctx).items():
                q = ctx.dataset.problem(pid)["question"]
                same = {(i, k): norm(texts[i]) == norm(texts[k]) or
                        bool((data.get(pair_key(done["judge"], q, texts[i], texts[k])) or {}).get("same"))
                        for i in range(len(texts)) for k in range(i + 1, len(texts))}
                add(name, done["judge"], pid, texts, group(len(texts), same))
    for path in sorted((ctx.runs / PAIR / "v10" / "judge").glob("shard*/groups.json")):
        name = f"v10/judge/{path.parent.name}"
        done = ctx.complete(name)
        if done is not None:
            for pid, v in read_json(path).items():
                add(name, done["judge"], pid, v["texts"], v["groups"])
    return index, inputs


def solution_rows(ctx, index):
    sel = ctx.complete("v10/select")
    used = {}
    if sel is not None:
        name_of = {v: k for k, v in SOURCES.items()}
        for pid, row in read_json(ctx.runs / PAIR / "v10/select" / "selected.json")["selected"].items():
            for src, texts in row.items():
                for x in texts:
                    names = used.setdefault((pid, solution_id(pid, x)), [])
                    if name_of[src] not in names:
                        names.append(name_of[src])
    groups = {}
    for (name, pid, sid), g in index.items():
        groups.setdefault((pid, sid), {})[name] = g
    from .diversity import equations
    for stage, src, tid in sources_of(ctx):
        for r, place in distinct_rows(ctx, shard_rows(ctx, tid)):
            key = (r["pid"], solution_id(r["pid"], r["text"]))
            yield {"id": key[1], "problem": key[0], "level": level(ctx, key[0]), "stage": stage, "source": src,
                   "task": tid, "sample": r["j"], "place": place, "tokens": r["tokens"], "characters": len(r["text"]),
                   "equations": len(equations(r["text"])), "groups": groups.get(key, {}),
                   "trained_in": used.get(key, []) if stage == "pool" else []}


def pair_rows(ctx, inputs):
    from .judge import Cache, norm, pair_key
    name, data = None, {}
    for task_id, model, pid, texts in inputs:
        if task_id != name:
            name, data = task_id, Cache(ctx.runs / PAIR / task_id / "judgments.jsonl").data
        q = ctx.dataset.problem(pid)["question"]
        ids = [solution_id(pid, x) for x in texts]
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                row = {"task": task_id, "judge": model, "problem": pid, "a": ids[i], "b": ids[j]}
                if norm(texts[i]) == norm(texts[j]):
                    yield {**row, "same": True, "p_same": None, "why": "same text"}
                    continue
                got = data.get(pair_key(model, q, texts[i], texts[j]))
                yield {**row, "same": got["same"] if got else None, "p_same": got["p_same"] if got else None}


def solution_files(ctx, base):
    """Write solutions.jsonl.gz and pairs.jsonl.gz again only when a finished task they read is new."""
    marks = [x[2] for x in sources_of(ctx)]
    marks += [x for x in [f"v10/pilot/judge/{s['key']}" for s in pilot_settings(ctx.cfg) if s["source"] == "a1"]
              + [f"v10/pilot/judge/h2/{j}" for j in judges(ctx.cfg)] + ["v10/select", "v10/pilot/decide"]
              + [f"v10/judge/{p.name}" for p in sorted((ctx.runs / PAIR / "v10" / "judge").glob("shard*"))]
              if ctx.complete(x) is not None]
    if ctx.complete("v10/pilot/decide") is None:
        return None
    state = {"schema": 1, "inputs": len(marks)}
    digest = hashlib.sha256()
    for m in marks:
        digest.update(m.encode())
        digest.update((ctx.runs / PAIR / m / "COMPLETE.json").read_bytes())
    state["inputs_sha256"] = digest.hexdigest()
    path = base / "solutions.state.json"
    old = read_json(path) if path.exists() else {}
    names = ("solutions.jsonl.gz", "pairs.jsonl.gz")
    if old.get("inputs_sha256") == state["inputs_sha256"] and old.get("schema") == 1 and all((base / n).exists() for n in names):
        return old
    index, inputs = group_index(ctx)
    state["solutions"] = write_lines(base / names[0], solution_rows(ctx, index))
    state["pairs"] = write_lines(base / names[1], pair_rows(ctx, inputs))
    write_json(path, state)
    return state


def selection_table(ctx):
    """(rows of selection.csv, summary) once v10/select is finished."""
    sel, d = ctx.complete("v10/select"), ctx.complete("v10/pilot/decide")
    if sel is None or d is None:
        return None
    from .diversity import equations
    from .v10 import covered, mixed
    S = vcfg(ctx.cfg)["selection"]
    need, cap = int(S["min_distinct"]), int(S["candidates"])
    srcs = pool_sources(d)
    pool, _ = ctx.pool(vcfg(ctx.cfg)["task"])
    cands = {s: {} for s in srcs}
    for stage, src, tid in sources_of(ctx):
        if stage == "pool":
            cands[src].update(candidates(ctx, shard_rows(ctx, tid)))
    chosen = read_json(ctx.runs / PAIR / "v10/select" / "selected.json")["selected"]
    stored = {}
    for path in sorted((ctx.runs / PAIR / "v10" / "judge").glob("shard*/groups.json")):
        stored.update(read_json(path))
    rows, by, empty = [], {}, []
    same_set = same_count = 0
    size = {c: [] for c in ("AD", "HI", "LO")}
    count = {c: [] for c in ("AD", "HI", "LO")}
    for pid in pool:
        lv = level(ctx, pid)
        b = by.setdefault(lv, {"pool": 0, "eligible": 0, **{f"{s} short": 0 for s in srcs}})
        b["pool"] += 1
        have = {s: len(cands[s].get(pid, [])) for s in srcs}
        lack = [s for s in srcs if have[s] < need]
        for s in lack:
            b[f"{s} short"] += 1
        row = {"problem": pid, "level": lv, **{f"{s}_distinct": have[s] for s in srcs}, "eligible": int(pid in chosen),
               "lacks": " ".join(lack)}
        if pid in chosen:
            b["eligible"] += 1
            if SOURCES["HI"] in chosen[pid]:
                if pid in stored:
                    texts, groups = stored[pid]["texts"], stored[pid]["groups"]
                else:
                    texts, _ = mixed([[], cands["A1"][pid][:cap], cands["D"][pid][:cap]])
                    groups = equation_groups(texts)
                empty.append(texts)
                row["candidate_groups"] = len(groups)
                row["candidates_without_equation"] = sum(not equations(x) for x in texts)
                for c in ("AD", "HI", "LO"):
                    mine = chosen[pid][SOURCES[c]]
                    row[f"{c}_groups"] = covered(groups, [texts.index(x) for x in mine if x in texts])
                    row[f"{c}_characters"] = mean([len(x) for x in mine])
                    size[c].append(row[f"{c}_characters"])
                    count[c].append(row[f"{c}_groups"])
                row["hi_lo_same_solutions"] = int(sorted(chosen[pid][SOURCES["HI"]]) == sorted(chosen[pid][SOURCES["LO"]]))
                row["hi_lo_same_group_count"] = int(row["HI_groups"] == row["LO_groups"])
                same_set += row["hi_lo_same_solutions"]
                same_count += row["hi_lo_same_group_count"]
        rows.append(row)
    n = len(count["HI"])
    out = {"pool": len(pool), "eligible": len(chosen), "by_level": dict(sorted(by.items()))}
    if n:
        out["hi_lo"] = {"problems": n, "same_solutions": same_set, "same_group_count": same_count,
                        "groups": {c: mean(v) for c, v in count.items()},
                        "characters": {c: mean(v) for c, v in size.items()}}
        out["no_equations_in_the_candidates"] = no_equations(empty)
    return rows, out


def selection_fields(rows):
    first = ["problem", "level", "eligible", "lacks"]
    rest = []
    for r in rows:
        rest += [k for k in r if k not in first and k not in rest]
    return first + rest


# ================================================================ E3: students
def student_rows(ctx, values, bands):
    from .analysis import seed_row
    cfg, d = ctx.cfg, ctx.complete("v10/pilot/decide")
    record_at = int(vcfg(cfg)["record_at"])
    out = []
    from .grid import grpo_id, sft_id
    for st in studies(cfg, ctx):
        for cond, n in st["conditions"].items():
            runs = condition_seeds(st, cond, d) if d is not None else []
            for seed in st["seeds"][:int(n)]:
                row = {"study": st["name"], "student": st["student"], "condition": cond, "seed": seed}
                if d is not None and seed not in runs:
                    out.append({**row, "state": "left out", "reason": left_out(ctx, d).get(cond, "")})
                    continue
                sft = ctx.complete("v10/" + sft_id(st, cond, seed)) if d is not None else None
                track = ctx.complete("v10/" + grpo_id(st, cond, seed) + "/track") if d is not None else None
                got = {p: seed_row(values[(st["name"], p, cond, seed)]) for p in ("sft", "grpo")
                       if (st["name"], p, cond, seed) in values}
                if sft is not None:
                    row["sft_updates"] = sft.get("updates")
                    row["sft_target_tokens"] = sft.get("target_tokens")
                for p, v in got.items():
                    row[f"{p}_pass@1"] = v["pass@1"]
                    row[f"{p}_pass@16"] = v.get("pass@16")
                if "grpo" in got:
                    row["grpo_mean_pass@k_1_to_64"] = got["grpo"].get("auc")
                    row.update({f"grpo_pass@1 {b}": x for b, x in bands.get((st["name"], cond, seed), {}).items()})
                for snap in (track or {}).get("snapshots", []):
                    if snap["step"] == record_at:
                        row[f"tracked_100_pass@1_at_{record_at}"] = 100 * snap["pass@1"]
                row["state"] = "finished" if len(got) == 2 else PENDING
                out.append(row)
    return out


def level_bands(ctx):
    """{(study, condition, seed): {band: pass@1 (points)}} of every finished evaluation after GRPO."""
    from .measure import read_rows
    from .v10 import BANDS, rl_runs
    cfg = ctx.cfg
    tn, lv = vcfg(cfg)["task"], {}
    for r in ctx.dataset.eval_set(cfg["tasks"][tn]["eval_set"], cfg["eval"].get("limit")):
        digits = "".join(ch for ch in str(r.get("level") or "") if ch.isdigit())
        lv[r["id"]] = int(digits) if digits else None
    out = {}
    for st, cond, seed, rid in rl_runs(cfg, ctx):
        path = ctx.runs / PAIR / f"{rid}/eval" / "eval.rows.jsonl.gz"
        if ctx.complete(f"{rid}/eval") is None or not path.exists():
            continue
        hits = {}
        for r in read_rows(path):
            hits.setdefault(lv.get(r["id"]), []).append(r["correct"])
        for band, members in BANDS:
            vals = [x for m in members for x in hits.get(m, [])]
            if vals:
                out.setdefault((st["name"], cond, seed), {})[band] = 100 * mean(vals)
    return out


def differences(ctx, values):
    """Every registered pair with the two-sided p, the 95% interval and the smallest difference the test could detect
    (80% power, two-sided); H3 and H4 have their registered one-sided tests in the part above."""
    from . import stats as S
    from .v10 import two_sided
    d = ctx.complete("v10/pilot/decide")
    out = {}
    if d is None:
        return out
    alpha = float(vcfg(ctx.cfg).get("alpha", 0.05))
    for st in studies(ctx.cfg, ctx):
        seeds = {c: condition_seeds(st, c, d) for c in st["conditions"]}
        for x, y in PAIRS:
            both = [s for s in seeds.get(x, []) if s in seeds.get(y, [])]
            if x not in st["conditions"] or y not in st["conditions"]:
                continue
            if not both:
                out.setdefault(st["name"], {})[f"{x} - {y}"] = {"n": 0, "status": "left out (gate not passed)"}
                continue
            r = two_sided(values, st["name"], x, y, both)
            sd = r.get("sd")
            r["mde"] = S.mde(sd, r["n"], alpha=alpha, alternative="two-sided") if sd and r["n"] >= 2 else None
            r["seeds_registered"] = len(both)
            out.setdefault(st["name"], {})[f"{x} - {y}"] = r
    return out


def reading(result, diffs, name):
    """What the registered outcomes allow the manuscript to say (plan section 5). None while a test is open."""
    t = (result or {}).get("tests")
    if (result or {}).get("decision") is None:
        return None
    if t is None:
        return ["gate not passed: H3 and H4 are not tested; no claim about students trained on diffusion solutions"]
    if t["H3"].get("supported") is None or t["H4"].get("supported") is None:
        return None
    h3, h4 = t["H3"]["supported"], t["H4"]["supported"]
    out = [{(True, True): "H3 and H4 supported: mixing in diffusion solutions helps, and at a fixed source more "
                          "approaches help",
            (True, False): "only H3 supported: report the effect of the mixture; do not say that diversity carries it",
            (False, True): "only H4 supported: report the effect of how solutions are chosen, not of diffusion decoding",
            (False, False): "neither supported: withdraw the claim that what diffusion adds in the pilot carries over "
                            "to students"}[(h3, h4)]]
    ax = diffs.get(name, {}).get("AD - AX", {})
    if h3:
        ci = ax.get("ci95")
        if ci is None:
            out.append("AD - AX is not measured yet: no statement about diffusion against another AR family")
        elif ci[0] > 0:
            out.append("AD is above AX (95% interval above 0): the gain is larger than with another AR family")
        else:
            out.append("AD is not above AX (95% interval reaches 0 or below): do not claim an advantage of its own for "
                       "diffusion")
    out.append("a difference that is not significant is not evidence that two conditions are equal")
    return out


def unsolved(ctx):
    """The problems the SFT-only AA student never solves, by which set holds a verified solution."""
    done, d = ctx.complete("v10/unsolved"), ctx.complete("v10/pilot/decide")
    path = ctx.runs / PAIR / "v10/unsolved" / "unsolved.ids.json"
    if done is None or not path.exists():
        return None
    never = set(read_json(path))
    by = {s: set() for s in ("A1", "A2", "D") if s in pool_sources(d)}
    for stage, src, tid in sources_of(ctx):
        if stage == "pool" and src in by:
            by[src] |= {r["pid"] for r in shard_rows(ctx, tid) if r["verified"]}
    have = {s: len(v & never) for s, v in by.items()}
    have["A1 or A2"] = len((by["A1"] | by["A2"]) & never)
    if "D" in by:
        have["A1 or D"] = len((by["A1"] | by["D"]) & never)
        have["D, not A1 or A2"] = len((by["D"] - by["A1"] - by["A2"]) & never)
    return {"never_solved": len(never), "problems": done["problems"], "with_solution": have,
            "levels": dict(sorted(Counter(level(ctx, i) for i in never).items()))}


# ================================================================ cost
def speed_key(t):
    """Tasks of one key share a speed: the same model and kind of work."""
    p = t["params"]
    if t["kind"] in ("v10_pilot_gen", "v10_generate"):
        name = p.get("source") or p["key"]
        return "sampling, " + ("Qwen3-8B" if name in ("x", "X") else "diffusion mode" if name.startswith(("d-", "D"))
                               else "AR mode")
    if t["kind"] in ("v10_calibration", "v10_pilot_judge", "v10_h2_judge", "v10_judge"):
        return "judging"
    return t["kind"]


def cost_rows(ctx):
    """Per stage and in total. Measured: GPU hours of finished tasks from runs/queue-logs. Remaining: the unfinished
    tasks at their planned hours, and each multiplied by measured / planned of the finished tasks of the same speed
    key (from any stage, so the pilot's sampling speed sets the pool's). Tasks that the queue lists only after the
    gate are taken from the plan with the gate passed."""
    from .grid import build_queue
    from .v10 import pool_tasks
    registered = read_json(ctx.root / "configs" / "prereg.json")["v10"]["planned_gpu_hours"] \
        if (ctx.root / "configs" / "prereg.json").exists() else {}
    tasks = [t for t in build_queue(ctx) if t["id"].startswith("v10/")]
    d = ctx.complete("v10/pilot/decide")
    if d is None and blocked(ctx) is None:
        tasks += pool_tasks(ctx, {"gate": {"passed": True}, "measure": "judge"})
    by_id = {t["id"]: t for t in tasks}
    spent, last = {}, {}
    for log in sorted((ctx.runs / "queue-logs").glob("*.jsonl")):
        for line in log.read_text().splitlines():
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if str(m.get("task", "")).startswith("v10/"):
                hours = m["hours"] * m.get("gpus", 1)
                spent[m["task"]] = spent.get(m["task"], 0.) + hours
                last[m["task"]] = hours
    speed = {}
    for tid, hours in last.items():
        t = by_id.get(tid)
        if t is not None and ctx.done(t):
            v = speed.setdefault(speed_key(t), {"tasks": 0, "measured": 0., "planned": 0.})
            v["tasks"] += 1
            v["measured"] += hours
            v["planned"] += t["hours"] * t["gpus"]
    ratio = {k: v["measured"] / v["planned"] for k, v in speed.items() if v["planned"]}
    rows = []
    for key, title, blocks in STAGES:
        mine = [t for t in tasks if t["block"] in blocks]
        todo = [t for t in mine if not ctx.done(t)]
        waiting = d is None and key in ("students", "unsolved")          # not listed before the gate
        planned = sum(t["hours"] * t["gpus"] for t in todo)
        known = [t for t in todo if speed_key(t) in ratio]
        rows.append({"stage": key, "title": title, "registered_estimate": registered.get(key),
                     "tasks_done": len(mine) - len(todo), "tasks": len(mine) if not waiting else "",
                     "measured": sum(spent.get(t["id"], 0.) for t in mine) if any(t["id"] in spent for t in mine) else None,
                     "remaining_planned": registered.get(key) if waiting else planned,
                     "remaining_at_measured_speed": None if waiting or (todo and not known) else
                     sum(t["hours"] * t["gpus"] * ratio.get(speed_key(t), 1.) for t in todo),
                     "remaining_tasks_with_measured_speed": f"{len(known)}/{len(todo)}"})
    total = {"stage": "total", "title": "Total", "registered_estimate": registered.get("total"),
             "tasks_done": sum(r["tasks_done"] for r in rows), "tasks": sum(r["tasks"] or 0 for r in rows),
             "measured": sum(r["measured"] or 0. for r in rows) if any(r["measured"] is not None for r in rows) else None,
             "remaining_planned": sum(r["remaining_planned"] or 0. for r in rows),
             "remaining_at_measured_speed": sum((r["remaining_at_measured_speed"] if r["remaining_at_measured_speed"] is not None
                                                 else r["remaining_planned"] or 0.) for r in rows) if ratio else None,
             "remaining_tasks_with_measured_speed": ""}
    return rows + [total], {k: {**v, "measured_over_planned": ratio.get(k)} for k, v in sorted(speed.items())}


COST_FIELDS = ["stage", "title", "registered_estimate", "tasks_done", "tasks", "measured", "remaining_planned",
               "remaining_at_measured_speed", "remaining_tasks_with_measured_speed"]


# ================================================================ manuscript tables and figure
def num(v, digits=1):
    return PENDING if v is None or v == "" else f"{v:,.{digits}f}" if isinstance(v, float) else f"{v:,}" \
        if isinstance(v, int) else str(v)


def tabular(cols, head, rows):
    body = [" & ".join(str(x).replace("%", "\\%").replace("_", "\\_") for x in r) + r"\\" for r in rows]
    return "\n".join([rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}", r"\toprule", " & ".join(head) + r"\\", r"\midrule",
                      *body, r"\bottomrule", r"\end{tabular}"]) + "\n"


def tables(ctx, base, settings, students, costs):
    """Tables 3, 4, 7 and 8 as LaTeX tabulars; a cell without a measured value says "pending" or "left out"."""
    cfg, sel, d = ctx.cfg, ctx.complete("v10/select"), ctx.complete("v10/pilot/decide")
    pct = lambda v: num(None if v is None else 100. * v)       # noqa: E731
    rows = []
    for src in ("A1", "A2", "D", "X", "AP"):
        v = ((sel or {}).get("sources") or {}).get(src)
        gone = "left out" if d is not None and src not in d["sources"] else PENDING
        rows.append([src] + ([pct(v["verified"]), num(v["solved"]), num(v["with_min_distinct"]),
                              num(float(v["distinct_per_problem"]), 2)] if v else [gone] * 4))
    (base / "tab-pool.txt").write_text(tabular("lrrrr", ["Set", r"Verified (\%)", "Solved", "Two distinct", "Distinct per problem"], rows))
    name = vcfg(cfg)["study"]["name"]
    rows = []
    for cond, n in vcfg(cfg)["conditions"].items():
        mine = [r for r in students if r["study"] == name and r["condition"] == cond]
        if mine and all(r["state"] == "left out" for r in mine):
            rows.append([cond, f"0/{n}"] + ["left out"] * 5)
            continue
        done = [r for r in mine if r["state"] == "finished"]
        avg = lambda k: num(float(mean([r[k] for r in done])) if done and all(r.get(k) is not None for r in done) else None)  # noqa: E731,B023
        first = next((r for r in mine if r.get("sft_updates")), {})
        rows.append([cond, f"{len(done)}/{n}", avg("sft_pass@1"), avg("grpo_pass@1"), avg("grpo_pass@16"),
                     num(first.get("sft_updates")), num(first.get("sft_target_tokens"))])
    (base / "tab-main.txt").write_text(tabular("lrrrrrr", ["Condition", "Seeds", "pass@1 before RL", "pass@1 after 600",
                                                          "pass@16 after 600", "SFT updates", "SFT tokens"], rows))
    rows = [[r["setting"], pct(r["accuracy"]), num(r["solved"]),
             "--" if r["approaches"] is None else num(float(r["approaches"]), 2),
             "--" if r["equation_sets"] is None else num(float(r["equation_sets"]), 2),
             "--" if r["only_d"] is None else num(r["only_d"]),
             r["state"].split(":")[0]] for r in settings or []] or [[PENDING] * 7]
    (base / "tab-pilot-grid.txt").write_text(tabular("lrrrrrl", ["Setting", r"Accuracy (\%)", "Solved", "Groups",
                                                                "Equation sets", "Only D", "State"], rows))
    rows = [[r["title"], num(r["registered_estimate"]), num(r["measured"]) + (
        "" if r["measured"] is None or not r["remaining_planned"] else " so far")] for r in costs]
    (base / "tab-cost.txt").write_text(tabular("lrr", ["Stage", "Estimate", "Measured"], rows))


def track_rows(ctx, records):
    """Figure 2: held-out pass@1 of the tracked problems every 25 updates and the training reward of every update, in
    two separate series; mean and range over the runs that have the point."""
    from .analysis import HELDOUT_SERIES, TRAIN_SERIES
    names = {st["name"] for st in studies(ctx.cfg, ctx)}
    got = {}
    for r in records:
        if r["study"] in names:
            for q in r[HELDOUT_SERIES]["points"]:
                got.setdefault((r["study"], r["condition"], "held-out pass@1", q["update"]), []).append(q["pass@1"])
            for q in r[TRAIN_SERIES]["points"]:
                got.setdefault((r["study"], r["condition"], "training reward", q["update"]), []).append(q["reward_mean"])
    return [{"study": s, "condition": c, "series": k, "update": u, "runs": len(v), "mean": 100 * mean(v),
             "min": 100 * min(v), "max": 100 * max(v)} for (s, c, k, u), v in sorted(got.items())]


def figure(ctx, rows):
    """TikZ picture of figure 2 without other packages: held-out pass@1 (left) and training reward, mean of 25 updates
    (right), one line per condition of the primary study."""
    name = vcfg(ctx.cfg)["study"]["name"]
    every, last = int(ctx.cfg["track"]["every"]), int(vcfg(ctx.cfg)["updates"])
    colors = ("black", "red!80!black", "blue!80!black", "orange!90!black", "teal", "violet", "brown", "gray")
    panels = []
    for series in ("held-out pass@1", "training reward"):
        lines = {}
        for r in rows:
            if r["study"] == name and r["series"] == series:
                lines.setdefault(r["condition"], []).append((r["update"], r["mean"]))
        if series == "training reward":
            lines = {c: [(b + every, mean([y for u, y in v if b < u <= b + every]))
                         for b in range(0, last, every) if any(b < u <= b + every for u, _ in v)]
                     for c, v in lines.items()}
        panels.append((series, lines))
    if not any(v for _, lines in panels for v in lines.values()):
        return None
    out = [r"\begin{tikzpicture}[x=1cm,y=1cm,font=\scriptsize]"]
    conds = [c for c in vcfg(ctx.cfg)["conditions"] if any(c in lines for _, lines in panels)]
    for k, (series, lines) in enumerate(panels):
        ys = [y for v in lines.values() for _, y in v]
        if not ys:
            continue
        lo, hi = 5 * (min(ys) // 5), 5 * (max(ys) // 5 + 1)
        x0 = 7.2 * k
        X, Y = lambda u: x0 + 5.6 * u / last, lambda y: 3.4 * (y - lo) / (hi - lo)       # noqa: E731,B023
        out += [rf"\draw ({x0:.2f},0) rectangle ({x0 + 5.6:.2f},3.4);", rf"\node at ({x0 + 2.8:.2f},3.65) {{{series} (\%)}};",
                rf"\node at ({x0 + 2.8:.2f},-0.65) {{GRPO updates}};"]
        out += [rf"\node[below] at ({X(u):.2f},0) {{{u:g}}};" for u in (0, last / 2, last)]
        out += [rf"\node[left] at ({x0:.2f},{Y(y):.2f}) {{{y:g}}};" for y in (lo, (lo + hi) / 2, hi)]
        for c, v in lines.items():
            color = colors[conds.index(c) % len(colors)] if c in conds else "gray"
            out.append(rf"\draw[{color},thick] " + " -- ".join(f"({X(u):.3f},{Y(y):.3f})" for u, y in v) + ";")
    out += [rf"\draw[{colors[i % len(colors)]},thick] ({1.5 * i:.2f},-1.1) -- ++(0.4,0) node[right,black] {{{c}}};"
            for i, c in enumerate(conds)]
    return "\n".join(out + [r"\end{tikzpicture}"]) + "\n"


# ================================================================ report
def records(ctx, values, result, base):
    """Write the files and return what the report prints; an error of a part is stored as its value."""
    if not enabled(ctx.cfg):
        return None
    base.mkdir(parents=True, exist_ok=True)
    out = {"folder": str(base), "blocked": bool(blocked(ctx))}

    def part(name, fn, *args):
        try:
            out[name] = fn(*args)
        except Exception as error:  # noqa: BLE001 - one part never stops the others or the report
            out[name] = {"error": f"{type(error).__name__}: {error}"[:300]}
        return None if isinstance(out[name], dict) and "error" in out[name] else out[name]
    part("modes", modes, ctx)
    part("problems", problems, ctx)
    table = part("pilot", pilot_table, ctx)
    if table:
        write_csv(base / "pilot.csv", table[0], PILOT_FIELDS)
        out["pilot"] = table[1]
    settings = part("settings", setting_rows, ctx)
    if settings:
        write_csv(base / "pilot_settings.csv", settings, SETTING_FIELDS)
        out["settings"] = len(settings)
    g = part("gate", gate, ctx, table)
    if g:
        write_json(base / "gate.json", g)
    selection = part("selection", selection_table, ctx)
    if selection:
        write_csv(base / "selection.csv", selection[0], selection_fields(selection[0]))
        out["selection"] = selection[1]
    part("solutions", solution_files, ctx, base)
    bands = part("bands", level_bands, ctx) or {}
    if "error" not in out["bands"]:
        out.pop("bands")
    students = part("students", student_rows, ctx, values, bands) or []
    if students:
        first = ["study", "student", "condition", "seed", "state", "reason"]
        write_csv(base / "student_metrics.csv", students,
                  first + sorted({k for r in students for k in r} - set(first)))
        out["students"] = {k: sum(r["state"] == k for r in students) for k in ("finished", PENDING, "left out")}
    diffs = part("differences", differences, ctx, values) or {}
    part("reading", reading, result.get("v10"), diffs, vcfg(ctx.cfg)["study"]["name"])
    part("unsolved", unsolved, ctx)
    costs = part("costs", cost_rows, ctx)
    if costs:
        write_csv(base / "costs.csv", costs[0], COST_FIELDS)
        out["costs"] = {"stages": costs[0], "speed": costs[1]}
        part("cost_share", measured_share, ctx, lambda task: task.startswith("v10/"))
        part("tables", tables, ctx, base, settings, students, costs[0])
    track = part("track", track_rows, ctx, result.get("intermediate") or [])
    if track:
        write_csv(base / "fig-track.csv", track, ["study", "condition", "series", "update", "runs", "mean", "min", "max"])
        drawn = part("figure", figure, ctx, track)
        if drawn:
            (base / "fig-track.txt").write_text(drawn)
        out["track"] = len(track)
        if not isinstance(out["figure"], dict):
            out["figure"] = bool(drawn)
    return out


def text(r):
    from .analysis import fmt
    if r is None:
        return []
    lines = [TITLE]
    bad = {k: v["error"] for k, v in r.items() if isinstance(v, dict) and "error" in v}
    lines += [f"  ERROR in {k}: {v}" for k, v in bad.items()]
    ok = lambda k: r.get(k) if k not in bad else None            # noqa: E731
    m = ok("modes")
    if m:
        for mode, v in m["modes"].items():
            lines.append(f"  mode {mode:<10} samples {v['samples']}  calls {v['calls']}  model evaluations per call "
                         f"{fmt(v['nfe_per_call'], 1)}  ended {v['ended']}  answer marker {v['answer_marker']}  tokens "
                         f"{fmt(v['tokens_per_sample'], 1)}  s per sample {fmt(v['seconds_per_sample'])}")
        lines.append(f"  modes: {'two different samplers' if m['distinct'] else 'NOT DISTINCT: hold the main experiment, a person decides'}"
                     f" ({m['same_texts']} diffusion texts equal to an AR text)")
    p = ok("problems")
    if p:
        for half in ("choosing", "test"):
            v = p[half]
            lines.append(f"  {half} half: {v['problems']} problems, levels "
                         + ", ".join(f"{k} {n}" for k, n in v["levels"].items()) + f", ids sha256 {v['ids_sha256'][:12]}")
        if not p["same_levels_in_both_halves"]:
            lines.append("  DEVIATION: the registration says the halves have equal level counts; the split drew half of the 200 "
                         "problems at random. The halves stay as drawn: samples depend on them. Counts per level are below")
    t = ok("pilot")
    if t:
        lines.append(f"  H1 problems without a verified A1 sample {t['h1_problems']}: "
                     + ", ".join(f"{k} {n}" for k, n in t["h1"].items()) + f"; H2 problems {t['h2_problems']}")
        for lv, v in t["test_half_by_level"].items():
            lines.append(f"    level {lv}: {v['problems']} problems; D only {v['D only']}, A2 only {v['A2 only']}, both {v['both']}, "
                         f"neither {v['neither']}; H2 problems {v['h2']}, sum of D minus A2 groups {v['h2_d_minus_a2']}")
        short = {k: n for k, n in t["fewer_samples_than_planned"].items() if n}
        lines.append(f"    problems with fewer than {t['samples']} samples: " + (", ".join(f"{k.upper()} {n}" for k, n in short.items()) or "none"))
        lines.append("  " + empty_line("H2 solutions", t["no_equations_in_the_joint_solutions"]))
    elif "pilot" not in bad:
        lines.append("  pilot: not finished yet")
    g = ok("gate")
    if g:
        lines.append(f"  grouping: {g['measure_reason']}")
        lines += [f"  left out: {c} ({why})" for c, why in g["left_out"].items()]
    s = ok("selection")
    if s:
        lines.append(f"  eligible problems {s['eligible']} of {s['pool']}; by level (eligible/pool; problems short of two distinct solutions per set):")
        for lv, v in s["by_level"].items():
            lines.append(f"    level {lv}: {v['eligible']}/{v['pool']} ({100 * v['eligible'] / v['pool']:.1f}%); "
                         + ", ".join(f"{k} {n}" for k, n in v.items() if k.endswith("short")))
        h = s.get("hi_lo")
        if h:
            lines.append(f"  HI and LO on {h['problems']} problems: the same four solutions on {h['same_solutions']} "
                         f"({100 * h['same_solutions'] / h['problems']:.1f}%), the same number of groups on {h['same_group_count']} "
                         f"({100 * h['same_group_count'] / h['problems']:.1f}%)")
            lines.append("    groups " + ", ".join(f"{c} {fmt(v)}" for c, v in h["groups"].items()) + "; characters per solution "
                         + ", ".join(f"{c} {fmt(v, 0)}" for c, v in h["characters"].items())
                         + f"; HI - LO: groups {fmt(h['groups']['HI'] - h['groups']['LO'])}, characters "
                         f"{fmt(h['characters']['HI'] - h['characters']['LO'], 0)}")
            lines.append("  " + empty_line("HI/LO candidates", s["no_equations_in_the_candidates"]))
    elif "selection" not in bad:
        lines.append("  selection: not finished yet")
    x = ok("solutions")
    if x:
        lines.append(f"  solutions.jsonl.gz {x['solutions']} rows, pairs.jsonl.gz {x['pairs']} rows")
    n = ok("students")
    if n:
        lines.append("  registered student runs: " + ", ".join(f"{k} {v}" for k, v in n.items()))
    for study, rows in (ok("differences") or {}).items():
        lines.append(f"  recorded two-sided differences, {study} (pass@1 points after GRPO; unadjusted):")
        for k, v in rows.items():
            ci = v.get("ci95")
            lines.append(f"    {k:<8} n {v['n']}" + (f" of {v['seeds_registered']}" if "seeds_registered" in v else "")
                         + f"  mean {fmt(v.get('mean'))}  p {fmt(v.get('p_two_sided'), 4)}  95% interval "
                         f"{'[' + fmt(ci[0]) + ', ' + fmt(ci[1]) + ']' if ci else '-'}  MDE {fmt(v.get('mde'))}"
                         + (f"  ({v['status']})" if v.get("status") else ""))
    q = ok("reading")
    lines += [f"  what may be written: {x}" for x in q or ["not yet, H3 or H4 is open"]]
    u = ok("unsolved")
    if u:
        lines.append(f"  never solved by the SFT-only AA student {u['never_solved']} of {u['problems']} (levels "
                     + ", ".join(f"{k} {v}" for k, v in u["levels"].items()) + "); with a verified solution: "
                     + ", ".join(f"{k} {v}" for k, v in u["with_solution"].items()))
    c = ok("costs")
    if c:
        lines.append("  GPU hours: registered estimate, measured, remaining as planned, remaining at measured speeds")
        for v in c["stages"]:
            lines.append(f"    {v['title']:<44} {fmt(v['registered_estimate'], 1):>8} {fmt(v['measured'], 1):>8} "
                         f"{fmt(v['remaining_planned'], 1):>8} {fmt(v['remaining_at_measured_speed'], 1):>8}"
                         + (f"  (measured speed for {v['remaining_tasks_with_measured_speed']} tasks left)"
                            if v["remaining_tasks_with_measured_speed"] else ""))
        for k, v in c["speed"].items():
            lines.append(f"    speed {k}: {v['tasks']} finished tasks, measured / planned {fmt(v['measured_over_planned'])}")
        lines.append("    measured: " + share_text(ok("cost_share")))
    lines.append(f"  files: {r['folder']}")
    return lines


def empty_line(name, v):
    if not v["solutions"]:
        return f"{name}: none"
    return (f"{name} without any equation: {100 * v['share_without_equation']:.1f}% of {v['solutions']}; equation sets put two or "
            f"more of them into one group on {v['problems_with_such_a_group']} of {v['problems']} problems, all solutions of "
            f"the problem on {v['problems_all_in_that_group']}")
