"""Finished-state files on the real configs for the "manuscript values" part of the report (tests/test_paperdata.py
and the check of `bash scripts/run.sh report` on a work folder before a push). Invented values, written in the
formats the tasks store: COMPLETE.json per task, eval.rows.jsonl.gz, sft-data.jsonl, pilot samples and judge groups,
v03/fit per_problem.json, runs/queue-logs. Only what the report reads is planted; nothing here is a result."""
import json

STEPS = list(range(25, 201, 25))
LONG_STEPS = list(range(25, 601, 25))
ZERO_KEY = "dream-entropy-at0-t0.6"
CHOSEN = {"diffusion": "dream-entropy-at1-t0.6", "ar": "ar-t1", "ar_prime": "ar-t1.2"}


def plant(c, tid, value):
    from sdrl.util import write_json
    write_json(c.runs / "sdrl" / tid / "COMPLETE.json", {**value, "task": tid})


def curve(base, n):
    return [round(min(1.0, base + 0.004 * k), 6) for k in range(n)]


def eval_rows(c, set_name, base, samples):
    """`samples` rows per evaluation problem; the share correct falls with the level (and is `base` at level 3)."""
    rows = []
    for k, p in enumerate(c.dataset.eval_set(set_name)):
        level = p.get("level") or 3
        for j in range(samples):
            ok = ((k * 7 + j * 3) % 100) < 100 * (base + 0.05 * (3 - level))
            rows.append({"id": p["id"], "j": j, "text": f"so \\boxed{{{p['gold']}}}" if ok else "no", "tokens": 9,
                         "finished": 1, "correct": int(ok), "lenient": int(ok), "source": "boxed"})
    return rows


def plant_run(c, st, cond, seed, sid, rid, base, *, steps=STEPS, updates=200, rows=True, judge=True):
    from sdrl.measure import write_rows
    head = {"study": st["name"], "condition": cond, "seed": seed}
    set_name = c.cfg["tasks"][st["task"]]["eval_set"]
    if sid is not None:
        plant(c, sid, {**head, "updates": 300 + 10 * len(cond), "examples_per_epoch": 7000 + 100 * len(cond),
                       "target_tokens": 2_000_000 + 1000 * seed, "adapter": "x", "adapter_sha256": "0" * 64})
        plant(c, sid + "/eval", {**head, "phase": "sft", "pass@1": base, "pass@k": curve(base, 16), "pass@k_auc": None})
        if rows:
            write_rows(c.runs / "sdrl" / sid / "eval" / "eval.rows.jsonl.gz", eval_rows(c, set_name, base, 2))
    plant(c, rid + "/eval", {**head, "phase": "grpo", "pass@1": base + 0.05, "pass@k": curve(base + 0.05, 64),
                             "pass@k_auc": 100 * (base + 0.17)})
    if rows:
        write_rows(c.runs / "sdrl" / rid / "eval" / "eval.rows.jsonl.gz", eval_rows(c, set_name, base + 0.05, 2))
    plant(c, rid, {**head, "updates": updates, "train_rewards": [
        {"update": u, "reward_mean": 0.2 + 0.001 * u + 0.0001 * seed, "identical_groups": 0.5 - 0.001 * u}
        for u in range(1, updates + 1)],
        "curve": [{"updates": [u - 24, u], "reward": 0.2 + 0.001 * u, "identical_groups": 0.5} for u in steps]})
    plant(c, rid + "/track", {**head, "snapshots": [{"step": u, "rows": f"u{u}.rows.jsonl.gz",
                                                     "pass@1": base + u / 10000 + seed / 100000,
                                                     "pass@k": curve(base + u / 10000, 16), "adapter_sha256": "0" * 64}
                                                    for u in steps]})
    if judge:
        plant_track_judge(c, st, rid, head, steps, set_name)


def plant_track_judge(c, st, rid, head, steps, set_name, problems=4):
    """The track/judge task with what the share of different pairs reads: per snapshot two correct solutions on the
    first tracking problems, and one stored judgment per problem (different or same by problem, seed and update)."""
    from sdrl.grid import track_ids
    from sdrl.judge import Cache, pair_key
    from sdrl.measure import write_rows
    seed = head["seed"]
    items = {r["id"]: r for r in c.dataset.eval_set(set_name)}
    ids = track_ids(c, set_name)[:problems]
    cache = Cache(c.runs / "sdrl" / rid / "track" / "judge" / "judgments.jsonl")
    for u in steps:
        rows, judged = [], []
        for i, pid in enumerate(ids):
            texts = [f"first way, update {u}", f"second way, update {u}"]
            rows += [{"id": pid, "j": j, "text": x, "correct": 1} for j, x in enumerate(texts)]
            same = bool((i + seed // 11 + u // 25) % 3 == 0)
            judged.append({"key": pair_key("fake", items[pid]["question"], *texts), "same": same, "p_same": float(same)})
        write_rows(c.runs / "sdrl" / rid / "track" / f"u{u}.rows.jsonl.gz", rows)
        cache.add(judged)
    plant(c, rid + "/track/judge", {**head, "on": "track", "judge": "fake", "sets": {
        f"u{u}": {"approaches": 2.0 + 0.001 * seed + u / 1000, "problems": 100, "pairs": 10} for u in steps}})


def plant_sft_data(c, sid, cond):
    from sdrl.util import write_jsonl
    source = {"B": "diffusion", "C": "ar", "Cp": "ar-div", "D": "reference-repeat"}.get(cond)
    rows = [{"pid": f"p{i}", "source": "reference", "prompt_ids": [1, 2], "target_ids": [3] * (10 + i)} for i in range(5)]
    if source:
        rows += [{"pid": f"p{i}", "source": source, "prompt_ids": [1, 2], "target_ids": [3] * (20 + i)}
                 for i in range(3) for _ in range(4)]
    write_jsonl(c.runs / "sdrl" / sid / "sft-data.jsonl", rows)


def plant_pilot(c):
    """The pilot's final choice, the samples and judge groups of the three chosen settings (two groups per problem
    on the first 20 problems) and one setting without a correct sample (short answers, no \\boxed)."""
    from sdrl.grid import pilot_ids, pilot_shards
    from sdrl.measure import write_rows
    from sdrl.util import write_json
    ids = pilot_ids(c)
    keys = list(CHOSEN.values())
    for key in keys + [ZERO_KEY]:
        clusters = {}
        for kk, part in enumerate(pilot_shards(c)):
            rows = []
            for pid in part:
                gold = c.dataset.problem(pid)["gold"]
                good = key != ZERO_KEY and ids.index(pid) < 20
                for j in range(16):
                    ok = good and j < 4
                    text = (f"Way {j % 2}: we compute $x = {j % 2} + 1$ and get \\boxed{{{gold}}}" if ok
                            else "The" if key == ZERO_KEY else f"I think it is \\boxed{{wrong{j}}}")
                    rows.append({"pid": pid, "j": j, "text": text, "tokens": 2 if key == ZERO_KEY else 40,
                                 "finished": True, "correct": int(ok), "verified": int(ok)})
                if good:
                    clusters[pid] = {"groups": [[0, 2], [1, 3]], "count": 2, "pairs": 6}
            write_rows(c.runs / "sdrl" / f"pilot/gen/{key}/shard{kk:02d}" / "samples.jsonl.gz", rows)
        write_json(c.runs / "sdrl" / f"pilot/judge/{key}" / "clusters.json", {"pilot": clusters})
        plant(c, f"pilot/judge/{key}", {"on": "pilot", "key": key, "judge": "fake", "approaches": 2.0 if clusters else None,
                                       "problems": len(clusters)})
    stat = lambda a: {"accuracy": a, "approaches": 2.0 if a else None, "equation_sets": 2.0 if a else None,  # noqa: E731
                      "unfinished": 0.0, "problems_with_2_correct": 20 if a else 0}
    side = lambda key: {"chosen": key, "eligible": [key], "no_setting_reached_floor": False}   # noqa: E731
    decision = {"floor": 0.2, "reference_accuracy": 0.25, "diffusion": side(CHOSEN["diffusion"]),
                "ar_prime": side(CHOSEN["ar_prime"]),
                "gate": {"passed": True, "diffusion_approaches": 2.0, "ar_prime_approaches": 2.0}}
    record = {"stage": "standard", "problems": len(ids), "samples": 16,
              "stats": {**{k: stat(0.025) for k in keys}, ZERO_KEY: stat(0.0)}, "decision": decision,
              "final": {"diffusion": CHOSEN["diffusion"], "diffusion_mode": "standard", "ar": CHOSEN["ar"],
                        "ar_prime": CHOSEN["ar_prime"], "outcome": "gate passed"}}
    plant(c, "pilot/decide", record)
    plant(c, "pilot/final", record)


def plant_finished(c, *, studies=("primary",)):
    """Finished runs of `studies`, the long-RL runs, the contrast runs, the pilot, the data fit and the queue log."""
    from sdrl import v03, v06
    from sdrl.grid import grpo_id, sft_id
    from sdrl.util import tag, write_json
    cfg = c.cfg
    log = []
    for st in [s for s in cfg["studies"] if s["name"] in studies]:
        for ci, cond in enumerate(cfg["conditions"]):
            for seed in st["seeds"]:
                sid, rid = sft_id(st, cond, seed), grpo_id(st, cond, seed)
                plant_run(c, st, cond, seed, sid, rid, 0.30 + 0.01 * ci + 0.0005 * seed)
                log += [(sid, 1.5), (sid + "/eval", 0.25), (rid, 3.0), (rid + "/eval", 1.0), (rid + "/track", 0.5)]
            plant_sft_data(c, sft_id(st, cond, st["seeds"][0]), cond)
    for st, cond, seed, rid in v03.long_runs(cfg, c):
        plant_run(c, st, cond, seed, None, rid, 0.40 + 0.0005 * seed, steps=LONG_STEPS, updates=600, judge=False)
        log.append((rid, 9.0))
    for st, cond, seed, rid in v06.rl_runs(cfg, c):
        plant_run(c, st, cond, seed, rid.replace("grpo/", "sft/", 1), rid, 0.33 + 0.0005 * seed, rows=False,
                  judge=False)
        log.append((rid, 3.0))
    plant_pilot(c)
    st = next(s for s in cfg["studies"] if s["name"] == "primary")
    fid = f"v03/fit/{tag(st['student'])}/{st['task']}"
    pids = [f"q{i}" for i in range(40)]
    per = {"reference": {p: 1.0 + 0.01 * i for i, p in enumerate(pids)},
           "diffusion": {p: 1.2 + 0.02 * i for i, p in enumerate(pids)},
           "ar": {p: 0.9 + 0.01 * i for i, p in enumerate(pids)},
           "ar-div": {p: 1.1 + 0.005 * i for i, p in enumerate(pids)}}
    write_json(c.runs / "sdrl" / fid / "per_problem.json", per)
    plant(c, fid, {"study": "primary", "student": st["student"], "task": st["task"], "intersection": len(pids),
                   "sources": {s: {"examples": len(v), "mean_target_tokens": 100.0, "token_nll": 1.0,
                                   "example_nll_per_token": 1.0} for s, v in per.items()},
                   "paired_per_problem": {}})
    logs = c.runs / "queue-logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "fixture.jsonl", "w") as handle:
        for tid, hours in log + [("pilot/decide", 0.1)]:
            handle.write(json.dumps({"task": tid, "hours": hours, "gpus": 1, "est_hours": hours, "block": "pilot"}) + "\n")
