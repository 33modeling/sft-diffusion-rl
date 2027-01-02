"""`sdrl queue status` (bash scripts/run.sh status): the queue on one screen, laid out like the V8 status screen
(copied from opdgrid.status and adapted). Read-only: no lease, failure or queue writes.

Default screen (common layout of every experiment repo; about 30 lines for any number of nodes and tasks), with the
key numbers at the bottom where the terminal shows them: title; needs attention (failed, stopped and hung tasks
grouped by error; red lines for real problems only); one nodes line (working, idle and silent node names); the stage
table (done/total, running, left, failed, finish per stage; total row = box); the summary box as the last two lines
(LEFT = RUNNING + FAILED + WAITING, finish time in KST, nodes and GPUs working). `status --full` (and the report)
puts every detail section between the title and that bottom block: path, this node; (1) time left as a range with the KST clock; (2) per block "done N of M" with
how many are running / can start / restart by themselves / waiting / STOPPED; (3) every unfinished task grouped by
what happens next (STOPPED with the last error, running with node, progress and time left, restart, can start,
waiting for which earlier step); (4) generators and the study x seed x condition grid, then the generator pilot
(settings done, decision and gate once made, the settings the main study uses) and the judge (approach counts
judged so far, calibration agreement, optional studies left out); (5) live nodes, what each
does and why idle
ones are idle, and how many more nodes would finish sooner; (6) health: old code on a node, unreadable
records, disk, peak GPU memory, stuck tasks, failure history, throughput; (7) recently finished tasks, measured
against planned; (8) a pointer to `run.sh report` for results (status shows progress only). Every number is a count over one task model, and
check_screen() compares the stage lines, the list and the grid and prints a red line if they disagree.
"""
from __future__ import annotations

import heapq
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import textwrap
import time

from . import operations
from .h100_recovery import retry_limit
from .lease import gone, server_time

COLOR = False   # set by the CLI only when stdout is a terminal (never in logs, pipes or tests)
STYLE = {"done": "34", "ok": "32", "run": "1;32", "bad": "1;31", "warn": "33", "dim": "2", "head": "1", "info": "36",
         "left": "1;33", "green": "32", "box": "1"}
STATES = ("done", "running", "ready", "retrying", "waiting", "person")
STATE_WORDS = (("running", "running"), ("ready", "can start"), ("retrying", "restart by themselves"),
               ("waiting", "waiting"), ("person", "STOPPED"))
BLOCKS = (("data", "data check", "tasks"), ("gen-sft", "generator SFT", "fine-tunes"),
          ("pilot", "generator pilot", "tasks"), ("generate", "generation", "shards"),
          ("select", "selection", "selections"), ("sft", "student SFT", "runs"), ("sft-eval", "SFT eval", "evaluations"),
          ("grpo", "GRPO", "runs"), ("grpo-eval", "GRPO eval", "evaluations"), ("judge", "approach judge", "tasks"),
          ("track", "RL tracking", "tasks"),
          # Planned Diffusion follow-up (listed only after a trigger fired; docs/PLAN-planned-diffusion.md)
          ("pd-prep", "PD annotate+SFT", "tasks"), ("pd-pilot", "PD pilot", "tasks"),
          ("pd-generate", "PD generation", "tasks"), ("pd-students", "PD students", "tasks"),
          # sft-diffusion-v0.6 (docs/DESIGN-v0.6-diversity-for-rl-2026-12-16.md)
          ("v06-select", "v0.6 diversity data", "tasks"), ("v06-students", "v0.6 diversity runs", "tasks"),
          # sft-diffusion-v0.4 (docs/DESIGN-v0.4.md): frontier pilot, then RL only when H9 holds
          ("v04-pilot", "v0.4 frontier pilot", "tasks"), ("v04-generate", "v0.4 generation", "tasks"),
          ("v04-students", "v0.4 students", "tasks"),
          # sft-diffusion-v0.3 additions (docs/DESIGN-v0.3.md), last in the queue
          ("v03-rl", "v0.3 long RL", "tasks"), ("v03-judge", "v0.3 judge 2", "tasks"), ("v03-fit", "v0.3 data fit", "tasks"),
          # sft-diffusion-v0.5 (docs/DESIGN-v0.5-additions-2026-12-16.md), after everything above
          ("v05-cross", "v0.5 cross judge", "tasks"), ("v05-pilot", "v0.5 pilot", "tasks"),
          ("v05-olmo", "v0.5 OLMo MATH", "tasks"), ("v05-generate", "v0.5 generation", "tasks"),
          ("v05-students", "v0.5 students", "tasks"),
          # sft-diffusion-v0.7 (docs/DESIGN-v0.7-noise-placement-2026-12-17.md), last
          ("v07-pilot", "v0.7 noise placement", "tasks"),
          # sft-diffusion-v0.8 (docs/DESIGN-v0.8-solution-paths-2026-12-17.md), last
          ("v08-select", "v0.8 path-count data", "tasks"), ("v08-students", "v0.8 path-count runs", "tasks"),
          # sft-diffusion-v1.0 (docs/DESIGN-v1.0-same-weights-decoding-2026-12-22.md), last
          ("v10-check", "v1.0 model check", "tasks"), ("v10-pilot", "v1.0 pilot", "tasks"),
          ("v10-generate", "v1.0 generation", "tasks"), ("v10-select", "v1.0 selection", "tasks"),
          ("v10-students", "v1.0 students", "tasks"), ("v10-record", "v1.0 unsolved", "tasks"),
          # sft-diffusion-v1.1 (docs/DESIGN-v1.1-equal-compute-other-tests-2026-12-29.md), last
          ("v11-pilot", "v1.1 equal time", "tasks"), ("v11-generate", "v1.1 generation", "tasks"),
          ("v11-students", "v1.1 students", "tasks"), ("v11-tests", "v1.1 other test sets", "tasks"),
          # sft-diffusion-v1.2 (docs/DESIGN-v1.2-tailsft-2026-12-31.md), last
          ("v12-students", "v1.2 TailSFT", "tasks"),
          # sft-diffusion-v1.3 (docs/DESIGN-v1.3-reviewer-controls-2027-01-02.md), last
          ("v13-select", "v1.3 data", "tasks"), ("v13-students", "v1.3 students", "tasks"), ("v13-record", "v1.3 judging", "tasks"),
          # sft-diffusion-v1.4 (docs/DESIGN-v1.4-logic-puzzles-2027-01-02.md), last
          ("v14-generate", "v1.4 puzzle data", "tasks"), ("v14-students", "v1.4 students", "tasks"))
BLOCK_LABEL = {b: label for b, label, _ in BLOCKS}
BLOCK_UNIT = {b: unit for b, _, unit in BLOCKS}
ALIVE_SECONDS = 90     # workers rewrite their heartbeat every 15 s
SILENT_SECONDS = 300   # a task lease is rewritten every 60 s; silent this long = not confirmed
QUIET_SECONDS = 1800   # running but no progress.json update this long: probably stuck (model load is minutes)
LOST_SECONDS = 900     # Leases.stale: after this the next free worker takes the task over (resumes latest.pt)
RETRY_COMMAND = "bash scripts/run.sh"
CELL_LEGEND = ("cells: done/total tasks of that study, seed and condition (SFT, eval, judge, GRPO, eval, judge, tracking; Cp = C′) · ✓ all done · "
               "N▶ running · N○ can start · N↻ restart by themselves · N✗ STOPPED, needs you · · = waiting only · "
               "- = no such run")


def paint(text, style):
    return f"\033[{STYLE[style]}m{text}\033[0m" if COLOR and style and str(text).strip() else text


def strip(text):
    return re.sub(r"\033\[[0-9;]*m", "", text)


def clip(line, width):
    plain = strip(line)
    if len(plain) <= width:
        return line
    return plain[:max(10, width - 1)] + "…"


def wrap(text, width, indent="     "):
    return textwrap.wrap(text, max(60, width - 1), break_on_hyphens=False, break_long_words=False,
                         subsequent_indent=indent) or [""]


def span(seconds):
    seconds = max(0, int(seconds))
    if seconds < 3600:
        return f"{max(1, seconds // 60)}m"
    if seconds < 100 * 3600:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    return f"{seconds / 86400:.1f}d"


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def age_text(seconds):
    if seconds is None:
        return "?"
    return f"{seconds / 60:.0f} min" if seconds >= 120 else f"{max(0, seconds):.0f}s"


def kst(t):
    return time.strftime("%m-%d %H:%M", time.gmtime(t + 9 * 3600))


def natural(text):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(text))]


def size_key(tag):
    try:
        return float(str(tag).split("b")[0])
    except ValueError:
        return 1e9


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def tail(path, size=16384):
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - size))
            return handle.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def parse_time(text):
    try:
        return time.mktime(time.strptime(str(text)[:19], "%Y-%m-%dT%H:%M:%S"))
    except (TypeError, ValueError):
        return None


def short_host(name):
    return str(name or "?").split(":")[0].split(".")[0]


def gpu_rows():
    """[(index, util %, MiB used)] from nvidia-smi, or None."""
    from .gpu_check import _kill as kill
    try:
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True, start_new_session=True)
    except OSError:
        return None
    try:
        out = p.communicate(timeout=20)[0]
    except subprocess.TimeoutExpired:   # on a lost GPU it may not even end when killed (subprocess.run would wait)
        kill(p)
        p.stdout.close()
        return None
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            rows.append((parts[0], int(parts[1]), int(parts[2])))
    return rows


def code_version(root):
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "unknown code"
    except (OSError, subprocess.SubprocessError):
        return "unknown code"


def parts_of(t):
    """(row: study name, or None for the generator line; seed; column) of a task."""
    p = t["params"]
    if p.get("study") is not None:
        return p["study"], p["seed"], p["condition"]
    if t["block"] == "pilot":
        return None, None, "pilot"
    if t["block"].startswith("pd-"):   # Planned Diffusion follow-up, before the student runs
        return None, None, {"pd-prep": "PD annotate+SFT", "pd-pilot": "PD pilot"}.get(t["block"], "PD generation")
    if t["kind"] == "gen_sft":
        return None, None, f"fine-tune {p['generator']}/{p['task']}"
    if t["kind"] == "generate":
        return None, None, f"{p['source']}/{p['task']}"
    if t["kind"] == "judge":
        return None, None, "judge calibration"
    return None, None, t["kind"]


# ================================================================ model
def task_model(ctx, leases=None, *, now=None, log_dir=None):
    from .grid import build_queue, other_versions
    now = time.time() if now is None else now
    tasks = build_queue(ctx)
    by_id = {t["id"]: t for t in tasks}
    runs = ctx.runs
    max_failures = leases.max_failures if leases is not None else 2

    held, extra = {}, []
    try:       # ages by the clock of the file server, not of this node
        clock = server_time(runs / ".leases") - time.time()
    except OSError:
        clock = 0.
    for path in sorted((runs / ".leases").iterdir()) if (runs / ".leases").exists() else []:
        if path.name.startswith("."):
            continue
        owner = read(path / "owner.json") or {}
        try:
            age = now + clock - (path / "owner.json").stat().st_mtime
        except OSError:
            try:
                age = now + clock - path.stat().st_mtime
            except OSError:
                continue
        if owner.get("task"):
            dead = gone(owner)
            if dead:
                age = max(age, LOST_SECONDS + 1)
            held[owner["task"]] = {**owner, "age": age, "dead": dead}
            if owner["task"] not in by_id and age <= LOST_SECONDS:     # a worker on another version of the queue
                extra.append({"id": owner["task"], "worker": owner.get("worker"), "code": owner.get("code"),
                              "host": short_host(owner.get("worker")), "age": age})
    failures = {}
    for path in sorted((runs / ".failures").glob("*.json")):
        f = read(path)
        if f and f.get("task"):
            failures[f["task"]] = {**f, "path": str(path)}

    measured = []
    lines = []
    for log in [runs / "queue.log"] + sorted((runs / "queue-logs").glob("*.jsonl")):   # old single log + per worker
        try:
            lines += log.read_text().splitlines()
        except OSError:
            continue
    for line in lines:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        t = by_id.get(m.get("task"))
        if m.get("est_hours") is None and t is not None:
            m["est_hours"] = t["hours"]
        m["t"] = parse_time(m.get("finished"))
        m["host"] = short_host(m.get("worker"))
        m["group"] = speed_group(t) if t is not None else None
        measured.append(m)
    last_run = {}
    for m in measured:
        last_run[m.get("task")] = m

    records = []
    for t in tasks:
        student, seed, col = parts_of(t)
        r = {"id": t["id"], "task": t, "block": t["block"], "kind": t["kind"], "gpus": t["gpus"], "student": student,
             "seed": seed, "col": col, "est": t["hours"], "deps": t["deps"], "why": None, "lease": None,
             "progress": None, "frac": 0., "elapsed": None, "host": None, "worker": None}
        f = failures.get(t["id"])
        h = held.get(t["id"])
        if ctx.done(t):
            r["state"] = "done"
            m = last_run.get(t["id"])
            if m:
                r["took"], r["host"] = m["hours"] * 3600, m["host"]
        elif h is not None and h["age"] <= LOST_SECONDS:
            r["state"] = "running"
            r["lease"] = h
            r["host"], r["worker"] = short_host(h.get("worker")), h.get("worker")
            started = h.get("started_epoch") or parse_time(h.get("started"))
            r["elapsed"] = now - started if started else None
            r["silent"] = h["age"] if h["age"] > SILENT_SECONDS else None
            prog = read(ctx.dir(t) / "progress.json") or {}
            if prog.get("time") and started and prog["time"] < started - 5:
                prog = {}   # left by an earlier attempt
            r["progress"] = prog
            ref = prog.get("time") or started
            r["quiet"] = now - ref if ref else None
            if prog.get("total"):
                r["frac"] = max(0., min(1., prog.get("done", 0) / prog["total"]))
        elif f is not None and f.get("count", 0) >= retry_limit(f.get("error"), max_failures):
            r["state"] = "person"
            lines = [x.strip() for x in str(f.get("error", "")).splitlines() if x.strip()]
            r["why"] = (f"failed {f.get('count')} times, no more automatic retries · last error: "
                        f"{lines[-1][:200] if lines else '?'}")
            r["host"] = short_host(f.get("worker"))
        elif all(ctx.complete(d) is not None for d in t["deps"]):
            if h is not None:
                what = "its worker on this node died" if h["dead"] else f"its node went silent {age_text(h['age'])} ago"
                r["state"], r["why"] = "retrying", (f"{what}; "
                                                     "the next free node resumes it from its last checkpoint")
                r["host"] = short_host(h.get("worker"))
            elif f is not None and f.get("count", 0) > 0:
                lines = [x.strip() for x in str(f.get("error", "")).splitlines() if x.strip()]
                r["state"], r["why"] = "retrying", (f"failed {f.get('count')} of {max_failures} so far · last error: "
                                                     f"{lines[-1][:200] if lines else '?'}")
                r["host"] = short_host(f.get("worker"))
            else:
                r["state"] = "ready"
        else:
            r["state"] = "waiting"
        if r["state"] in ("running", "retrying", "ready"):
            r["starts"] = operations.starts_without_progress(ctx, t["id"])
        records.append(r)
    index = {r["id"]: r for r in records}
    dependents = {}
    for r in records:
        for d in r["deps"]:
            dependents.setdefault(d, []).append(r["id"])

    # speed: measured / planned per group (median = low, slowest quarter = high)
    speed = {}
    for g in ("generate-diffusion", "generate-ar", "gen_sft", "sft", "grpo", "eval", "judge"):
        ratios = sorted(m["hours"] / m["est_hours"] for m in measured
                        if m.get("group") == g and m.get("est_hours") and m.get("hours") is not None)
        speed[g] = (quantile(ratios, .5), quantile(ratios, .75), len(ratios)) if ratios else None
    every = sorted(m["hours"] / m["est_hours"] for m in measured if m.get("est_hours") and m.get("hours") is not None)
    overall = (quantile(every, .5), quantile(every, .75), len(every)) if every else None

    workers = []
    for path in sorted((runs / ".workers").glob("*.json")):
        w = read(path)
        if not w:
            continue
        age = now - float(w.get("time", 0))
        if gone(w) and w.get("state") != "stopped":
            w = {**w, "state": "stopped"}   # this host: the process is gone (killed without a last heartbeat)
            age = max(age, ALIVE_SECONDS + 1)
        mine = [r for r in records if r["state"] == "running" and r["worker"] == w.get("worker")]
        other = [x["id"] for x in extra if x["worker"] == w.get("worker")]
        if mine or other:
            state = "running"
        elif age > ALIVE_SECONDS:
            state = "finished" if w.get("state") in ("stopped",) and w.get("reason") == "queue complete" else "gone"
        elif w.get("state") == "starting":
            state = "starting"
        elif w.get("state") == "stopped":
            state = "gone"
        elif w.get("state") == "running":
            state = "busy"   # between a finished task and the next claim
        else:
            state = "idle"
        workers.append({**w, "host": short_host(w.get("host") or w.get("worker")), "age": age, "state": state,
                        "tasks": [r["id"] for r in mine], "other": other, "gpus": int(w.get("gpus") or 1)})
    # a lease held by a worker without a heartbeat file (older code) still counts as a working node
    known = {w.get("worker") for w in workers}
    for r in records:
        if r["state"] == "running" and r["worker"] not in known:
            known.add(r["worker"])
            workers.append({"worker": r["worker"], "host": r["host"], "age": r["lease"]["age"], "state": "running",
                            "tasks": [r["id"]], "gpus": r["gpus"], "visible": None})
    for x in extra:
        if x["worker"] not in known:
            known.add(x["worker"])
            workers.append({"worker": x["worker"], "host": x["host"], "age": x["age"], "state": "running", "tasks": [],
                            "other": [x["id"]], "gpus": 1, "visible": None, "code": x["code"]})

    model = {"now": now, "runs": runs, "records": records, "index": index, "dependents": dependents,
             "speed": speed, "overall": overall, "measured": measured, "workers": workers,
             "other_code": extra, "other_versions": other_versions(ctx, tasks),
             "max_failures": max_failures, "log_dir": Path(log_dir) if log_dir else None}
    for r in records:
        r["dur_low"], r["dur_high"] = durations(r, model)
        r["left_s"] = left_seconds(r) if r["state"] == "running" else None
    model["eta"] = eta(model)
    return model


def speed_group(t):
    if t["kind"] in ("generate", "pilot_gen"):
        return "generate-" + t["params"]["generator"]
    if t["kind"] == "track":
        return "eval"
    return t["kind"]


def quantile(values, q):
    if not values:
        return None
    k = (len(values) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def durations(r, model):
    """(low, high) seconds of one task from its planning estimate and the measured/planned ratio of its group."""
    sp = model["speed"].get(speed_group(r["task"])) or model["overall"]
    lo, hi = (sp[0], sp[1]) if sp else (1.0, 2.0)   # nothing measured yet: the design's calendar factor 1-2x
    return r["est"] * 3600 * lo, r["est"] * 3600 * max(lo, hi)


def left_seconds(r):
    """Seconds left of a running task; None when that is not known yet. A resumed task did not start at 0, so the rate
    counts from the first progress of this attempt."""
    p = r.get("progress") or {}
    if r["frac"] >= 0.05 and p.get("from") is not None and p.get("from_time") and p.get("total"):
        moved, seconds = p["done"] - p["from"], p["time"] - p["from_time"]
        if moved <= 0:
            return None
        return max(0., seconds * (p["total"] - p["done"]) / moved - (r.get("quiet") or 0.))
    if r["elapsed"] is not None and r["frac"] >= 0.05:
        return r["elapsed"] * (1 - r["frac"]) / r["frac"]
    return max(60., r["dur_low"] - (r["elapsed"] or 0.))


# ================================================================ time left
def eta(model):
    """Time left as (low, high) seconds: a longest-chain-first schedule of all unfinished work on the live workers
    (2-GPU tasks only on 2-GPU workers), at the median (low) and slowest-quarter (high) measured speed, never below
    the total work / GPUs nor the longest dependency chain. None when no live worker serves the queue."""
    slots = [w["gpus"] for w in model["workers"] if w["state"] in ("running", "idle", "busy", "starting")]
    if not slots:
        return None
    out = {"slots": len(slots), "gpus": sum(slots)}
    for scenario in ("low", "high"):
        ends = {}
        out[scenario] = schedule(model, slots, scenario, ends)
        out[scenario + "_ends"] = ends
    out["high"] = max(out["high"], out["low"])
    return out


def schedule(model, slots, scenario, ends=None):
    records, index, dependents = model["records"], model["index"], model["dependents"]
    todo = [r for r in records if r["state"] != "done"]
    if not todo:
        return 0.
    dur = {}
    for r in todo:
        d = r["dur_low"] if scenario == "low" else r["dur_high"]
        if r["state"] == "running":
            d = r["left_s"] if r["left_s"] is not None else r["dur_low"] * (1 - r["frac"])
            d *= (1 if scenario == "low" else max(1., r["dur_high"] / max(1., r["dur_low"])))
        dur[r["id"]] = d
    chain = {}

    def tail_len(i):
        if i in chain:
            return chain[i]
        best = 0.
        for j in dependents.get(i, ()):
            if j in dur:
                best = max(best, tail_len(j))
        chain[i] = dur.get(i, 0.) + best
        return chain[i]
    for r in todo:
        tail_len(r["id"])
    longest = max(chain.values(), default=0.)
    work = sum(dur[i] * index[i]["gpus"] for i in dur)
    pending = {i: sum(1 for d in index[i]["deps"] if d in dur) for i in dur}
    ready = {1: [], 2: []}
    clock, events = 0., []
    free = sorted(slots, reverse=True)
    for r in todo:
        if r["state"] == "running":
            g = r["gpus"]
            if g in free:
                free.remove(g)
            elif free:
                g = free.pop(0)
            heapq.heappush(events, (dur[r["id"]], r["id"], g))
    for i, n in pending.items():
        if n == 0 and index[i]["state"] != "running":
            heapq.heappush(ready[min(2, index[i]["gpus"])], (-chain[i], i))
    finish = 0.
    guard = 0
    while (events or ready[1] or ready[2]) and guard < 10 * len(dur) + 100:
        guard += 1
        started = True
        while started:
            started = False
            for k, g in enumerate(list(free)):
                heap = ready[2] if g >= 2 and ready[2] else ready[1] if ready[1] else None
                if heap is None:
                    continue
                _, i = heapq.heappop(heap)
                free.remove(g)
                heapq.heappush(events, (clock + dur[i], i, g))
                started = True
                break
        if not events:
            break   # remaining tasks need a 2-GPU worker that does not exist
        clock, i, g = heapq.heappop(events)
        finish = max(finish, clock)
        if ends is not None:
            ends[i] = clock
        free.append(g)
        free.sort(reverse=True)
        for j in dependents.get(i, ()):
            if j in pending:
                pending[j] -= 1
                if pending[j] == 0 and index[j]["state"] != "running":
                    heapq.heappush(ready[min(2, index[j]["gpus"])], (-chain[j], j))
    if ready[2] and not any(g >= 2 for g in slots):
        return math.inf
    return max(finish, work / max(1, sum(slots)), longest)


def range_text(lo, hi, now):
    if math.isinf(hi):
        return "never (2-GPU tasks left but no 2-GPU worker)", "2-GPU tasks are left but no worker has 2 GPUs: run with PAIRS=1"
    short = "about " + span(lo) + ("" if span(lo) == span(hi) else "–" + span(hi))
    a, b = kst(now + lo), kst(now + hi)
    when = a if a == b else f"{a} – {b[6:] if a[:5] == b[:5] else b}"
    return short, f"{short} left, done around {when} KST"


# ================================================================ words
def tname(r):
    return r["id"]


def progress_words(r):
    p = r.get("progress") or {}
    if p.get("stage") == "train":
        return f"update {p['done']} of {p['total']}"
    if p.get("stage") == "sampling":
        return f"sampled {p['done']} of {p['total']}"
    if str(p.get("stage", "")).startswith("model "):
        return "checking / downloading " + p["stage"][6:]
    if p.get("stage") == "loading":
        return "loading models"
    return "starting"


def left_words(r):
    if r.get("left_s") is None:
        return "time left unknown"
    return "<1m left" if r["left_s"] < 60 else f"~{span(r['left_s'])} left"


def state_phrase(r):
    st = r["state"]
    if st == "running":
        return f"running on {r['host']}, {left_words(r)}"
    return {"ready": "can start now", "retrying": "will restart by itself",
            "person": "STOPPED, needs you: these never start until it is fixed", "waiting": "itself waiting",
            "done": "done; picked up at the next queue scan"}[st]


def blocker(r, model):
    """The earliest unfinished input of a waiting task (by the queue's dependency lists)."""
    index = model["index"]
    for d in r["deps"]:
        b = index.get(d)
        if b is not None and b["state"] != "done":
            return b
    return None


def group_names(items, b):
    """'eval' for the evaluation of one run; '8 student SFT, 8 SFT eval' for a selection."""
    if b is not None and all(i["id"].startswith(b["id"] + "/") for i in items):
        return ", ".join(i["id"][len(b["id"]) + 1:] for i in items)
    if len(items) <= 4:
        return ", ".join(i["id"] for i in items)
    counts = {}
    for i in items:
        counts[i["block"]] = counts.get(i["block"], 0) + 1
    return ", ".join(f"{n} {BLOCK_LABEL.get(k, k)}" for k, n in sorted(counts.items(), key=lambda x: -x[1]))


def stage_counts(model):
    out = {}
    for b, _, _ in BLOCKS:
        out[b] = {s: 0 for s in (*STATES, "total")}
    for r in model["records"]:
        c = out.setdefault(r["block"], {s: 0 for s in (*STATES, "total")})
        c[r["state"]] += 1
        c["total"] += 1
    return out


def stage_line(model, block, c):
    text = f"     {BLOCK_LABEL.get(block, block):<15} done {c['done']} of {c['total']} {BLOCK_UNIT.get(block, 'tasks')}"
    parts = [f"{c[s]} {w}" for s, w in STATE_WORDS if c[s]]
    if parts:
        text += " · " + " · ".join(parts)
    left = [r for r in model["records"] if r["block"] == block and r["state"] != "done"]
    e = model.get("eta")
    if left and e and e.get("low_ends") and e.get("high_ends"):
        lo = max((e["low_ends"].get(r["id"], 0.) for r in left), default=0.)
        hi = max((e["high_ends"].get(r["id"], 0.) for r in left), default=0.)
        if lo > 0:
            text += f" · ~{span(lo)}" + ("" if span(lo) == span(max(lo, hi)) else f"–{span(max(lo, hi))}") + " left"
    if 0 < len(left) <= 4:
        text += " → not done: " + "; ".join(f"{r['id']} ({state_phrase(r)})" for r in left)
    return text


STAGE_RE = re.compile(r"^     (.+?) +done (\d+) of (\d+) ")


def read_stage_line(line):
    m = STAGE_RE.match(strip(line))
    if not m:
        return None
    c = {s: 0 for s in (*STATES, "total")}
    c["done"], c["total"] = int(m.group(2)), int(m.group(3))
    body = strip(line).split(" → not done: ")[0]
    for s, w in STATE_WORDS:
        k = re.search(r" · (\d+) " + re.escape(w) + r"(?= ·| \(|$)", body)
        c[s] = int(k.group(1)) if k else 0
    return c


# ================================================================ sections
def unfinished_lines(model, width, idle_nodes, live_nodes=1):
    todo = [r for r in model["records"] if r["state"] != "done"]
    listed = {s: 0 for s in STATES}
    out = [paint(f" not finished {len(todo)} of {len(model['records'])}", "head")]
    if not todo:
        return out + ["   everything is done"], listed
    by = {s: [r for r in todo if r["state"] == s] for s in STATES}

    def head(text, style):
        out.append(paint("   " + text, style))
    if by["person"]:
        listed["person"] = len(by["person"])
        head(f"STOPPED — needs you ({len(by['person'])}):", "bad")
        for r in by["person"][:12]:
            for part in wrap(f"     {r['id']} [{r['host']}]: {r['why']}", width, "       "):
                out.append(paint(part, "bad"))
        if len(by["person"]) > 12:
            out.append(paint(f"     … {len(by['person']) - 12} more: " + ", ".join(r["id"] for r in by["person"][12:18]),
                             "bad"))
        out.append(paint(f"     → fix the cause, then start `{RETRY_COMMAND}` again on any node (it clears the failure records;"
                         " records: runs/.failures/)", "bad"))
    if by["running"]:
        listed["running"] = len(by["running"])
        head(f"running now ({len(by['running'])}):", "run")
        rows = []
        for r in sorted(by["running"], key=lambda r: (natural(r["host"]), r["id"])):
            ran = f"ran {span(r['elapsed'])}" if r["elapsed"] is not None else ""
            note = f" · no lease beat {age_text(r['silent'])}" if r.get("silent") else ""
            if (r.get("quiet") or 0) > QUIET_SECONDS:
                note += f" · no progress record for {age_text(r['quiet'])}"
            rows.append((r["id"], f"on {r['host']} ({r['gpus']} GPU)", progress_words(r), left_words(r) + note, ran))
        w = [max(len(x[i]) for x in rows) for i in range(4)]
        for x in rows[:24]:
            out.append(clip(f"     {x[0]:<{w[0]}}  {x[1]:<{w[1]}}  {x[2]:<{w[2]}}  {x[3]:<{w[3]}}  {x[4]}", width))
        if len(rows) > 24:
            out.append(f"     … {len(rows) - 24} more")
    if by["retrying"]:
        listed["retrying"] = len(by["retrying"])
        head(f"will restart by itself on the next free node, from its last checkpoint ({len(by['retrying'])}):", "warn")
        for r in by["retrying"][:6]:
            for part in wrap(f"     {r['id']}: {r['why']}", width, "       ")[:3]:
                out.append(paint(part, "warn"))
        if len(by["retrying"]) > 6:
            out.append(paint(f"     … {len(by['retrying']) - 6} more", "warn"))
    if by["ready"]:
        listed["ready"] = len(by["ready"])
        two = sum(r["gpus"] == 2 for r in by["ready"])
        why = (f"{idle_nodes} node{'s are' if idle_nodes != 1 else ' is'} idle — see nodes below for why" if idle_nodes
               else "every live node is busy" if live_nodes else "no node is running")
        head(f"can start now, waiting for a free node ({len(by['ready'])}, {two} need 2 GPUs; {why}):", "info")
        names = [r["id"] for r in by["ready"]]
        for part in wrap("     " + ", ".join(names[:8]) + (f", … {len(names) - 8} more" if len(names) > 8 else ""),
                         width, "       "):
            out.append(part)
    if by["waiting"]:
        listed["waiting"] = len(by["waiting"])
        head(f"waiting for an earlier step ({len(by['waiting'])}):", "dim")
        groups = {}
        for r in by["waiting"]:
            b = blocker(r, model)
            groups.setdefault(b["id"] if b else None, (b, []))[1].append(r)
        lines = []
        merged = {}
        for key, (b, items) in groups.items():
            if b is not None and b["state"] == "running":
                lines.append((b.get("left_s") or 0, f"after {b['id']} ({state_phrase(b)}): {group_names(items, b)}", None))
            else:
                merged.setdefault(b["state"] if b else "none", []).append((b, items))
        lines.sort(key=lambda x: x[0])
        shown = [(text, style) for _, text, style in lines[:6]]
        if len(lines) > 6:
            rest = lines[6:]
            shown.append((f"after {len(rest)} more running steps: " + "; ".join(t.split(" (")[0][6:] for _, t, _ in rest[:6])
                          + (" …" if len(rest) > 6 else ""), None))
        words = (("person", "a STOPPED step — they never start until it is fixed", "bad"),
                 ("retrying", "a step that restarts by itself", "warn"), ("ready", "a step that can start now", None),
                 ("waiting", "a step that is itself waiting", "dim"), ("done", "a finished step", "dim"))
        for st, text, style in words:
            part = merged.get(st)
            if part:
                n = sum(len(items) for _, items in part)
                shown.append((f"after {text} ({n}): " + "; ".join(f"{b['id']} → {group_names(items, b)}"
                                                                    for b, items in part[:4])
                              + (f"; … {len(part) - 4} more steps" if len(part) > 4 else ""), style))
        for text, style in shown:
            parts = wrap("     " + text, width, "       ")
            if len(parts) > 3:
                parts = parts[:3]
                parts[2] = clip(parts[2] + " …", width)
            for part in parts:
                out.append(paint(part, style) if style else part)
    return out, listed


def grid_cell(items):
    if not items:
        return "-", None
    n = {s: sum(r["state"] == s for r in items) for s in STATES}
    total = len(items)
    if n["done"] == total:
        return f"{total}✓", "done"
    text = f"{n['done']}/{total}"
    marks = [(n["running"], "▶"), (n["ready"], "○"), (n["retrying"], "↻"), (n["person"], "✗")]
    text += "".join(f" {k}{m}" for k, m in marks if k)
    style = ("bad" if n["person"] else "run" if n["running"] else "warn" if n["retrying"] else
             "info" if n["ready"] else "dim")
    return text, style


def cell_counts(text):
    c = {s: 0 for s in (*STATES, "total")}
    if text == "-":
        return c
    m = re.match(r"(\d+)✓$", text)
    if m:
        c["done"] = c["total"] = int(m.group(1))
        return c
    m = re.match(r"(\d+)/(\d+)", text)
    c["done"], c["total"] = int(m.group(1)), int(m.group(2))
    for k, mark in (("running", "▶"), ("ready", "○"), ("retrying", "↻"), ("person", "✗")):
        x = re.search(r" (\d+)" + mark, text)
        c[k] = int(x.group(1)) if x else 0
    c["waiting"] = c["total"] - sum(c[s] for s in ("done", "running", "ready", "retrying", "person"))
    return c


def grid_lines(model, width):
    records = model["records"]
    drawn = {s: 0 for s in (*STATES, "total")}
    lines = [paint(" generators (fine-tune + generation shards), data and selection", "head")]
    gens = {}
    for r in records:
        if r["student"] is None:
            gens.setdefault(r["col"], []).append(r)
    cells = []
    for col in sorted(gens, key=lambda c: (c in ("data", "select"), natural(c))):
        text, style = grid_cell(gens[col])
        for k, v in cell_counts(text).items():
            drawn[k] += v
        cells.append(f"{col} " + paint(text, style))
    for part in wrap("   " + " · ".join(strip(c) for c in cells), width, "   "):
        lines.append(part)
    lines.append(paint(" by study, seed and condition", "head"))
    rows, cols = [], []
    for r in records:
        if r["student"] is not None:
            if r["student"] not in rows:
                rows.append(r["student"])
            if r["col"] not in cols:
                cols.append(r["col"])
    place = {}
    for r in records:
        if r["student"] is not None:
            place.setdefault((r["student"], r["seed"], r["col"]), []).append(r)
    seeds = {s: sorted({r["seed"] for r in records if r["student"] == s}) for s in rows}
    table = {(s, e, c): grid_cell(place.get((s, e, c), [])) for s in rows for e in seeds[s] for c in cols}
    for (text, _style) in table.values():
        for k, v in cell_counts(text).items():
            drawn[k] += v
    first = max([12] + [len(f"   {s} s{e}") + 1 for s in rows for e in seeds[s]])
    widths = {c: max([len(c)] + [len(table[(s, e, c)][0]) for s in rows for e in seeds[s]]) for c in cols}
    lines.append(paint("  ".join([f"{'   study':<{first}}", *(f"{c:<{widths[c]}}" for c in cols)]).rstrip(), "dim"))
    for s in rows:
        for e in seeds[s]:
            cells = [paint(f"{table[(s, e, c)][0]:<{widths[c]}}", table[(s, e, c)][1]) for c in cols]
            lines.append("  ".join([f"{'   ' + s + ' s' + str(e):<{first}}", *cells]).rstrip())
    for part in wrap("   " + CELL_LEGEND, width, "     "):
        lines.append(paint(part, "dim"))
    return lines, drawn


def worker_log_line(model, w):
    if model["log_dir"] is None or not w.get("visible"):
        return None
    ids = str(w["visible"]).replace(",", "-")
    # The launcher names each file with hostname -s. A prefix glob can also pick up node10 for node1.
    path = model["log_dir"] / f"queue-{w['host']}-gpu{ids}.log"
    return next((line.strip()[:160] for line in reversed(tail(path)) if line.strip()), None)


def node_lines(model, width, wanted, all_nodes=False):
    workers = model["workers"]
    if not workers:
        return [paint(" nodes", "head") + ": no worker has started yet" +
                (f" · {wanted} tasks could start now" if wanted else "")]
    live = [w for w in workers if w["state"] in ("running", "busy", "starting", "idle")]
    hosts = sorted({w["host"] for w in live}, key=natural)
    count = lambda k: sum(w["state"] == k for w in workers)   # noqa: E731
    parts = [f"{count('running')} working"] + [f"{count(k)} {k}" for k in ("busy", "starting") if count(k)]
    if count("idle"):
        from collections import Counter
        why = Counter(w.get("reason") or "waiting for work" for w in workers if w["state"] == "idle")
        parts.append(f"{count('idle')} idle — why: " + "; ".join(x for x, _ in why.most_common(3)))
    head = (paint(f" nodes: {len(hosts)} live ({', '.join(hosts) or '-'}) · {len(live)} workers · "
                  f"{sum(w['gpus'] for w in live)} GPUs", "head") + " — " + ", ".join(parts))
    out = wrap(head, width + len(head) - len(strip(head)), "   ")
    index = model["index"]
    word = {"running": "working", "busy": "busy", "starting": "starting", "idle": "idle", "gone": "gone",
            "finished": "finished"}
    shown = workers if all_nodes else live
    per_host = {}
    for m in model["measured"]:
        h = per_host.setdefault(m["host"], [0, 0.])
        h[0] += 1
        h[1] += m["hours"] * m.get("gpus", 1)
    for host in sorted({w["host"] for w in shown} | ({w["host"] for w in workers} if all_nodes else set()), key=natural):
        mine = [w for w in shown if w["host"] == host]
        done, gpu_h = per_host.get(host, [0, 0.])
        out.append(paint(f"   {host}", "head") + paint(f" · {plural(len([w for w in mine if w in live]), 'worker')}, "
                                                       f"{plural(sum(w['gpus'] for w in mine if w in live), 'GPU')} · finished "
                                                       f"{done} tasks ({gpu_h:.1f} GPU-h) so far", "dim"))
        for w in sorted(mine, key=lambda w: natural(w.get("visible") or "")):
            gpu = f"GPU {w.get('visible') or '?'}"
            if w["state"] == "running":
                if not w["tasks"]:
                    out.append(clip(f"     {gpu:<9} {word['running']:<8} {w['other'][0]}  (not in the queue of this "
                                    "checkout: other code version)", width))
                    continue
                r = index[w["tasks"][0]]
                text = (f"     {gpu:<9} {word['running']:<8} {r['id']}  {progress_words(r)}  {left_words(r)}  "
                        f"ran {span(r['elapsed'] or 0)}")
                line = worker_log_line(model, w)
                out.append(clip(text, width))
                if line:
                    out.append(paint(clip(f"               log: {line}", width), "dim"))
                continue
            what = {"busy": "finished a task, claiming the next", "starting": "loading / checking the node",
                    "gone": f"no heartbeat {age_text(w['age'])}: stopped, crashed or removed; nothing waits for it",
                    "finished": "queue complete"}.get(w["state"], w.get("reason") or "waiting for work")
            out.append(paint(clip(f"     {gpu:<9} {word[w['state']]:<8} {what} · seen {age_text(w['age'])} ago", width),
                             {"busy": "warn", "starting": "info", "idle": "dim", "gone": "dim"}.get(w["state"])))
    slots = len(live)
    more = max(0, wanted - slots)
    out.append(paint(f"   {wanted} task{'s' if wanted != 1 else ''} could run now (running + can start + will restart) "
                     f"on {slots} live worker{'s' if slots != 1 else ''}", "dim") +
               (paint(f" → {more} more worker{'s' if more != 1 else ''} (GPU or GPU pair) would finish sooner", "info")
                if more else ""))
    ready2 = sum(r["state"] in ("ready", "retrying") and r["gpus"] == 2 for r in model["records"])
    if ready2 and not any(w["gpus"] >= 2 for w in live):
        out.append(paint(f"   {ready2} task(s) need 2 GPUs but no live worker has 2: start nodes with PAIRS=1 (default)",
                         "bad"))
    hidden = [f"{count(k)} {k}" for k in ("gone", "finished") if count(k)]
    if hidden and not all_nodes:
        out.append(paint(f"   ({', '.join(hidden)} not shown; --all-nodes)", "dim"))
    return out


def recent_lines(model, width, n=8):
    """The last finished tasks with their measured and planned time (from runs/queue-logs/)."""
    done = sorted((m for m in model["measured"] if m["t"]), key=lambda m: m["t"])[-n:]
    if not done:
        return []
    out = [paint(" recently finished (measured / planned)", "head")]
    for m in reversed(done):
        est = m.get("est_hours")
        slow = est and m["hours"] > 2 * est
        line = (f"   {kst(m['t'])}  {m['host']:<12} {m['task']}  {span(m['hours'] * 3600)} / "
                f"{span(est * 3600) if est else '?'}" + ("  (over 2x planned)" if slow else ""))
        out.append(paint(clip(line, width), "warn" if slow else None))
    return out


def pilot_lines(model, ctx, width):
    """The generator pilot and the judge: settings sampled and judged, the decision and gate when made, the settings
    the main study uses, calibration agreement, mean approach count so far, optional studies left out."""
    runs = Path(model["runs"])
    recs = [r for r in model["records"] if r["block"] == "pilot"]
    out = [paint(" generator pilot and approach judge", "head")]
    gens = [r for r in recs if r["kind"] == "pilot_gen"]
    judges = [r for r in recs if r["kind"] == "judge"]
    settings = {r["task"]["params"]["key"] for r in gens}
    done_settings = {r["task"]["params"]["key"] for r in judges if r["state"] == "done"}
    out.append(f"   settings judged {len(done_settings)} of {len(settings)} · sample shards done "
               f"{sum(r['state'] == 'done' for r in gens)} of {len(gens)}")
    d = read(runs / "sdrl" / "pilot" / "decision.json")
    if not d:
        out.append(paint("   decision: not made yet (pilot/decide runs when every setting is judged)", "dim"))
    else:
        dec = d["decision"]
        stats = d.get("stats") or {}

        def cell(key, table=stats):
            v = table.get(key) or {}
            acc, ap = v.get("accuracy"), v.get("approaches")
            return (f"{key} (accuracy {100 * acc:.1f}%" if acc is not None else f"{key} (accuracy -") + \
                   (f", approaches {ap:.2f})" if ap is not None else ", approaches -)")
        out.append(f"   floor: accuracy >= {100 * dec['floor']:.1f}% (AR T=1.0 {100 * dec['reference_accuracy']:.1f}% "
                   "minus 5 points)")
        out.append(f"   chosen Dream {cell(dec['diffusion']['chosen'])} · AR' {cell(dec['ar_prime']['chosen'])}")
        g = dec["gate"]
        out.append(paint(f"   gate: {'passed' if g['passed'] else 'FAILED'} (approaches Dream - AR' = "
                         f"{g['difference'] if g['difference'] is None else round(g['difference'], 3)})",
                         "ok" if g["passed"] else "warn"))
        if d.get("infill"):
            gi = d["infill"]["gate"]
            out.append(paint(f"   infilling: chosen {cell(d['infill']['diffusion']['chosen'], d.get('infill_stats') or {})}"
                             f" · gate {'passed' if gi['passed'] else 'FAILED'}", "ok" if gi["passed"] else "warn"))
        elif not g["passed"]:
            out.append(paint("   infilling pilot running or waiting (the gate failed once)", "warn"))
        f = d.get("final")
        if f:
            out.append(paint(f"   main study uses: Dream {f['diffusion']} ({f['diffusion_mode']}) · C: {f['ar']} · "
                             f"C': {f['ar_prime']} — {f['outcome']}", "bad" if f["negative"] else "ok"))
        else:
            out.append(paint("   main-study settings: not final yet (pilot/final)", "dim"))
    if ctx is not None:
        cal = ctx.complete("judge/calibration")
        if cal is not None:
            if cal.get("available"):
                out.append(f"   judge calibration (arXiv 2606.29985, {cal['problems']} problems): exact approach-count "
                           f"agreement {100 * cal['exact_count_agreement']:.0f}%, within one "
                           f"{100 * cal['within_one']:.0f}%, all-distinct kappa "
                           f"{'-' if cal['all_distinct_kappa'] is None else round(cal['all_distinct_kappa'], 2)}")
            else:
                out.append(paint(f"   judge calibration not possible: {cal.get('reason')}", "warn"))
        table = {}
        for r in model["records"]:
            if r["kind"] == "judge" and r["state"] == "done" and r["task"]["params"].get("study"):
                p = r["task"]["params"]
                c = ctx.complete(r["id"]) or {}
                if c.get("approaches") is not None:
                    table.setdefault((p["study"], p["phase"]), {}).setdefault(p["condition"], []).append(c["approaches"])
        for (study, phase), arms in sorted(table.items()):
            cells = [f"{a} {sum(v) / len(v):.2f} (n {len(v)})" for a, v in sorted(arms.items())]
            for part in wrap(f"   approaches {study} {phase}: " + " · ".join(cells), width, "          "):
                out.append(part)
    pd = [r for r in model["records"] if r["block"].startswith("pd-")]
    if pd:
        trig = read(runs / "sdrl" / "planned" / "trigger.json") or {}
        dec = read(runs / "sdrl" / "planned" / "decision.json")
        text = (f"   Planned Diffusion follow-up: triggered by {', '.join(trig.get('triggers') or ['(being recorded)'])}"
                f" · {sum(r['state'] == 'done' for r in pd)} of {len(pd)} tasks done")
        if dec:
            g = dec["gate"]
            text += (f" · PD pilot chose {dec['chosen']}, gate vs C' {'passed' if g['passed'] else 'FAILED (negative)'}")
        for part in wrap(text, width, "          "):
            out.append(paint(part, "info"))
    for path in sorted((runs / "sdrl" / "unavailable").glob("*.json")):
        u = read(path) or {}
        out.append(paint(clip(f"   left out: {u.get('model')} could not be downloaded ({u.get('error', '')[:120]}); "
                              "its study is skipped and reported as not run", width), "warn"))
    try:   # sft-diffusion-v1.0: a blocked generator, a gate that did not pass
        from .v10 import status_lines
        out += [paint(clip("   " + x, width), "warn") for x in status_lines(runs)]
    except Exception:  # noqa: BLE001 - status never fails on this
        pass
    return out


def model_lines(ctx, width):
    """Every model the run needs and where it comes from: a cluster copy (/group-volume/models/<name>), a finished
    download, a download in progress, or missing (needs a download: copy it to /group-volume/models/<name>, or the
    prefetch of bash scripts/run.sh fetches it)."""
    if ctx is None:
        return []
    from . import models
    c = ctx.cfg
    need = [c["generators"]["diffusion"]["model"], c["generators"]["ar"]["model"], c["judge"]["model"]]
    need += [s["student"] for s in c["studies"]] + [c["eval"]["embedding_model"]]
    pins = c.get("model_revisions") or {}
    flowing = {}
    for r in models.downloads():   # the record of the pinned commit first
        repo = r.get("repo")
        if repo not in flowing or (pins.get(repo) and r.get("revision") == pins.get(repo)):
            flowing[repo] = r
    out, missing = [paint(" models", "head")], []
    for repo in dict.fromkeys(need):
        copy = models.local(repo)
        pin = pins.get(repo)
        if copy:
            out.append(paint(clip(f"   {repo:<34} cluster copy {copy}", width), "ok"))
        elif models.have(repo, pin):
            out.append(paint(clip(f"   {repo:<34} downloaded (revision {(pin or models.ready(repo))[:12]})", width),
                             "ok"))
        elif repo in flowing:
            r = flowing[repo]
            out.append(paint(clip(f"   {repo:<34} downloading {r.get('gb', 0):.1f} / {r.get('total_gb') or 0:.1f} GB "
                                  f"on {short_host(r.get('host', '?'))}", width), "warn"))
        elif models.ready(repo):   # a download of another commit than the pin: tasks download the pin first
            out.append(paint(clip(f"   {repo:<34} old commit {models.ready(repo)[:12]} downloaded, pinned {pin[:12]} "
                                  "missing (the first task or the prefetch downloads it)", width), "warn"))
        else:
            missing.append(repo)
            out.append(paint(clip(f"   {repo:<34} MISSING: needs a download", width), "bad"))
    if missing:
        root = os.environ.get("SDRL_LOCAL_MODELS") or "/group-volume/models"
        for part in wrap("   to skip the download, put them at " + ", ".join(f"{root}/{m.split('/')[-1]}"
                                                                          for m in missing), width, "     "):
            out.append(paint(part, "bad"))
    return out


def health_lines(model, width, root):
    """Things that stop or slow the run before they show up as failures: old code on a node, unreadable queue
    records, little disk left, GPU memory close to 80 GB, tasks without progress, repeated failures."""
    out, runs, now = [], Path(model["runs"]), model["now"]
    current = code_version(root)
    for w in model["workers"]:
        if w["state"] in ("running", "busy", "starting", "idle") and w.get("code") and w["code"] != current:
            out.append(("warn", f"{w['host']} GPU {w.get('visible') or '?'} runs code {w['code']}, this checkout is "
                                f"{current}: git pull there, stop it (Ctrl-C) and start bash scripts/run.sh again"))
    for name in ("", ".leases", ".failures", ".workers", "sdrl"):
        path = runs / name
        if path.exists() and not os.access(path, os.R_OK | os.X_OK):
            out.append(("bad", f"cannot read {path} as {os.environ.get('USER', '?')}: counts above are incomplete; run "
                               "status as the account that runs the workers"))
    try:
        import shutil
        free = shutil.disk_usage(runs.resolve()).free / 2 ** 30
        style = "bad" if free < 100 else "warn" if free < 300 else None
        out.append((style, f"disk free under {runs.resolve().parent}: {free:,.0f} GB"
                           + (" — tasks refuse to start below 30 GB" if style else "")))
    except OSError:
        pass
    peaks = {}
    for m in model["measured"]:
        peak = m.get("peak_gpu_gb")
        if isinstance(peak, list) and peak:
            key = ("train" if m.get("group") == "train" else m.get("group") or "?", int(m.get("gpus", 1)))
            peaks[key] = max(peaks.get(key, 0.), max(peak))
    if peaks:
        text = ", ".join(f"{k} {g}-GPU {v:.1f} GB" for (k, g), v in sorted(peaks.items()))
        top = max(peaks.values())
        out.append(("bad" if top > 76 else "warn" if top > 70 else None,
                    f"peak GPU memory so far (of 80 GB): {text}"))
    quiet = [r for r in model["records"] if r["state"] == "running" and (r.get("quiet") or 0) > QUIET_SECONDS]
    for r in quiet[:4]:
        out.append(("bad", f"{r['id']} on {r['host']}: no progress record for {age_text(r['quiet'])} "
                           "(stuck? check its log; stopping that worker hands the task to the next free node)"))
    failures = [x for x in (read(p) for p in sorted((runs / ".failures").glob("*.json"))) if x]
    recovered = [f for f in failures if model["index"].get(f.get("task"), {}).get("state") == "done"]
    if failures:
        from collections import Counter
        kinds = Counter((str(f.get("error", "")).strip().splitlines() or ["?"])[-1].split(":")[0][:40] for f in failures)
        out.append(("warn" if len(failures) > len(recovered) else None,
                    f"{len(failures)} task(s) failed at least once, {len(recovered)} of them later finished · "
                    "errors: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common(4))))
    rates = []
    for hours in (1, 6, 24):
        got = [m for m in model["measured"] if m["t"] and now - m["t"] <= hours * 3600]
        rates.append(f"last {hours}h {len(got)} tasks ({sum(m['hours'] * m.get('gpus', 1) for m in got):.1f} GPU-h)")
    out.append((None, "finished: " + " · ".join(rates)))
    lines = [paint(" health", "head")]
    for style, text in out:
        for part in wrap("   " + text, width, "     "):
            lines.append(paint(part, style))
    return lines


def check_screen(model, top, listed, drawn):
    """The stage lines, the not-finished list and the grid must give the same counts."""
    out = []
    a = {s: sum(c.get(s, 0) for c in top.values()) for s in (*STATES, "total")}
    if (a["done"], a["total"]) != (drawn["done"], drawn["total"]):
        out.append(f"stage lines {a['done']} of {a['total']} done but grid {drawn['done']} of {drawn['total']}")
    for st, word in STATE_WORDS:
        if not a[st] == drawn[st] == listed.get(st, 0):
            out.append(f"{word}: stage lines {a[st]}, grid {drawn[st]}, list {listed.get(st, 0)}")
    working = {i for w in model["workers"] if w["state"] == "running" for i in w["tasks"]}
    running = {r["id"] for r in model["records"] if r["state"] == "running"}
    if working != running:
        out.append(f"running tasks not in the node list: {sorted(running - working)[:4]}")
    return out


# ================================================================ summary box and stage table (common layout)
START_COMMAND = "bash scripts/run.sh   (on each node)"
REPORT_COMMAND = "bash scripts/run.sh report"


def kst_full(t):
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(t + 9 * 3600))


def summary_counts(records):
    """LEFT = total - done = RUNNING + FAILED + WAITING. FAILED: failed or lost tasks that need a person (STOPPED) or
    a retry (restart by themselves); WAITING: can start now or waiting for an earlier step."""
    n = {s: 0 for s in STATES}
    for r in records:
        n[r["state"]] += 1
    total = len(records)
    out = {"total": total, "done": n["done"], "left": total - n["done"], "running": n["running"],
           "failed": n["person"] + n["retrying"], "waiting": n["ready"] + n["waiting"]}
    return out


def finish_range(model, ids=None):
    """(low, high) seconds from now until the given unfinished tasks (all when None) are done, from the measured
    schedule; None when unknown (no live worker, or no measured run yet)."""
    e = model.get("eta")
    if e is None or model.get("overall") is None:
        return None
    if ids is None:
        return e["low"], e["high"]
    lo = max((e["low_ends"].get(i, 0.) for i in ids), default=0.)
    hi = max((e["high_ends"].get(i, 0.) for i in ids), default=0.)
    if lo <= 0:
        return None
    return lo, max(lo, hi)


def finish_text(now, rng):
    if rng is None:
        return "unknown"
    lo, hi = rng
    if math.isinf(hi):
        return "never (no 2-GPU worker)"
    a, b = kst(now + lo), kst(now + hi)
    return a if a == b else f"{a}–{b[6:] if a[:5] == b[:5] else b}"


def hours_text(lo, hi):
    a, b = span(lo), span(hi)
    return a if a == b else f"{a}–{b}"


def box_lines(model, c=None):
    """The two-line summary box: the last two lines of the screen."""
    now = model["now"]
    c = c or summary_counts(model["records"])
    bar = paint("┃", "box")
    nums = (f"{paint('LEFT ' + format(c['left'], ',') + ' of ' + format(c['total'], ','), 'left')}   "
            f"{paint('RUNNING ' + format(c['running'], ','), 'run')}   "
            f"{paint('DONE ' + format(c['done'], ','), 'green')}   "
            f"{paint('FAILED ' + format(c['failed'], ','), 'bad' if c['failed'] else 'dim')}   "
            f"WAITING {c['waiting']:,}")
    out = [f"{bar} {nums}"]
    if c["total"] and c["left"] == 0:
        last = max((m["t"] for m in model["measured"] if m.get("t")), default=None)
        out.append(f"{bar} " + paint(f"ALL DONE {c['done']:,} of {c['total']:,} · last task finished "
                                     f"{kst(last) + ' KST' if last else 'unknown'} · results: {REPORT_COMMAND}", "ok"))
        return out
    if c["running"] == 0:
        out.append(f"{bar} " + paint(f"no node is working · start: {START_COMMAND}", "bad"))
        return out
    hosts = {w["host"] for w in model["workers"] if w["state"] == "running"}   # same count as the nodes line
    gpus = sum(w["gpus"] for w in model["workers"] if w["state"] == "running")
    where = f"{plural(len(hosts), 'node')}, {gpus} GPU{'' if gpus == 1 else 's'} working"
    rng = finish_range(model)
    if rng is None:
        when = "finish unknown (no measured run yet)"
    elif math.isinf(rng[1]):
        when = "finish never: 2-GPU tasks left but no 2-GPU worker (run with PAIRS=1)"
    else:
        when = f"finish {finish_text(now, rng)} KST (in {hours_text(*rng)})"
    out.append(f"{bar} {when} · {where}")
    return out


def stage_rows(model):
    """[(stage, done, total, running, left, failed, finish text)] per block, then the total row."""
    now = model["now"]
    rows = []
    for b, label, _ in BLOCKS:
        recs = [r for r in model["records"] if r["block"] == b]
        if not recs:
            continue
        c = summary_counts(recs)
        todo = [r["id"] for r in recs if r["state"] != "done"]
        fin = "done" if not todo else finish_text(now, finish_range(model, todo))
        rows.append((label, c["done"], c["total"], c["running"], c["left"], c["failed"], fin))
    known = {b for b, _, _ in BLOCKS}
    extra = [r for r in model["records"] if r["block"] not in known]
    if extra:
        c = summary_counts(extra)
        rows.append(("other", c["done"], c["total"], c["running"], c["left"], c["failed"], "unknown"))
    t = [sum(r[k] for r in rows) for k in range(1, 6)]
    c = summary_counts(model["records"])
    fin = "done" if not c["left"] else finish_text(now, finish_range(model))
    rows.append(("total", *t, fin))
    return rows


def stage_table_lines(model, rows=None):
    rows = rows or stage_rows(model)
    out = [paint(f" {'stage':<16} {'done/total':>12} {'running':>8} {'left':>7} {'failed':>7}   finish (KST)", "head")]
    for name, done, total, running, left, failed, fin in rows:
        line = (f" {name:<16} {f'{done:,}/{total:,}':>12} {running:>8,} {left:>7,} {failed:>7,}   {fin}")
        style = "head" if name == "total" else "bad" if failed else "run" if running else "done" if not left else None
        out.append(paint(line, style))
    return out


def box_check(c, rows):
    """The box arithmetic and the table's total row against the box; empty when they agree."""
    out = []
    if c["left"] != c["running"] + c["failed"] + c["waiting"]:
        out.append(f"LEFT {c['left']} != RUNNING {c['running']} + FAILED {c['failed']} + WAITING {c['waiting']}")
    if c["left"] != c["total"] - c["done"]:
        out.append(f"LEFT {c['left']} != total {c['total']} - DONE {c['done']}")
    t = rows[-1]
    if (t[1], t[2], t[3], t[4], t[5]) != (c["done"], c["total"], c["running"], c["left"], c["failed"]):
        out.append(f"stage table total {t[1]}/{t[2]} running {t[3]} left {t[4]} failed {t[5]} differs from the box")
    return out


ATTENTION_MAX = 8
NAMES_MAX = 8
SILENT_HOST_SECONDS = 1800   # a node whose workers have not written a heartbeat for this long
FORGET_HOST_SECONDS = 86400  # nodes gone longer than this are not listed at all


def last_error(r):
    why = str(r.get("why") or "?")
    return why.split("last error: ", 1)[1] if "last error: " in why else why


def names(items):
    items = sorted(set(items), key=natural)
    return " ".join(items[:NAMES_MAX]) + (f" +{len(items) - NAMES_MAX}" if len(items) > NAMES_MAX else "")


def attention_lines(model, broken, hung, width):
    """Failed, stopped and hung tasks grouped by error (one line per error, with a count and the nodes), then red
    lines for real problems only (STOP requested, screen counts disagree, hung task on this node)."""
    groups = {}
    for r in model["records"]:
        if r["state"] in ("person", "retrying"):
            tag = "STOPPED" if r["state"] == "person" else "retrying"
            key = (tag, last_error(r)[:100])
        elif r["state"] == "running" and (r.get("quiet") or 0) > QUIET_SECONDS:
            key = ("hung?", f"no progress record > {QUIET_SECONDS // 60} min")
        elif (r.get("starts") or 0) >= RESTART_LOOP:
            key = ("restart loop", restart_text(r))
        else:
            continue
        groups.setdefault(key, []).append(r)
    order = {"STOPPED": 0, "hung?": 1, "restart loop": 1.5, "retrying": 2}
    items = sorted(groups.items(), key=lambda kv: (order[kv[0][0]], -len(kv[1]), kv[0][1]))
    out = []
    for (tag, err), rs in items[:ATTENTION_MAX]:
        if len(rs) == 1:
            r = rs[0]
            out.append(clip(f"   {r['id']} · {r.get('host') or '?'} · {tag}: {err}", width))
        else:
            out.append(clip(f"   {len(rs)}× {tag}: {err} · {names(r.get('host') or '?' for r in rs)}", width))
    if len(items) > ATTENTION_MAX:
        rest = sum(len(rs) for _, rs in items[ATTENTION_MAX:])
        out.append(f"   +{len(items) - ATTENTION_MAX} more errors ({rest} tasks; status --full)")
    real = []
    if (Path(model["runs"]) / "STOP").exists():
        real.append(" STOP REQUESTED: workers stop after their current task (starting run.sh again clears it)")
    if broken:
        real.append(f" ✗ screen counts disagree: {broken[0]}" + (f" (+{len(broken) - 1} more)" if len(broken) > 1 else ""))
    real += hung[:2]
    n = sum(len(rs) for _, rs in items)
    if not out and not real:
        return []
    return [paint(f" needs attention ({n})", "bad")] + out + [paint(clip(x, width), "bad") for x in real]


def nodes_line(model):
    """One line for any number of nodes: how many work, which are idle, which went silent."""
    hosts = {}
    for w in model["workers"]:
        hosts.setdefault(w["host"], []).append(w)
    working, idle, silent = [], [], []
    for h, ws in hosts.items():
        if any(w["state"] == "running" for w in ws):
            working.append(h)
        elif any(w["state"] in ("idle", "busy", "starting") for w in ws):
            idle.append(h)
        elif not all(w["state"] == "finished" for w in ws):
            age = min(w["age"] for w in ws)
            if SILENT_HOST_SECONDS < age < FORGET_HOST_SECONDS:
                silent.append(h)
    if not (working or idle or silent):
        return " nodes 0 working"
    text = f" nodes {len(working)} working"
    if idle:
        text += f" · {len(idle)} idle ({names(idle)})"
    if silent:
        text += f" · {len(silent)} silent >{SILENT_HOST_SECONDS // 60} min ({names(silent)})"
    return paint(text, None if working else "warn")


def node_task_lines(model, width):
    """Which node holds what: one cell per node (stage x count of its running tasks), packed into columns."""
    label = {b: name for b, name, _ in BLOCKS}
    index = model.get("index") or {r["id"]: r for r in model["records"]}
    hosts = {}
    for w in model["workers"]:
        hosts.setdefault(w["host"], []).append(w)
    cells = []
    for h in sorted(hosts, key=natural):
        ws = hosts[h]
        from collections import Counter
        what = Counter(label.get(index[t]["block"], index[t]["block"]) for w in ws if w["state"] == "running"
                       for t in w.get("tasks") or [] if t in index)
        if what:
            cells.append((h + " " + ", ".join(f"{k} ×{n}" for k, n in what.most_common()), None))
        elif any(w["state"] in ("idle", "busy", "starting") for w in ws):
            cells.append((h + " idle", "warn"))
    if not cells:
        return []
    cw = max(len(c) for c, _ in cells) + 3
    per = max(1, (width - 3) // cw)
    out = []
    for i in range(0, len(cells), per):
        row = cells[i:i + per]
        out.append("   " + "".join(paint(f"{c:<{cw}}" if j < len(row) - 1 else c, st) for j, (c, st) in enumerate(row)))
    return out


def bottom_screen(model, head, counts, rows, broken, hung, width):
    """head (title, and with --full every detail section), then the core at the bottom where the terminal shows it:
    needs attention, nodes line, stage table, and the summary box as the last two lines."""
    out = list(head) + attention_lines(model, broken, hung, width) + [nodes_line(model)] + node_task_lines(model, width) + [""]
    out += stage_table_lines(model, rows) + [""] + box_lines(model, counts)
    return "\n".join(out) + "\n"

# ================================================================ screen
# ================================================================ compact screen (default)
BLOCK_WHAT = {"data": "data checks", "gen-sft": "fine-tune the generators", "pilot": "pilot: sample + score generator settings",
              "judge": "judge which approach each sample uses", "generate": "generate the SFT data (shards)",
              "select": "pick the generator setting", "sft": "student SFT runs", "sft-eval": "evaluate SFT students",
              "grpo": "student GRPO runs", "grpo-eval": "evaluate GRPO students", "track": "held-out curve points",
              "pd-prep": "PD annotate + SFT", "pd-pilot": "PD pilot", "pd-generate": "PD generation",
              "pd-students": "PD students", "v03-rl": "v0.3 GRPO to 600 updates", "v03-judge": "v0.3 second judge (phi-4)",
              "v03-fit": "v0.3 data fit (NLL)", "v04-pilot": "v0.4 frontier pilot (perturbed Dream vs AR)",
              "v04-generate": "v0.4 generation of the frontier choices", "v04-students": "v0.4 students",
              "v05-cross": "v0.5 judge Dream against AR solutions of the same problem",
              "v05-pilot": "v0.5 pilot (left-to-right Dream, AR rationale, AR approach list)",
              "v05-olmo": "v0.5 OLMo student on MATH", "v05-generate": "v0.5 generation for the student controls",
              "v05-students": "v0.5 student controls",
              "v06-select": "v0.6 group and select the added solutions (many / few approaches, mixtures)",
              "v06-students": "v0.6 students: does diversity help RL",
              "v07-pilot": "v0.7 where the decoding noise is placed (early, middle, late, every step)",
              "v08-select": "v0.8 write the added solutions (one / two distinct diffusion solutions, repeated)",
              "v08-students": "v0.8 students: how many distinct solutions per problem before RL",
              "v10-check": "v1.0 the generator loads and both modes return text (blocked if not)",
              "v10-pilot": "v1.0 pilot: what the diffusion mode solves and writes that the AR mode does not",
              "v10-generate": "v1.0 generation over the pool (AR mode twice, other AR family, AR told to differ, diffusion mode)",
              "v10-select": "v1.0 group and select the four added solutions of every condition",
              "v10-students": "v1.0 students: SFT on mixed sources, GRPO to 600 updates",
              "v10-record": "v1.0 training problems the SFT-only student never solves",
              "v11-pilot": "v1.1 AR samples for the GPU time of the diffusion mode, pilot problems",
              "v11-generate": "v1.1 the same over the training problems, group and select condition HA",
              "v11-students": "v1.1 students of condition HA: SFT, GRPO to 600 updates",
              "v11-tests": "v1.1 final students on AMC 2023, AIME 2024, AIME 2025",
              "v12-students": "v1.2 TailSFT on the data of C' and B, random left-out control: SFT, GRPO",
              "v13-select": "v1.3 controls of v1.0: choose the solutions from the stored pool",
              "v13-students": "v1.3 students: equal length, added problems, more seeds, second draw: SFT, GRPO",
              "v13-record": "v1.3 judges: are the steps valid, how many approaches do the students use",
              "v14-generate": "v1.4 logic puzzles: AR and diffusion solutions, gate, selection",
              "v14-students": "v1.4 students on logic puzzles: SFT, GRPO to 600 updates"}


def _study(block):
    return "v0.3" if block.startswith("v03") else "v0.4" if block.startswith("v04") else \
        "v0.5" if block.startswith("v05") else "v0.6" if block.startswith("v06") else \
        "v0.7" if block.startswith("v07") else "v0.8" if block.startswith("v08") else \
        "v1.0" if block.startswith("v10") else "v1.1" if block.startswith("v11") else \
        "v1.2" if block.startswith("v12") else "v1.3" if block.startswith("v13") else \
        "v1.4" if block.startswith("v14") else \
        "planned diffusion" if block.startswith("pd-") else "main study"


def speed_lines(model, running, width):
    """Is it slow or stuck? Measured hours / planned hours per kind of task (finished tasks), running tasks with no
    progress record for QUIET_SECONDS (stuck?), running tasks past 3x their planned hours (slow), and a one-line
    verdict."""
    out = []
    sp = {g: v for g, v in (model.get("speed") or {}).items() if v}
    if sp:
        out.append(clip("SPEED measured/planned (finished tasks): " + "  ".join(
            f"{g} x{v[0]:.1f} (n {v[2]})" for g, v in sorted(sp.items(), key=lambda kv: -kv[1][0])), width))
    else:
        out.append("SPEED nothing finished with a time record yet")
    stuck = [r for r in running if (r.get("quiet") or 0) > QUIET_SECONDS or r.get("silent")]
    slow = [r for r in running if r not in stuck and r.get("elapsed") and r.get("est")
            and r["elapsed"] > 3 * r["est"] * 3600]
    for name, rows, why in (("STUCK", stuck, f"no progress > {QUIET_SECONDS // 60} min"),
                            ("SLOW", slow, "running > 3x planned")):
        if rows:
            out.append(f"{name} {len(rows)} of {len(running)} running ({why}):")
            for r in sorted(rows, key=lambda r: -(r.get("elapsed") or 0))[:5]:
                ran = span(r["elapsed"]) if r.get("elapsed") is not None else "?"
                out.append(clip(f"  {r['id']} @{r.get('host') or '?'} ran {ran}, planned {r['est']:.1f}h, "
                                f"{int(100 * r.get('frac') or 0)}% done", width))
            if len(rows) > 5:
                out.append(f"  ... {len(rows) - 5} more")
    worst = max(sp.values(), key=lambda v: v[0]) if sp else None
    if stuck:
        verdict = (f"PROBLEM: {len(stuck)} running tasks show no progress (stop those workers and run "
                   "bash scripts/run.sh again; the task resumes on a free node)")
    elif worst and worst[0] >= 2:
        g = max(sp, key=lambda k: sp[k][0])
        verdict = f"NO FAULT FOUND: {g} runs {worst[0]:.1f}x slower than planned; that is why it takes long"
    else:
        verdict = "NO FAULT FOUND: tasks progress at about the planned speed"
    out.append(verdict)
    return out



EXP_RE = re.compile(r"^(?:(v03|v04|v05|v06|v08|v10|v11|v12|v13|v14|planned)/)?(?:sft|grpo)/([^/]+)/([^/]+)/([^/]+)/(s\d+)")
STEP_ORDER = ("SFT", "SFT eval", "RL", "RL eval", "curve")


def _exp_step(tid):
    m = EXP_RE.match(tid)
    rest = tid[m.end():]
    is_sft = tid[len(m.group(1) or "") + (1 if m.group(1) else 0):].startswith("sft/")
    if rest.startswith("/track"):
        return "curve"
    if rest.startswith("/eval"):
        return "SFT eval" if is_sft else "RL eval"
    return "SFT" if is_sft else "RL"


RESTART_LOOP = 3


def restart_text(r):
    return f"started {r['starts']} times without saving more than before"


def version_notes(model):
    """Workers on tasks this checkout does not know, and finished results made by another version of the code."""
    out, extra, other = [], model.get("other_code") or [], model.get("other_versions") or {}
    if extra:
        out.append(f"other code version: {len(extra)} running task(s) are not in the queue of this checkout ("
                   + ", ".join(x["id"] for x in extra[:3]) + (", ..." if len(extra) > 3 else "") + "); their nodes are busy")
    for name, text in (("scorer", "another version of the scorer"), ("settings", "other settings than this checkout has")):
        ids = sorted(i for i, what in other.items() if name in what)
        if ids:
            out.append(f"{len(ids)} finished task(s) made with {text} ({', '.join(ids[:3])}{', ...' if len(ids) > 3 else ''}); "
                       "used as they are, listed in the report")
    return out


def experiments(recs):
    """One experiment = one student model x task x SFT data source x seed: SFT, its evaluation, GRPO (RL), its
    evaluation and the held-out curve (main study), or one long RL run with its evaluation (v0.3). Every other task
    (data checks, generator fine-tunes, pilot, generation shards, judging, selection, fits) is shared preparation."""
    exps, prep = {}, []
    for r in recs:
        m = EXP_RE.match(r["id"])
        if not m:
            prep.append(r)
            continue
        study = _study(r["block"])
        exps.setdefault((study, m.group(2), m.group(3), m.group(4), m.group(5)), []).append(r)
    rows = []
    for key, rs in exps.items():
        states = {r["state"] for r in rs}
        open_ = [r for r in rs if r["state"] != "done"]
        if not open_:
            state = "done"
        elif "person" in states:
            state = "failed"
        elif "running" in states:       # a task that waits for its next worker is not running
            state = "running"
        else:
            state = "waiting"
        step = min((_exp_step(r["id"]) for r in open_), key=lambda st: STEP_ORDER.index(st)) if open_ else ""
        rows.append({"study": key[0], "model": key[1], "task": key[2], "source": key[3], "seed": key[4],
                     "state": state, "step": step, "tasks": rs})
    return rows, prep


UNIT = "one experiment run"


def chain_lines(model, prep):
    """One line per unfinished preparation stage, in queue order: done of total, running, can start, waiting,
    STOPPED, and for a stage where nothing runs or can start, the stage it waits for (or the error that stopped it).
    The screen showed only 'N of M done' before, which hid where the chain stood and why nothing moved."""
    label = {b: name for b, name, _ in BLOCKS}
    by = {}
    for r in prep:
        by.setdefault(r["block"], []).append(r)
    order = [b for b, _, _ in BLOCKS if b in by] + sorted(b for b in by if b not in label)
    out = []
    for b in order:
        rs = by[b]
        n = {s: sum(r["state"] == s for r in rs) for s in STATES}
        if n["done"] == len(rs):
            continue
        text = f"  {label.get(b, BLOCK_LABEL.get(b, b)):<16} {n['done']:,} of {len(rs):,} done"
        text += "".join(f" · {n[s]:,} {w}" for s, w in STATE_WORDS if n[s])
        if not n["running"] and not n["ready"] and not n["retrying"]:
            if n["person"]:
                first = next(r for r in rs if r["state"] == "person")
                text += f" · error: {last_error(first)[:90]}"
            else:
                waits = {}
                index = model.get("index") or {r["id"]: r for r in model["records"]}
                for r in rs:
                    if r["state"] == "waiting":
                        x = next((index[d] for d in r.get("deps") or () if d in index and index[d]["state"] != "done"),
                                 None)
                        if x is not None:
                            k = label.get(x["block"], BLOCK_LABEL.get(x["block"], x["block"]))
                            waits[k] = waits.get(k, 0) + 1
                if waits:
                    text += " · waits for " + ", ".join(sorted(waits, key=lambda k: -waits[k])[:2])
        out.append(text)
    return out


def idle_lines(model, idle, running):
    """Why live nodes hold no task, in the workers' own words (their last recorded reason), and what could start.
    Printed when a node is idle or nothing runs."""
    workers = [w for w in model["workers"] if w["state"] in ("idle", "busy", "starting") and w["host"] in idle]
    if not workers and running:
        return []
    out = []
    if workers:
        why = {}
        for w in workers:
            k = str(w.get("reason") or ("starting" if w["state"] == "starting" else "no reason recorded yet"))
            why.setdefault(k, set()).add(w["host"])
        for k, hosts in sorted(why.items(), key=lambda kv: -len(kv[1]))[:3]:
            out.append(f"idle ({len(hosts)} node{'s' if len(hosts) != 1 else ''}): {k[:150]}")
    elif not running:
        out.append("no node is working and no live node is idle: start bash scripts/run.sh on a node")
    ready = [r for r in model["records"] if r["state"] == "ready"]
    stopped = [r for r in model["records"] if r["state"] == "person"]
    if ready and (workers or not running):
        kinds = {}
        for r in ready:
            k = BLOCK_LABEL.get(r["block"], r["block"])
            kinds[k] = kinds.get(k, 0) + 1
        out.append(f"  {len(ready):,} tasks can start now: "
                   + ", ".join(f"{n:,} {k}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1])[:4]))
    if stopped:
        blocked = sum(1 for r in model["records"] if r["state"] == "waiting")
        out.append(f"  {len(stopped):,} tasks STOPPED after failures ({blocked:,} tasks wait behind unfinished steps); "
                   "starting bash scripts/run.sh again on a node clears the failure records and retries them")
    return out


def forecast(model, box, finish, working, idle, silent, color=False):
    """The ANSWER lines of the common screen: progress, nodes, finish, recent speed, and what 1/2/4/8 nodes would do."""
    from . import status_box as sb
    now, recs = model["now"], model["records"]
    left = [r for r in recs if r["state"] != "done"]
    weigh = lambda r: r["est"] * r["gpus"]   # noqa: E731
    remain = sum(weigh(r) * (1 - r["frac"] if r["state"] == "running" else 1) for r in left)
    size, index = {}, model["index"]
    for m in model.get("measured") or []:
        r = index.get(m.get("task"))
        if r is not None and r["state"] == "done" and m.get("t"):
            size[r["id"]] = (m["t"], weigh(r))   # a task counts once, at its last finish
    ratio = (model.get("overall") or (1.,))[0]
    lo, hi = finish if isinstance(finish, tuple) else (None, None)
    live = [w for w in model["workers"] if w["state"] in ("running", "busy", "starting", "idle")]
    note = finish if isinstance(finish, str) else "" if model.get("overall") else "no measured run yet"
    if left and all(r["state"] == "person" for r in left):
        note = "every task left is STOPPED"
    return sb.answer_lines(
        box, now, work_done=sum(weigh(r) for r in recs) - remain, work_left=remain, hours=remain * ratio,
        lo=lo, hi=hi, working=working, idle=idle, silent=silent, gpus=sum(w["gpus"] for w in live),
        recent=sb.pace(size.values(), remain, now), plans=what_if(model) if left and model.get("overall") else (),
        note=note, start="bash scripts/run.sh", color=color)


def what_if(model, counts=None):
    """(nodes, seconds): the later end of the same schedule on that many empty 4-GPU nodes (one GPU pair + two single
    GPUs each, as run.sh starts them); running tasks continue from where they are."""
    from . import status_box as sb
    records = []
    for r in model["records"]:
        if r["state"] == "running":
            low = r["dur_low"] * (1 - r["frac"]) if r["left_s"] is None else r["left_s"]
            r = dict(r, state="ready", dur_low=low, dur_high=low * max(1., r["dur_high"] / max(1., r["dur_low"])))
        records.append(r)
    m = dict(model, records=records, index={r["id"]: r for r in records})
    pair = NODE_SLOTS if any(r["gpus"] >= 2 for r in records if r["state"] != "done") else [1] * sum(NODE_SLOTS)
    return [(n, schedule(m, pair * n, "high")) for n in (counts or sb.PLAN_NODES)]


NODE_SLOTS = [2, 1, 1]   # the workers of one 4-GPU node


def compact(model, *, root=None, width=None):
    """Default screen: the common layout of all three repos (status_box.screen, same as switch and opd), counted in
    experiments. Title, unit, preparation (while open), needs attention, nodes and what each one runs, experiments
    per student model and task, LEFT/RUNNING/DONE/FAILED/WAITING box last."""
    from . import status_box as sb
    now = model["now"]
    recs = model["records"]
    exps, prep = experiments(recs)
    groups = {}
    for x in exps:
        name = {"main study": "", "planned diffusion": "PD "}.get(x["study"], x["study"] + " ") + \
            f"{x['model']} {x['task']}"
        groups.setdefault((x["study"] != "main study", x["study"], name), []).append(x)
    rows = []
    for (_, _, name), xs in sorted(groups.items()):
        open_ids = [r["id"] for x in xs for r in x["tasks"] if r["state"] != "done"]
        rng = finish_range(model, open_ids) if open_ids else None
        rows.append(dict(name=name, total=len(xs), done=sum(x["state"] == "done" for x in xs),
                         running=sum(x["state"] == "running" for x in xs),
                         failed=sum(x["state"] == "failed" for x in xs),
                         lo=rng[0] if rng else None, hi=rng[1] if rng else None))
    box = sb.counts(len(exps), sum(x["state"] == "done" for x in exps), sum(x["state"] == "running" for x in exps),
                    sum(x["state"] == "failed" for x in exps))
    e = model.get("eta")
    lo, hi = (e["low"], e["high"]) if e and box["left"] else (None, None)
    owner = {r["id"]: x for x in exps for r in x["tasks"]}
    running = [r for r in recs if r["state"] == "running"]
    holding = []
    for r in running:
        x = owner.get(r["id"])
        if x:
            holding.append((r.get("host"), f"{x['model']} {x['task']}", _exp_step(r['id'])))
        else:
            holding.append((r.get("host"), "preparation", BLOCK_LABEL.get(r["block"], r["block"])))
    live = [w for w in model["workers"] if w["state"] in ("running", "busy", "starting", "idle")]
    working = {r.get("host") for r in running} | {x["host"] for x in model.get("other_code") or []}
    holding += [(x["host"], "other code version", x["id"]) for x in model.get("other_code") or []]
    idle = {w["host"] for w in live} - working
    silent = {r.get("host") for r in running if (r.get("quiet") or 0) > QUIET_SECONDS or r.get("silent")}
    attention = [(r["id"], r.get("host"), "STOPPED", last_error(r)) for r in recs if r["state"] == "person"]
    attention += [(r["id"], r.get("host"), "restarts by itself", last_error(r)) for r in recs if r["state"] == "retrying"]
    attention += [(r["id"], r.get("host"), "restarts from the same point", restart_text(r))
                  for r in recs if (r.get("starts") or 0) >= RESTART_LOOP]
    attention += [(r["id"], r.get("host"), "hung", f"no progress > {QUIET_SECONDS // 60} min")
                  for r in running if (r.get("quiet") or 0) > QUIET_SECONDS]
    pdone = sum(r["state"] == "done" for r in prep)
    prun = sum(r["state"] == "running" for r in prep)
    box["prep"] = prun
    notes = [f"preparation (shared tasks, not experiments): {pdone:,} of {len(prep):,} done, {prun:,} running"] \
        if pdone < len(prep) else []
    if pdone < len(prep):
        notes += chain_lines(model, prep)
    notes += version_notes(model) + idle_lines(model, idle, running or model.get("other_code"))
    if (Path(model["runs"]) / "STOP").exists():
        notes.append("STOP REQUESTED: workers stop after their current task")
    try:   # sft-diffusion-v1.0: a blocked generator, a gate that did not pass
        from .v10 import status_lines
        notes += status_lines(model["runs"])
    except Exception:  # noqa: BLE001 - status never fails on this
        pass
    last = max((m["t"] for m in model.get("measured") or [] if m.get("t")), default=None)
    model["answer"] = sb.answer_or_reason(forecast, model, box, finish_range(model), working, idle, silent, COLOR)
    lines = sb.screen("sft-diffusion-rl", code_version(root or Path(__file__).resolve().parents[2]), now, rows, box,
                      lo=lo, hi=hi, gpus=sum(w["gpus"] for w in live if w["host"] in working) or None,
                      start="bash scripts/run.sh on every node", report="bash scripts/run.sh report",
                      last_done=last, color=COLOR, unit=UNIT, notes=notes, attention=attention,
                      working=working, idle=idle, silent=silent, holding=holding,
                      answer=model["answer"])
    if prep and pdone < len(prep):
        # 12-16: the box counts experiments, which do not move while shared preparation runs (DONE 31 of 170 for
        # 21 h with 16 workers on generation); a reader of the box alone saw a stopped run. The last box line
        # carries the preparation progress until preparation is finished.
        if "ALL DONE" in lines[-1]:
            # the experiments of a staged block are listed only after its preparation (v1.0 students after its
            # gate): with preparation left, the experiments listed so far being done is not the end of the run
            lines[-1] = lines[-1].replace("ALL DONE", "NOT FINISHED (preparation left) · experiments listed so far: done", 1)
        lines[-1] += f" · preparation {pdone:,} of {len(prep):,} done ({100 * pdone / len(prep):.1f}%)"
    return "\n".join(lines) + "\n"


def with_answer(text, model, root=None):
    """The ANSWER lines of the short screen, put above the last two lines (the box) of the full one."""
    try:
        if model.get("answer") is None:
            compact(model, root=root)
        lines = text.rstrip("\n").split("\n")
        return "\n".join(lines[:-2] + list(model.get("answer") or ()) + lines[-2:]) + "\n"
    except Exception:  # noqa: BLE001 - an aid only
        return text


def render(model, *, width=None, gpus=None, host=None, all_nodes=False, root=None, ctx=None, full=False):
    """Title, (full=True: every detail section), needs attention, nodes line, stage table, summary box last.
    The default screen stays about 30 lines for any number of nodes and tasks; per-task and per-node lines are
    only in full (status --full, and the report)."""
    import shutil
    if not full:
        return compact(model, root=root, width=width)
    now = model["now"]
    width = width or max(80, min(shutil.get_terminal_size((120, 40)).columns, 170))
    host = short_host(host or socket.gethostname())
    gpus = gpu_rows() if gpus is None else gpus
    records = model["records"]
    runs = Path(model["runs"])
    work = runs.resolve().parent
    mine = [r for r in records if r["state"] == "running" and r["host"] == host]
    gpu_line = " ".join(f"{i}:{u}%/{m / 1024:.0f}G" for i, u, m in gpus) if gpus else "unknown"
    box_counts = summary_counts(records)
    rows = stage_rows(model)
    title = paint(f"sft-diffusion-rl status · code {code_version(root or Path(__file__).resolve().parents[2])} · "
                  f"{kst_full(now)} KST", "head")
    box_broken = box_check(box_counts, rows)
    out = [paint(str(runs.resolve()), "dim"),
           f"this node ({host}): " + (paint(f"{len(mine)} task(s): " + "; ".join(
               f"{r['id']} · {progress_words(r)} · {left_words(r)}" for r in mine[:2]) +
               (" …" if len(mine) > 2 else ""), "run") if mine else "no task here") + f" · GPU util/memory {gpu_line}"]
    setup = work / ".setup.done"
    out.append(paint(f"setup done {setup.read_text().strip()}", "dim") if setup.exists()
               else paint("setup not done yet (bash scripts/run.sh runs it first)", "warn"))
    if (runs / "STOP").exists():
        out.append(paint("STOP REQUESTED: workers stop after their current task (starting run.sh again clears it)", "warn"))
    out.append("")

    # 1. time left
    left = [r for r in records if r["state"] != "done"]
    live = [w for w in model["workers"] if w["state"] in ("running", "busy", "starting", "idle")]
    hosts = sorted({w["host"] for w in live}, key=natural)
    est_done = sum(r["est"] * r["gpus"] for r in records if r["state"] == "done")
    est_all = sum(r["est"] * r["gpus"] for r in records)
    pct = int(100 * est_done / est_all) if est_all else 0
    out.append(paint(" time left", "head"))
    e = model["eta"]
    if not left:
        out.append("   finished")
    elif e is None:
        out.append(paint("   unknown — no live node is working on the queue (start: bash scripts/run.sh on each node)",
                         "warn"))
    else:
        out.append(f"   {range_text(e['low'], e['high'], now)[1]} "
                   f"({len(hosts)} node{'s' if len(hosts) != 1 else ''}, {e['slots']} workers, {e['gpus']} GPUs working on it)")
        measured = {g: v for g, v in model["speed"].items() if v}
        if measured:
            note = "measured/planned time: " + ", ".join(f"{g} ×{v[0]:.2f} (slowest quarter ×{v[1]:.2f}, n {v[2]})"
                                                         for g, v in measured.items())
        else:
            note = "nothing measured yet: planning estimates (configs/main.json estimates_hours) ×1–2"
        for part in wrap("     " + note + " · longer end if runs take as long as the slowest quarter", width, "       "):
            out.append(paint(part, "dim"))
    out.append(paint(f"   {len(hosts)} node{'s' if len(hosts) != 1 else ''} running "
                     f"({sum(w['gpus'] for w in live)} GPUs) · {len(left)} of {len(records)} tasks left", "head") +
               f" · {pct}% of the planned GPU-hours done · "
               f"{sum(m['hours'] * m.get('gpus', 1) for m in model['measured']):.0f} GPU-h measured so far")
    out.append("")

    out += model_lines(ctx, width) + ([""] if ctx is not None else [])

    # 2. stages
    out.append(paint(" stages by what happens next", "head"))
    counts = stage_counts(model)
    top = {}
    for b, _, _ in BLOCKS:
        c = counts.get(b)
        if not c or not c["total"]:
            continue
        line = stage_line(model, b, c)
        top[b] = read_stage_line(line)
        style = ("bad" if c["person"] else "run" if c["running"] else "done" if c["done"] == c["total"] else None)
        for part in wrap(line, width, "         "):
            out.append(paint(part, style) if style in ("done",) else part)
    out.append("")

    # 3. unfinished
    idle_nodes = sum(w["state"] == "idle" for w in model["workers"])
    lines, listed = unfinished_lines(model, width, idle_nodes, len(live))
    out += lines + [""]

    # 4. grid
    lines, drawn = grid_lines(model, width)
    out += lines + [""]

    out += pilot_lines(model, ctx, width) + [""]

    broken = check_screen(model, top, listed, drawn) + box_broken
    idle = gpus is not None and len(gpus) > 0 and not any(u >= 10 for _, u, _ in gpus)
    hung = []
    for r in mine:
        p_age = now - r["progress"]["time"] if (r.get("progress") or {}).get("time") else None
        if idle and p_age is not None and p_age > 1800:
            hung.append(f" WARNING {r['id']}: no progress record for {age_text(p_age)} and this node's GPUs "
                        "are idle (hung? stop that worker and run the same command again)")
    if not full:
        return bottom_screen(model, [title], box_counts, rows, broken, hung, width)

    # 5. nodes
    wanted = sum(r["state"] in ("running", "ready", "retrying") for r in records)
    out += node_lines(model, width, wanted, all_nodes)
    try:
        from .models import downloads
        flying = downloads()
    except Exception:  # noqa: BLE001 - status never fails on this
        flying = []
    for d in flying:
        total = f"/{d['total_gb']:.0f}" if d.get("total_gb") else ""
        out.append(clip(paint(f"   download {d['repo']} on {d['host']}: {d['gb']:.1f}{total} GB", "warn"), width))

    out += [""] + health_lines(model, width, root or Path(__file__).resolve().parents[2])
    recent = recent_lines(model, width)
    if recent:
        out += [""] + recent
    out += [""] + speed_lines(model, [r for r in records if r["state"] == "running"], width)
    out += ["", paint(f" results: {REPORT_COMMAND}", "dim")]

    if broken:
        out.append(paint(f" ✗ screen counts disagree ({len(broken)}): report this; the queue itself is not changed", "bad"))
        out += [paint(clip("   " + x, width), "bad") for x in broken[:8]]
    return with_answer(bottom_screen(model, [title] + out + [""], box_counts, rows, broken, hung, width), model, root)
