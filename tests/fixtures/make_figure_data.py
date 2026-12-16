#!/usr/bin/env python3
"""Tables for the two result figures (fig_passk.tex, fig_track.tex), read from the files that
`bash scripts/run.sh report` writes in the experiment repository (33modeling/sft-diffusion-rl):

  runs/analysis/intermediate.jsonl   one JSON line per (study, condition, seed, series, update)
      series "heldout_eval":          "pass@1", "pass@16" (fractions) at updates 25, 50, ..., 200
      series "training_batch_reward": "reward_mean", "identical_groups" (fractions) at every update
      rows with "status": "not measured" carry no value and are skipped
  runs/analysis/analysis.json
      studies.<study>.exploratory.tracking.<condition>.<update>.approaches   mean over seeds (no per-seed values)
      studies.<study>.student, .task, .seeds

pgfplots cannot read JSON, so this script only reshapes those values into whitespace-separated tables
(mean, lowest and highest seed, number of seeds per point). It computes nothing else and fills in nothing:
a point without a measured value is written as nan.

Two things the figures need are not in the report (code 0c1eb13); they are read from the report if a later
version adds them, otherwise from the run directory given with --runs:
  pass@k curves       analysis.json studies.<study>.per_seed["<phase> <condition>"][<seed>]["pass@k"]   (not exported)
                      --runs: sdrl/<sft|grpo>/<student>/<task>/<cond>/s<seed>/eval/COMPLETE.json  "pass@k"
  approaches per seed intermediate.jsonl heldout_eval rows, key "approaches"                         (not exported)
                      --runs: sdrl/grpo/<student>/<task>/<cond>/s<seed>/track/judge/COMPLETE.json  sets.u<update>.approaches
Without them fig_track draws the approach count as a mean without a seed range and fig_passk cannot be drawn.

Usage:
  python3 figures/make_figure_data.py --analysis RUNS/analysis/analysis.json \
      --intermediate RUNS/analysis/intermediate.jsonl [--runs RUNS] [--study primary] [--out figures/data]
Output (in --out): passk_after.dat, passk_before.dat, track_heldout.dat, track_approaches.dat, track_train.dat,
available.tex. Condition columns are named A, B, C, Cp, D, E (Cp is C').
"""
import argparse
import json
import sys
from pathlib import Path

CONDITIONS = ["A", "B", "C", "Cp", "D", "E"]          # column names and directory names
LABEL = {"Cp": "C′"}                              # the report writes C' as "C′" (grid.CONDITION_LABEL)
NAN = "nan"


def label(cond):
    return LABEL.get(cond, cond)


def stat(values):
    """(mean, min, max, n) of the measured values of one point; nan when there is none."""
    v = [float(x) for x in values if x is not None]
    if not v:
        return (None, None, None, 0)
    return (sum(v) / len(v), min(v), max(v), len(v))


def fmt(x, scale=1.0):
    return NAN if x is None else f"{x * scale:.6g}"


def write_table(path, xname, xs, blocks, scale=1.0):
    """blocks: [(column prefix, {x: (mean, min, max, n)})]; one row per x."""
    head = [xname] + [f"{p}_{s}" for p, _ in blocks for s in ("mean", "min", "max", "n")]
    lines = [" ".join(head)]
    for x in xs:
        row = [str(x)]
        for _, data in blocks:
            m, lo, hi, n = data.get(x, (None, None, None, 0))
            row += [fmt(m, scale), fmt(lo, scale), fmt(hi, scale), str(n)]
        lines.append(" ".join(row))
    path.write_text("\n".join(lines) + "\n")


def tag(model):
    return str(model).rstrip("/").split("/")[-1].lower()


def read_json(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--intermediate", required=True)
    ap.add_argument("--runs", default=None, help="run directory (the one that contains sdrl/), optional")
    ap.add_argument("--study", default="primary")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "data"))
    args = ap.parse_args()

    analysis = read_json(args.analysis)
    if args.study not in analysis.get("studies", {}):
        sys.exit(f"study {args.study!r} is not in {args.analysis}: {sorted(analysis.get('studies', {}))}")
    st = analysis["studies"][args.study]
    seeds = [int(s) for s in st["seeds"]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    notes, missing = [], []

    # ---------------------------------------------------------------- intermediate.jsonl
    held = {c: {} for c in CONDITIONS}     # cond -> update -> seed -> row
    train = {c: {} for c in CONDITIONS}
    unmeasured = 0
    by_label = {label(c): c for c in CONDITIONS}
    for line in Path(args.intermediate).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("study") != args.study or r.get("condition") not in by_label:
            continue
        if r.get("status") != "measured":
            unmeasured += 1
            continue
        c = by_label[r["condition"]]
        target = held if r["series"] == "heldout_eval" else train if r["series"] == "training_batch_reward" else None
        if target is not None:
            target[c].setdefault(int(r["update"]), {})[int(r["seed"])] = r
    if unmeasured:
        notes.append(f"{unmeasured} rows of {args.study} are marked 'not measured' in the report and were skipped")

    def series(store, key):
        return {c: {u: stat([row.get(key) for row in by_seed.values()]) for u, by_seed in store[c].items()}
                for c in CONDITIONS}

    for name, store in (("held-out", held), ("training-batch", train)):
        for c in CONDITIONS:
            short = sorted(u for u, by_seed in store[c].items() if len(by_seed) < len(seeds))
            if not store[c]:
                missing.append(f"{name} series of condition {label(c)}: no measured row")
            elif short:
                notes.append(f"{name} series of {label(c)}: fewer than {len(seeds)} seeds at updates {short[:8]}"
                             f"{' ...' if len(short) > 8 else ''}")

    held_updates = sorted({u for c in CONDITIONS for u in held[c]})
    train_updates = sorted({u for c in CONDITIONS for u in train[c]})
    p1, p16 = series(held, "pass@1"), series(held, "pass@16")
    write_table(out / "track_heldout.dat", "update", held_updates,
                [(f"{c}_{m}", d[c]) for c in CONDITIONS for m, d in (("p1", p1), ("p16", p16))], scale=100.0)
    rew, ident = series(train, "reward_mean"), series(train, "identical_groups")
    write_table(out / "track_train.dat", "update", train_updates,
                [(f"{c}_{m}", d[c]) for c in CONDITIONS for m, d in (("reward", rew), ("ident", ident))])

    # ---------------------------------------------------------------- approach count during RL
    per_seed = {c: {u: [row.get("approaches") for row in by_seed.values() if row.get("approaches") is not None]
                    for u, by_seed in held[c].items()} for c in CONDITIONS}
    source = "intermediate.jsonl (key approaches)"
    if not any(v for c in CONDITIONS for v in per_seed[c].values()) and args.runs:
        source = "--runs track/judge COMPLETE.json"
        for c in CONDITIONS:
            for seed in seeds:
                p = Path(args.runs) / "sdrl" / "grpo" / tag(st["student"]) / st["task"] / c / f"s{seed}" / "track" / "judge" / "COMPLETE.json"
                if not p.exists():
                    continue
                for name, v in (read_json(p).get("sets") or {}).items():
                    if name.startswith("u") and name[1:].isdigit() and v.get("approaches") is not None:
                        per_seed[c].setdefault(int(name[1:]), []).append(v["approaches"])
    have_range = any(v for c in CONDITIONS for v in per_seed[c].values())
    if have_range:
        appr = {c: {u: stat(v) for u, v in per_seed[c].items()} for c in CONDITIONS}
        notes.append(f"approach count during RL: per-seed values from {source}")
    else:   # the report's mean over seeds; no range can be drawn
        tracking = (st.get("exploratory") or {}).get("tracking") or {}
        appr = {c: {} for c in CONDITIONS}
        for c in CONDITIONS:
            for u, v in (tracking.get(label(c)) or {}).items():
                if v.get("approaches") is not None:
                    appr[c][int(u)] = (float(v["approaches"]), None, None, 0)
        if any(appr[c] for c in CONDITIONS):
            notes.append("approach count during RL: mean over seeds only (analysis.json exploratory.tracking); "
                         "the seed range is not in the report")
        else:
            missing.append("approach count during RL: no value in analysis.json exploratory.tracking")
    write_table(out / "track_approaches.dat", "update", sorted({u for c in CONDITIONS for u in appr[c]}),
                [(c, appr[c]) for c in CONDITIONS])
    (out / "available.tex").write_text(
        "% written by make_figure_data.py: 1 if the approach count during RL exists per seed (range can be drawn)\n"
        f"\\def\\FigApproachRange{{{1 if have_range else 0}}}\n")

    # ---------------------------------------------------------------- pass@k curves
    for phase, fname, samples in (("grpo", "passk_after.dat", 64), ("sft", "passk_before.dat", 16)):
        curves = {c: {} for c in CONDITIONS}      # cond -> seed -> [pass@k]
        src = "analysis.json per_seed"
        for c in CONDITIONS:
            for seed, v in ((st.get("per_seed") or {}).get(f"{phase} {label(c)}") or {}).items():
                if isinstance(v.get("pass@k"), list) and v["pass@k"]:
                    curves[c][int(seed)] = v["pass@k"]
        if not any(curves[c] for c in CONDITIONS) and args.runs:
            src = "--runs eval COMPLETE.json"
            for c in CONDITIONS:
                for seed in seeds:
                    p = Path(args.runs) / "sdrl" / phase / tag(st["student"]) / st["task"] / c / f"s{seed}" / "eval" / "COMPLETE.json"
                    if p.exists() and read_json(p).get("pass@k"):
                        curves[c][seed] = read_json(p)["pass@k"]
        if not any(curves[c] for c in CONDITIONS):
            missing.append(f"{fname}: pass@k curve per condition and seed ({'after' if phase == 'grpo' else 'before'} RL, "
                           f"k = 1..{samples}) is not in the report; give --runs or add it to analysis.json")
            continue
        ks = list(range(1, samples + 1))
        table = {c: {k: stat([cv[k - 1] for cv in curves[c].values() if len(cv) >= k]) for k in ks} for c in CONDITIONS}
        write_table(out / fname, "k", ks, [(c, table[c]) for c in CONDITIONS], scale=100.0)
        short = [label(c) for c in CONDITIONS if len(curves[c]) < len(seeds)]
        notes.append(f"{fname}: from {src}" + (f"; fewer than {len(seeds)} seeds for {', '.join(short)}" if short else ""))

    print(f"study {args.study}: {st['student']} on {st['task']}, seeds {seeds}; tables in {out}")
    for n in notes:
        print("  note:", n)
    for m in missing:
        print("  MISSING:", m)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
