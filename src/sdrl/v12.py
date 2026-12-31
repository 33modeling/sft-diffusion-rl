"""sft-diffusion-v1.2: TailSFT inside this study (registered 2026-12-31 before any v1.2 run;
docs/DESIGN-v1.2-tailsft-2026-12-31.md, configs/prereg-v12.json, configs/v12.json). Nothing of the earlier versions changes
and nothing new is generated. Task ids start with v12/; the tasks are listed last.

TailSFT (Malladi et al., arXiv 2608.25756) keeps the model able to reach many solutions after SFT by leaving out of the
loss the examples it has already learned best: in every selection batch the smallest margins l_t - l_0 (current minus
base-model mean loss), with a left-out share that rises linearly from 0 to `fraction` over the run. This study gets
variety from the data (diffusion solutions), TailSFT from the training rule. Conditions (study primary-tailsft: the
student, task, seeds, SFT, GRPO, evaluation, judge after RL and tracking of the primary study):
  T_A   the data of C' (AR'), TailSFT
  R_A   the data of C', the same number of examples left out at random
  T_D   the data of B (diffusion), TailSFT
The SFT plan (examples, their order, updates, first adapter) is the plan of the primary C' or B run of the same seed.

Family {H22, H23}: one-sided paired t over the seeds, Holm, alpha 0.05, pass@1 after GRPO.
  H22   T_A > C'   TailSFT helps on AR data.
  H23   B > T_A    diffusion data with standard SFT beats AR data with TailSFT.
Recorded without a decision: T_A against R_A (is it which examples are left out?), T_D against B (do the two add up?),
R_A against C', the same before RL, approaches, equation sets, AUC.

Fixed here: selection batch = 16 consecutive examples of an update in plan order, the last one may be smaller; number
left out = round half up of size x share, never all; ties by position; loss = mean over the target tokens of the kept
examples of the update; l_0 is computed once per run with the untrained adapter (identical to the base model).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .train import SFTRun

V = "v12"
CONDITIONS = ("T_A", "R_A", "T_D")
RULES = ("tail", "random")
NOTE = "registered 2026-12-31 before any v1.2 run"
TITLE = ("\n== sft-diffusion-v1.2: TailSFT on the data of C' and B (docs/DESIGN-v1.2-tailsft-2026-12-31.md; "
         "registered 2026-12-31)")


def vcfg(cfg):
    return cfg.get(V) or {}


def enabled(cfg):
    return bool(vcfg(cfg).get("enabled"))


def main_study(cfg):
    return next(x for x in cfg["studies"] if x["name"] == vcfg(cfg)["main_study"])


def study(cfg):
    return {**main_study(cfg), "name": vcfg(cfg)["study"], "optional": False}


# ---------------------------------------------------------------- tasks
def v12_tasks(ctx):
    from .grid import student_tasks
    cfg = ctx.cfg
    if not enabled(cfg):
        return []
    C, st = vcfg(cfg), study(cfg)
    gs = cfg["generation"]["generation_seed"]
    if not 0 < float(C["fraction"]) < 1 or int(C["selection_batch"]) < 2:
        raise ValueError("v12: fraction must lie between 0 and 1 and selection_batch must be at least 2")
    for cond, c in C["conditions"].items():
        if cond not in CONDITIONS or c["data"] not in ("B", "Cp") or c["rule"] not in RULES:
            raise ValueError(f"v12.conditions {cond}: {c}")
    out = []
    for seed in st["seeds"]:
        for cond, c in C["conditions"].items():
            drop = {"rule": c["rule"], "fraction": float(C["fraction"]), "batch": int(C["selection_batch"])}
            out += student_tasks(ctx, st, cond, seed, gs, prefix="v12/", block="v12-students", judge_after_rl=True,
                                 track=True, extra={"drop": drop, "data_of": [C["main_study"], c["data"]], "track": True})
    return out


def rl_runs(cfg, ctx):
    """[(study, condition, seed, grpo id)] of the v1.2 GRPO runs (all tracked)."""
    from .grid import grpo_id
    if not enabled(cfg) or ctx is None:
        return []
    st = study(cfg)
    return [(st, cond, seed, "v12/" + grpo_id(st, cond, seed)) for seed in st["seeds"] for cond in vcfg(cfg)["conditions"]]


# ---------------------------------------------------------------- the rule
def left_out(size, step, steps, fraction):
    """How many of `size` examples are left out at update `step` of `steps`."""
    share = fraction * (step / (steps - 1) if steps > 1 else 1.)
    return max(0, min(math.floor(size * share + 0.5), size - 1))


def dropped(rule, current, base, n, *, key):
    """Positions left out of one selection batch. current, base: mean target loss per example; key: seeds `random`."""
    if n <= 0:
        return []
    if rule == "random":
        return sorted(int(i) for i in np.random.default_rng([int(k) for k in key]).choice(len(current), size=n, replace=False))
    if rule != "tail":
        raise ValueError(f"unknown rule {rule}")
    margin = np.asarray(current, float) - np.asarray(base, float)
    if not np.isfinite(margin).all():
        raise RuntimeError("nonfinite example loss")
    return sorted(int(i) for i in np.lexsort((np.arange(len(margin)), margin))[:n])


class DropRun(SFTRun):
    """SFTRun (objective ce) that leaves examples out of the loss. plan["drop"] = {"rule", "fraction", "batch"}."""

    def prepare(self):
        from .util import read_json, write_json
        super().prepare()
        path, digest = self.out / "base-loss.json", self.plan["data"]["sha256"]
        try:
            saved = read_json(path)
        except (FileNotFoundError, ValueError):
            saved = {}
        if (saved.get("data_sha256"), saved.get("model"), len(saved.get("loss", ()))) != (digest, self.plan["model"], len(self.examples)):
            self.runtime.reset_adapter(self.plan["adapter_seed"])      # the added weights start at zero: the base model
            self.runtime.model.eval()
            size, loss = int(self.plan["micro_batch"]) * 8, []
            with torch.no_grad():
                for s in range(0, len(self.examples), size):
                    self.guard()
                    loss += self.losses(self.examples[s:s + size])[1]
                    if self.report is not None:
                        self.report(stage="base-model loss", done=len(loss), total=len(self.examples))
            saved = {"data_sha256": digest, "model": self.plan["model"], "loss": loss}
            write_json(path, saved)
        self.base = saved["loss"]

    def losses(self, items):
        """([summed target loss with gradient], [mean target loss]) per example."""
        logps = self.runtime.token_logprobs([(x["prompt_ids"], x["target_ids"]) for x in items],
                                            micro_batch=int(self.plan["micro_batch"]))
        return [-lp.sum() for lp in logps], [float(-lp.detach().float().mean()) for lp in logps]

    def step(self, optimizer, index, spec):
        D, runtime = self.plan["drop"], self.runtime
        optimizer.zero_grad(set_to_none=True)
        runtime.model.train()
        total, tokens, out, margins = 0., 0, [], {"kept": [], "left_out": []}
        size = int(D["batch"])
        for part, s in enumerate(range(0, len(spec), size)):
            ids = list(spec[s:s + size])
            items = [self.examples[i] for i in ids]
            sums, now = self.losses(items)
            base = [self.base[i] for i in ids]
            n = left_out(len(ids), index, len(self.plan["steps"]), float(D["fraction"]))
            gone = set(dropped(D["rule"], now, base, n, key=(self.plan["seed"], 7, index, part)))
            kept = [k for k in range(len(ids)) if k not in gone]
            loss = sum(sums[k] for k in kept)
            loss.backward()
            total += float(loss.detach())
            tokens += sum(len(items[k]["target_ids"]) for k in kept)
            out += [ids[k] for k in sorted(gone)]
            for k in range(len(ids)):
                margins["left_out" if k in gone else "kept"].append(now[k] - base[k])
        for p in runtime.parameters().values():       # the kept tokens of the update are known only now
            if p.grad is not None:
                p.grad.div_(tokens)
        norm = self._finish(optimizer)
        rows = [self.examples[i] for i in spec]
        sources = sorted({x["source"] for x in rows})
        return {"loss": total / tokens, "tokens": sum(len(x["target_ids"]) for x in rows), "kept_tokens": tokens,
                "sequences": len(rows), "gradient_norm": norm, "sources": {k: sum(x["source"] == k for x in rows) for k in sources},
                "left_out": out, "left_out_sources": {k: sum(self.examples[i]["source"] == k for i in out) for k in sources},
                "margin": {k: sum(v) / len(v) if v else None for k, v in margins.items()}}

    def summarize(self, rows):
        gone = {}
        for r in rows:
            for k, v in r["left_out_sources"].items():
                gone[k] = gone.get(k, 0) + v
        return {**super().summarize(rows), "kept_tokens": sum(r["kept_tokens"] for r in rows),
                "left_out": sum(len(r["left_out"]) for r in rows), "left_out_sources": gone}


def run_sft(ctx, t, out):
    """kind "sft" with params drop: the plan of the primary run of the same data and seed, plus the rule."""
    from . import gpu_time
    from .grid import build_sft_plan, student_runtime
    p = t["params"]
    name, cond = p["data_of"]
    rt = student_runtime(ctx, p["student"], p["task"], p["seed"])
    plan, rows = build_sft_plan(ctx, {**t, "params": {**p, "study": name, "condition": cond}}, out, rt)
    plan = {**plan, "condition": p["condition"], "data_of": f"{name}/{cond}", "drop": dict(p["drop"])}
    gpu_time.wrap(DropRun, "step", "train")
    result = DropRun(rt, plan, out / "run", report=ctx.report, guard=ctx.check_lease).run()
    return {**result, "condition": p["condition"], "objective": plan["objective"], "examples_per_epoch": len(rows), "matched": plan["matched"],
            "drop": plan["drop"], "target_tokens": sum(len(rows[i]["target_ids"]) for s in plan["steps"] for i in s)}


def run_error(ctx, t, out):
    raise RuntimeError(f"the v1.2 tasks could not be listed: {t['params']['error']} (fix the code or configs/v12.json; "
                       "the other studies are not affected)")


EXECUTORS = {"v12_error": run_error}


# ---------------------------------------------------------------- analysis and report
def analysis(ctx, values):
    from . import stats as S
    from .analysis import label, seed_row, supported, test
    from .grid import sft_id
    cfg = ctx.cfg
    if not enabled(cfg):
        return None
    C, st = vcfg(cfg), study(cfg)
    name, seeds, alpha = st["name"], st["seeds"], float(C["alpha"])
    vals = dict(values)          # A, B, C', D of the primary study: the same pool, problems and seeds
    for (s_, phase, cond, seed), c in values.items():
        if s_ == C["main_study"] and cond in ("A", "B", "Cp", "D"):
            vals[(name, phase, cond, seed)] = c
    tests = {"H22": test(vals, name, "grpo", "pass@1", "T_A", "Cp", seeds=seeds),
             "H23": test(vals, name, "grpo", "pass@1", "B", "T_A", seeds=seeds)}
    full = all(v["p"] is not None for v in tests.values())
    adjusted = S.holm({h: v["p"] for h, v in tests.items()}) if full else {}
    for h, v in tests.items():
        v["p_holm"] = adjusted.get(h)
        v["supported"] = supported(v, alpha, "p_holm")
    rec = {}
    for x, y in (("T_A", "R_A"), ("T_D", "B"), ("R_A", "Cp"), ("T_A", "Cp"), ("B", "T_A")):
        for phase, m in (("grpo", "pass@1"), ("grpo", "auc"), ("grpo", "approaches"), ("sft", "pass@1"), ("sft", "pass@16"),
                         ("sft", "approaches"), ("sft", "equations")):
            if (phase, m) == ("grpo", "pass@1") and (x, y) in (("T_A", "Cp"), ("B", "T_A")):
                continue                                               # H22 and H23
            v = test(vals, name, phase, m, x, y, seeds=seeds)
            rec[f"{m} {phase.upper()} {x} > {label(y)}"] = {**v, "supported": supported(v, alpha)}
    data, table = {}, {}
    for cond in C["conditions"]:
        done = [c for c in (ctx.complete("v12/" + sft_id(st, cond, s)) for s in seeds) if c is not None]
        data[cond] = {"runs": len(done), **{k: sum(c[k] for c in done) / len(done) if done else None
                                            for k in ("updates", "sequences", "left_out", "tokens", "kept_tokens")},
                      "left_out_sources": {k: sum(c["left_out_sources"].get(k, 0) for c in done) for k in
                                           sorted({k for c in done for k in c["left_out_sources"]})}}
    for (s_, phase, cond, seed), c in values.items():
        if s_ == name:
            table.setdefault(f"{phase} {cond}", {})[str(seed)] = seed_row(c)
    return {"note": NOTE, "study": name, "tests": tests, "recorded": rec, "sft_data": data, "per_seed": table}


def text(r):
    from .analysis import fmt, test_line
    lines = [TITLE]
    if r is None:
        return lines + ["  disabled (v12.enabled false)"]
    lines += ["  T_A = C' data + TailSFT, R_A = C' data + the same number left out at random, T_D = B data + TailSFT; "
              "C' and B: the primary study's runs",
              test_line("H22 pass@1 GRPO T_A-C'", r["tests"]["H22"]), test_line("H23 pass@1 GRPO B-T_A", r["tests"]["H23"]),
              "  SFT (mean over the finished runs):"]
    for cond, v in r["sft_data"].items():
        lines.append(f"    {cond:<3} runs {v['runs']}  updates {fmt(v['updates'], 0)}  examples {fmt(v['sequences'], 0)}  left out "
                     f"{fmt(v['left_out'], 0)}  tokens in the loss {fmt(v['kept_tokens'], 0)} of {fmt(v['tokens'], 0)}  left out by source "
                     + (", ".join(f"{k} {n}" for k, n in v["left_out_sources"].items()) or "-"))
    lines.append("  recorded (unadjusted):")
    lines += [test_line(k, v) for k, v in r["recorded"].items()]
    for key in sorted(r["per_seed"]):
        for seed, v in sorted(r["per_seed"][key].items(), key=lambda x: int(x[0])):
            lines.append(f"    {key:<10} s{seed:<4} p@1 {fmt(v['pass@1'])}  AUC {fmt(v['auc'])}  appr {fmt(v['approaches'])}")
    return lines
