"""Training runs: SFT (cross-entropy for AR models, masked diffusion for Dream) and GRPO, resumable.

A run = a start adapter (a fresh LoRA adapter, B = 0, A from the run's adapter seed; or a finished run's adapter), a
fresh AdamW (no weight decay), gradient clipping, and a fixed list of steps in plan.json. latest.pt (adapter,
optimizer, history) is written at most 25 updates apart or earlier under time pressure. A restart verifies hashes
and falls back to previous.pt if needed. Random draws are seeded per (run seed, step, item), so a resumed run repeats the same
draws.

SFT step: the examples of the step (target tokens = solution + end token).
  ce    loss = summed token cross-entropy of the targets / target tokens in the step.
  mdm   loss = mean over the step's sequences of the masked-diffusion loss (diffusion.py).
  planned  Planned Diffusion generator (planned.py, Eq. 10 of arXiv 2510.18087): mean over the step's sequences of
        (plan CE + masked body CE / t) / response length, one forward pass under the plan/chunk attention mask.
  gem   condition E (design v0.2.0): GEM of Li et al., ICLR 2025 (arXiv 2408.16673, Algorithm 1 and Appendix B;
        reference code github.com/liziniu/GEM sft_trainer_v2.gem_loss): per target token with logits z,
        target y, q = softmax(z / beta) (no gradient), w_j = h'(z_j - z_y) (no gradient),
            loss_token = sum_j q_j w_j (log f_j - log f_y),   f = softmax(z),
        h "logsigmoid" (as in the paper's experiments and the code default): w_j = sigmoid(0.01 (z_j - z_y));
        h "linear": w_j = 1. beta = 0.7 (paper). loss = summed token losses / target tokens in the step, as ce.
        With h linear and beta = 1 its gradient equals the cross-entropy gradient (tests/test_gem.py).
GRPO step (implemented here, no library): P problems of the step x g samples at the rollout temperature; reward =
  scoring.score(...)["correct"]; advantage (r - mean) / (std + 1e-4) within each problem's group (unbiased std);
  log-probabilities of the sampled tokens under the policy before the update are kept as old log-probabilities;
  the P x g responses are split into `minibatches` (fixed order from the seed) and each minibatch takes one
  optimizer step on the clipped objective
      L = -(1 / T_mb) sum_tokens min(rho A, clip(rho, 1 - eps, 1 + eps) A) + beta * k3(pi, pi_ref)
  rho = exp(logp - logp_old) per token, T_mb = response tokens of the minibatch (zero-advantage responses count
  in T_mb and add no gradient; with beta = 0 their forward pass is skipped). k3 = exp(ref - logp) - (ref - logp) - 1
  against the start (SFT) adapter, only when beta > 0. Every condition gets the same problems in the same order,
  the same number of updates and the same number of responses (no dynamic sampling). With `snapshot_every` the
  adapter is also saved after every that many updates (snapshots/u<step>.pt, before the last update; the last one is
  adapter.pt) for the held-out tracking evaluation (every 25 RL updates in every study, set before any run on
  2026-12-03; design v0.2.0 said 32). The summary keeps the training-batch reward of every update
  ("train_rewards") and the mean over windows of `curve_every` updates ("curve").
SFT checkpoint rule (v0.2.0): the adapter after the last of the fixed number of updates is the SFT result; no
checkpoint is chosen by accuracy.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import uuid

import torch

from . import h100_ops as ops, h100_recovery as rec, lora, operations, recovery, util
from .util import read_json, read_jsonl, sha256_file, sha256_json, stable_seed


def write_json(path, value):
    return rec.io_retry(lambda: util.write_json(path, value), guard=operations.before_save)


def write_jsonl(path, rows):
    return rec.io_retry(lambda: util.write_jsonl(path, rows), guard=operations.before_save)


def gem_token_loss(logits, targets, *, beta=0.7, h="logsigmoid"):
    """Per-token GEM loss (see the module docstring); logits [T, V] float, targets [T]."""
    logp = logits.log_softmax(-1)
    real = logp.gather(-1, targets[:, None])
    with torch.no_grad():
        q = (logits / beta).softmax(-1)
        if h == "linear":
            w = torch.ones_like(logits)
        elif h == "logsigmoid":
            w = torch.sigmoid(0.01 * (logits - logits.gather(-1, targets[:, None])))
        else:
            raise ValueError(h)
    return (q * w * (logp - real)).sum(-1)


def save_adapter(path, runtime, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"adapter": lora.adapter_state(runtime.model), "policy_hash": runtime.policy_hash(), **(extra or {})}, tmp)
    tmp.replace(path)
    return sha256_file(path)


def load_adapter(path, runtime, *, sha256=None):
    if sha256 is not None and sha256_file(path) != sha256:
        raise ValueError(f"{path}: sha256 differs from the recorded value")
    state = torch.load(path, map_location="cpu", weights_only=False)
    lora.load_adapter_state(runtime.model, state["adapter"])
    if runtime.policy_hash() != state["policy_hash"]:
        raise ValueError(f"{path}: policy hash mismatch after loading")
    return state


class Run:
    def __init__(self, runtime, plan, out_dir, *, report=None, guard=None):
        self.runtime, self.plan = runtime, plan
        self.out = Path(out_dir)
        self.plan_hash = sha256_json(plan)
        self.report = report
        self._validated, self._snapshots = None, {}
        self.guard = guard or (lambda: None)   # raises when this worker lost its lease (grid.Context.check_lease)

    def start(self):
        if self.plan.get("start"):
            load_adapter(self.plan["start"]["adapter"], self.runtime, sha256=self.plan["start"].get("sha256"))
        else:
            self.runtime.reset_adapter(self.plan["adapter_seed"])

    def run(self):
        complete = self.out / "COMPLETE.json"
        self.guard()
        if complete.exists():
            try:
                return recovery.verify_complete(complete, self.plan)
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                if not (self.out / "latest.pt").exists() and not (self.out / "previous.pt").exists():
                    raise
        self.out.mkdir(parents=True, exist_ok=True)
        plan = self.out / "plan.json"
        if plan.exists() and sha256_json(read_json(plan)) != self.plan_hash:
            raise ValueError(f"{plan}: plan hash differs; refusing to resume")
        self.prepare()
        runtime = self.runtime
        self.start()
        start_hash = runtime.policy_hash()
        optimizer = runtime.optimizer(self.plan["lr"])
        rows, step = rec.io_retry(lambda: recovery.restore(self, optimizer), guard=self.guard)
        self.guard()
        write_json(plan, self.plan)
        if step:
            write_jsonl(self.out / "updates.jsonl", rows)
        steps = self.plan["steps"]
        every = min(25, max(1, int(self.plan.get("checkpoint_every", 25))))
        # progress for status is the update count in the task's own record (self.report); the runtime's per-call
        # sampling reports (GRPO rollouts: done == total on every call) would overwrite it with "all done"
        sampling, runtime.on_batch = runtime.on_batch, None
        try:
            self._progress(step, len(steps), saved=bool(step))
            with recovery.stop_at_boundary() as stopping:
                summary = self._loop(optimizer, rows, step, steps, every, start_hash, stopping)
        finally:
            runtime.on_batch = sampling
        return summary

    def _loop(self, optimizer, rows, step, steps, every, start_hash, stopping):
        runtime = self.runtime
        complete = self.out / "COMPLETE.json"
        saved, last, cost = step, time.monotonic(), None
        snap = int(self.plan.get("snapshot_every") or 0)
        while step < len(steps):
            if stopping:
                if step != saved:
                    self._checkpoint(optimizer, step, rows)
                raise KeyboardInterrupt(stopping[0])
            began = time.monotonic()
            row = self.step(optimizer, step, steps[step])
            row["step"], row["seconds"] = step, time.monotonic() - began
            rows.append(row)
            step += 1
            if snap and step % snap == 0 and step < len(steps):
                self.guard()
                path = self.out / "snapshots" / f"u{step}.pt"
                self._snapshots[path.name] = save_adapter(path, runtime, {"step": step, "plan_hash": self.plan_hash})
            interval = float(os.environ.get("SDRL_SAVE_SECONDS", "3600"))
            due = time.monotonic() - last >= ops.interval(default=interval, save_seconds=cost)
            if stopping or due or step % every == 0 or step == len(steps):
                began = time.monotonic()
                self._checkpoint(optimizer, step, rows)
                saved, last = step, time.monotonic()
                cost = last - began
                operations.checkpoint_cost(cost, self._checkpoint_bytes)
            try:
                self._progress(step, len(steps), saved=step == saved)
            except KeyboardInterrupt:
                if step != saved:
                    self._checkpoint(optimizer, step, rows)
                raise
            if stopping:
                if step != saved:
                    self._checkpoint(optimizer, step, rows)
                raise KeyboardInterrupt(stopping[0])
        self.guard()
        recovery.check_rows(rows, step, self.plan)
        write_jsonl(self.out / "updates.jsonl", rows)
        sha = save_adapter(self.out / "adapter.pt", runtime, {"plan_hash": self.plan_hash})
        snaps = recovery.snapshots(self.out, self.plan, step)
        if self._snapshots != {p.name: sha256_file(p) for p in snaps}:
            raise ValueError("snapshot changed during training")
        summary = {"kind": self.plan["kind"], "updates": len(rows), "plan_hash": self.plan_hash,
                   "updates_sha256": sha256_file(self.out / "updates.jsonl"),
                   "snapshots": [{"step": int(q.stem[1:]), "adapter": str(q), "sha256": self._snapshots[q.name]} for q in snaps],
                   "start_policy_hash": start_hash, "final_policy_hash": runtime.policy_hash(),
                   "adapter": str(self.out / "adapter.pt"), "adapter_sha256": sha,
                   "train_seconds": sum(r.get("seconds", 0.) for r in rows), **self.summarize(rows)}
        self.guard()
        write_json(complete, summary)
        return summary

    def prepare(self):
        pass

    def summarize(self, rows):
        return {}

    def _progress(self, step, total, *, saved=False):
        try:
            write_json(self.out / "progress.json", {"stage": "train", "done": step, "total": total, "time": time.time()})
        except OSError:
            pass
        if self.report is not None:   # the record status reads (<task>/progress.json); also stops on a lost lease
            self.report(stage="train", done=step, total=total, saved=saved)

    def _checkpoint(self, optimizer, step, rows):
        self.guard()
        recovery.check_rows(rows, step, self.plan)
        path = self.out / "latest.pt"
        tmp = path.with_name(f"latest.{uuid.uuid4().hex}.tmp")
        payload = {"adapter": lora.adapter_state(self.runtime.model), "optimizer": optimizer.state_dict(),
                   "step": step, "plan_hash": self.plan_hash, "history": json.dumps(rows),
                   "snapshots": self._snapshots, "rng": recovery.rng_state()}

        def stage():
            with tmp.open("wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            return sha256_file(tmp), tmp.stat().st_size

        try:
            digest, self._checkpoint_bytes = rec.io_retry(stage, guard=self.guard)
            self._publish_checkpoint(tmp, path, step, digest, rows)
        finally:
            tmp.unlink(missing_ok=True)

    def _publish_checkpoint(self, tmp, path, step, digest, rows):
        meta = {"step": step, "sha256": digest, "plan_hash": self.plan_hash,
                "policy_hash": self.runtime.policy_hash()}
        self.guard()
        rec.io_retry(lambda: recovery.retain_previous(self), guard=self.guard)
        self.guard()
        write_json(self.out / "latest.next.json", meta)
        self.guard()
        tmp.replace(path)
        write_json(self.out / "latest.json", meta)
        self._validated = ("latest", meta)
        self.guard()
        write_jsonl(self.out / "updates.jsonl", rows)

    def _finish(self, optimizer):
        params = list(self.runtime.parameters().values())
        norm = torch.nn.utils.clip_grad_norm_(params, float(self.plan.get("clip", 1.)))
        if not torch.isfinite(norm):
            raise RuntimeError("nonfinite gradient")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.runtime.model.eval()
        return float(norm)


# ================================================================ SFT
class SFTRun(Run):
    """plan: kind "sft", objective "ce" | "mdm", data {"file", "sha256"} (jsonl of {"pid", "source", "prompt_ids",
    "target_ids"}), steps [[example index]], micro_batch, gen_length (mdm)."""

    def prepare(self):
        data = self.plan["data"]
        if sha256_file(data["file"]) != data["sha256"]:
            raise ValueError(f"{data['file']}: sha256 differs from the plan")
        self.examples = read_jsonl(data["file"])

    def step(self, optimizer, index, spec):
        runtime = self.runtime
        items = [self.examples[i] for i in spec]
        if self.plan["objective"] in ("ce", "gem"):
            # micro-batches of similar length (each is padded to its longest member): about 1.3x padded tokens per
            # update instead of 2.7x on MATH. The loss is sum / tokens of the whole update, so the order only changes
            # float summation; the plan (and its hash) keeps the shuffled order. mdm keeps it: its mask draws follow
            # the item order.
            items = sorted(items, key=lambda x: len(x["prompt_ids"]) + len(x["target_ids"]))
        optimizer.zero_grad(set_to_none=True)
        runtime.model.train()
        micro = int(self.plan.get("micro_batch", 8))
        tokens = sum(len(x["target_ids"]) for x in items)
        total, record = 0., {}
        if self.plan["objective"] == "ce":
            for s in range(0, len(items), micro):
                part = items[s:s + micro]
                logps = runtime.token_logprobs([(x["prompt_ids"], x["target_ids"]) for x in part], micro_batch=micro)
                loss = -sum(lp.sum() for lp in logps) / tokens
                loss.backward()
                total += float(loss.detach())
        elif self.plan["objective"] == "gem":
            G = self.plan["gem"]
            for s in range(0, len(items), micro):
                part = items[s:s + micro]
                losses = runtime.token_gem_losses([(x["prompt_ids"], x["target_ids"]) for x in part],
                                                  beta=G["beta"], h=G["h"], micro_batch=micro)
                loss = sum(lt.sum() for lt in losses) / tokens
                loss.backward()
                total += float(loss.detach())
        elif self.plan["objective"] == "mdm":
            from .diffusion import draw_masks, mdm_loss
            gen = torch.Generator().manual_seed(stable_seed(self.plan["seed"], "mdm", index))
            masked_share = []
            for s in range(0, len(items), micro):
                part = items[s:s + micro]
                ids, response, attention, positions = runtime.batch([(x["prompt_ids"], x["target_ids"]) for x in part],
                                                                    self.plan["gen_length"])
                t, masked = draw_masks(response, gen)
                per_seq, rec = mdm_loss(runtime.hidden, runtime.model.get_output_embeddings(), ids, response, t,
                                        masked, runtime.mask_id, attention=attention, position_ids=positions,
                                        chunk=runtime.chunk)
                loss = per_seq.sum() / len(items)
                loss.backward()
                total += float(loss.detach())
                masked_share.append(rec["masked_share"])
            record["masked_share"] = sum(masked_share) / len(masked_share)
        elif self.plan["objective"] == "planned":
            # Planned Diffusion generator (planned.py, paper Eq. 10): plan tokens by causal CE, chunk bodies by the
            # masked-diffusion CE / t, one forward pass under the plan/chunk attention mask
            from .diffusion import draw_masks
            from .planned import BODY, attention, batch_examples, planned_loss, positions_of
            gen = torch.Generator().manual_seed(stable_seed(self.plan["seed"], "planned", index))
            plan_ce, body_ce = [], []
            for s in range(0, len(items), micro):
                part = items[s:s + micro]
                ids, types, iters, chunks = batch_examples(part, runtime.pad_id, runtime.device)
                t, masked = draw_masks(types == BODY, gen)
                per_seq, rec = planned_loss(runtime.hidden, runtime.model.get_output_embeddings(), ids, types, t,
                                            masked, runtime.mask_id,
                                            attention_mask=attention(types, iters, chunks,
                                                                     dense=self.plan.get("dense", True)),
                                            position_ids=positions_of(types), chunk=runtime.chunk)
                loss = per_seq.sum() / len(items)
                loss.backward()
                total += float(loss.detach())
                plan_ce.append(rec["plan_ce"])
                body_ce.append(rec["body_ce"])
            record["plan_ce"] = sum(v for v in plan_ce if v is not None) / max(1, sum(v is not None for v in plan_ce))
            record["body_ce"] = sum(v for v in body_ce if v is not None) / max(1, sum(v is not None for v in body_ce))
        else:
            raise ValueError(self.plan["objective"])
        norm = self._finish(optimizer)
        return {"loss": total, "tokens": tokens, "sequences": len(items), "gradient_norm": norm,
                "sources": {s: sum(x["source"] == s for x in items) for s in {x["source"] for x in items}}, **record}

    def summarize(self, rows):
        sources = {}
        for r in rows:
            for k, v in r["sources"].items():
                sources[k] = sources.get(k, 0) + v
        return {"tokens": sum(r["tokens"] for r in rows), "sequences": sum(r["sequences"] for r in rows),
                "sources": sources, "loss_first": rows[0]["loss"] if rows else None,
                "loss_last": rows[-1]["loss"] if rows else None}


# ================================================================ GRPO
def group_advantages(rewards, group):
    """(r - mean) / (std + 1e-4) within consecutive groups of `group` rewards (unbiased std); 0 when all equal."""
    values = torch.as_tensor(rewards, dtype=torch.float32).view(-1, group)
    mean = values.mean(1, keepdim=True)
    std = values.std(1, keepdim=True) if group > 1 else torch.zeros_like(mean)
    return ((values - mean) / (std + 1e-4)).view(-1)


def clipped_objective(logp, old, advantages, eps):
    """Per-token PPO/GRPO loss -min(rho A, clip(rho) A) and whether the token was clipped; advantages per token."""
    ratio = torch.exp(logp - old)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - eps, 1 + eps) * advantages
    loss = -torch.minimum(unclipped, clipped)
    return loss, (clipped < unclipped).detach()


def k3(logp, ref):
    d = ref - logp
    return torch.exp(d) - d - 1


class GRPORun(Run):
    """plan: kind "grpo", start {adapter, sha256}, steps [{"problems": [pid], "cycle"}], group, temperature, top_p,
    max_new, clip_eps, kl_beta, minibatches, sample_batch, logprob_batch, curve_every."""

    def __init__(self, runtime, plan, out_dir, *, problems, score, report=None, guard=None):
        super().__init__(runtime, plan, out_dir, report=report, guard=guard)
        self.problems, self.score = problems, score

    def prepare(self):
        if self.plan.get("kl_beta", 0) > 0:
            self.ref_state = torch.load(self.plan["start"]["adapter"], map_location="cpu", weights_only=False)["adapter"]

    def step(self, optimizer, index, spec):
        runtime, plan = self.runtime, self.plan
        g = int(plan["group"])
        prompts, seeds, owners = [], [], []
        for pid in spec["problems"]:
            problem = self.problems[pid]
            prompt = runtime.prompt_ids(problem)
            for j in range(g):
                prompts.append(prompt)
                seeds.append(stable_seed(plan["seed"], "grpo", pid, spec.get("cycle", 0), j))
                owners.append(pid)
        samples = runtime.sample(prompts, seeds, max_new=plan["max_new"], temperature=plan["temperature"],
                                 top_p=plan.get("top_p", 1.0), batch_seqs=int(plan.get("sample_batch", 64)))
        if len(samples) != len(prompts):
            raise ValueError("GRPO did not return one response for every scheduled prompt and seed")
        texts = [runtime.decode(s["response_ids"]) for s in samples]
        rewards = [float(self.score(t, self.problems[pid]["gold"])["correct"]) for t, pid in zip(texts, owners)]
        adv = group_advantages(rewards, g)
        responses = [s["response_ids"] for s in samples]
        lb = int(plan.get("logprob_batch", 8))
        use = [i for i in range(len(samples)) if responses[i] and (adv[i] != 0 or plan.get("kl_beta", 0) > 0)]
        with torch.no_grad():
            old = dict(zip(use, runtime.token_logprobs([(prompts[i], responses[i]) for i in use], micro_batch=lb)))
            ref = {}
            if plan.get("kl_beta", 0) > 0 and use:
                current = lora.adapter_state(runtime.model)
                lora.load_adapter_state(runtime.model, self.ref_state)
                try:
                    ref = dict(zip(use, runtime.token_logprobs([(prompts[i], responses[i]) for i in use], micro_batch=lb)))
                finally:
                    lora.load_adapter_state(runtime.model, current)
        order = sorted(range(len(samples)), key=lambda i: stable_seed(plan["seed"], "minibatch", index, i))
        m = max(1, int(plan.get("minibatches", 1)))
        size = -(-len(order) // m)
        clipped, counted, losses, norms = 0, 0, [], []
        for b in range(m):
            part = order[b * size:(b + 1) * size]
            if not part:
                continue
            tokens = sum(len(responses[i]) for i in part)
            optimizer.zero_grad(set_to_none=True)
            runtime.model.train()
            work = [i for i in part if i in old]
            total = 0.
            if work and tokens:
                logps = runtime.token_logprobs([(prompts[i], responses[i]) for i in work], micro_batch=lb)
                loss = 0.
                for i, lp in zip(work, logps):
                    per_tok, was_clipped = clipped_objective(lp, old[i].to(lp), adv[i].to(lp), plan["clip_eps"])
                    if plan.get("kl_beta", 0) > 0:
                        per_tok = per_tok + plan["kl_beta"] * k3(lp, ref[i].to(lp))
                    loss = loss + per_tok.sum()
                    clipped += int(was_clipped.sum())
                    counted += len(lp)
                loss = loss / tokens
                loss.backward()
                total = float(loss.detach())
            else:
                for p in runtime.parameters().values():   # nothing to learn from: AdamW still steps (moments decay)
                    p.grad = torch.zeros_like(p)
            norms.append(self._finish(optimizer))
            losses.append(total)
        groups = [rewards[k:k + g] for k in range(0, len(rewards), g)]
        return {"problems": spec["problems"], "cycle": spec.get("cycle", 0), "responses": len(samples),
                "reward_mean": sum(rewards) / len(rewards), "rewards": rewards,
                "identical_groups": sum(len(set(x)) == 1 for x in groups) / len(groups),
                "clip_fraction": clipped / counted if counted else 0., "loss": sum(losses) / len(losses),
                "gradient_norm": max(norms) if norms else 0.,
                "response_tokens": sum(map(len, responses)) / len(responses),
                "unfinished": sum(not s["finished"] for s in samples) / len(samples)}

    def summarize(self, rows):
        every = int(self.plan.get("curve_every", 25))
        curve = []
        for s in range(0, len(rows), every):
            part = rows[s:s + every]
            curve.append({"updates": [s + 1, s + len(part)], "reward": sum(r["reward_mean"] for r in part) / len(part),
                          "identical_groups": sum(r["identical_groups"] for r in part) / len(part),
                          "clip_fraction": sum(r["clip_fraction"] for r in part) / len(part),
                          "response_tokens": sum(r["response_tokens"] for r in part) / len(part)})
        # per-update training-batch rewards (the P x g responses of that update), kept apart from the held-out
        # tracking evaluation (grid.run_track); analysis.intermediate exports both series
        train_rewards = [{"update": k + 1, "reward_mean": r["reward_mean"], "identical_groups": r["identical_groups"],
                          "responses": r["responses"]} for k, r in enumerate(rows)]
        return {"responses": sum(r["responses"] for r in rows), "curve": curve, "train_rewards": train_rewards,
                "mixed_groups_first_update": (1 - rows[0]["identical_groups"]) if rows else None,
                "reward_first": curve[0]["reward"] if curve else None, "reward_last": curve[-1]["reward"] if curve else None}
