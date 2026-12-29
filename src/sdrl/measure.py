"""Generation of the extra solutions, their verification and selection, and the evaluation of students.

Generation seeds: stable_seed(generation seed, source, task, problem id, j) per sample j (AR: per sequence, so a
sample does not depend on its batch; Dream: the first sample of a batch seeds the global RNG for the whole batch, so a
Dream sample depends on its batch; batches are fixed by the shard order and saved about once an hour, so a
resumed shard reads the saved batches and draws the rest as they were; resume.py, docs/DESIGN.md Part 3, item 9). Evaluation seeds: stable_seed(eval_seed, "eval", set, id, j),
the same for every checkpoint, so all conditions and seeds are scored on the same items with the same sampler seeds.

Evaluation summary (design v0.2.0, manuscript eb69f37 Sec. 4.3): pass@1 = mean accuracy over all samples of the
evaluation (16 before RL, 64 after RL); pass@k for k = 1..samples with the unbiased estimator 1 - C(n-c, k)/C(n, k);
pass@k AUC = mean of pass@k over k = 1..64, in percent (only when >= 64 samples); pass@1 over the first 4 samples is
kept as a record. Also: mean next-token entropy (temperature 1) along the sampled responses, and the loss on
held-out reference solutions (mean token cross-entropy of the evaluation set's references under the checkpoint).
"""
from __future__ import annotations

import gzip
import json
from math import comb
import os
from pathlib import Path
import time

from . import diversity, operations
from .resume import append, ar_sample, dream_chunks, policy, read_lines
from .scoring import score, verified, verified_body
from .util import mean, read_json, sha256_file, sha256_json, stable_seed, write_json


# ---------------------------------------------------------------- rows
def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def pass_at_k(n, c, k):
    if n < k:
        return None
    if n - c < k:
        return 1.
    return 1. - comb(n - c, k) / comb(n, k)


# ---------------------------------------------------------------- generation (one shard of one generator)
TIMING = "timing.jsonl"


def generation_time(out_dir):
    """(seconds, rows they cover) of a shard over every attempt, from timing.jsonl (one line per saved block).
    (None, 0) when no block was timed. Rows saved before this file existed (2026-12-29) are not covered."""
    rows = [r for r in read_lines(Path(out_dir) / TIMING) if "seconds" in r and "rows" in r]
    return (sum(r["seconds"] for r in rows), sum(r["rows"] for r in rows)) if rows else (None, 0)


def sample_row(runtime, p, j, o, task, infill=False):
    text = runtime.decode(o["response_ids"])
    row = {"pid": p["id"], "j": j, "text": text, "tokens": len(o["response_ids"]), "finished": bool(o["finished"])}
    if infill:
        body = runtime.decode(o.get("body_ids", []))
        ok = int(verified_body(body, p["gold"], task))
        row.update({"body": body, "correct": ok, "verified": ok, "infill": True})
    else:
        row.update({"correct": score(text, p["gold"])["correct"],
                    "verified": int(verified(text, p["gold"], task, finished=o["finished"]))})
    return row


def _sample(runtime, prompts, seeds, settings, max_new, suffixes=None):
    early = {}   # sft-diffusion-v0.4 early phase; absent in every main-study setting, so the calls stay as before
    if settings.get("early_fraction"):
        n = int(round(float(settings["early_fraction"]) * (settings["steps"] if settings["kind"] == "diffusion"
                                                            else max_new)))
        early = ({"early_steps": n, "early_temperature": settings.get("early_temperature"),
                  "early_order": settings.get("early_order")} if settings["kind"] == "diffusion" else
                 {"early_tokens": n, "early_temperature": settings["early_temperature"]})
        if settings["kind"] == "diffusion" and settings.get("early_start_fraction"):   # sft-diffusion-v0.7
            early["early_start"] = int(round(float(settings["early_start_fraction"]) * settings["steps"]))
    if settings["kind"] == "diffusion":
        return runtime.sample(prompts, seeds, max_new=max_new, steps=settings["steps"],
                              temperature=settings["temperature"], top_p=settings.get("top_p"),
                              alg=settings["alg"], alg_temp=settings.get("alg_temp"),
                              batch_seqs=int(settings.get("batch", 32)), suffixes=suffixes, **early)
    return runtime.sample(prompts, seeds, max_new=max_new, temperature=settings["temperature"],
                          top_p=settings.get("top_p", 1.0), batch_seqs=int(settings.get("batch", 32)), **early)


def generate_shard(runtime, problems, *, generator, task, gen_seed, n, max_new, settings, out_dir, report=None,
                   block=None, engine=None):
    """n samples per problem; rows appended to partial.jsonl after every block (a restarted task skips what is
    there). generator = the seed name of the source (generator, or pilot setting key). settings: "kind", sampler
    fields, "prompt" ("standard" | "different": sample j sees the last `window` earlier samples of its problem, so
    samples are drawn in rounds j = 0..n-1 over all problems), "infill" (Dream: answer-conditioned infilling).
    engine: optional callable(prompts, seeds) -> outputs replacing runtime sampling (vLLM). Returns (rows, seconds):
    seconds of every saved block over all attempts (generation_time), so a restart does not shorten it."""
    from .prompts import infill_suffix
    out_dir = Path(out_dir)
    partial = out_dir / "partial.jsonl"
    chunks = out_dir / "chunks.jsonl"
    problem_ids = {p["id"] for p in problems}
    if len(problem_ids) != len(problems) or not problem_ids or n < 1:
        raise ValueError("generation needs unique problems and a positive sample count")
    key = sha256_json([generator, task, gen_seed, n, max_new, settings, block, problems, policy(runtime)])
    manifest = out_dir / "partial.identity.json"
    if partial.exists() and manifest.exists() and read_json(manifest).get("key") != key:
        raise ValueError("saved responses belong to a different generator, seed, policy or problem set")
    done = {}
    for row in read_lines(partial):
        if (not isinstance(row, dict) or row.get("pid") not in problem_ids
                or type(row.get("j")) is not int or not 0 <= row["j"] < n):
            raise ValueError("saved response is outside the scheduled shard")
        group = done.setdefault(row["pid"], {})
        if row["j"] in group and group[row["j"]] != row:
            raise ValueError("conflicting responses for the same problem and sample")
        group[row["j"]] = row
    operations.before_save()
    write_json(manifest, {"key": key})
    infill = bool(settings.get("infill"))
    sequential = settings.get("prompt", "standard") == "different"
    strategic = settings.get("prompt", "standard") == "strategy"   # v0.4: sample j gets STRATEGIES[j mod 8]
    if strategic:
        from .prompts import STRATEGIES
    window = int(settings.get("window", 3))
    total = len(problems) * n

    def run(todo):   # todo = [(problem, j)]
        began, restored = time.monotonic(), 0.
        prompts, seeds, suffixes = [], [], []
        for p, j in todo:
            earlier = None
            if sequential and j > 0:
                earlier = [done[p["id"]][i]["text"] for i in range(max(0, j - window), j)]
            if strategic:
                prompts.append(runtime.prompt_ids(p, strategy=STRATEGIES[j % len(STRATEGIES)]))
            else:
                prompts.append(runtime.prompt_ids(p, earlier) if earlier else runtime.prompt_ids(p))
            seeds.append(stable_seed(gen_seed, generator, task, p["id"], j))
            if infill:
                suffixes.append(runtime.encode(infill_suffix(task, p["gold"])) + [runtime.end_id])
        if engine is not None:
            outs = engine(prompts, seeds)
        elif settings["kind"] == "diffusion":     # a block of Dream batches takes 1-2 h: saved about once an hour
            with dream_chunks(runtime, chunks) as kept:
                outs = _sample(runtime, prompts, seeds, settings, max_new, suffixes if infill else None)
            restored = kept["seconds"]
        else:
            outs = _sample(runtime, prompts, seeds, settings, max_new, suffixes if infill else None)
        if len(outs) != len(todo):
            raise ValueError(f"generation returned {len(outs)} rows for {len(todo)} prompts")
        rows = [sample_row(runtime, p, j, o, task, infill) for (p, j), o in zip(todo, outs)]
        append(partial, rows)
        append(out_dir / TIMING, [{"rows": len(rows), "seconds": time.monotonic() - began + restored}])
        chunks.unlink(missing_ok=True)            # the rows of the block are in partial.jsonl now
        for r in rows:
            done.setdefault(r["pid"], {})[r["j"]] = r
        if report:
            report(stage="sampling", done=sum(len(v) for v in done.values()), total=total)

    if sequential:
        # A later sample's prompt includes earlier answers. Recreate the suffix after a torn row.
        for group in done.values():
            gap = next((j for j in range(n) if j not in group), n)
            for j in range(gap, n):
                group.pop(j, None)
        for j in range(n):
            todo = [(p, j) for p in problems if j not in done.get(p["id"], {})]
            size = block or max(1, int(settings.get("batch", 32))) * 4
            for s in range(0, len(todo), size):
                run(todo[s:s + size])
    else:
        size = block or max(1, int(settings.get("batch", 32)) // max(1, n) or 1) * 4
        if settings["kind"] == "ar":
            left = [p for p in problems if len(done.get(p["id"], {})) < n]
            for s in range(0, len(left), size):
                run([(p, j) for p in left[s:s + size] for j in range(n) if j not in done.get(p["id"], {})])
        else:     # a sample depends on its batch: a block with a missing row is repeated as a whole
            for s in range(0, len(problems), size):
                part = problems[s:s + size]
                if any(len(done.get(p["id"], {})) < n for p in part):
                    run([(p, j) for p in part for j in range(n)])
    rows = [done[p["id"]][j] for p in problems for j in range(n)]
    return rows, generation_time(out_dir)[0]


class VLLMEngine:
    """AR generation with vLLM on a float32 merged copy of the fine-tuned model (opt-in: generators.ar.engine "vllm";
    float32 so the merged LoRA update is not rounded away)."""

    def __init__(self, merged_dir, *, max_new, temperature, top_p, stop_ids, gpu_memory=0.85):
        from vllm import LLM   # noqa: lazy, optional
        self.llm = LLM(model=str(merged_dir), dtype="float32", gpu_memory_utilization=gpu_memory, seed=0)
        self.max_new, self.temperature, self.top_p, self.stop_ids = max_new, temperature, top_p, list(stop_ids)

    def __call__(self, prompts, seeds):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        params = [SamplingParams(n=1, temperature=self.temperature, top_p=self.top_p, max_tokens=self.max_new,
                                 seed=int(s) % (2 ** 31), stop_token_ids=self.stop_ids) for s in seeds]
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prompts], params)
        result = []
        for o in outs:
            c = o.outputs[0]
            ids = list(c.token_ids)
            result.append({"response_ids": ids, "finished": c.finish_reason == "stop"})
        return result


# ---------------------------------------------------------------- selection
def select(problems, rows_by_gen, *, k, n=3, reference_key="solution"):
    """Intersection selection (diversity module docstring). rows_by_gen = {generator: [rows]}. Returns
    (selected {pid: {generator: [texts]}}, per-generator stats, intersection ids)."""
    by = {g: {} for g in rows_by_gen}
    for g, rows in rows_by_gen.items():
        for r in rows:
            by[g].setdefault(r["pid"], []).append(r)
    stats, candidates = {}, {g: {} for g in rows_by_gen}
    for g, rows in rows_by_gen.items():
        for p in problems:
            mine = sorted(by[g].get(p["id"], []), key=lambda r: r["j"])
            texts = [r["text"] for r in mine if r["verified"]]
            keep = diversity.dedupe(texts, p[reference_key])
            candidates[g][p["id"]] = [texts[i] for i in keep]
        n_rows = len(rows)
        stats[g] = {"samples": n_rows, "sample_accuracy": mean([r["correct"] for r in rows]),
                    "verified_share": mean([r["verified"] for r in rows]),
                    "unfinished_share": mean([0 if r["finished"] else 1 for r in rows]),
                    "problems": len(problems),
                    "problems_with_verified": sum(bool(candidates[g][p["id"]]) for p in problems),
                    "problems_with_k": sum(len(candidates[g][p["id"]]) >= k for p in problems),
                    "distinct_verified_per_problem": mean([len(candidates[g][p["id"]]) for p in problems])}
    intersection = [p["id"] for p in problems if all(len(candidates[g][p["id"]]) >= k for g in rows_by_gen)]
    selected = {}
    for p in problems:
        if p["id"] not in set(intersection):
            continue
        selected[p["id"]] = {}
        for g in rows_by_gen:
            chosen, gaps = diversity.greedy_select(candidates[g][p["id"]], [p[reference_key]], k, n)
            selected[p["id"]][g] = [candidates[g][p["id"]][i] for i in chosen]
    for g in rows_by_gen:
        texts = [selected[i][g] for i in intersection]
        stats[g].update({"selected_ngram_distance": mean([diversity.mean_pairwise(t, n) for t in texts]),
                         "selected_equation_sets": mean([diversity.distinct_equation_sets(t) for t in texts])})
    return selected, stats, intersection


# ---------------------------------------------------------------- evaluation
def _saved_evaluation(path, key, rows, summary):
    """A finished evaluation can precede the queue marker, e.g. the first of three v1.1 test sets."""
    try:
        record = read_json(path)
        if (isinstance(record, dict) and record.get("key") == key
                and record.get("summary") == sha256_file(summary) and record.get("rows") == sha256_file(rows)):
            return read_json(summary)
    except (FileNotFoundError, ValueError):
        pass  # legacy, interrupted or damaged record: try the partial responses instead
    return None


def evaluate(runtime, problems, *, eval_seed, set_name, samples, pass1_samples, temperature, top_p, max_new,
             out_dir, batch_seqs=64, embedder=None, n=3, near_duplicate=0.1, meta=None, auc_k=64, heldout=None,
             rows_name="eval.rows.jsonl.gz", summary_name="eval.json"):
    if len({p["id"] for p in problems}) != len(problems) or not problems or samples < 1:
        raise ValueError("evaluation needs unique problems and a positive sample count")
    prompts, seeds, owners, inputs = [], [], [], []
    for p in problems:
        ids = runtime.prompt_ids(p)
        inputs.append((p["id"], p["gold"], list(map(int, ids))))
        for j in range(samples):
            prompts.append(ids)
            seeds.append(stable_seed(eval_seed, "eval", set_name, p["id"], j))
            owners.append((p, j))
    out_dir = Path(out_dir)
    partial = out_dir / f"{summary_name}.partial.jsonl"
    record = out_dir / f"{summary_name}.resume.json"
    identity = policy(runtime) if (meta or {}).get("adapter_task") else None
    key = None
    if identity is not None:
        key = sha256_json([1, identity, meta, inputs, eval_seed, set_name, samples, pass1_samples,
                           temperature, top_p, max_new, batch_seqs, getattr(embedder, "name", None), n,
                           near_duplicate, auc_k, heldout])
        saved = _saved_evaluation(record, key, out_dir / rows_name, out_dir / summary_name)
        if saved is not None:
            print(f"evaluation continues: {set_name} already saved ({len(owners)} responses)", flush=True)
            partial.unlink(missing_ok=True)
            return saved
    started = time.monotonic()
    runtime.track_entropy = True
    try:
        outs = ar_sample(runtime, prompts, seeds, path=partial, batch_seqs=batch_seqs, max_new=max_new,
                         temperature=temperature, top_p=top_p)
    finally:
        runtime.track_entropy = False
    tokens = sum(len(o["response_ids"]) for o in outs)
    entropy = (sum(o["entropy_sum"] for o in outs) / tokens if tokens and all("entropy_sum" in o for o in outs)
               else None)
    generated = time.monotonic() - started
    rows = []
    for (p, j), o in zip(owners, outs):
        text = runtime.decode(o["response_ids"])
        sc = score(text, p["gold"])
        rows.append({"id": p["id"], "j": j, "text": text, "tokens": len(o["response_ids"]), "finished": int(o["finished"]),
                     "correct": sc["correct"], "lenient": sc["lenient"], "source": sc["source"]})
        if "entropy_sum" in o:
            rows[-1]["entropy_sum"] = o["entropy_sum"]
    write_rows(out_dir / rows_name, rows)
    summary = summarize(rows, samples=samples, pass1_samples=pass1_samples, embedder=embedder, n=n,
                        near_duplicate=near_duplicate, auc_k=auc_k)
    summary["entropy"] = entropy
    if heldout:
        summary["heldout_loss"] = heldout_loss(runtime, heldout, batch=max(1, batch_seqs // 16))
    summary.update({**(meta or {}), "eval_seed": eval_seed, "set": set_name, "temperature": temperature,
                    "max_new_tokens": max_new, "generation_s": generated, "seconds": time.monotonic() - started})
    write_json(out_dir / summary_name, summary)
    if key is not None:
        write_json(record, {"key": key, "summary": sha256_file(out_dir / summary_name),
                            "rows": sha256_file(out_dir / rows_name)})
    partial.unlink(missing_ok=True)
    return summary


def reuse_rows(rows, ids, *, samples, pass1_samples, out_dir, rows_name, summary_name, embedder=None, n=3,
               near_duplicate=0.1, meta=None):
    """Snapshot summary from rows already sampled by evaluate() with the same adapter, seeds and sampler: the rows of
    `ids` (in that order) with j < samples. Entropy = token-weighted mean of the rows' entropy_sum (None when a row
    has none). Same files and fields as evaluate(..., auc_k=0)."""
    by = {}
    for r in rows:
        if r["j"] < samples:
            by.setdefault(r["id"], []).append(r)
    if len(ids) != len(set(ids)) or not ids or samples < 1:
        raise ValueError("tracking needs unique problems and a positive sample count")
    missing = [i for i in ids if sorted(r["j"] for r in by.get(i, [])) != list(range(samples))]
    if missing:
        raise ValueError(f"evaluation rows lack {len(missing)} tracking problem(s) / samples, e.g. {missing[:3]}")
    picked = [r for i in ids for r in sorted(by[i], key=lambda r: r["j"])]
    out_dir = Path(out_dir)
    write_rows(out_dir / rows_name, picked)
    summary = summarize(picked, samples=samples, pass1_samples=pass1_samples, embedder=embedder, n=n,
                        near_duplicate=near_duplicate, auc_k=0)
    tokens = sum(r["tokens"] for r in picked)
    summary["entropy"] = (sum(r["entropy_sum"] for r in picked) / tokens
                          if tokens and all("entropy_sum" in r for r in picked) else None)
    summary.update({**(meta or {}), "generation_s": 0., "seconds": 0.})
    write_json(out_dir / summary_name, summary)
    return summary


def heldout_loss(runtime, problems, *, batch=8):
    """Mean token cross-entropy of the reference solutions (+ end token) of `problems` given the student prompt."""
    import torch
    pairs = [(runtime.prompt_ids(p), runtime.target_ids(p["solution"])) for p in problems if p.get("solution")]
    if not pairs:
        return None
    total, tokens = 0., 0
    with torch.no_grad():
        for lp in runtime.token_logprobs(pairs, micro_batch=batch):
            total -= float(lp.sum())
            tokens += len(lp)
    return total / tokens if tokens else None


def pass_curve(items, samples):
    """[mean over problems of pass@k for k = 1..samples] (unbiased estimator)."""
    return [mean([pass_at_k(len(v), sum(r["correct"] for r in v), k) for v in items]) for k in range(1, samples + 1)]


def summarize(rows, *, samples, pass1_samples, embedder=None, n=3, near_duplicate=0.1, auc_k=64, diversity_samples=16):
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r)
    items = list(by.values())
    first = [r["correct"] for v in items for r in v if r["j"] < pass1_samples]
    curve = pass_curve(items, samples)
    out = {"items": len(items), "responses": len(rows), "samples": samples,
           "pass@1": mean([r["correct"] for r in rows]), f"pass@1_first{pass1_samples}": mean(first),
           "pass@k": curve, "pass@k_auc": (100. * sum(curve[:auc_k]) / auc_k) if samples >= auc_k and auc_k else None,
           "lenient_pass@1": mean([r["lenient"] for v in items for r in v if r["j"] < pass1_samples]),
           f"pass@{samples}": mean([pass_at_k(len(v), sum(r["correct"] for r in v), samples) for v in items]),
           "unfinished": mean([1 - r["finished"] for r in rows]), "mean_tokens": mean([r["tokens"] for r in rows])}
    per = []
    for v in items:   # diversity on the first `diversity_samples` samples (16: the same in both phases)
        texts = [r["text"] for r in sorted(v, key=lambda r: r["j"]) if r["correct"] and r["j"] < diversity_samples]
        vectors = embedder.encode(texts) if embedder is not None and len(texts) >= 2 else None
        per.append(diversity.problem_diversity(texts, embeddings=vectors, n=n, near_duplicate=near_duplicate))
    two = [d for d in per if d["correct"] >= 2]
    out["diversity"] = {"problems_with_2_correct": len(two),
                        "embedding_distance": mean([d["embedding_distance"] for d in two]),
                        "equation_sets": mean([d["equation_sets"] for d in two]),
                        "ngram_distance": mean([d["ngram_distance"] for d in two]),
                        "ngram_distinct": mean([d["ngram_distinct"] for d in two]),
                        "embedding_model": getattr(embedder, "name", None)}
    return out
