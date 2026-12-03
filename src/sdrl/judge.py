"""LLM judge of solution approaches (design v0.2.0; manuscript eb69f37 Sec. 4.3) and the approach count.

Judge: Qwen3-14B, chat template with thinking off, prompt prompts.JUDGE_TEMPLATE. For every pair of correct
solutions of a problem (i < j in sample order; solution i shown first) the judge's next-token logits of "A" (same
approach) and "B" (different approaches) are compared: same = logit(A) >= logit(B); P(same) = softmax over the two is
recorded. Pairs whose texts are equal after whitespace/case normalization are "same" without a call. Each solution
is cut to `max_solution_tokens` judge tokens. Batched over all pairs of a task.

Grouping rule (fixed before any run): solutions are taken in sample order; a solution joins the existing group with
the largest share of "same" judgments against its members when that share is above one half (ties: the earlier
group), otherwise it starts a new group. The approach count of a problem is the number of groups.

Measure (H3, pilot): the approach count among the correct (verified, for generators) solutions in the first 16
samples of a problem, averaged over the problems with at least two such solutions. Secondary (reported next to it,
no decision depends on it): the same count averaged over the common subset, the problems with at least two such
solutions in every compared condition or setting (common_subset).

Cache: every judgment is appended to <task dir>/judgments.jsonl as {"key", "same", "p_same"}, key = sha256 of (judge
model, prompt version, problem, first, second); a restarted task reads it and judges only the missing pairs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .util import mean, sha256_bytes

PROMPT_VERSION = "judge-v0.2.0"


def norm(text):
    return " ".join(str(text).lower().split())


def pair_key(model, problem, first, second):
    return sha256_bytes(json.dumps([model, PROMPT_VERSION, problem, first, second], ensure_ascii=False).encode())


def group(n, same):
    """Groups of solutions 0..n-1 from pairwise decisions same[(i, j)] (i < j), by the rule above. Returns a list of
    lists of indices."""
    groups = []
    for j in range(n):
        best, share = None, 0.5
        for g in groups:
            s = sum(bool(same[(i, j)]) for i in g) / len(g)
            if s > share:
                best, share = g, s
        if best is None:
            groups.append([j])
        else:
            best.append(j)
    return groups


class Cache:
    def __init__(self, path):
        self.path = Path(path) if path else None
        self.data = {}
        if self.path is not None and self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue   # a line cut by a kill
                self.data[row["key"]] = row

    def add(self, rows):
        for r in rows:
            self.data[r["key"]] = r
        if self.path is not None and rows:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as handle:
                for r in rows:
                    handle.write(json.dumps(r) + "\n")
                handle.flush()
                os.fsync(handle.fileno())


class LLMJudge:
    """judge(items) with items = [(problem text, first, second)] -> [(same, p_same)]; runtime = an ARRuntime of the
    judge model loaded with chat=True and lora_cfg None."""

    def __init__(self, runtime, *, max_solution_tokens=1024, micro_batch=8):
        self.rt = runtime
        self.name = runtime.name
        self.max_tokens = max_solution_tokens
        self.micro = micro_batch
        tok = runtime.tokenizer
        from .prompts import JUDGE_DIFFERENT, JUDGE_SAME
        ids = [tok.encode(x, add_special_tokens=False) for x in (JUDGE_SAME, JUDGE_DIFFERENT)]
        if any(len(i) != 1 for i in ids):
            raise ValueError(f"judge answer letters are not single tokens: {ids}")
        self.choices = [i[0] for i in ids]

    def cut(self, text):
        ids = self.rt.encode(text)
        return text if len(ids) <= self.max_tokens else self.rt.decode(ids[:self.max_tokens])

    def __call__(self, items, report=None):
        import torch
        from .prompts import judge_messages
        prompts = [self.rt.chat_ids(judge_messages(p, self.cut(a), self.cut(b))) for p, a, b in items]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        step = max(1, self.micro * 16)
        for s in range(0, len(order), step):
            part = order[s:s + step]
            logits = self.rt.choice_logits([prompts[i] for i in part], self.choices, micro_batch=self.micro)
            p = torch.softmax(logits.float(), -1)[:, 0]
            for k, i in enumerate(part):
                out[i] = (bool(logits[k, 0] >= logits[k, 1]), float(p[k]))
            if report:
                report(stage="judging", done=s + len(part), total=len(order))
        return out


def cluster_problems(problems, judge, *, model, cache=None, report=None, batch_pairs=4096):
    """problems = [{"id", "problem", "texts": [correct solution texts in sample order]}] -> {id: {"groups",
    "count", "pairs"}}. Every pair (i < j) is judged once (cache first); then grouped."""
    cache = cache or Cache(None)
    todo, seen = [], set()
    for p in problems:
        texts = p["texts"]
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if norm(texts[i]) == norm(texts[j]):
                    continue
                key = pair_key(model, p["problem"], texts[i], texts[j])
                if key not in cache.data and key not in seen:
                    seen.add(key)
                    todo.append((key, p["problem"], texts[i], texts[j]))
    for s in range(0, len(todo), batch_pairs):
        part = todo[s:s + batch_pairs]
        res = judge([(q, a, b) for _, q, a, b in part])
        cache.add([{"key": k, "same": same, "p_same": ps} for (k, *_), (same, ps) in zip(part, res)])
        if report:
            report(stage="judging", done=s + len(part), total=len(todo))
    out = {}
    for p in problems:
        texts = p["texts"]
        same = {}
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if norm(texts[i]) == norm(texts[j]):
                    same[(i, j)] = True
                else:
                    same[(i, j)] = cache.data[pair_key(model, p["problem"], texts[i], texts[j])]["same"]
        groups = group(len(texts), same)
        out[p["id"]] = {"groups": groups, "count": len(groups), "pairs": len(same)}
    return out


def approach_count(clusters, min_correct=2):
    """Mean approach count over problems with >= min_correct judged solutions (None when there is none)."""
    vals = [c["count"] for c in clusters.values() if sum(len(g) for g in c["groups"]) >= min_correct]
    return {"approaches": mean(vals), "problems": len(vals)}


def problem_counts(clusters, min_correct=2):
    """{problem id: approach count} of the problems with >= min_correct judged solutions."""
    return {pid: c["count"] for pid, c in clusters.items() if sum(len(g) for g in c["groups"]) >= min_correct}


def common_subset(counts):
    """Secondary approach measure (added before any run, 2026-12-03): the problems that have >= 2 correct solutions
    in EVERY compared condition (counts = [problem_counts(...)] of each), and each condition's mean approach count
    over exactly those problems. The registered measure averages over each condition's own problems with >= 2
    correct, a set that grows with accuracy; this one compares the conditions on the same problems.
    Returns (sorted ids, [mean per condition or None when the subset is empty])."""
    if not counts:
        return [], []
    ids = sorted(set.intersection(*(set(c) for c in counts)))
    return ids, [mean([c[i] for i in ids]) if ids else None for c in counts]


class FakeJudge:
    """For tests: same approach when the two texts have the same set of equations (diversity.equations)."""
    name = "fake-judge"

    def __init__(self):
        self.calls = 0

    def __call__(self, items, report=None):
        from .diversity import equations
        self.calls += len(items)
        return [((equations(a) == equations(b)), 1.0 if equations(a) == equations(b) else 0.0) for _, a, b in items]
