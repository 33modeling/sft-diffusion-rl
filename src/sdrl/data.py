"""Data: pinned sources, the processed file (committed), training pools and evaluation sets.

Sources (pinned Hub commits; every file checked against its sha256):
  gsm8k     openai/gsm8k main/{train,test}. Reference solution = the "answer" field with the calculator annotations
            <<...>> removed (it ends with "#### <number>"); gold = the number after "####".
  math      EleutherAI/hendrycks_math, train split of all seven subjects; levels 1-5 form the training pool.
            Reference solution = the "solution" field (it ends in \\boxed{...}); gold = the last \\boxed{} content.
  math500   HuggingFaceH4/MATH-500 test.jsonl (500 problems of the MATH test split); gold = "answer".
Evaluation items keep their reference solution (GSM8K test "answer" without calculator annotations, MATH-500
"solution"); it is never shown to a model and is used only for the held-out loss (exploratory, design v0.2.0).

`python -m sdrl data build` downloads them (HF_ENDPOINT, default huggingface.co) and writes
data/processed/processed.json and manifest.json. Both are committed, so the cluster needs no dataset download; the
`data/<task>` task only checks the file against the manifest, builds the pool and checks that no pool problem
appears in an evaluation set (normalized text; such problems are dropped from the pool and counted) and that the
committed near-duplicate list (NEAR_DUP below) matches a fresh computation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import urllib.request

from .util import draw, read_json, sha256_file, sha256_json, now, write_json

HF_DEFAULT = "https://huggingface.co"
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus")
SOURCES = {
    "gsm8k": {"repo": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866", "license": "MIT",
              "files": {"main/train-00000-of-00001.parquet": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
                        "main/test-00000-of-00001.parquet": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"}},
    "math": {"repo": "EleutherAI/hendrycks_math", "revision": "21a5633873b6a120296cce3e2df9d5550074f4a3", "license": "MIT",
             "files": {
                 "algebra/train-00000-of-00001.parquet": "73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f",
                 "counting_and_probability/train-00000-of-00001.parquet": "d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31",
                 "geometry/train-00000-of-00001.parquet": "9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f",
                 "intermediate_algebra/train-00000-of-00001.parquet": None,
                 "number_theory/train-00000-of-00001.parquet": "81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4",
                 "prealgebra/train-00000-of-00001.parquet": "765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc",
                 "precalculus/train-00000-of-00001.parquet": None}},
    "math500": {"repo": "HuggingFaceH4/MATH-500", "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
                "license": "MIT", "files": {"test.jsonl": None}},
}
CALC_RE = re.compile(r"<<[^<>]*>>")
# Judge calibration set (design v0.2.0): the multi-approach MATH problems released with arXiv 2606.29985 (Lee et al.,
# EMNLP 2026), held-out split data/eval.jsonl of github.com/helmsman12/LLM_reasoning_diversity (MIT), pinned commit.
# Each problem lists 3-4 solution approaches (name, core idea, plan) and the number of genuinely distinct ones among
# them as decided by the authors' human-calibrated GPT-5.2 judge. GitHub is not reachable from the cluster, so the
# trimmed file is committed (data/calibration/approaches.json) like processed.json.
CALIBRATION = {"repo": "helmsman12/LLM_reasoning_diversity", "revision": "9057288fb5c4c894a6c46a0c85de1cdc2656a5e9",
               "file": "data/eval.jsonl", "sha256": "9e299df5c5da1f1582621b653147a50f3c3ed8d81ea7f758835c638d1ea75e01",
               "license": "MIT", "paper": "arXiv 2606.29985"}


# ---------------------------------------------------------------- download and parse (data build only)
def source_url(source, filename):
    spec = SOURCES[source]
    endpoint = os.environ.get("HF_ENDPOINT", HF_DEFAULT).rstrip("/")
    return f"{endpoint}/datasets/{spec['repo']}/resolve/{spec['revision']}/{filename}"


def fetch(source, filename, cache):
    """Download one pinned file into cache/<source>/<revision[:12]>/<filename>; check its sha256 when pinned."""
    spec = SOURCES[source]
    path = Path(cache) / source / spec["revision"][:12] / filename
    expected = spec["files"][filename]
    if path.exists() and (expected is None or sha256_file(path) == expected):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = source_url(source, filename)
    tmp = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "sdrl-data/0.1"})
    with urllib.request.urlopen(request, timeout=600) as response, open(tmp, "wb") as handle:
        while block := response.read(1 << 20):
            handle.write(block)
    digest = sha256_file(tmp)
    if expected is not None and digest != expected:
        tmp.unlink()
        raise ValueError(f"{url}: sha256 {digest} differs from the pinned {expected}")
    os.replace(tmp, path)
    return path


def read_parquet(path):
    import pyarrow.parquet as pq  # only `data build` needs pyarrow
    return pq.read_table(path).to_pylist()


def gsm8k_item(row, split, index):
    from .scoring import canonical_number, parse_gold
    solution = CALC_RE.sub("", row["answer"]).strip()
    gold = canonical_number(parse_gold(row["answer"].rsplit("####", 1)[1].strip()))
    return {"id": f"gsm8k:{split}:{index}", "question": row["question"].strip(), "gold": gold, "solution": solution}


def math_item(row, subject, index):
    """None when the solution has no \\boxed{} (no gold)."""
    from .scoring import last_boxed
    gold = last_boxed(row["solution"])
    if gold is None or not gold.strip():
        return None
    level = str(row.get("level") or "")
    match = re.search(r"(\d)", level)
    return {"id": f"math:{subject}:train:{index}", "question": row["problem"].strip(), "gold": gold.strip(),
            "solution": row["solution"].strip(), "level": int(match.group(1)) if match else None, "subject": subject}


def math500_item(row, index):
    level = row.get("level")
    return {"id": f"math500:{index}", "question": row["problem"].strip(), "gold": str(row["answer"]).strip(),
            "level": int(level) if str(level).isdigit() else None, "subject": row.get("subject"),
            "unique_id": row.get("unique_id"), "solution": str(row.get("solution") or "").strip()}


def build(out_dir, cache):
    """Write processed.json + manifest.json from the pinned sources."""
    files = {source: {name: fetch(source, name, cache) for name in spec["files"]} for source, spec in SOURCES.items()}
    train_g = read_parquet(files["gsm8k"]["main/train-00000-of-00001.parquet"])
    test_g = read_parquet(files["gsm8k"]["main/test-00000-of-00001.parquet"])
    math_rows, dropped = [], 0
    for subject in MATH_SUBJECTS:
        for k, row in enumerate(read_parquet(files["math"][f"{subject}/train-00000-of-00001.parquet"])):
            item = math_item(row, subject, k)
            if item is None:
                dropped += 1
            else:
                math_rows.append(item)
    with open(files["math500"]["test.jsonl"]) as handle:
        m500 = [math500_item(json.loads(line), k) for k, line in enumerate(handle) if line.strip()]
    processed = {"train": {"gsm8k": [gsm8k_item(r, "train", k) for k, r in enumerate(train_g)], "math": math_rows},
                 "eval": {"gsm8k": [gsm8k_item(r, "test", i) for i, r in enumerate(test_g)], "math500": m500}}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "processed.json"
    path.write_text(json.dumps(processed, ensure_ascii=False, indent=0) + "\n")
    manifest = {"built": now(), "processed_sha256": sha256_file(path),
                "sources": {s: {"repo": v["repo"], "revision": v["revision"], "license": v["license"],
                                "files": {n: sha256_file(files[s][n]) for n in v["files"]}}
                            for s, v in SOURCES.items()},
                "counts": {"train": {k: len(v) for k, v in processed["train"].items()},
                           "eval": {k: len(v) for k, v in processed["eval"].items()},
                           "math_train_without_boxed_dropped": dropped}}
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def build_calibration(out_dir, cache):
    """data/calibration/approaches.json from the pinned release (problems with a recorded approach count only)."""
    c = CALIBRATION
    path = Path(cache) / "calibration" / c["revision"][:12] / "eval.jsonl"
    if not (path.exists() and sha256_file(path) == c["sha256"]):
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{c['repo']}/{c['revision']}/{c['file']}"
        request = urllib.request.Request(url, headers={"User-Agent": "sdrl-data/0.1"})
        with urllib.request.urlopen(request, timeout=600) as response:
            path.write_bytes(response.read())
        if sha256_file(path) != c["sha256"]:
            raise ValueError(f"{url}: sha256 differs from the pinned {c['sha256']}")
    items = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("num_unique_approaches") is None:
            continue
        approaches = [{"name": a.get("name", ""), "core_idea": a.get("core_idea", ""), "plan": list(a.get("plan") or [])}
                      for a in (row.get("response") or {}).get("approaches", [])]
        items.append({"id": f"calib:{row['index']}", "problem": row["problem"], "answer": row.get("answer"),
                      "approaches": approaches, "distinct": int(row["num_unique_approaches"])})
    out = Path(out_dir) / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "approaches.json", {"source": c, "built": now(), "items": items})
    return len(items)


def approach_text(a):
    """One approach of the calibration set as the judge sees it (in place of a solution)."""
    return f"{a['name']}: {a['core_idea']}\n" + "\n".join(f"{k + 1}. {step}" for k, step in enumerate(a["plan"]))


# ---------------------------------------------------------------- pools and evaluation sets
def normalize(text):
    return " ".join(re.sub(r"[^\w]+", " ", str(text).lower()).split())


# Near-duplicate check (added before any run, 2026-12-03; the exact check above missed reworded copies such as
# MATH algebra train 1509 = MATH-500 237). A training problem is a near-duplicate of an evaluation problem when the
# normalized questions have character 5-gram Jaccard similarity >= 0.5 or share a normalized word 13-gram, AND the
# two gold answers are equal (scoring.answer_equal either way). Template siblings with other numbers and another
# answer are not counted (they do not leak the evaluation answer). The list is computed by
# `python -m sdrl data near-duplicates` into data/processed/near_duplicates.json (committed; counts in the manifest),
# the pool drops the listed training problems, and the data/<task> task recomputes the list and fails on a mismatch.
NEAR_DUP = {"char_ngram": 5, "jaccard": 0.5, "word_ngram": 13, "same_gold": True}


def _char_grams(text, n):
    s = normalize(text)
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def _word_grams(text, n):
    w = normalize(text).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def near_duplicates(processed, rule=None):
    """{"rule", "counts", "pairs"}: every (training problem, evaluation problem) pair that meets the similarity part of
    the rule, with its Jaccard, shared-13-gram flag and gold equality; "dropped" = training ids of pairs with equal
    gold. Counts per training source: problems sharing a 13-gram with an evaluation question, problems with Jaccard
    >= the threshold, and problems dropped."""
    from collections import Counter, defaultdict
    from .scoring import answer_equal
    rule = dict(NEAR_DUP, **(rule or {}))
    n, thr, w = rule["char_ngram"], rule["jaccard"], rule["word_ngram"]
    ev = [(name, r) for name, rows in processed["eval"].items() for r in rows]
    ev_grams = [_char_grams(r["question"], n) for _, r in ev]
    inverted, words = defaultdict(list), defaultdict(set)
    for k, (_, r) in enumerate(ev):
        for g in ev_grams[k]:
            inverted[g].append(k)
        for g in _word_grams(r["question"], w):
            words[g].add(k)
    pairs, counts = [], {}
    for source, rows in processed["train"].items():
        c13, cj, dropped = set(), set(), set()
        for r in rows:
            grams = _char_grams(r["question"], n)
            shared = Counter()
            for g in grams:
                for k in inverted.get(g, ()):
                    shared[k] += 1
            jac = {k: v / (len(grams) + len(ev_grams[k]) - v) for k, v in shared.items()}
            by_words = set()
            for g in _word_grams(r["question"], w):
                by_words |= words.get(g, set())
            hits = {k for k, v in jac.items() if v >= thr} | by_words
            for k in sorted(hits):
                e = ev[k][1]
                same = bool(answer_equal(e["gold"], r["gold"]) or answer_equal(r["gold"], e["gold"]))
                pairs.append({"train": r["id"], "eval": e["id"], "jaccard": round(jac.get(k, 0.), 4),
                              "shared_word_ngram": k in by_words, "same_gold": same})
                (c13 if k in by_words else set()).add(r["id"])
                if jac.get(k, 0.) >= thr:
                    cj.add(r["id"])
                if same:
                    dropped.add(r["id"])
        counts[source] = {"training_problems": len(rows), f"share_word_{w}gram": len(c13),
                          f"char_{n}gram_jaccard_ge_{thr}": len(cj), "dropped_same_gold": len(dropped)}
    return {"rule": rule, "counts": counts, "pairs": pairs,
            "dropped": sorted({p["train"] for p in pairs if p["same_gold"]})}


def write_near_duplicates(out_dir):
    """data/processed/near_duplicates.json from processed.json, and its counts and sha256 in manifest.json."""
    out_dir = Path(out_dir)
    record = near_duplicates(read_json(out_dir / "processed.json"))
    record["built"] = now()
    write_json(out_dir / "near_duplicates.json", record)
    manifest = read_json(out_dir / "manifest.json")
    manifest["near_duplicates"] = {"file": "near_duplicates.json", "sha256": sha256_file(out_dir / "near_duplicates.json"),
                                   "rule": record["rule"], "counts": record["counts"], "dropped": record["dropped"]}
    write_json(out_dir / "manifest.json", manifest)
    return record


class Dataset:
    def __init__(self, processed, *, cfg, near_dups=None):
        self.processed = processed
        self.cfg = cfg
        self.near_dups = near_dups      # data/processed/near_duplicates.json (None: no near-duplicate list)
        self.items = {}
        self.knights = None
        for rows in processed["train"].values():
            for r in rows:
                self.items[r["id"]] = r
        for name, rows in processed["eval"].items():
            for r in rows:
                self.items[f"eval:{name}:{r['id']}"] = r

    @classmethod
    def load(cls, path, *, cfg):
        near = Path(path).with_name("near_duplicates.json")
        return cls(read_json(path), cfg=cfg, near_dups=read_json(near) if near.exists() else None)

    def rows(self, part, name):
        """Rows of a source. knights (sft-diffusion-v1.4) is a file of its own, read when first asked for: processed.json
        and the checks of data/<task> stay as they are."""
        if name == "knights" and name not in self.processed[part]:
            if self.knights is None:
                from . import knights
                self.knights = knights.load()
                self.items.update({r["id"]: r for r in self.knights["train"]})
                self.items.update({f"eval:knights:{r['id']}": r for r in self.knights["test"]})
            return self.knights["train" if part == "train" else "test"]
        return self.processed[part][name]

    def eval_set(self, name, limit=None):
        rows = self.rows("eval", name)
        return rows[:limit] if limit else rows

    def eval_questions(self):
        return {normalize(r["question"]) for rows in self.processed["eval"].values() for r in rows}

    def pool(self, task):
        """Training pool of a task: (ids in a fixed order, record). The pool is drawn from the config alone, so the
        queue can count shards before the data task has run."""
        spec = self.cfg["tasks"][task]
        rows = self.rows("train", spec["source"])
        if spec.get("levels"):
            rows = [r for r in rows if r.get("level") in set(spec["levels"])]
        evals = self.eval_questions()
        overlap = sorted(r["id"] for r in rows if normalize(r["question"]) in evals)
        listed = set((self.near_dups or {}).get("dropped", ()))
        near = sorted(r["id"] for r in rows if r["id"] in listed and r["id"] not in set(overlap))
        ids = [r["id"] for r in rows if r["id"] not in set(overlap) and r["id"] not in set(near)]
        size = spec.get("pool_size")
        if size and size < len(ids):
            ids = draw(ids, size, spec.get("pool_seed", 20261202), "pool", task)
        return ids, {"source": spec["source"], "levels": spec.get("levels"), "candidates": len(rows),
                     "dropped_overlap": overlap, "dropped_near_duplicate": near,
                     "near_duplicate_list": self.near_dups is not None, "size": len(ids), "ids_sha256": sha256_json(ids)}

    def problem(self, pid):
        if pid not in self.items and str(pid).startswith("knights:"):
            self.rows("train", "knights")
        return self.items[pid]
