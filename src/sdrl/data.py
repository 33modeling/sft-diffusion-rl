"""Data: pinned sources, the processed file (committed), training pools and evaluation sets.

Sources (pinned Hub commits; every file checked against its sha256):
  gsm8k     openai/gsm8k main/{train,test}. Reference solution = the "answer" field with the calculator annotations
            <<...>> removed (it ends with "#### <number>"); gold = the number after "####".
  math      EleutherAI/hendrycks_math, train split of all seven subjects; levels 1-3 form the training pool.
            Reference solution = the "solution" field (it ends in \\boxed{...}); gold = the last \\boxed{} content.
  math500   HuggingFaceH4/MATH-500 test.jsonl (500 problems of the MATH test split); gold = "answer".
Evaluation items keep their reference solution (GSM8K test "answer" without calculator annotations, MATH-500
"solution"); it is never shown to a model and is used only for the held-out loss (exploratory, design v0.2.0).

`python -m sdrl data build` downloads them (HF_ENDPOINT, default huggingface.co) and writes
data/processed/processed.json and manifest.json. Both are committed, so the cluster needs no dataset download; the
`data/<task>` task only checks the file against the manifest, builds the pool and checks that no pool problem
appears in an evaluation set (normalized text; such problems are dropped from the pool and counted).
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


class Dataset:
    def __init__(self, processed, *, cfg):
        self.processed = processed
        self.cfg = cfg
        self.items = {}
        for rows in processed["train"].values():
            for r in rows:
                self.items[r["id"]] = r
        for name, rows in processed["eval"].items():
            for r in rows:
                self.items[f"eval:{name}:{r['id']}"] = r

    @classmethod
    def load(cls, path, *, cfg):
        return cls(read_json(path), cfg=cfg)

    def eval_set(self, name, limit=None):
        rows = self.processed["eval"][name]
        return rows[:limit] if limit else rows

    def eval_questions(self):
        return {normalize(r["question"]) for rows in self.processed["eval"].values() for r in rows}

    def pool(self, task):
        """Training pool of a task: (ids in a fixed order, record). The pool is drawn from the config alone, so the
        queue can count shards before the data task has run."""
        spec = self.cfg["tasks"][task]
        rows = self.processed["train"][spec["source"]]
        if spec.get("levels"):
            rows = [r for r in rows if r.get("level") in set(spec["levels"])]
        evals = self.eval_questions()
        overlap = sorted(r["id"] for r in rows if normalize(r["question"]) in evals)
        ids = [r["id"] for r in rows if r["id"] not in set(overlap)]
        size = spec.get("pool_size")
        if size and size < len(ids):
            ids = draw(ids, size, spec.get("pool_seed", 20261202), "pool", task)
        return ids, {"source": spec["source"], "levels": spec.get("levels"), "candidates": len(rows),
                     "dropped_overlap": overlap, "size": len(ids), "ids_sha256": sha256_json(ids)}

    def problem(self, pid):
        return self.items[pid]
