"""Shared helpers: deterministic seeds and draws, hashing, atomic JSON files (from opdgrid.util)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
import time


def stable_seed(*parts):
    """The first 8 hex digits of sha256(":".join(parts)) (same rule as opdgrid)."""
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def draw(names, size, seed, *tags, label="sdrl"):
    """Seeded draw without replacement from the sorted names."""
    left = sorted(names)
    if size > len(left):
        raise ValueError(f"{tags}: asked for {size}, only {len(left)}")
    return sorted(random.Random(stable_seed(seed, label, *tags)).sample(left, size))


def shuffled(names, seed, *tags, label="sdrl"):
    left = list(names)
    random.Random(stable_seed(seed, label + "-order", *tags)).shuffle(left)
    return left


def model_size(name):
    """Parameter count in billions from a model name ("Qwen/Qwen2.5-1.5B" -> 1.5, ".../Dream-v0-Instruct-7B" -> 7)."""
    match = re.search(r"-(\d+(?:\.\d+)?)B(?:-|$)", str(name).split("/")[-1])
    if not match:
        raise ValueError(f"no size in model name {name}")
    return float(match.group(1))


def tag(model):
    """Short directory tag: "Qwen/Qwen2.5-1.5B" -> "qwen2.5-1.5b", "Qwen/Qwen3-1.7B-Base" -> "qwen3-1.7b-base"."""
    return str(model).rstrip("/").split("/")[-1].lower()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_json(value):
    return sha256_bytes(canonical_json(value).encode())


def write_json(path, value):
    """Atomic write (tmp file + rename) so an interrupted task never leaves a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False, sort_keys=False) + "\n")
    os.replace(tmp, path)
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None
