"""Knights-and-knaves puzzles of sft-diffusion-v1.4, made by this file (no download, no licence).

Every person is a knight (tells the truth) or a knave (lies) and says one sentence. A puzzle is kept when exactly one
assignment fits all sentences, checked by trying every assignment. The answer is one number: one digit per person in
the order of the question, 1 for a knight and 2 for a knave, so the MATH verifier grades it unchanged. Two puzzles that
differ only in the names or the order of the people count as one, so no test puzzle is a renamed training puzzle.

The reference solution is a written search: people are assigned in order, a branch ends at the first sentence that
does not fit, and the text stops at the assignment where everything fits. Puzzles whose text is longer than MAX_WORDS
are not used, so the reference fits the response length of the generators.

`python -m sdrl.knights` rewrites data/extra/knights.json; tests/test_v14.py checks that the committed file is its output."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import random

PATH = Path(__file__).resolve().parents[2] / "data" / "extra" / "knights.json"
SEED, PEOPLE, COUNTS, MAX_WORDS = 20270102, (4, 5), {"train": 1536, "test": 500}, 320
NAMES = ("Ava", "Ben", "Cora", "Dan", "Ella", "Finn", "Gina", "Hugo", "Iris", "Jack", "Kara", "Liam", "Mona", "Noah", "Opal", "Paul")
KINDS = ("knight", "knave", "same", "different", "either", "count")


def holds(s, world):
    """Truth of a sentence; world[i] is True for a knight."""
    kind, *a = s
    if kind == "knight":
        return world[a[0]]
    if kind == "knave":
        return not world[a[0]]
    if kind == "same":
        return world[a[0]] == world[a[1]]
    if kind == "different":
        return world[a[0]] != world[a[1]]
    if kind == "either":                       # first is a knave, or second is a knight, or both
        return (not world[a[0]]) or world[a[1]]
    if kind == "count":
        return sum(world) == a[0]
    raise ValueError(f"unknown sentence {s}")


def solutions(sentences):
    n = len(sentences)
    return [w for w in itertools.product((True, False), repeat=n) if all(holds(s, w) == w[i] for i, s in enumerate(sentences))]


def text(s, names):
    kind, *a = s
    if kind in ("knight", "knave"):
        return f"{names[a[0]]} is a {kind}."
    if kind == "same":
        return f"{names[a[0]]} and {names[a[1]]} are of the same kind."
    if kind == "different":
        return f"{names[a[0]]} and {names[a[1]]} are of different kinds."
    if kind == "either":
        return f"{names[a[0]]} is a knave or {names[a[1]]} is a knight, or both."
    return f"Exactly {a[0]} of us {'is a knight' if a[0] == 1 else 'are knights'}."


def sentence(rng, n, speaker):
    others = [i for i in range(n) if i != speaker]
    kind = KINDS[rng.randrange(len(KINDS))]
    if kind in ("knight", "knave"):
        return (kind, others[rng.randrange(len(others))])
    if kind == "count":
        return (kind, rng.randrange(n + 1))
    a = others.pop(rng.randrange(len(others)))
    return (kind, a, others[rng.randrange(len(others))])


def canonical(said):
    """The same value for two puzzles that differ only in the order or the names of the people."""
    best = None
    for p in itertools.permutations(range(len(said))):
        row = [None] * len(said)
        for i, (kind, *a) in enumerate(said):
            if kind != "count":
                a = [p[j] for j in a]
            row[p[i]] = (kind, *(sorted(a) if kind in ("same", "different") else a))
        best = tuple(row) if best is None or tuple(row) < best else best
    return best


def proof(said, names):
    """The written search described at the top."""
    n, kind = len(said), {True: "knight", False: "knave"}
    lines = ["Go through the people in order and stop a branch at the first sentence that does not fit."]

    def go(world):
        i = len(world)
        if i == n:
            lines.append(", ".join(f"{names[j]} {kind[world[j]]}" for j in range(n)) + ": every sentence fits.")
            return world
        for value in (True, False):
            new = world + (value,)
            for j, s in enumerate(said[:i + 1]):       # sentences whose speaker and people are all assigned by now
                last = n - 1 if s[0] == "count" else max((j, *s[1:]))
                if last == i and holds(s, new) != new[j]:
                    state = ", ".join(f"{names[k]} {kind[new[k]]}" for k in range(i + 1))
                    lines.append(f"{state}: {names[j]} is a {kind[new[j]]} but the sentence of {names[j]} is {'false' if new[j] else 'true'}. No.")
                    break
            else:
                found = go(new)
                if found:
                    return found
        return None
    world = go(())
    return "\n".join(lines) + "\nThe answer is $\\boxed{" + "".join("1" if w else "2" for w in world) + "}$."


def puzzle(rng, n):
    while True:
        said = tuple(sentence(rng, n, i) for i in range(n))
        found = solutions(said)
        if len(found) == 1:
            break
    left = list(NAMES)
    names = [left.pop(rng.randrange(len(left))) for _ in range(n)]
    listed = ", ".join(names[:-1]) + f" and {names[-1]}"
    question = (f"On an island every person is either a knight, who always tells the truth, or a knave, who always lies. You meet {n} people: {listed}.\n"
                + "\n".join(f"{names[i]} says: \"{text(s, names)}\"" for i, s in enumerate(said))
                + f"\nWho is a knight and who is a knave? Give the answer as one {n}-digit number without spaces, one digit per person in the order "
                + f"{', '.join(names)}: 1 for a knight, 2 for a knave.")
    return said, {"question": question, "gold": "".join("1" if k else "2" for k in found[0]), "solution": proof(said, names), "level": n}


def make(seed=SEED, people=PEOPLE, counts=COUNTS):
    """{"train": rows, "test": rows}: the same number of puzzles for each number of people, in a shuffled order."""
    rng, seen, out = random.Random(seed), set(), {}
    for split, total in counts.items():
        rows = []
        for n in people:
            have = 0
            while have < total // len(people):
                said, row = puzzle(rng, n)
                if len(row["solution"].split()) > MAX_WORDS:
                    continue
                key = canonical(said)
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
                    have += 1
        rng.shuffle(rows)
        out[split] = [{"id": f"knights:{split}:{k}", **r} for k, r in enumerate(rows)]
    return out


def dump(rows):
    return json.dumps(rows, ensure_ascii=True, indent=0) + "\n"


def load():
    return json.loads(PATH.read_text())


if __name__ == "__main__":
    PATH.write_text(dump(make()))
