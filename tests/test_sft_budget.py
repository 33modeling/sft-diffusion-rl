"""SFT data per condition and the token/update matching: A same epochs as B (fewer updates), C, C', D and E the update
count of B with tokens equal up to the last example of each update, D = references plus k reference copies on the
intersection, B/C/C' exactly k generated solutions per intersection problem from their source, A and E references."""
import pytest

from sdrl.grid import condition_examples, pack


def problems(n=10):
    return [{"id": f"p{i}", "solution": "r" * (10 + i)} for i in range(n)]


def selected(k=2):
    inter = ["p1", "p3", "p5"]
    return {"intersection": inter,
            "selected": {p: {"diffusion": [f"d{p}-{j}" * 3 for j in range(k)], "ar": [f"a{p}-{j}" * 5 for j in range(k)],
                             "ar-div": [f"x{p}-{j}" * 4 for j in range(k)]} for p in inter}}


def test_condition_examples():
    pool, sel = problems(), selected()
    a = condition_examples("A", pool, None, 2)
    b = condition_examples("B", pool, sel, 2)
    c = condition_examples("C", pool, sel, 2)
    d = condition_examples("D", pool, sel, 2)
    cp = condition_examples("Cp", pool, sel, 2)
    e = condition_examples("E", pool, sel, 2)
    assert len(a) == len(e) == 10 and len(b) == len(c) == len(d) == len(cp) == 16 and a == e
    assert {s for _, s, _ in b[10:]} == {"diffusion"} and {s for _, s, _ in c[10:]} == {"ar"}
    assert {s for _, s, _ in cp[10:]} == {"ar-div"}
    assert [p for p, _, _ in d[10:]] == ["p1", "p1", "p3", "p3", "p5", "p5"]
    assert all(t == next(x["solution"] for x in pool if x["id"] == p) for p, _, t in d[10:])
    bad = {"intersection": ["p1"], "selected": {"p1": {"diffusion": ["x"], "ar": ["y"], "ar-div": ["z"]}}}
    with pytest.raises(ValueError):
        condition_examples("B", pool, bad, 2)


def test_token_and_update_matching():
    tokens = {"B": [30, 12, 50, 8, 41, 22, 19, 33], "C": [60, 70, 15, 44, 52, 38, 61, 20], "D": [10, 11, 12, 13] * 2}
    per = 64
    b = pack(tokens["B"], seed=3, tokens_per_update=per, epochs=2, tag_="B")
    a = pack(tokens["B"][:4], seed=3, tokens_per_update=per, epochs=2, tag_="A")
    assert len(a) < len(b)
    total_b = sum(tokens["B"][i] for s in b for i in s)
    assert total_b == 2 * sum(tokens["B"])            # two whole epochs
    for cond in ("C", "D"):     # (C', E use the same update matching)
        steps = pack(tokens[cond], seed=3, tokens_per_update=per, updates=len(b), tag_=cond)
        assert len(steps) == len(b)
        total = sum(tokens[cond][i] for s in steps for i in s)
        # every full update holds >= per tokens and exceeds it by less than its last example
        assert all(per <= sum(tokens[cond][i] for i in s) < per + max(tokens[cond]) for s in steps)
        assert abs(total - total_b) <= len(b) * max(max(tokens["B"]), max(tokens[cond]))
    assert pack(tokens["B"], seed=3, tokens_per_update=per, epochs=2, tag_="B") == b    # deterministic
    assert pack(tokens["B"], seed=4, tokens_per_update=per, epochs=2, tag_="B") != b    # seed sets the order
