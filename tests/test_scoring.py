"""Answer rule edge cases (unit tails, 2026-12-03 fix): a number followed by a variable, the imaginary unit, Euler's e
or a second answer joined by "and" / "or" is not that number; a unit word after it (\\text{}, \\mbox{}, \\mathrm{},
or a plain unit word) still is. The reference solutions of MATH train, GSM8K train, MATH-500 and GSM8K test score as
correct against their own gold answers (checked over every item)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

WRONG = [(r"\boxed{2i}", "2"), (r"\boxed{2 i}", "2"), (r"\boxed{2n}", "2"), (r"\boxed{5x}", "5"), (r"\boxed{5e}", "5"),
         (r"\boxed{2\mathrm{i}}", "2"), (r"\boxed{5 \text{ and } 6}", "5"), (r"\boxed{5 \text{and} 6}", "5"),
         (r"\boxed{5 \text{ or } 6}", "5"), (r"\boxed{2 \pi}", "2"), (r"\boxed{2\sqrt{3}}", "2"), ("#### 5 and 6", "5"),
         ("#### 7 m", "7"), (r"\boxed{3xy}", "3")]
RIGHT = [(r"\boxed{5\text{ cm}}", "5"), (r"\boxed{5 \text{ cm}^2}", "5"), (r"\boxed{5\mbox{ cm}}", "5"),
         (r"\boxed{5 \mathrm{cm}}", "5"), (r"\boxed{10\text{ inches}}", "10"), ("#### 18 dollars", "18"),
         ("#### 18 apples", "18"), ("#### 18 cm", "18"), (r"\boxed{90^\circ}", "90"), (r"\boxed{\$18}", "18"),
         ("#### 1,000", "1000"), (r"\boxed{\frac{1}{2}}", "0.5"), (r"\boxed{2i}", "2i"), (r"\boxed{5 \text{ and } 6}", r"5 \text{ and } 6")]


@pytest.mark.parametrize("text,gold", WRONG)
def test_unit_tail_false_positives_rejected(text, gold):
    from sdrl.scoring import score
    assert score(text, gold)["correct"] == 0


@pytest.mark.parametrize("text,gold", RIGHT)
def test_units_still_accepted(text, gold):
    from sdrl.scoring import score
    assert score(text, gold)["correct"] == 1


def test_references_score_against_their_gold():
    from sdrl.scoring import score, verified
    from sdrl.util import read_json
    d = read_json(ROOT / "data" / "processed" / "processed.json")
    counts = {}
    for split, name, task in (("train", "math", "math"), ("train", "gsm8k", "gsm8k"), ("eval", "math500", "math"),
                              ("eval", "gsm8k", "gsm8k")):
        rows = [r for r in d[split][name] if r.get("solution")]
        bad = [r["id"] for r in rows if not score(r["solution"], r["gold"])["correct"]]
        unverified = [r["id"] for r in rows if not verified(r["solution"], r["gold"], task)]
        counts[name + ":" + split] = len(rows)
        assert bad == [] and unverified == [], (split, name, bad[:5], unverified[:5])
    assert counts == {"math:train": 7498, "gsm8k:train": 7473, "math500:eval": 500, "gsm8k:eval": 1319}
