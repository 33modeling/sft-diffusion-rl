"""Verification filter, intersection and greedy diversity selection; the H3 measures (equation sets, embedding
distance) and the answer rule."""
from sdrl import diversity
from sdrl.measure import select
from sdrl.scoring import score, verified

REF = "He has 3 + 4 = 7.\n#### 7"


def rows(g, texts, pid="p1", finished=True):
    return [{"pid": pid, "j": j, "text": t, "finished": finished, "correct": score(t, "7")["correct"],
             "verified": int(verified(t, "7", "gsm8k", finished=finished))} for j, t in enumerate(texts)]


def test_verification_rule():
    assert verified("3 + 4 = 7\n#### 7", "7", "gsm8k")
    assert not verified("3 + 4 = 7\n#### 7", "7", "gsm8k", finished=False)       # truncated
    assert not verified("so \\boxed{7}", "7", "gsm8k")                           # not the task's format
    assert verified("so \\boxed{7}", "7", "math") and not verified("#### 8", "7", "gsm8k")
    assert score("#### 2\\sqrt{3}", "2")["correct"] == 0 and score("#### $1,000 dollars", "1000")["correct"] == 1


def test_intersection_and_greedy_selection():
    problem = {"id": "p1", "solution": REF}
    other = {"id": "p2", "solution": REF}
    diff = ["He has 3 + 4 = 7.\n#### 7",                       # equal to the reference: removed
            "Tom starts with 3 and gets 4 more, so 7.\n#### 7",
            "Tom starts with 3 and gets 4 more, so 7 !\n#### 7",   # near copy of the previous one
            "Count: four plus three equals seven.\n#### 7",
            "wrong\n#### 8"]
    ar = ["Three plus four is seven.\n#### 7", "Adding gives 7.\n#### 7", "#### 7"]
    sel, stats, inter = select([problem, other], {"diffusion": rows("d", diff) + rows("d", ar[:1], "p2"),
                                                  "ar": rows("a", ar) + rows("a", ar, "p2")}, k=2)
    assert inter == ["p1"]                                     # p2: the diffusion generator has only 1 verified
    chosen = sel["p1"]["diffusion"]
    assert len(chosen) == 2 and REF not in chosen and diff[4] not in chosen
    assert diff[3] in chosen                                    # farthest from the reference first
    assert not (diff[1] in chosen and diff[2] in chosen)        # the near copy is not chosen with its original
    assert stats["diffusion"]["problems_with_k"] == 1 and stats["ar"]["problems_with_k"] == 2
    assert stats["diffusion"]["sample_accuracy"] == 5 / 6


def test_greedy_is_max_min_and_deterministic():
    texts = ["a b c d e f", "a b c d e g", "x y z u v w", "a b c x y z"]
    chosen, gaps = diversity.greedy_select(texts, ["a b c d e f"], 3)
    assert chosen[0] == 2 and gaps == sorted(gaps, reverse=True)
    assert diversity.greedy_select(texts, ["a b c d e f"], 3) == (chosen, gaps)


def test_equation_sets_normalize_numbers_and_operand_order():
    e = diversity.equations
    assert e("3 * 4 = 12") == e("4 × 3 = 12") == e("4 x 3 = 12.0")
    assert e("5 + 7 = 12") == e("7+5=12") and e("12 - 5 = 7") != e("5 - 12 = 7")
    assert e("$\\frac{6}{2} = 3$") == e("6/2 = 3") and e("1,000 - 5 = 995") == e("1000-5=995")
    a = "Tom has 3 + 4 = 7.\n#### 7"
    b = "4 + 3 = 7 apples.\n#### 7"
    c = "He doubles: 2 * 3 = 6, then 6 + 1 = 7.\n#### 7"
    assert diversity.distinct_equation_sets([a, b, c]) == 2


def test_embedding_distance_and_problem_record(tiny):
    emb = diversity.Embedder(tiny["embedder"])
    v = emb.encode(["one two", "one two", "a totally different sentence"])
    assert abs(float(v[0] @ v[1]) - 1) < 1e-5 and diversity.mean_cosine_distance(v[:2]) < 1e-5
    assert diversity.mean_cosine_distance(v) > 0 and diversity.mean_cosine_distance(v[:1]) is None
    rec = diversity.problem_diversity(["3+4=7 #### 7", "4+3=7 #### 7"], embeddings=v[:2])
    assert rec["equation_sets"] == 1 and rec["correct"] == 2
    assert diversity.problem_diversity(["x"])["embedding_distance"] is None


def test_intersection_over_three_sources():
    problem = {"id": "p1", "solution": REF}
    other = {"id": "p2", "solution": REF}
    good = ["Three plus four is seven.\n#### 7", "Adding gives 7.\n#### 7", "Count up: 4, 5, 6, 7.\n#### 7"]
    rows_ = {"diffusion": rows("d", good) + rows("d", good, "p2"), "ar": rows("a", good) + rows("a", good, "p2"),
             "ar-div": rows("x", good) + rows("x", good[:1], "p2")}
    sel, stats, inter = select([problem, other], rows_, k=2)
    assert inter == ["p1"] and set(sel["p1"]) == {"diffusion", "ar", "ar-div"}     # ar-div has 1 on p2
    assert stats["ar-div"]["problems_with_k"] == 1 and stats["ar"]["problems_with_k"] == 2
