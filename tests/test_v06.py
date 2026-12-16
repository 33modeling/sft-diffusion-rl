"""sft-diffusion-v0.6 (src/sdrl/v06.py): the queue additions and their isolation, the two selection rules, the
mixtures, the stored-data readers on planted samples, and the registration. The end-to-end run on tiny CPU models is
tests/test_e2e_tiny.py::test_v06_diversity_contrasts."""
from itertools import combinations
from pathlib import Path
import random

import pytest

from test_v05 import ctx  # noqa: F401  (the registered configuration)

ROOT = Path(__file__).resolve().parents[1]


def test_queue_v06_isolated_counts_and_hours(ctx):  # noqa: F811
    from sdrl.grid import Context, build_queue
    q = build_queue(ctx)
    off = Context({**ctx.cfg, "v06": {**ctx.cfg["v06"], "enabled": False}}, root=ROOT)
    off.runs = ctx.runs
    base = build_queue(off)
    v06 = [t for t in q if t["id"].startswith("v06/")]
    assert [t for t in q if not t["id"].startswith("v06/")] == base            # nothing else changes
    first = q.index(v06[0])
    assert q[first:first + len(v06)] == v06 and q[first + len(v06)]["id"].startswith("v04/") and first == 3150
    ids = {t["id"] for t in q}
    assert len(ids) == len(q) and all(d in ids for t in v06 for d in t["deps"])
    assert not any(t["kind"].endswith(("generate", "gen")) for t in v06)        # no new generation
    judges = [t for t in v06 if t["kind"] == "v06_judge"]
    assert len(judges) == 15 and sum(t["params"]["problems"] for t in judges) == 7479
    runs = [t for t in v06 if t["kind"] == "grpo"]
    assert len(runs) == 4 * 8 and {t["params"]["study"] for t in runs} == {"primary-diversity"}
    assert {t["params"]["seed"] for t in runs} == set(ctx.cfg["studies"][0]["seeds"])
    for cond, ref, name in (("B_HI", "B_HI", "contrast"), ("B_LO", "B_HI", "contrast"),
                            ("M_D", "M_D", "supplement"), ("M_A", "M_D", "supplement")):
        s = next(t for t in v06 if t["id"] == f"v06/sft/qwen2.5-1.5b/math/{cond}/s11")
        assert s["params"]["match"] == ref and s["params"]["k"] == 4
        assert s["params"]["select"] == f"v06/select/{name}/math/g1" and s["params"]["select"] in s["deps"]
    assert sum(t["kind"] == "track" for t in v06) == 32
    hours = {b: sum(t["hours"] * t["gpus"] for t in v06 if t["block"] == b) for b in ("v06-select", "v06-students")}
    print(hours)
    assert abs(hours["v06-select"] - 8.57) < 0.05 and abs(hours["v06-students"] - 127.7) < 0.3, hours


def test_wide_and_narrow_reach_the_extremes():
    from sdrl.v06 import covered, narrow, wide
    assert wide([[0, 1, 2, 5], [3], [4, 6]], 4) == [0, 3, 4, 1] and narrow([[0, 1, 2, 5], [3], [4, 6]], 4) == [0, 1, 2, 5]
    assert wide([[3, 4], [0, 1], [2]], 2) == [0, 2] and narrow([[3, 4], [0, 1], [2]], 4) == [0, 1, 3, 4]
    with pytest.raises(ValueError):
        wide([[0], [1]], 3)
    rng = random.Random(5)
    for _ in range(200):
        n = rng.randint(4, 8)
        groups = {}
        for i in range(n):
            groups.setdefault(rng.randint(0, 3), []).append(i)
        groups = list(groups.values())
        reach = [covered(groups, c) for c in combinations(range(n), 4)]
        w, m = wide(groups, 4), narrow(groups, 4)
        assert len(set(w)) == len(set(m)) == 4
        assert covered(groups, w) == max(reach) == min(4, len(groups)) and covered(groups, m) == min(reach)


def test_complete_passes_over_repeats():
    from sdrl.v06 import complete
    assert complete(["a", "b"], ["B ", "c", "d", "e"], 2) == (["a", "b", "c", "d"], 0)
    assert complete(["a"], ["A"], 1) == (["a", "A"], 1)
    with pytest.raises(ValueError):
        complete(["a"], [], 1)


def test_gain_of_rl_is_after_minus_before():
    from sdrl.v06 import gain_test, gains
    values = {}
    for s in (1, 2, 3):
        for cond, before, after in (("B_HI", 0.20, 0.30 + 0.01 * s), ("B_LO", 0.20, 0.25)):
            values[("x", "sft", cond, s)] = {"pass@1": before}
            values[("x", "grpo", cond, s)] = {"pass@1": after}
    g = gains(values, "x", [1, 2, 3], ("B_HI", "B_LO", "M_D"))
    assert set(g) == {"B_HI", "B_LO"} and abs(g["B_HI"][2] - 12) < 1e-6 and abs(g["B_LO"][1] - 5) < 1e-6
    t = gain_test(g, "B_HI", "B_LO", [1, 2, 3], 0.05)
    assert abs(t["mean"] - 7) < 1e-6 and t["p"] is not None
    assert gain_test(g, "B_HI", "B_LO", [1, 2, 3, 4], 0.05)["status"] == "incomplete"


def test_prereg_v06_registered():
    from sdrl.util import read_json, sha256_file
    pre = read_json(ROOT / "configs" / "prereg.json")
    v = pre["v06"]
    assert v["registered_before_any_v06_run"] is True and set(v["hypotheses"]) == {"H16", "H17"}
    for path, digest in {**v["files_sha256"], **pre["v05"]["files_sha256"], **pre["v04"]["files_sha256"],
                         **pre["config_sha256"]}.items():
        assert sha256_file(ROOT / path) == digest, path


def test_names_in_ascii_and_status_rows():
    from sdrl import status
    assert (ROOT / "src" / "sdrl" / "v06.py").read_text().isascii()
    assert status._study("v06-students") == "v0.6"
    m = status.EXP_RE.match("v06/grpo/qwen2.5-1.5b/math/B_HI/s11/eval")
    assert m and m.group(1) == "v06" and m.group(4) == "B_HI"
