"""sft-diffusion-v1.4 (src/sdrl/v14.py, src/sdrl/knights.py): the puzzle file, the queue additions, the gate both ways, the
whole block on the tiny models of test_v10.py, the report and the registration."""
import json
from pathlib import Path
import re

import pytest

import test_v10 as t10
from test_v10 import main, plant  # noqa: F401 - fixture and helper

ROOT = Path(__file__).resolve().parents[1]
GATE = {"gate": {"passed": True}, "measure": "judge"}


def mine(ctx):
    from sdrl.grid import build_queue
    ctx.__dict__.pop("_complete", None)
    return [t for t in build_queue(ctx) if t["id"].startswith("v14/")]


class Puzzler:
    """The tiny generator with answers to the puzzles: AR mode solves the even ones, the diffusion mode all of them."""

    def __init__(self, tokenizer, able):
        from fake_nemotron import FakeNemotron
        from sdrl import knights
        self.gold = {re.sub(r"\s", "", r["question"]): r for r in knights.load()["train"]}
        outer, self.seen = self, 0

        class Fake(FakeNemotron):
            def _text(self, mode, prompt, temperature, threshold=None):
                import torch
                plain = re.sub(r"\s", "", prompt)
                row = next((r for q, r in outer.gold.items() if q in plain), None)
                if row is None:
                    return super()._text(mode, prompt, temperature, threshold)
                outer.seen += 1
                word = ("So", "Then", "Thus", "Now", "Well", "Next")[int(torch.randint(0, 6, (1,)))]
                good = able and (mode == "diffusion" or int(row["id"].split(":")[-1]) % 2 == 0)
                return f"{word} it is.\n#### {row['gold'] if good else '7'}", "ok"
        self.model = Fake(tokenizer, "adds", True)


def world(tiny, root, able=True):
    from sdrl.nemotron import NemotronRuntime
    ctx = t10.world_ctx(tiny, root, "adds")
    ctx.cfg["v14"]["study"]["student"] = tiny["student"]
    t10.run_v10(ctx, only=lambda t: t["id"].startswith(("data/", "v10/check", "v10/pilot", "v10/calibration")))
    fake = Puzzler(tiny["tokenizer"], able)
    ctx._runtime.clear()
    ctx.nemotron_factory = lambda: NemotronRuntime("fake-nemotron", {"device": "cpu"}, task="gsm8k", model=fake.model, tokenizer=tiny["tokenizer"])
    ran = []
    from sdrl.grid import execute
    while True:
        todo = [t for t in mine(ctx) if not ctx.done(t) and all(ctx.complete(d) is not None for d in t["deps"])]
        if not todo:
            assert fake.seen
            return ctx, ran
        execute(ctx, todo[0])
        ran.append(todo[0]["id"])


@pytest.fixture(scope="module")
def done(tiny, tmp_path_factory):
    return world(tiny, tmp_path_factory.mktemp("v14"))


def test_puzzle_file():
    from sdrl import knights
    from sdrl.scoring import score, verified
    from sdrl.util import read_json, sha256_file
    rows = knights.load()
    assert knights.PATH.read_text() == knights.dump(knights.make())
    assert sha256_file(knights.PATH) == read_json(ROOT / "configs/v14.json")["v14"]["data_sha256"]
    assert {k: len(v) for k, v in rows.items()} == knights.COUNTS
    both = rows["train"] + rows["test"]
    assert len({r["id"] for r in both}) == len({r["question"] for r in both}) == len(both)
    for r in both:
        assert len(r["gold"]) == r["level"] and len(r["solution"].split()) <= knights.MAX_WORDS
        assert verified(r["solution"], r["gold"], "math") and not verified("\\boxed{" + r["gold"][::-1] + "3}", r["gold"], "math")
    assert score("The answer is \\boxed{12212}.", "12212")


def test_the_written_search_is_right():
    """Independent check: the gold is the only assignment under which the sentences, read from the question, fit."""
    import itertools
    from sdrl import knights
    rules = ((r"(\w+) is a knave or (\w+) is a knight, or both\.", lambda w, a, b: not w[a] or w[b]), (r"(\w+) is a (knight|knave)\.", lambda w, a, k: w[a] == (k == "knight")),
             (r"(\w+) and (\w+) are of the same kind\.", lambda w, a, b: w[a] == w[b]), (r"(\w+) and (\w+) are of different kinds\.", lambda w, a, b: w[a] != w[b]),
             (r"Exactly (\d) of us (?:is a knight|are knights)\.", lambda w, n: sum(w.values()) == int(n)))
    for r in knights.load()["test"]:
        said = re.findall(r'(\w+) says: "([^"]+)"', r["question"])
        names = re.search(r"in the order ([^:]+):", r["question"])[1].split(", ")
        assert names == [n for n, _ in said]

        def true(w, s):
            f, m = next((f, m) for p, f in rules if (m := re.fullmatch(p, s)))
            return f(w, *m.groups())
        fits = ["".join("1" if x else "2" for x in v) for v in itertools.product((True, False), repeat=len(names))
                if all(true(dict(zip(names, v)), s) == dict(zip(names, v))[n] for n, s in said)]
        assert fits == [r["gold"]]
        last = r["solution"].splitlines()[-2]
        assert last == ", ".join(f"{n} {'knight' if d == '1' else 'knave'}" for n, d in zip(names, r["gold"])) + ": every sentence fits."


def test_same_puzzle_with_other_people_counts_once():
    from sdrl.knights import canonical
    a = (("knight", 1), ("knave", 2), ("same", 0, 1))
    b = (("same", 2, 1), ("knight", 2), ("knave", 0))          # the people of a in the order 2, 0, 1
    assert canonical(a) == canonical(b) != canonical((("knave", 1), ("knave", 2), ("same", 0, 1)))


def test_queue_waits_for_both_gates_and_is_last(main):   # noqa: F811
    from sdrl.grid import Context, build_queue
    assert not mine(main)
    plant(main, "v10/pilot/decide", {**GATE, "gate": {"passed": False}})
    assert not mine(main)
    plant(main, "v10/pilot/decide", GATE)
    first = mine(main)
    assert [t["id"] for t in first][-1] == "v14/gate" and len(first) == 2 + 2 + 8 + 1
    plant(main, "v14/gate", {"passed": False})
    assert mine(main) == first
    plant(main, "v14/gate", {"passed": True})
    q, now = build_queue(main), mine(main)
    off = Context({**main.cfg, "v14": {**main.cfg["v14"], "enabled": False}}, root=ROOT)
    off.runs = main.runs
    assert q == build_queue(off) + now
    known = {t["id"] for t in q}
    assert len(known) == len(q) and all(d in known for t in now for d in t["deps"])
    assert sum(t["kind"] == "grpo" for t in now) == 40 and sum(t["kind"] == "v14_generate" for t in now) == 24 + 24 + 96
    hours = {b: round(sum(t["hours"] for t in now if t["block"] == b), 1) for b in ("v14-generate", "v14-students")}
    print("planned GPU-hours", hours, "gate", round(sum(t["hours"] for t in first), 1))


def test_whole_block(done):
    from sdrl.util import read_json
    ctx, ran = done
    todo = mine(ctx)
    assert all(ctx.done(t) for t in todo) and len(ran) == len(todo) and ran.index("v14/gate") == 4    # A1, A2, D, D, gate
    sel = read_json(ctx.runs / "sdrl/v14/select/selected.json")
    assert sel["intersection"] and all(int(i.split(":")[-1]) % 2 == 0 for i in sel["intersection"])     # A1 solves the even ones only
    for row in sel["selected"].values():
        assert len(row["v10-aa"]) == len(row["v10-ad"]) == sel["k"] and row["v10-aa"][:2] == row["v10-ad"][:2]
    got = ctx.complete("v14/select")
    assert got["h28"]["b"] == got["a1_unsolved"] > 0 and got["h28"]["c"] == 0
    from sdrl.v14 import student_runs
    plans = {}
    for st, cond, seed, sid, rid in student_runs(ctx.cfg, ctx):
        plans[(cond, seed)] = read_json(ctx.runs / "sdrl" / sid / "run" / "plan.json")
        assert ctx.complete(rid)["train_rewards"] and ctx.complete(rid + "/track")["snapshots"]
    assert all(len(p["steps"]) == len(plans[("AA", s)]["steps"]) for (_, s), p in plans.items())


def test_failed_gate_trains_nobody(tiny, tmp_path):
    from sdrl import v14
    ctx, ran = world(tiny, tmp_path, able=False)
    assert ran[-1] == "v14/gate" and ctx.complete("v14/gate")["passed"] is False and not v14.rl_runs(ctx.cfg, ctx)
    text = "\n".join(v14.text(v14.analysis(ctx, {})))
    assert "gate FAILED: 0 of 4" in text and "no student is trained" in text


def test_report_and_intermediate_records(done):
    from sdrl.analysis import intermediate, report_text, write_analysis
    from sdrl.v14 import rl_runs
    ctx, _ = done
    _, result = write_analysis(ctx)
    r = result["v14"]
    assert "error" not in r, r
    assert r["tests"]["H27"]["n"] == 2 and r["tests"]["H28"]["p"] is not None
    text = report_text(result)
    for part in ("sft-diffusion-v1.4", "gate passed", "H27 pass@1 GRPO AD-AA", "H28 puzzles without", "grpo AD - R", "4 people"):
        assert part in text, part
    want = {(c, s) for _, c, s, _ in rl_runs(ctx.cfg, ctx)}
    assert want <= {(x["condition"], x["seed"]) for x in intermediate(ctx) if x["study"] == "v14-puzzles"}


def test_waiting_report(main):   # noqa: F811
    from sdrl import v14
    assert "waits" in "\n".join(v14.text(v14.analysis(main, {})))


def test_registered_files_and_screen_text():
    from sdrl import status
    from sdrl.util import read_json, sha256_file
    reg = read_json(ROOT / "configs" / "prereg-v14.json")
    for path, digest in reg["files_sha256"].items():
        assert sha256_file(ROOT / path) == digest, path
    assert set(reg["hypotheses"]) == {"H27", "H28"}
    assert all((ROOT / p).read_text().isascii() for p in ("src/sdrl/v14.py", "src/sdrl/knights.py", "configs/v14.json", "data/extra/knights.json"))
    assert {"v14-generate", "v14-students"} <= {b for b, _, _ in status.BLOCKS}
