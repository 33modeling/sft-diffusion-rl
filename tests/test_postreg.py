"""Post-registration analyses (src/sdrl/postreg.py): the share of different pairs from stored judgments, the main
diversity check in split-half form, and the guarantee that they only read: no judge call, no file written or changed,
the queue and the registered decision untouched."""
import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ctx(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


def tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def test_pair_share_counts_identical_texts_as_same_and_reports_missing():
    from sdrl.judge import pair_key
    from sdrl.postreg import pair_share, problem_shares
    q, texts = "Q", ["a = 1", "A  =  1", "b = 2", "c = 3"]      # 0 and 1 are identical after normalisation
    data = {pair_key("m", q, x, y): {"same": s} for x, y, s in (
        ("a = 1", "b = 2", False), ("a = 1", "c = 3", False), ("A  =  1", "b = 2", False), ("A  =  1", "c = 3", True),
        ("b = 2", "c = 3", True))}
    assert pair_share(q, texts, "m", data) == (3, 6, 0)
    shares, missing = problem_shares([{"id": "p", "problem": q, "texts": texts},
                                      {"id": "one", "problem": q, "texts": ["a"]}], "m", data)
    assert shares == {"p": 0.5} and missing == 0
    del data[pair_key("m", q, "b = 2", "c = 3")]
    assert pair_share(q, texts, "m", data) == (3, 5, 1)
    shares, missing = problem_shares([{"id": "p", "problem": q, "texts": texts}], "m", data)
    assert shares == {} and missing == 1                        # a problem with a missing pair is left out
    assert pair_share(q, texts, "other-model", data)[2] == 5    # judgments of another judge are not used


def test_shares_match_the_judges_decisions_and_nothing_is_written(ctx, monkeypatch):
    from sdrl import grid, postreg
    from sdrl.judge import Cache, FakeJudge, cluster_problems
    from sdrl.util import write_json
    key = "ar-t1"
    tid = f"pilot/judge/{key}"
    out = ctx.runs / "sdrl" / tid
    problems = [{"id": "p1", "problem": "Q1", "texts": ["x = 1 + 1 = 2", "x = 1 + 1 = 2 so", "y = 3 * 2 = 6"]},
                {"id": "p2", "problem": "Q2", "texts": ["2 + 2 = 4", "2 + 2 = 4 done"]},
                {"id": "p3", "problem": "Q3", "texts": ["5 - 1 = 4"]}]
    judge = FakeJudge()
    clusters = cluster_problems(problems, judge, model=judge.name, cache=Cache(out / "judgments.jsonl"))
    write_json(out / "clusters.json", {"pilot": clusters})
    write_json(out / "COMPLETE.json", {"on": "pilot", "judge": judge.name, "key": key})
    rows = [{"pid": p["id"], "j": j, "verified": 1, "text": t} for p in problems for j, t in enumerate(p["texts"])]
    monkeypatch.setattr(grid, "judge_sets", lambda c, p: {"pilot": (rows, [p_["id"] for p_ in problems],
                                                                    lambda i: "Q" + i[1:], "pid", "verified")})
    task = {"id": tid, "kind": "judge", "deps": [], "params": {"on": "pilot", "key": key}}
    before, calls = tree(ctx.runs), judge.calls
    r = postreg.pair_shares(ctx, tasks=[task])
    assert tree(ctx.runs) == before and judge.calls == calls    # read only, no judging
    s = r["settings"][key]
    assert s["problems"] == 2 and s["missing_pairs"] == 0
    assert abs(s["different_share"] - (2 / 3 + 0.0) / 2) < 1e-12     # p1: 2 of 3 pairs differ; p2: 0 of 1
    assert r["_per_problem"][("setting", key)] == {"p1": 2 / 3, "p2": 0.0}
    # the share does not grow with the number of correct solutions the way the count does
    assert clusters["p1"]["count"] == 2 and clusters["p2"]["count"] == 1
    # an unfinished task and the second judge's tasks are skipped; an unreadable task is reported, not raised
    other = {"id": "pilot/judge/none", "kind": "judge", "deps": [], "params": {"on": "pilot", "key": "none"}}
    assert postreg.pair_shares(ctx, tasks=[other])["settings"] == {}
    monkeypatch.setattr(grid, "judge_sets", lambda c, p: 1 / 0)
    assert "ZeroDivisionError" in postreg.pair_shares(ctx, tasks=[task])["errors"][0]


def plant_main_pilot(c, counts, acc):
    from sdrl import pilot
    from sdrl.grid import pilot_ids, pilot_shards
    from sdrl.measure import write_rows
    from sdrl.util import write_json
    ids = pilot_ids(c)
    for s in pilot.settings(c.cfg):
        key = s["key"]
        for kk, part in enumerate(pilot_shards(c)):
            rows = [{"pid": i, "j": j, "correct": int(j < 16 * acc[key]), "verified": int(j < 16 * acc[key]),
                     "finished": True, "text": "x"} for i in part for j in range(16)]
            write_rows(c.runs / "sdrl" / f"pilot/gen/{key}/shard{kk:02d}" / "samples.jsonl.gz", rows)
        write_json(c.runs / "sdrl" / f"pilot/judge/{key}" / "clusters.json",
                   {"pilot": {i: {"count": counts[key](i), "groups": [[0, 1]] * counts[key](i)} for i in ids}})


def test_split_half_check_chooses_on_one_half_and_tests_on_the_other(ctx):
    from sdrl import pilot, postreg
    from sdrl.grid import build_queue, pilot_ids
    from sdrl.util import draw
    assert postreg.split_half_check(ctx) is None                 # nothing finished yet
    keys = {g: [s["key"] for s in pilot.settings(ctx.cfg) if s["generator"] == g] for g in ("diffusion", "ar")}
    assert len(keys["diffusion"]) == 21 and len(keys["ar"]) == 4
    ids = pilot_ids(ctx)
    sel = set(draw(ids, 100, ctx.cfg["v04"]["split_seed"], "v04-split"))
    counts = {k: (lambda i: 2) for k in keys["diffusion"] + keys["ar"]}
    acc = {k: 0.5 for k in counts}
    lucky, low, steady = keys["diffusion"][3], keys["diffusion"][5], keys["diffusion"][7]
    counts[lucky] = lambda i: 5 if i in sel else 1               # best on the selection half only: selection luck
    counts[steady] = lambda i: 3
    counts[low] = lambda i: 9                                    # most approaches, below the floor: not eligible
    acc[low] = 0.25
    queue_before = [(t["id"], t["deps"], t["params"]) for t in build_queue(ctx)]
    plant_main_pilot(ctx, counts, acc)
    before = tree(ctx.runs)
    r = postreg.split_half_check(ctx)
    assert tree(ctx.runs) == before
    assert r["split"] == {"seed": ctx.cfg["v04"]["split_seed"], "label": "v04-split", "selection": 100, "test": 100}
    assert r["candidates"] == {"diffusion": 21, "ar": 4}
    assert r["diffusion"]["chosen"] == lucky and low not in r["diffusion"]["eligible"]
    assert r["problems"] == 100 and abs(r["mean"] - (1 - 2)) < 1e-9
    assert r["favours_diffusion"] is not True                    # the selection-half advantage does not carry over
    assert abs(r["test"][lucky]["approaches"] - 1) < 1e-9
    counts[lucky] = lambda i: 2
    counts[steady] = lambda i: 3 + (sum(map(ord, i)) % 2)
    plant_main_pilot(ctx, counts, acc)
    r = postreg.split_half_check(ctx)
    assert r["diffusion"]["chosen"] == steady and r["favours_diffusion"] is True and r["p"] < 0.05
    # the queue is the same as before any of this: the analyses add no task and change none
    assert [(t["id"], t["deps"], t["params"]) for t in build_queue(ctx)] == queue_before


def test_report_has_the_section_and_survives_an_empty_run(ctx):
    from sdrl import postreg
    r = postreg.analysis(ctx)
    assert r["split_half"] is None and r["different_share"]["settings"] == {}
    text = "\n".join(postreg.text(r))
    assert "post-registration analyses" in text and "decides nothing" in text
    assert "no finished judge task yet" in text and "waiting for the samples" in text
    assert "(not computed)" in "\n".join(postreg.text(None))


def test_registered_files_are_not_touched():
    import json
    reg = json.loads((ROOT / "configs" / "prereg.json").read_text())
    assert "src/sdrl/postreg.py" not in json.dumps(reg)          # outside the registration; nothing registered changed

