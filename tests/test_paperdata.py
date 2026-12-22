"""The "manuscript values" part of the report (src/sdrl/paperdata.py) on finished-state files of the real configs
(tests/paper_fixture.py): every part prints values that equal the planted files, absent files print "not stored" or
an empty note instead of a number, and an empty runs folder still gives a report."""
from pathlib import Path

import pytest

from paper_fixture import CHOSEN, STEPS, ZERO_KEY, plant_finished

ROOT = Path(__file__).resolve().parents[1]


def context(runs):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(runs)}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


@pytest.fixture
def ctx(tmp_path):
    return context(tmp_path / "runs")


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One planted work folder and its report for the whole file (the tests only read it)."""
    from sdrl.analysis import report_text, write_analysis
    c = context(tmp_path_factory.mktemp("paperdata") / "runs")
    plant_finished(c)
    _, result = write_analysis(c)
    return c, result, report_text(result)


def lines_of(text, head):
    return [x for x in text.splitlines() if x.startswith(head)]


def test_every_part_has_values(finished):
    ctx, result, text = finished
    p = result["paper"]
    assert not [k for k, v in p.items() if isinstance(v, dict) and v.get("error")], p
    assert "== manuscript values" in text
    for tag in ("AUC", "INTER", "TRACK", "GEN", "EX", "RLGAIN", "LONGRL", "FIT", "COMPUTE", "ZERO"):
        assert f"\n-- {tag}:" in text and lines_of(text, f"{tag} "), tag
    assert " error: " not in text.split("== manuscript values")[1].split("\n== ")[0]


def test_pass_at_k_curves_equal_the_stored_lists(finished):
    from sdrl.grid import grpo_id, label
    ctx, result, text = finished
    st = next(s for s in ctx.cfg["studies"] if s["name"] == "primary")
    for cond in ctx.cfg["conditions"]:
        stored = [ctx.complete(grpo_id(st, cond, s) + "/eval")["pass@k"] for s in st["seeds"]]
        c = result["paper"]["passk"]["primary"][f"grpo {label(cond)}"]
        assert c["k"] == 64 and c["n"] == len(st["seeds"])
        for k in (0, 15, 63):
            col = [100 * x[k] for x in stored]
            assert c["mean"][k] == pytest.approx(sum(col) / len(col))
            assert c["min"][k] == pytest.approx(min(col)) and c["max"][k] == pytest.approx(max(col))
        assert result["paper"]["passk"]["primary"][f"sft {label(cond)}"]["k"] == 16
    row = lines_of(text, "AUC primary grpo B mean ")[0].split()
    assert len(row) == 5 + 64 and float(row[5]) == pytest.approx(result["paper"]["passk"]["primary"]["grpo B"]["mean"][0],
                                                                 abs=0.005)


def test_levels_from_the_stored_rows(finished):
    from sdrl.grid import grpo_id
    from sdrl.measure import read_rows
    ctx, result, text = finished
    st = next(s for s in ctx.cfg["studies"] if s["name"] == "primary")
    lv = result["paper"]["levels"]
    level = {r["id"]: r["level"] for r in ctx.dataset.eval_set("math500")}
    assert sum(lv["problems"].values()) == len(level) and not lv["missing"]
    per_seed = []
    for seed in st["seeds"]:
        rows = read_rows(ctx.runs / "sdrl" / (grpo_id(st, "B", seed) + "/eval") / "eval.rows.jsonl.gz")
        mine = [r["correct"] for r in rows if level[r["id"]] == 5]
        per_seed.append(100 * sum(mine) / len(mine))
    got = lv["phases"]["grpo"]["B"]["5"]
    assert got["n"] == len(st["seeds"]) and got["mean"] == pytest.approx(sum(per_seed) / len(per_seed))
    assert got["min"] == pytest.approx(min(per_seed))
    assert lv["phases"]["grpo"]["B"]["1"]["mean"] > got["mean"]            # the fixture makes level 1 easier
    assert len(lines_of(text, "INTER primary grpo ")) == 6 * 5 and len(lines_of(text, "INTER primary sft ")) == 6 * 5


def test_tracking_ranges_training_series_and_contrast_curves(finished):
    from sdrl import v06
    from sdrl.grid import grpo_id
    ctx, result, text = finished
    st = next(s for s in ctx.cfg["studies"] if s["name"] == "primary")
    p = result["paper"]
    snaps = [next(x for x in ctx.complete(grpo_id(st, "A", s) + "/track")["snapshots"] if x["step"] == 100)
             for s in st["seeds"]]
    point = p["heldout"]["primary"]["A"][100]
    assert point["pass@1"]["n"] == 8
    assert point["pass@1"]["min"] == pytest.approx(100 * min(x["pass@1"] for x in snaps))
    assert point["pass@1"]["max"] == pytest.approx(100 * max(x["pass@1"] for x in snaps))
    assert point["approaches"]["n"] == 8 and point["approaches"]["max"] > point["approaches"]["min"]
    train = p["train"]["B"]
    assert train["updates"] == list(range(1, 201)) and set(train["n"]) == {8}
    rewards = [ctx.complete(grpo_id(st, "B", s))["train_rewards"][49]["reward_mean"] for s in st["seeds"]]
    assert train["reward"]["mean"][49] == pytest.approx(sum(rewards) / 8)
    assert train["reward"]["max"][49] == pytest.approx(max(rewards))
    assert len(lines_of(text, "TRACK train primary B reward mean ")[0].split()) == 6 + 200
    name = v06.study(ctx.cfg)["name"]
    assert p["contrast_study"] == name and set(p["heldout"][name]) == set(v06.CONDITIONS)
    assert len(lines_of(text, f"RLGAIN heldout {name} ")) == len(v06.CONDITIONS) * len(STEPS)
    assert not lines_of(text, f"TRACK heldout {name} ")                    # the contrast runs are printed once
    assert len(lines_of(text, "TRACK heldout primary-long ")) == 4 * 24


def test_share_of_different_pairs_from_the_stored_judgments(finished):
    ctx, result, text = finished
    shares = result["paper"]["tracking_shares"]["primary"]
    assert set(shares) == {"A", "B", "C", "C′", "D", "E"} and sorted(shares["B"]) == STEPS
    # fixture: of 4 problems, problem i is "same" when (i + seed // 11 + u // 25) % 3 == 0
    per_seed = [sum((i + seed // 11 + 4) % 3 != 0 for i in range(4)) / 4 for seed in (11, 22, 33, 44, 55, 66, 77, 88)]
    point = shares["B"][100]
    assert point["n"] == 8 and point["mean"] == pytest.approx(sum(per_seed) / 8)
    assert point["min"] == pytest.approx(min(per_seed)) and point["max"] == pytest.approx(max(per_seed))
    assert len(lines_of(text, "TRACK different primary ")) == 6 * len(STEPS)


def test_share_of_different_pairs_at_the_tracked_updates(ctx):
    from sdrl.grid import grpo_id
    from sdrl.paperdata import text, tracking_shares
    st = next(s for s in ctx.cfg["studies"] if s["name"] == "primary")
    stored = {grpo_id(st, "Cp", seed) + "/track/judge": {"u25": {"different_share": 0.2 + seed / 1000},
                                                         "u200": {"different_share": 0.4}}
              for seed in (11, 22)}
    got = tracking_shares(ctx, {"postreg": {"different_share": {"tracking": stored}}})
    assert got["primary"]["C′"][25]["n"] == 2 and got["primary"]["C′"][25]["mean"] == pytest.approx(0.2165)
    assert got["primary"]["C′"][25]["max"] == pytest.approx(0.222)
    assert "TRACK different primary C′ u200 mean 0.400 min 0.400 max 0.400 n 2" in "\n".join(
        text({"tracking_shares": got}))


def test_sft_data_long_rl_fit_and_gpu_hours(finished):
    from sdrl import v03
    ctx, result, text = finished
    p = result["paper"]
    b = p["sft_data"]["primary"]["conditions"]["B"]
    assert b["runs"] == 8 and b["epoch_from"] == "s11"
    assert b["epoch"]["diffusion"] == {"examples": 12, "target_tokens": 4 * (20 + 21 + 22)}
    assert b["epoch"]["reference"] == {"examples": 5, "target_tokens": 10 + 11 + 12 + 13 + 14}
    assert "GEN primary math B epoch s11 source diffusion examples 12 target_tokens 252" in text
    assert "GEN rep-gsm8k gsm8k A runs 0" in text                           # an unfinished study prints no number
    assert not lines_of(text, "GEN rep-gsm8k gsm8k A epoch")
    long = p["long_rl"]
    assert long["updates"] == 600 and set(long["conditions"]) == {"A", "B", "C′", "D"}
    st = v03.long_study(ctx.cfg, ctx)
    stored = [100 * ctx.complete(v03.long_rid(st, "D", s) + "/eval")["pass@1"] for s in st["seeds"]]
    assert long["conditions"]["D"]["pass@1"]["mean"] == pytest.approx(sum(stored) / 8)
    assert long["conditions"]["D"]["per_seed"]["44"]["pass@1"] == pytest.approx(stored[3])
    assert len(lines_of(text, "LONGRL primary-long u600 ")) == 4 * (1 + 8)
    f = p["fit"]["primary"]["sources"]["diffusion"]
    d = [0.2 + 0.01 * i for i in range(40)]
    assert f["problems"] == 40 and f["mean"] == pytest.approx(sum(d) / 40) and f["share_above_reference"] == 1.0
    assert p["fit"]["primary"]["sources"]["ar"]["share_above_reference"] == 0.0
    assert f["median"] == pytest.approx((d[19] + d[20]) / 2)
    assert "not stored" in p["fit"]["rep-gsm8k"]["note"]
    c = p["compute"]["runs"]["primary"]["B"]
    assert c["seeds"] == 8 and c["tasks"] == 40 and c["gpu_hours"] == pytest.approx(8 * 6.25)
    assert c["kinds"] == pytest.approx({"sft": 12.0, "eval-sft": 2.0, "grpo": 24.0, "eval-grpo": 8.0, "track": 4.0})
    assert p["compute"]["runs"]["primary-long"]["A"]["gpu_hours"] == pytest.approx(72.0)
    assert p["compute"]["shared"]["pilot"] == {"tasks": 1, "runs": 1, "gpu_hours": pytest.approx(0.1)}
    assert "COMPUTE primary B gpu_hours 50.0 tasks 40 seeds 8 per_seed 6.25" in text


def test_gpu_hours_count_a_task_finished_twice_once(finished):
    """Regression (report of 2026-12-21, code ef139b8): the 15 Planned Diffusion annotate shards redone under
    pd-annotate-v2 were counted as 30 tasks, so the GPU table summed to 4,818 tasks against 4,803. A task finished
    again is one task and two runs; measured hours keep both runs, planned hours count the task once."""
    import json
    from sdrl.analysis import gpu_hours
    from sdrl.paperdata import compute
    ctx, _, _ = finished
    extra = ctx.runs / "queue-logs" / "again.jsonl"
    try:
        extra.write_text(json.dumps({"task": "pilot/decide", "hours": 0.3, "gpus": 1, "est_hours": 0.1,
                                     "block": "pilot"}) + "\n")
        g = gpu_hours(ctx)["pilot"]
        assert g["tasks"] == 1 and g["runs"] == 2
        assert g["gpu_hours"] == pytest.approx(0.4) and g["planned"] == pytest.approx(0.1)
        c = compute(ctx)["shared"]["pilot"]
        assert c == {"tasks": 1, "runs": 2, "gpu_hours": pytest.approx(0.4)}
    finally:
        extra.unlink()


def test_example_candidates_and_zero_accuracy_settings(finished):
    from sdrl.grid import pilot_ids
    ctx, result, text = finished
    ex = result["paper"]["examples"]
    assert ex["problems_with_all_three"] == 20 and len(ex["candidates"]) == 6
    assert ex["settings"] == {"Dream": CHOSEN["diffusion"], "AR": CHOSEN["ar"], "AR'": CHOSEN["ar_prime"]}
    first = ex["candidates"][0]
    assert first["problem"] in pilot_ids(ctx)[:20]
    assert first["question"] == ctx.dataset.problem(first["problem"])["question"]
    dream = first["sources"][0]
    assert dream["verified"] == 4 and [g["samples"] for g in dream["groups"]] == [[0, 2], [1, 3]]
    assert dream["groups"][1]["text"].startswith("Way 1:") and dream["equation_sets"] == 2
    assert len(lines_of(text, "EX 1 Dream group ")) == 2 and lines_of(text, "EX 6 AR' group 2 samples 1,3 ")
    z = result["paper"]["zero"]["settings"]
    assert set(z) == {f"pilot/{ZERO_KEY}", f"pilot/{CHOSEN['diffusion']}"}  # the zero setting and the reference
    zero = z[f"pilot/{ZERO_KEY}"]
    assert zero["accuracy"] == 0 and not zero["reference"] and zero["samples"] == 3200
    assert zero["tokens"]["median"] == 2 and zero["tokens"]["share_at_most_8"] == 1.0
    assert zero["answer_format"] == 0 and zero["distinct_texts"] == pytest.approx(1 / 3200)
    assert len(zero["raw"]) == 4 and zero["raw"][0]["head"] == "The" and zero["raw"][0]["tail"] is None
    assert zero["raw"][0]["gold"] == ctx.dataset.problem(zero["raw"][0]["problem"])["gold"]
    ref = z[f"pilot/{CHOSEN['diffusion']}"]
    assert ref["reference"] and ref["answer_format"] == 1.0 and ref["correct"] == 80
    assert f"ZERO pilot/{ZERO_KEY} accuracy 0.00% samples 3200 correct 0" in text
    assert len(lines_of(text, f"ZERO pilot/{ZERO_KEY} raw ")) == 4


def test_a_setting_with_unreadable_rows_is_named_and_the_others_stay(ctx):
    from sdrl.measure import write_rows
    from sdrl.paperdata import text, zero_settings
    pid = ctx.pool("math")[0][0]
    good = [{"pid": pid, "j": j, "text": "The", "tokens": 2, "finished": True, "correct": 0, "verified": 0}
            for j in range(2)]
    write_rows(ctx.runs / "sdrl" / "v07/pilot/gen/dream-window-all-t2/shard00" / "samples.jsonl.gz", good)
    write_rows(ctx.runs / "sdrl" / "planned/pilot/gen/pd-other/shard00" / "samples.jsonl.gz", [{"j": 0, "correct": 0}])
    z = zero_settings(ctx, {})
    assert list(z["settings"]) == ["v07/pilot/dream-window-all-t2"] and z["checked"] == 2
    assert len(z["unreadable"]) == 1 and z["unreadable"][0].startswith("planned/pilot/pd-other: KeyError")
    assert any(x.startswith("ZERO unreadable planned/pilot/pd-other") for x in text({"zero": z}))


def test_long_text_is_cut_to_head_and_tail(ctx):
    from sdrl.paperdata import RAW_HEAD, RAW_TAIL, raw_samples
    pid = ctx.pool("math")[0][0]
    gold = ctx.dataset.problem(pid)["gold"]
    body = "a" * 1000 + f" \\boxed{{{gold}}}"
    raw = raw_samples(ctx, [{"pid": pid, "j": 0, "text": body, "tokens": 300, "finished": True, "correct": 1,
                             "verified": 1}])
    assert len(raw) == 1 and raw[0]["chars"] == len(body) and raw[0]["head"] == body[:RAW_HEAD]
    assert raw[0]["tail"] == body[-RAW_TAIL:] and raw[0]["answer_read"] is not None


def test_empty_runs_folder_still_gives_the_report(ctx):
    from sdrl.analysis import report_text, write_analysis
    _, result = write_analysis(ctx)
    text = report_text(result)
    part = text.split("== manuscript values")[1].split("\n== ")[0]
    assert "AUC no evaluation with a pass@k list is finished" in part
    assert "EX the pilot's final choice is not written yet" in part
    assert "COMPUTE no finished task is logged" in part and "ZERO settings with stored samples 0" in part
    assert " error: " not in part and "== generators" in text
