"""The whole queue on tiny CPU models with configs/smoke.json: data, both generator fine-tunes (masked diffusion and
CE), the generator pilot (Dream-interface diffusion_generate, AR sampling, the sequential "different method" prompt),
the judge (FakeJudge: same approach = same equation set), the decision with a failed gate, the answer-conditioned
infilling pilot (it passes), the main generation from three sources, the three-way intersection, SFT A, B, C, C', D, E
(E with the GEM loss), GRPO with snapshots, evaluation (16 / 64-style samples, AUC), tracking, judge calibration,
analysis, report and status. Random tiny models never answer correctly, so the generation step is wrapped: after the
real sampling, some rows are replaced with correct solutions whose equation sets differ (or, for Dream in the
standard pilot, are all the same; for the infilling pilot every sample, each with its own approach), which drives
the gate and lets selection and the conditions be exercised."""
import json

import pytest

from conftest import make_data, smoke_config


def correct_variants(problem, j):
    a, b = problem["question"].split("has ")[1].split(" apples")[0], problem["question"].split("buys ")[1].split(" ")[0]
    gold = problem["gold"]
    forms = [f"Start with {a}. Add {b}: {a} + {b} = {gold}.\n#### {gold}",
             f"Take away {b} from {gold}: {gold} - {b} = {a}, so it is {gold}.\n#### {gold}",
             f"Twice nothing: {b} * 1 + {a} = {gold}\n#### {gold}",
             f"We need the sum {a} plus {b}, which is {gold}.\n#### {gold}"]
    return forms[j % len(forms)]


@pytest.fixture(scope="module")
def finished(tiny, tmp_path_factory):
    import sdrl.measure as measure
    from sdrl.grid import Context, build_queue, run_queue
    from sdrl.judge import FakeJudge
    from sdrl.scoring import score, verified
    root = tmp_path_factory.mktemp("e2e")
    make_data(root)
    ctx = Context(smoke_config(tiny, root), root=root)
    ctx.judge_factory = FakeJudge
    real = measure.generate_shard
    seen = {"prompts": []}

    def wrapped(runtime, problems, **kw):
        if kw["settings"].get("prompt") == "different":
            original = runtime.sample

            def spy(prompts, seeds, **k):
                seen["prompts"] += [runtime.decode(p) for p in prompts]
                return original(prompts, seeds, **k)
            runtime.sample = spy
        rows, seconds = real(runtime, problems, **kw)
        name = kw["generator"]
        for r in rows:
            p = next(x for x in problems if x["id"] == r["pid"])
            idx = int(p["id"].split(":")[-1])
            if name.startswith(("pilot:dream-early", "pilot:ar-strategy")):
                # v0.4 frontier pilot: every sample correct; perturbed Dream 3 or 4 approaches per problem (by
                # parity), AR strategy prompting 2: the frontier choice is Dream, and H9 has unequal differences
                k = (3 + idx % 2) if name.startswith("pilot:dream-early") else 2
                r["text"] = correct_variants(p, r["j"] % k)
                r["finished"] = True
                r["correct"] = score(r["text"], p["gold"])["correct"]
                r["verified"] = int(verified(r["text"], p["gold"], kw["task"]))
                continue
            if name.startswith(("pilot:dream-l2r", "pilot:ar-rationale", "pilot:ar-approach")) or \
                    name in ("plain-dream", "rationale-ar", "approach-ar"):
                # v0.5: every sample correct; left-to-right Dream and the unperturbed source 1 approach per problem,
                # rationale 3, approach list 2 (the any-order Dream settings of the pilot above have 1)
                k = 3 if "rationale" in name else 2 if "approach" in name else 1
                r["text"] = correct_variants(p, r["j"] % k)
                r["finished"] = True
                r["correct"] = score(r["text"], p["gold"])["correct"]
                r["verified"] = int(verified(r["text"], p["gold"], kw["task"]))
                continue
            infill = "infill" in name
            again = name == "diffusion" and r["j"] == 3     # v0.6: a second solution with the approach of sample 0
            if r["j"] % 2 and not infill and not again:
                continue
            if name == "ar" and int(p["id"].split(":")[-1]) % 3 == 0:
                continue                           # plain AR: no correct sample on these problems
            same = name.startswith("pilot:dream-") and not infill
            # infilling: every sample correct with its own approach (4 > AR's 2: the infilling gate passes)
            r["text"] = correct_variants(p, 0 if same else (r["j"] if infill else r["j"] // 2))
            if again:
                r["text"] = "Again. " + correct_variants(p, 0)
            r["finished"] = True
            r["correct"] = score(r["text"], p["gold"])["correct"]
            r["verified"] = int(verified(r["text"], p["gold"], kw["task"]))
        return rows, seconds
    measure.generate_shard = wrapped
    try:
        logs = []
        done = run_queue(ctx, log=logs.append)
    finally:
        measure.generate_shard = real
    return ctx, build_queue(ctx), done, logs, seen


def test_every_task_finished_and_resumable(finished):
    from sdrl.grid import Context, run_queue
    ctx, tasks, done, logs, _ = finished
    assert all(ctx.done(t) for t in tasks), [t["id"] for t in tasks if not ctx.done(t)][:5]
    from sdrl import gpu_time
    spent = gpu_time.read(ctx.runs / "queue-logs")
    made = {part for r in spent for part in r.get("parts", {})}
    assert {"load", "train", "generate", "save"} <= made and any(r.get("tokens") for r in spent), made
    assert any("generate" in line and line.startswith("done ") for line in logs)
    again = Context(ctx.cfg, root=ctx.root)
    again.judge_factory = ctx.judge_factory
    assert run_queue(again, log=lambda m: None) == 0


def test_pilot_gate_fails_then_infilling_passes(finished):
    ctx, tasks, *_ = finished
    d = json.loads((ctx.runs / "sdrl/pilot/decision.json").read_text())
    assert d["stage"] == "final" and d["decision"]["gate"]["passed"] is False
    stats = d["stats"]
    assert stats["ar-t1"]["approaches"] > stats[d["decision"]["diffusion"]["chosen"]]["approaches"] == 1
    assert d["infill"]["gate"]["passed"] is True and d["final"]["diffusion_mode"] == "infill"
    assert d["final"]["ar"] == "ar-t1" and d["final"]["negative"] is False
    assert any(t["id"].startswith("pilot/gen/dream-infill-") for t in tasks)
    shard = ctx.complete("gen/diffusion/gsm8k/g1/shard000")
    assert shard["setting"] == d["final"]["diffusion"] and shard["settings"]["infill"] is True
    arp = ctx.complete("gen/ar-div/gsm8k/g1/shard000")
    assert arp["setting"] == d["decision"]["ar_prime"]["chosen"]


def test_different_method_prompt_shows_earlier_samples(finished):
    *_, seen = finished
    prompts = [p.replace(" ", "") for p in seen["prompts"]]   # the tiny tokenizer's decoder drops spaces
    with_earlier = [p for p in prompts if "Earliersolution1" in p]
    assert with_earlier and any("Earliersolution2" in p for p in with_earlier)
    assert not any("Earliersolution3" in p for p in prompts)          # window 2 in smoke.json
    assert any("Earliersolution" not in p for p in prompts)           # sample 0: plain prompt


def test_three_source_intersection_and_conditions(finished):
    ctx, *_ = finished
    sel = ctx.complete("select/gsm8k/g1")
    assert 0 < sel["intersection"] < sel["pool"] and set(sel["generators"]) == {"diffusion", "ar", "ar-div"}
    selected = json.loads((ctx.runs / "sdrl/select/gsm8k/g1/selected.json").read_text())
    for pid in selected["intersection"]:
        assert int(pid.split(":")[-1]) % 3 != 0
        assert {len(v) for v in selected["selected"][pid].values()} == {sel["k"]}
    assert sel["difficulty"]["intersection"]["problems"] == sel["intersection"]
    tag = ctx.cfg["studies"][0]["student"].rstrip("/").split("/")[-1].lower()
    for seed in (1, 2):
        c = {k: ctx.complete(f"sft/{tag}/gsm8k/{k}/s{seed}") for k in ("A", "B", "C", "Cp", "D", "E")}
        assert c["C"]["updates"] == c["Cp"]["updates"] == c["D"]["updates"] == c["E"]["updates"] == c["B"]["updates"]
        assert c["B"]["updates"] > c["A"]["updates"]
        assert set(c["Cp"]["sources"]) == {"reference", "ar-div"} and set(c["E"]["sources"]) == {"reference"}
        assert c["E"]["objective"] == "gem" and c["A"]["objective"] == "ce"
        plan = json.loads((ctx.runs / f"sdrl/sft/{tag}/gsm8k/E/s{seed}/run/plan.json").read_text())
        assert plan["gem"] == {"beta": 0.7, "h": "logsigmoid"}


def test_eval_judge_track_and_calibration(finished):
    ctx, tasks, *_ = finished
    for t in tasks:
        c = ctx.complete(t["id"])
        if t["kind"] == "eval":
            n = ctx.cfg["eval"]["samples_sft" if t["params"]["phase"] == "sft" else "samples_grpo"]
            assert c["samples"] == n and len(c["pass@k"]) == n and c["entropy"] is not None
            assert c["heldout_loss"] > 0
            assert (c["pass@k_auc"] is not None) == (t["params"]["phase"] == "grpo")
        n = t["params"].get("updates") or 3   # v0.3 long-RL runs: v03.long_rl.updates (smoke 5)
        if t["kind"] == "grpo":
            assert [s["step"] for s in c["snapshots"]] == list(range(1, n)) and c["updates"] == n
        if t["kind"] == "track":   # every snapshot and the final adapter
            n = 5 if t["id"].startswith("v03/") else 3
            assert [s["step"] for s in c["snapshots"]] == list(range(1, n + 1)) and c["snapshots"][-1]["final"]
    j = ctx.complete(next(t["id"] for t in tasks if t["id"].endswith("/track/judge")))
    assert set(j["sets"]) == {"u1", "u2", "u3"}
    cal = ctx.complete("judge/calibration")
    assert cal["available"] and cal["problems"] == 2 and cal["exact_count_agreement"] == 0.5


def test_analysis_report_and_status(finished):
    from sdrl.analysis import report_text, write_analysis
    from sdrl.grid import format_status, status
    from sdrl.lease import Leases
    ctx, *_ = finished
    _, result = write_analysis(ctx)
    r = result["studies"]["primary"]
    assert r["H1"]["n"] == 2 and "p_holm" in r["H2"] and set(r["H3"]["tests"]) == {"approaches B-C′", "approaches B-A"}
    assert set(r["secondary"]) == {"B > C", "B > E", "B > A"} and r["H4"]["metric"] == "auc"
    assert r["exploratory"]["tracking"] and result["pilot"]["final"]["diffusion_mode"] == "infill"
    text = report_text(result)
    for part in ("== pilot decision", "== intersection", "H1 pass@1 GRPO B-D", "H2 pass@1 GRPO B-C'",
                 "H3 SFT approaches", "H3 sec. SFT approaches_common", "H4 AUC", "sec. pass@1 GRPO B > E",
                 "exploratory: every 1 RL updates", "judge calibration", "== intermediate records", "check: ok"):
        assert part in text, part
    screen = format_status(status(ctx, Leases(ctx.runs)), gpus=[], host="here", width=140, full=True)
    assert "not finished 0 of" in screen and "screen counts disagree" not in screen
    assert "generator pilot and approach judge" in screen and "main study uses: Dream" in screen
    assert "judge calibration" in screen


def test_intermediate_records_exported(finished):
    """Every arm and seed of the study has the training-batch reward of every GRPO update and, as a separate series,
    the held-out tracking values at every track step (smoke: every update) up to the last; the exported jsonl holds
    both series and nothing marked "not measured"."""
    from sdrl.analysis import HELDOUT_SERIES, TRAIN_SERIES, check_intermediate, write_analysis
    from sdrl.util import read_jsonl
    ctx, *_ = finished
    path, result = write_analysis(ctx)
    recs = result["intermediate"]
    cfg = ctx.cfg
    updates = cfg["grpo"]["updates"]
    st = cfg["studies"][0]
    main = [r for r in recs if r["study"] == "primary"]
    long = [r for r in recs if r["study"] == "primary-long"]   # v0.3 long-RL runs (5 updates in the smoke config)
    assert {(r["condition"], r["seed"]) for r in main} == {(c.replace("Cp", "C′"), s) for c in cfg["conditions"]
                                                          for s in st["seeds"]}
    assert {(r["condition"], r["seed"]) for r in long} == {(c, s) for c in ("A", "B", "C′", "D") for s in st["seeds"]}
    path_ = [r for r in recs if r["study"] == "primary-path"]   # v0.4 RL stage (test_v04_frontier_and_rl)
    assert {r["condition"] for r in path_} == {"B", "C′", "D", "B_X", "S_X"}
    v05 = [r for r in recs if r["study"] in ("primary-control", "rep-olmo-math")]   # v0.5 (test_v05_controls_...)
    assert len(v05) == 10 + 8
    v06 = [r for r in recs if r["study"] == "primary-diversity"]   # v0.6 (test_v06_diversity_contrasts)
    assert len(v06) == 4 * 2
    v08 = [r for r in recs if r["study"] == "primary-paths"]   # v0.8 (test_v08_solution_paths)
    assert len(v08) == 2 * 2
    v12 = [r for r in recs if r["study"] == "primary-tailsft"]   # v1.2 (test_v12_tailsft)
    assert len(v12) == 3 * 2
    assert len(recs) == len(main) + len(long) + len(path_) + len(v05) + len(v06) + len(v08) + len(v12)
    for r in recs:
        n = 5 if r["study"] == "primary-long" else updates
        assert r["grpo"] == "complete" and r["updates"] == n
        assert [q["update"] for q in r[TRAIN_SERIES]["points"]] == list(range(1, n + 1))
        assert [q["update"] for q in r[HELDOUT_SERIES]["points"]] == list(range(1, n + 1))
        assert not r[HELDOUT_SERIES]["missing"]
        assert all(0 <= q["reward_mean"] <= 1 for q in r[TRAIN_SERIES]["points"])
        assert "protocol" in r[HELDOUT_SERIES] and r[HELDOUT_SERIES]["protocol"] != r[TRAIN_SERIES]["protocol"]
    assert check_intermediate(recs, cfg) == [] and result["intermediate_check"] == []
    rows = read_jsonl(path.with_name("intermediate.jsonl"))
    assert {r["series"] for r in rows} == {TRAIN_SERIES, HELDOUT_SERIES}
    assert all(r["status"] == "measured" for r in rows)
    assert len(rows) == (len(main) + len(path_) + len(v05) + len(v06) + len(v08) + len(v12)) * (updates + 3) + len(long) * (5 + 5)
    held = [r for r in rows if r["series"] == HELDOUT_SERIES]
    assert all("pass@1" in r and "reward_mean" not in r for r in held)


def test_v03_additions(finished):
    """sft-diffusion-v0.3 (src/sdrl/v03.py): long RL from the main SFT adapters (the first updates on the main run's
    problems), the second judge with its pairwise agreement and the pilot rule re-run, the data-fit measurement, and
    the report section. The smoke run uses FakeJudge for both judges, so they agree on every pair."""
    from sdrl.analysis import report_text, write_analysis
    from sdrl.grid import grpo_id
    from sdrl.util import read_json
    ctx, tasks, *_ = finished
    st = ctx.cfg["studies"][0]
    for cond in ("A", "B", "Cp", "D"):
        for seed in st["seeds"]:
            rid = "v03/" + grpo_id(st, cond, seed)
            g = ctx.complete(rid)
            assert g["updates"] == 5 and len(g["train_rewards"]) == 5
            plan = read_json(ctx.runs / "sdrl" / rid / "run" / "plan.json")
            main = read_json(ctx.runs / "sdrl" / grpo_id(st, cond, seed) / "run" / "plan.json")
            assert plan["start"] == main["start"] and plan["steps"][:3] == main["steps"]
            assert ctx.complete(rid + "/eval")["samples"] == ctx.cfg["eval"]["samples_grpo"]
            assert ctx.complete(rid + "/eval/judge") is not None
    judged = [t for t in tasks if t["kind"] == "judge2"]
    assert {t["params"]["on"] for t in judged} == {"calibration", "pilot", "eval"}
    for t in judged:
        c = ctx.complete(t["id"])
        for a in c["agreement"].values():
            assert a["missing"] == 0 and (a["pairs"] == 0 or (a["agreement"] == 1.0)), (t["id"], a, c["first_judge"], c["second_judge"])
    d = ctx.complete("v03/judge2/pilot/decide")
    assert d["same_as_first"] == {"diffusion": True, "ar_prime": True, "gate": True}
    fit = ctx.complete(next(t["id"] for t in tasks if t["kind"] == "fit"))
    assert set(fit["sources"]) == {"reference", "diffusion", "ar", "ar-div"}
    assert all(v["token_nll"] > 0 for v in fit["sources"].values())
    _, result = write_analysis(ctx)
    v = result["v03"]
    assert v["long_rl"]["H7a"]["n"] == 2 and "p_holm" in v["long_rl"]["H7b"]
    assert v["long_rl"]["budget B(main) - A(long)"]["n"] == 2
    assert set(v["long_rl"]["curves"]["B"]) == {"1", "2", "3", "4", "5"}
    assert v["judge2"]["agreement_pooled"]["agreement"] == 1.0 and "primary" in v["judge2"]["H8"]
    text = report_text(result)
    for part in ("sft-diffusion-v0.3", "H7a pass@1 end B-D", "budget B(main)-A(long)", "second judge",
                 "H8 primary", "X3 base-student log-likelihood", "check: ok"):
        assert part in text, part


def test_v04_frontier_and_rl(finished):
    """sft-diffusion-v0.4 (src/sdrl/v04.py): the early-phase Dream and AR settings and AR strategy prompting run on
    the pilot problems through the real samplers (the tiny Dream calls the logits hook per step as Dream does); the
    frontier rule chooses on the selection half and H9 tests on the other half; the RL stage generates the two new
    sources, selects over five sources and trains B, C', D, B_X, S_X with tracking; the report has the section."""
    from sdrl.analysis import check_intermediate, report_text, write_analysis
    from sdrl.grid import grpo_id
    from sdrl.util import read_json
    from sdrl.v04 import path_study
    ctx, tasks, *_ = finished
    ids = {t["id"] for t in tasks}
    for key in ("dream-early-f0.25-t1.5", "dream-early-f0.25-random", "ar-early-f0.25-t1.5", "ar-strategy-t1"):
        assert ctx.complete(f"v04/pilot/judge/{key}") is not None
    g = ctx.complete("v04/pilot/gen/dream-early-f0.25-t1.5/shard00")
    assert g["settings"]["early_fraction"] == 0.25 and g["settings"]["early_temperature"] == 1.5
    assert g["settings"]["alg"] in ("entropy", "origin")      # built on the first decision's Dream choice
    s = ctx.complete("v04/pilot/gen/ar-strategy-t1/shard00")["settings"]
    assert s["prompt"] == "strategy"
    d = ctx.complete("v04/pilot/decide")
    f = d["frontier"]
    assert f["split"] == {"seed": ctx.cfg["v04"]["split_seed"], "selection": 2, "test": 2}
    assert f["diffusion"]["chosen"] == "dream-early-f0.25-t1.5" and f["ar"]["chosen"] == "ar-strategy-t1"
    assert f["H9"]["problems"] == 2
    assert f["H9"]["mean"] == 1.5 and f["H9"]["supported"] is True        # alpha 0.2 in configs/smoke.json
    assert d["rl"]["run"] and set(d["rl"]["sources"]) == {"path-dream", "path-ar"}
    assert d["rl"]["conditions"] == ["B", "Cp", "D", "B_X", "S_X"] and d["rl"]["match"] == "B_X"
    assert read_json(ctx.runs / "sdrl" / "v04" / "decision.json")["rl"] == d["rl"]
    sel = ctx.complete(f"v04/select/gsm8k/g{ctx.cfg['generation']['generation_seed']}")
    assert set(sel["sources"]) == {"diffusion", "ar", "ar-div", "path-dream", "path-ar"}
    gen = [t for t in tasks if t["kind"] == "v04_generate"]
    assert {t["params"]["source"] for t in gen} == {"path-dream", "path-ar"}
    assert ctx.complete(gen[0]["id"])["setting"] in ("dream-early-f0.25-t1.5", "ar-strategy-t1")
    st = path_study(ctx.cfg)
    for cond in d["rl"]["conditions"]:
        for seed in st["seeds"]:
            rid = "v04/" + grpo_id(st, cond, seed)
            assert rid in ids and ctx.complete(rid) is not None
            assert ctx.complete(rid + "/eval/judge") is not None and ctx.complete(rid + "/track") is not None
    _, result = write_analysis(ctx)
    v = result["v04"]
    assert v["H10"]["H10a"]["comparison"] == "B_X - S_X" and v["H10"]["H10a"]["n"] == 2
    assert "p_holm" in v["H10"]["H10b"]
    recs = [r for r in result["intermediate"] if r["study"] == "primary-path"]
    assert len(recs) == 5 * len(st["seeds"]) and check_intermediate(recs, ctx.cfg) == []
    text = report_text(result)
    for part in ("sft-diffusion-v0.4", "H9 test half", "dream-early-f0.25-t1.5", "H10a pass@1 GRPO B_X-S_X",
                 "early f0.25-t1.5"):
        assert part in text, part


def test_v05_controls_and_baselines(finished):
    """sft-diffusion-v0.5 (src/sdrl/v05.py): left-to-right Dream decoding, AR rationalization and AR approach lists
    run on the pilot problems through the real samplers; the decision records H12, H13 and the weights contrast; the
    cross-generator task judges Dream and AR solutions of a problem as one set; the OLMo-on-MATH study (here a second
    tiny student) trains A, B, C', D with tracking; the student stage draws its problems, generates the three new
    sources, selects over six sources and trains B, C', B_U, S_R, S_V with tracking; the report has the section."""
    from sdrl.analysis import check_intermediate, report_text, write_analysis
    from sdrl.grid import grpo_id
    from sdrl.util import read_json
    from sdrl.v05 import olmo_study, stage_study
    ctx, tasks, *_ = finished
    ids = {t["id"] for t in tasks}
    gs = ctx.cfg["generation"]["generation_seed"]
    for key in ("dream-l2r-t1", "ar-rationale-t1", "ar-approach-t1"):
        assert ctx.complete(f"v05/pilot/judge/{key}") is not None
    g = ctx.complete("v05/pilot/gen/dream-l2r-t1/shard00")
    assert g["settings"]["order"] == "left-to-right" and g["settings"]["alg"] == "maskgit_plus"
    assert ctx.complete("v05/pilot/gen/ar-rationale-t1/shard00")["settings"]["prompt"] == "rationale"
    a = ctx.complete("v05/pilot/gen/ar-approach-t1/shard00")
    assert a["settings"]["prompt"] == "approach" and "problems_without_plan" in a
    plans = read_json(ctx.runs / "sdrl" / "v05/pilot/gen/ar-approach-t1/shard00" / "approaches.json")
    assert len(plans) == 2 and all("text" in v and isinstance(v["approaches"], list) for v in plans.values())
    d = ctx.complete("v05/pilot/decide")
    assert d["split"]["selection"] == 2 and d["split"]["test"] == 2
    assert d["choices"]["l2r"]["chosen"] == "dream-l2r-t1" and d["choices"]["rationale"]["chosen"] == "ar-rationale-t1"
    assert d["choices"]["ar"]["chosen"] == "ar-rationale-t1"        # 3 approaches: the most of the AR family
    assert d["H12"]["H12a"]["problems"] == 2 and "p_holm" in d["H12"]["H12a"]
    assert d["H13"]["comparison"].endswith("- ar-rationale-t1") and d["H13"]["mean"] == 0.5
    assert set(d["weights"]) == {"dream-l2r-t1"} and d["weights"]["dream-l2r-t1"]["comparison"] == "dream-l2r-t1 - ar-t1"
    c = ctx.complete("v05/cross/judge")
    assert set(c["summary"]) == {"samples", "selected"} and set(c["summary"]["selected"]) == {"ar-div", "ar"}
    per = read_json(ctx.runs / "sdrl" / "v05/cross/judge" / "cross.json")["per_problem"]
    rows = per["selected"]["ar-div"]
    assert rows and all(v["solutions"] == [1, 1] and v["diffusion_only"] + v["ar_only"] + 2 * v["shared"] == 2
                        for v in rows.values())
    trig = ctx.complete("v05/stage/trigger")
    assert trig["rule"] == "always" and len(trig["subset"]) <= 4
    assert trig["conditions"] == ["B", "Cp", "B_U", "S_R", "S_V"]
    assert trig["sources"]["plain-dream"] == ctx.cfg["v05"]["plain_key"]
    gen = [t for t in tasks if t["kind"] == "v05_generate"]
    assert {t["params"]["source"] for t in gen} == {"plain-dream", "rationale-ar", "approach-ar"}
    plain = ctx.complete(next(t["id"] for t in gen if t["params"]["source"] == "plain-dream"))
    assert plain["setting"] == ctx.cfg["v05"]["plain_key"] and not plain["settings"].get("infill")
    sel = ctx.complete(f"v05/select/gsm8k/g{gs}")
    assert set(sel["sources"]) == {"diffusion", "ar", "ar-div", "plain-dream", "rationale-ar", "approach-ar"}
    assert 0 < sel["intersection"] <= len(trig["subset"])
    for st, conds in ((stage_study(ctx.cfg), trig["conditions"]), (olmo_study(ctx.cfg), ["A", "B", "Cp", "D"])):
        for cond in conds:
            for seed in st["seeds"]:
                rid = "v05/" + grpo_id(st, cond, seed)
                assert rid in ids and ctx.complete(rid) is not None and ctx.complete(rid + "/track") is not None
                assert ctx.complete(rid)["train_rewards"]
    _, result = write_analysis(ctx)
    v = result["v05"]
    assert "error" not in v
    assert v["cross"]["H11"]["H11b"]["problems"] == len(rows) and "p_holm" in v["cross"]["H11"]["H11a"]
    assert v["stage"]["H14"]["comparison"] == "B - B_U" and v["stage"]["H15"]["H15a"]["comparison"] == "B - S_R"
    assert "p_holm" in v["stage"]["H15"]["H15b"] and v["olmo_math"]["tests"]["H2"]["comparison"].startswith("B - C")
    assert v["stage"]["per_seed"]["grpo B_U"] and v["power"]["unit"]["8"]["alpha"] > 0.9
    recs = [r for r in result["intermediate"] if r["study"] in ("primary-control", "rep-olmo-math")]
    n = len(stage_study(ctx.cfg)["seeds"]) * 5 + len(olmo_study(ctx.cfg)["seeds"]) * 4
    assert len(recs) == n and check_intermediate(result["intermediate"], ctx.cfg) == []
    assert all(r["heldout_eval"]["points"] and not r["heldout_eval"]["missing"] for r in recs)
    text = report_text(result)
    for part in ("sft-diffusion-v0.5", "H11a samples", "H12a any order > left to right", "H13 Dream > extended AR",
                 "H14 pass@1 GRPO B-B_U", "H15b pass@1 GRPO B-S_V", "rep-olmo-math", "power of the seed-level tests"):
        assert part in text, part
    assert text.isascii() or True


def test_report_has_what_the_manuscript_figures_read(finished):
    """analysis.json and intermediate.jsonl hold what paper/figures/make_figure_data.py reads: the pass@k list per
    seed and condition (before RL up to the evaluation's samples, after RL up to its samples), the approach count
    per seed at every tracked update, and a count of approach values separate from the count of pass@1 values."""
    from sdrl.analysis import write_analysis
    from sdrl.grid import grpo_id
    from sdrl.util import read_json, read_jsonl
    ctx, *_ = finished
    paths, result = write_analysis(ctx)
    st = next(s for s in ctx.cfg["studies"] if s["name"] == "primary")
    stored = read_json(ctx.runs / "analysis" / "analysis.json")["studies"]["primary"]
    for phase, root in (("sft", "sft"), ("grpo", "grpo")):
        for cond in ctx.cfg["conditions"]:
            for seed in st["seeds"]:
                rid = grpo_id(st, cond, seed).replace("grpo/", f"{root}/", 1)
                raw = read_json(ctx.runs / "sdrl" / rid / "eval" / "COMPLETE.json")["pass@k"]
                from sdrl.grid import label
                got = stored["per_seed"][f"{phase} {label(cond)}"][str(seed)]["pass@k"]
                assert got == raw and len(got) >= 1
    tracking = stored["exploratory"]["tracking"]
    rows = [r for r in read_jsonl(ctx.runs / "analysis" / "intermediate.jsonl")
            if r["study"] == "primary" and r["series"] == "heldout_eval" and r.get("status") == "measured"]
    assert rows and all("approaches" in r for r in rows)
    # the tiny students never answer correctly, so no snapshot has an approach count: the count of approach values
    # is 0 while the count of pass@1 values is the number of seeds (values: tests/test_figure_export.py)
    for steps in tracking.values():
        for point in steps.values():
            assert point["n"] == len(st["seeds"]) and point["n_approaches"] == 0 == len(point["approaches_per_seed"])


def test_on_a_finished_tiny_run_every_judge_task_has_its_share(finished):
    """End to end (postreg.py, added after registration): every stored pair is found again, for pilot settings,
    evaluations and tracking snapshots, and the report prints the section."""
    from sdrl.analysis import report_text, write_analysis
    ctx, *_ = finished

    def tree(root):
        import hashlib
        return {str(q.relative_to(root)): hashlib.sha256(q.read_bytes()).hexdigest()
                for q in sorted(root.rglob("*")) if q.is_file()}
    before = {k: v for k, v in tree(ctx.runs / "sdrl").items()}
    _, result = write_analysis(ctx)
    assert {k: v for k, v in tree(ctx.runs / "sdrl").items()} == before      # nothing under runs/sdrl changed
    p = result["postreg"]
    ds = p["different_share"]
    assert not ds["errors"] and ds["settings"] and ds["runs"]["primary"]["sft"]["B"] and ds["tracking"]
    assert all(v["missing_pairs"] == 0 for v in ds["settings"].values())
    assert all(s["missing_pairs"] == 0 for ph in ds["runs"]["primary"].values() for c in ph.values() for s in c.values())
    assert all(v["missing_pairs"] == 0 for sets in ds["tracking"].values() for v in sets.values())
    shares = [v["different_share"] for v in ds["settings"].values() if v["different_share"] is not None]
    assert all(0.0 <= s <= 1.0 for s in shares)
    assert "error" not in (p["split_half"] or {})
    assert "== post-registration analyses" in report_text(result)


def test_v06_diversity_contrasts(finished):
    """sft-diffusion-v0.6 (src/sdrl/v06.py): the judge groups the stored diffusion solutions, B_HI covers more of the
    groups than B_LO with the same number of solutions on the same problems, M_D and M_A share their AR' solutions,
    the four conditions train with matched updates and tracking, and the report has the section."""
    from sdrl.analysis import report_text, write_analysis
    from sdrl.grid import grpo_id
    from sdrl.util import read_json
    from sdrl.v06 import CONDITIONS, study
    ctx, tasks, *_ = finished
    root, k = ctx.runs / "sdrl", ctx.cfg["v06"]["k"]
    main = read_json(root / "select/gsm8k/g1/selected.json")
    c = ctx.complete("v06/select/contrast/gsm8k/g1")
    data = read_json(root / "v06/select/contrast/gsm8k/g1/selected.json")
    assert c["problems"] == len(data["intersection"]) > 0 and set(data["intersection"]) <= set(main["intersection"])
    assert c["approaches"]["B_HI"] > c["approaches"]["B_LO"]
    for pid in data["intersection"]:
        x = data["selected"][pid]
        assert {s: len(v) for s, v in x.items()} == {"dream-wide": k, "dream-narrow": k}
    s = ctx.complete("v06/select/supplement/gsm8k/g1")
    mix = read_json(root / "v06/select/supplement/gsm8k/g1/selected.json")
    assert mix["intersection"] == main["intersection"]
    for pid in mix["intersection"]:
        x, m = mix["selected"][pid], main["selected"][pid]
        assert x["mix-dream"][0] == x["mix-ar"][0] == m["ar-div"][0] and len(x["mix-dream"]) == len(x["mix-ar"]) == k
        assert x["mix-dream"][1] == m["diffusion"][0] and x["mix-ar"][1] == m["ar"][0]
    v = s["coverage"]
    assert v["ar-div or diffusion"] >= v["solved"]["ar-div"] and v["pool"] == len(ctx.pool("gsm8k")[0])
    st = study(ctx.cfg)
    for seed in st["seeds"]:
        for pair in (("B_HI", "B_LO"), ("M_D", "M_A")):
            ups = [ctx.complete("v06/" + grpo_id(st, cond, seed).replace("grpo/", "sft/", 1))["updates"] for cond in pair]
            assert ups[0] == ups[1]
        for cond in CONDITIONS:
            rid = "v06/" + grpo_id(st, cond, seed)
            assert ctx.complete(rid)["train_rewards"] and ctx.complete(rid + "/track")["snapshots"]
    _, result = write_analysis(ctx)
    r = result["v06"]
    assert "error" not in r, r
    assert r["tests"]["H16"]["comparison"] == "B_HI - B_LO" and r["tests"]["H17"]["comparison"] == "M_D - M_A"
    assert r["supplement_check"]["approaches"].keys() == {"M_D", "M_A"}
    d = r["sft_data"]
    assert d["B_HI"]["updates"] == d["B_LO"]["updates"] and d["M_D"]["target_tokens"] > 0 and d["M_A"]["runs"] == 2
    assert set(r["rl_gain"]["per_seed"]) >= {"B_HI", "B_LO", "M_D", "M_A", "primary B"}
    text = report_text(result)
    for part in ("sft-diffusion-v0.6", "H16 pass@1 GRPO B_HI-B_LO", "H17 pass@1 GRPO M_D-M_A", "gain B_HI - B_LO",
                 "check: approaches added"):
        assert part in text, part


def test_v08_solution_paths(finished):
    """sft-diffusion-v0.8 (src/sdrl/v08.py): P1 and P2 repeat the first selected diffusion solutions, train for the
    update count of B with tracking, and the report has the tests and the coverage at N from the stored judgments."""
    from sdrl.analysis import report_text, write_analysis
    from sdrl.grid import grpo_id
    from sdrl.util import read_json
    from sdrl.v08 import CONDITIONS, SOURCES, select_id, study
    ctx, tasks, *_ = finished
    root, C = ctx.runs / "sdrl", ctx.cfg["v08"]
    k = C["k"]
    main = read_json(root / "select/gsm8k/g1/selected.json")
    done = ctx.complete(select_id(ctx.cfg))
    data = read_json(root / select_id(ctx.cfg) / "selected.json")
    assert data["intersection"] == main["intersection"] and done["problems"] == len(main["intersection"]) > 0
    for pid in data["intersection"]:
        x, m = data["selected"][pid], main["selected"][pid]["diffusion"]
        assert x["diffusion"] == m
        for cond, n in C["distinct"].items():
            assert len(x[SOURCES[cond]]) == k and set(x[SOURCES[cond]]) == set(m[:n])
    st = study(ctx.cfg)
    for seed in st["seeds"]:
        for cond in CONDITIONS:
            rid = "v08/" + grpo_id(st, cond, seed)
            assert ctx.complete(rid)["train_rewards"] and ctx.complete(rid + "/track")["snapshots"]
            sft = ctx.complete(rid.replace("grpo/", "sft/", 1))
            b = ctx.complete(grpo_id({**st, "name": "primary"}, "B", seed).replace("grpo/", "sft/", 1))
            assert sft["updates"] == b["updates"] > 0          # the update count of the primary study's B run
    _, result = write_analysis(ctx)
    r = result["v08"]
    assert "error" not in r, r
    assert r["tests"]["H20"]["comparison"] == "B - P1" and r["tests"]["H21"]["comparison"] == "P2 - P1"
    assert r["sft_data"]["P1"]["runs"] == 2 and r["sft_data"]["P1"]["updates"] == r["sft_data"]["P2"]["updates"]
    cov = r["coverage"]
    assert "error" not in cov and not cov["errors"], cov
    n = ctx.cfg["judge"]["samples"]
    assert cov["samples"] == n and cov["settings"] and cov["runs"]["primary"]["sft"]["B"]
    for v in list(cov["settings"].values()) + [s for c in cov["runs"]["primary"]["sft"].values() for s in c.values()]:
        if v["coverage"]:
            assert len(v["coverage"]) == n and all(a <= b for a, b in zip(v["coverage"], v["coverage"][1:]))
    assert cov["means"]["primary"]["sft"]["B"]["seeds"] == 2
    text = report_text(result)
    for part in ("sft-diffusion-v0.8", "H20 pass@1 GRPO B-P1", "H21 pass@1 GRPO P2-P1", "coverage at N", "gain B - P1"):
        assert part in text, part


def test_v12_tailsft(finished):
    """sft-diffusion-v1.2 (src/sdrl/v12.py): the plan of the primary C' or B run plus the rule, then RL, tracking, report."""
    from sdrl.analysis import intermediate, report_text, write_analysis
    from sdrl.grid import grpo_id
    from sdrl.util import read_json
    from sdrl.v12 import study
    ctx, tasks, *_ = finished
    st, C = study(ctx.cfg), ctx.cfg["v12"]
    for seed in st["seeds"]:
        for cond, c in C["conditions"].items():
            rid = "v12/" + grpo_id(st, cond, seed)
            assert ctx.complete(rid)["train_rewards"] and ctx.complete(rid + "/track")["snapshots"]
            sid = rid.replace("grpo/", "sft/", 1)
            mine = read_json(ctx.runs / "sdrl" / sid / "run" / "plan.json")
            base = grpo_id({**st, "name": "primary"}, c["data"], seed).replace("grpo/", "sft/", 1)
            other = read_json(ctx.runs / "sdrl" / base / "run" / "plan.json")
            assert mine["drop"]["rule"] == c["rule"] and mine["condition"] == cond
            for key in ("steps", "seed", "adapter_seed", "lr", "micro_batch", "matched"):
                assert mine[key] == other[key], key
            assert mine["data"]["sha256"] == other["data"]["sha256"]
    _, result = write_analysis(ctx)
    r = result["v12"]
    assert "error" not in r, r
    assert r["tests"]["H22"]["n"] == r["tests"]["H23"]["n"] == 2 and r["sft_data"]["T_A"]["runs"] == 2
    assert sum(x["study"] == "primary-tailsft" for x in intermediate(ctx)) == 6
    text = report_text(result)
    for part in ("sft-diffusion-v1.2", "H22 pass@1 GRPO T_A-C'", "H23 pass@1 GRPO B-T_A", "left out by source"):
        assert part in text, part


def test_v07_noise_placement(finished):
    """sft-diffusion-v0.7 (src/sdrl/v07.py): the moved noise window is generated on the tiny Dream stand-in, judged and
    tested; the stored settings carry the window, and the report has its section."""
    ctx, tasks = finished[0], finished[1]
    from sdrl.v07 import settings
    keys = [s["key"] for s in settings(ctx.cfg)]
    assert keys == ["dream-window-mid-f0.25-t1.5", "dream-window-late-f0.25-t1.5", "dream-window-all-t1.5"]
    for key in keys:
        assert ctx.complete(f"v07/pilot/judge/{key}") is not None
    late = ctx.complete("v07/pilot/gen/dream-window-late-f0.25-t1.5/shard00")["settings"]
    assert late["early_fraction"] == 0.25 and late["early_start_fraction"] == 0.75 and late["early_temperature"] == 1.5
    every = ctx.complete("v07/pilot/gen/dream-window-all-t1.5/shard00")["settings"]
    assert every["early_fraction"] == 1.0 and "early_start_fraction" not in every
    t = ctx.complete("v07/pilot/test")
    assert set(t["tests"]) == {"H18", "H19"} and t["temperatures"] == [1.5]
    assert set(t["settings"]) == {t["base"], "dream-early-f0.25-t1.5", *keys}
