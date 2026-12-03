"""The whole queue on tiny CPU models with configs/smoke.json: data, both generator fine-tunes (masked diffusion and
CE), the generator pilot (Dream-interface diffusion_generate, AR sampling, the sequential "different method" prompt),
the judge (FakeJudge: same approach = same equation set), the decision with a failed gate, the answer-conditioned
infilling pilot (it passes), the main generation from three sources, the three-way intersection, SFT A, B, C, C', D, E
(E with the GEM loss), GRPO with snapshots, evaluation (16 / 64-style samples, AUC), tracking, judge calibration,
analysis, report and status. Random tiny models never answer correctly, so the generation step is wrapped: after the
real sampling, some rows are replaced with correct solutions whose equation sets differ (or, for Dream in the
standard pilot, are all the same), which drives the gate and lets selection and the conditions be exercised."""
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
            if r["j"] % 2:
                continue
            if name == "ar" and int(p["id"].split(":")[-1]) % 3 == 0:
                continue                           # plain AR: no correct sample on these problems
            same = name.startswith("pilot:dream-") and "infill" not in name
            r["text"] = correct_variants(p, 0 if same else r["j"] // 2)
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
        if t["kind"] == "grpo":
            assert [s["step"] for s in c["snapshots"]] == [1, 2]
        if t["kind"] == "track":
            assert [s["step"] for s in c["snapshots"]] == [1, 2]
    j = ctx.complete(next(t["id"] for t in tasks if t["id"].endswith("/track/judge")))
    assert set(j["sets"]) == {"u1", "u2"}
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
                 "H3 SFT approaches", "H4 AUC", "sec. pass@1 GRPO B > E", "exploratory: every 32", "judge calibration"):
        assert part in text, part
    screen = format_status(status(ctx, Leases(ctx.runs)), gpus=[], host="here", width=140)
    assert "not finished 0 of" in screen and "screen counts disagree" not in screen
    assert "generator pilot and approach judge" in screen and "main study uses: Dream" in screen
    assert "judge calibration" in screen
