"""The Planned Diffusion follow-up end to end on tiny CPU models (configs/smoke.json with planned enabled): the main
queue runs first (as in test_e2e_tiny), trigger T2 fires on its result (random tiny students: H1/H2 not supported),
and the follow-up runs through the same worker loop: annotation (a scripted stand-in for Qwen3-14B, one in three
annotations changes the text and is discarded), the PD generator fine-tune (Eq. 10), the PD pilot and its gate, PD
generation, the four-source intersection, and the B, C', D, B_PD students; then the report and the status screen.
Random tiny models never write a valid plan, so generation rows are replaced by correct solutions as in
test_e2e_tiny."""
import json

import pytest

from conftest import make_data, make_dream, smoke_config


def correct_variants(problem, j):
    a, b = problem["question"].split("has ")[1].split(" apples")[0], problem["question"].split("buys ")[1].split(" ")[0]
    gold = problem["gold"]
    forms = [f"Start with {a}. Add {b}: {a} + {b} = {gold}.\n#### {gold}",
             f"Take away {b} from {gold}: {gold} - {b} = {a}, so it is {gold}.\n#### {gold}",
             f"Twice nothing: {b} * 1 + {a} = {gold}\n#### {gold}",
             f"We need the sum {a} plus {b}, which is {gold}.\n#### {gold}"]
    return forms[j % len(forms)]


def annotator():
    calls = {"n": 0}

    def annotate(items, seeds):
        out = []
        for question, solution in items:
            calls["n"] += 1
            first, last = solution.rsplit("\n", 1)
            if calls["n"] % 3 == 0:
                first = first + " extra"          # text changed: discarded by the validator
            out.append(f'<async topic="add apples">{first}</async>\n<sync/>\n<async topic="final answer">{last}</async>')
        return out
    return annotate


@pytest.fixture(scope="module")
def finished(tiny, tmp_path_factory):
    import sdrl.measure as measure
    from sdrl.grid import Context, build_queue, deep_update, run_queue
    from sdrl.judge import FakeJudge
    from sdrl.scoring import score, verified
    root = tmp_path_factory.mktemp("pd-e2e")
    make_data(root)
    dream = make_dream(root / "dream", tiny["tokenizer"], seed=3, positions=2048)
    cfg = smoke_config({**tiny, "dream": dream}, root)
    # v0.6 off: this fixture has one solution per approach, so no problem qualifies (tests/test_e2e_tiny.py runs it)
    cfg = deep_update(cfg, {"v06": {"enabled": False}, "planned": {"enabled": True, "task": "gsm8k", "max_new": 300, "plan_tokens": 24,
                                        "batch": 8, "annotate": {"shard_problems": 4, "batch": 2},
                                        "pilot": {"plan_temperature": [1.0], "content_temperature": [0.2, 0.6]}}})
    ctx = Context(cfg, root=root)
    ctx.judge_factory = FakeJudge
    ctx.annotator_factory = annotator
    real = measure.generate_shard
    names = []

    def wrapped(runtime, problems, **kw):
        rows, seconds = real(runtime, problems, **kw)
        name = kw["generator"]
        names.append(name)
        for r in rows:
            p = next(x for x in problems if x["id"] == r["pid"])
            infill = "infill" in name
            if r["j"] % 2 and not infill:
                continue
            if name == "ar" and int(p["id"].split(":")[-1]) % 3 == 0:
                continue
            same = name.startswith("pilot:dream-") and not infill
            r["text"] = correct_variants(p, 0 if same else (r["j"] if infill else r["j"] // 2))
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
    return ctx, build_queue(ctx), done, logs, names


def test_follow_up_triggered_and_finished(finished):
    ctx, tasks, done, logs, names = finished
    left = [t["id"] for t in tasks if not ctx.done(t)]
    assert not left, (left[:5], logs[-20:])
    trig = json.loads((ctx.runs / "sdrl" / "planned" / "trigger.json").read_text())
    assert trig["triggers"] == ["T2"] and trig["T1"]["fired"] is False
    pd = [t for t in tasks if t["id"].startswith("planned/")]
    assert {t["block"] for t in pd} == {"pd-prep", "pd-pilot", "pd-generate", "pd-students"}
    assert any(n.startswith("pd-pilot:") for n in names) and "planned" in names


def test_generator_annotation_pilot_and_selection(finished):
    ctx, *_ = finished
    g = ctx.complete("planned/gen-sft/gsm8k")
    assert g["annotated"] > 0 and 0.5 <= g["kept_share"] < 1 and g["examples"] == g["kept"]
    assert g["updates"] == ctx.complete("gen-sft/diffusion/gsm8k")["updates"]
    rows = [json.loads(x) for x in (ctx.runs / "sdrl" / "planned/gen-sft/gsm8k" / "sft-data.jsonl").read_text().splitlines()]
    assert all(len(r["target_ids"]) == len(r["types"]) <= 300 for r in rows)
    d = json.loads((ctx.runs / "sdrl" / "planned" / "decision.json").read_text())
    assert d["chosen"] in d["stats"] and d["ar_prime"] == ctx.complete("pilot/decide")["decision"]["ar_prime"]["chosen"]
    plans = (ctx.runs / "sdrl" / "planned/pilot/gen" / d["chosen"] / "shard00" / "plans.jsonl").read_text().splitlines()
    assert plans and all("reason" in json.loads(x) for x in plans)
    sel = ctx.complete("planned/select/gsm8k/g1")
    assert sel["sources"] == ["diffusion", "ar", "ar-div", "planned"] and sel["intersection"] > 0
    picked = json.loads((ctx.runs / "sdrl" / "planned/select/gsm8k/g1" / "selected.json").read_text())
    assert all(set(v) == {"diffusion", "ar", "ar-div", "planned"} for v in picked["selected"].values())


def test_students_and_report(finished):
    ctx, tasks, *_ = finished
    from sdrl.analysis import report_text, write_analysis
    sft = {t["params"]["condition"]: t["id"] for t in tasks
           if t["kind"] == "sft" and t["id"].startswith("planned/") and t["params"]["seed"] == 1}
    assert set(sft) == {"B", "Cp", "D", "B_PD"}
    b = ctx.complete(sft["B_PD"])
    assert b["matched"] is None and "planned" in b["sources"]
    for cond in ("D", "Cp"):
        c = ctx.complete(sft[cond])
        assert c["matched"]["to"] == "B_PD"
        updates = c["updates"]
        assert updates == b["updates"]
    _, result = write_analysis(ctx)
    text = report_text(result)
    assert "Planned Diffusion follow-up" in text and "H5a pass@1 GRPO B_PD-C'" in text and "H6 SFT approaches" in text
    assert "primary-pd" not in result["studies"]          # the registered main analysis is unchanged
    from sdrl.grid import format_status, status
    from sdrl.lease import Leases
    screen = format_status(status(ctx, Leases(ctx.runs)), gpus=[], host="here", width=140)
    assert "screen counts disagree" not in screen and "does not add up" not in screen
