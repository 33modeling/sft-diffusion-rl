"""Planned Diffusion follow-up (src/sdrl/planned.py, grid.planned_*): annotation validator, layout and attention
mask, the Eq. 10 loss, the sampler (Algorithm 1) on the tiny remote-code diffusion model, the triggers T1 / T2, and
that the main queue is unchanged while no trigger fired. CPU only, nothing downloaded."""
import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SOLUTION = ("The roots satisfy $x^2-5x+6=0$, which factors as $(x-2)(x-3)=0$. So the roots are $2$ and $3$, and "
            "their product is $6$. The answer is $\\boxed{6}$.")
GOOD = ('<async topic="factor quadratic">The roots satisfy $x^2-5x+6=0$, which factors as $(x-2)(x-3)=0$.</async>\n'
        '<sync/>\n<async topic="multiply roots">So the roots are $2$ and $3$, and their product is $6$.</async>\n'
        '<async topic="final answer">The answer is $\\boxed{6}$.</async>')


def words(text):
    return len(text)          # a stand-in token counter: one token per character


# ---------------------------------------------------------------- validator
def test_validator_keeps_good_and_rejects_malformed():
    from sdrl.planned import validate
    its, reason = validate(SOLUTION, "<think>\n</think>\n" + GOOD, words)
    assert reason is None and [len(i) for i in its] == [1, 2]
    assert its[0][0]["topic"] == "factor quadratic" and its[1][1]["n"] == math.ceil(len("The answer is $\\boxed{6}$.") / 10)
    bad = {
        "changed": GOOD.replace("product", "sum"),
        "outside": "Note: " + GOOD,
        "unbalanced": GOOD.replace("their product is $6$.</async>", "their product is $6$."),
        "generic": GOOD.replace("multiply roots", "step 2"),
        "long topic": GOOD.replace("multiply roots", "multiply the two roots"),
        "nested": GOOD.replace("So the roots", "<async topic=\"x y\">So the roots"),
        "none": SOLUTION,
    }
    for name, text in bad.items():
        its, reason = validate(SOLUTION, text, words)
        assert its is None and reason, name
    # a piece of more than 200 tokens is rejected (N <= 20)
    its, reason = validate(SOLUTION, GOOD, lambda t: 500)
    assert its is None and "tokens" in reason
    # a short piece in the middle (fewer than 5 words) fails; the last one may be short
    mid = ('<async topic="factor quadratic">The roots satisfy $x^2-5x+6=0$, which factors as $(x-2)(x-3)=0$.</async>'
           '<async topic="read roots">So the roots are $2$ and $3$,</async><async topic="multiply roots">and their '
           'product is $6$.</async><async topic="final answer">The answer is $\\boxed{6}$.</async>')
    assert validate(SOLUTION, mid, words)[0] is not None
    mid2 = mid.replace('and their product is $6$.</async><async topic="final answer">',
                       'and their product</async><async topic="final answer">is $6$. ')
    its, reason = validate(SOLUTION, mid2, words)
    assert its is None and "words" in reason


# ---------------------------------------------------------------- layout and attention
class CharCodec:
    def __init__(self):
        from sdrl.planned import Codec
        self.c = Codec(lambda t: [ord(ch) for ch in t], fill_id=1, mask_id=2)


def example():
    from sdrl.planned import build_example, validate
    its, _ = validate(SOLUTION, GOOD, words)
    return its, build_example(its, CharCodec().c, seed=7, pid="p")


def test_layout_plan_then_chunks_and_n_matches_slots():
    from sdrl.planned import BODY, PLAN, TAG, UNIT, parse_plan
    its, ex = example()
    assert len(ex["plan"]) == 2 and ex["plan"][0].endswith("<sync/>") and ex["plan"][1].endswith("<eos/>")
    for i, plan in enumerate(ex["plan"]):
        entries, last = parse_plan(plan)
        assert last == (i == 1) and [t for t, _ in entries] == [c["topic"] for c in its[i]]
        for c, (_, n) in enumerate(entries):
            body = [k for k, (ty, it, ch) in enumerate(zip(ex["types"], ex["iters"], ex["chunks"]))
                    if ty == BODY and it == i and ch == c]
            assert len(body) == n * UNIT                     # N counts slots in units of 10
            text = "".join(chr(ex["ids"][k]) for k in body if ex["ids"][k] != 1)
            assert text == its[i][c]["text"]
    # order: plan of an iteration, then its chunks (tags around bodies)
    first_tag = ex["types"].index(TAG)
    assert set(ex["types"][:first_tag]) == {PLAN}
    # the stripped text gives the solution back (whitespace-normalized)
    from sdrl.planned import norm_space, strip_text
    assert norm_space(strip_text([[c["text"] for c in it] for it in its])) == norm_space(SOLUTION)


def test_attention_rules_dense_and_pdsa():
    from sdrl.planned import BODY, NONE, PLAN, PROMPT, TAG, attention, batch_examples
    _, ex = example()
    item = {"prompt_ids": [5, 6, 7], "target_ids": ex["ids"], "types": ex["types"], "iters": ex["iters"],
            "chunks": ex["chunks"]}
    short = {**item, "prompt_ids": [5], "target_ids": ex["ids"][:30], "types": ex["types"][:30],
             "iters": ex["iters"][:30], "chunks": ex["chunks"][:30]}
    ids, types, iters, chunks = batch_examples([item, short], pad_id=0)
    for dense in (True, False):
        a = attention(types, iters, chunks, dense=dense)[:, 0]
        b, length = types.shape
        for r in range(b):
            for q in range(length):
                for k in range(length):
                    tq, tk = int(types[r, q]), int(types[r, k])
                    iq, ik = int(iters[r, q]), int(iters[r, k])
                    if q == k:
                        expect = True
                    elif tk == NONE:
                        expect = False
                    elif tq == PROMPT:
                        expect = tk == PROMPT
                    elif tq == PLAN:
                        expect = k < q
                    elif tq in (TAG, BODY):
                        expect = tk == PROMPT or ik < iq or (tk == PLAN and ik == iq) or (
                            tk in (TAG, BODY) and ik == iq and (dense or int(chunks[r, q]) == int(chunks[r, k])))
                    else:
                        expect = False
                    assert bool(a[r, q, k]) == expect, (dense, r, q, k)
    # plan tokens never see later positions (causal), content of iteration 0 never sees iteration 1
    a = attention(types, iters, chunks)[0, 0]
    plan = (types[0] == PLAN).nonzero().flatten()
    assert not a[plan[0], plan[0] + 1:].any()


# ---------------------------------------------------------------- loss
class Toy(nn.Module):
    def __init__(self, vocab=300, h=6):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(vocab, h)
        self.head = nn.Linear(h, vocab, bias=False)
        self.calls = []

    def hidden(self, x, attention, positions):
        self.calls.append(x.clone())
        return self.emb(x)


def test_eq10_loss_by_hand():
    from sdrl.planned import BODY, PLAN, PROMPT, TAG, planned_loss
    model = Toy()
    ids = torch.tensor([[9, 10, 11, 12, 13, 14, 15, 16]])
    types = torch.tensor([[PROMPT, PROMPT, PLAN, PLAN, TAG, BODY, BODY, TAG]])
    masked = torch.tensor([[0, 0, 0, 0, 0, 1, 0, 0]]).bool()
    t = torch.tensor([0.25])
    per_seq, rec = planned_loss(model.hidden, model.head, ids, types, t, masked, mask_id=2, attention_mask=None,
                                position_ids=None)
    x = model.calls[-1]
    assert x.tolist() == [[9, 10, 11, 12, 13, 2, 15, 16]]
    logits = model.head(model.emb(x))[0]
    nll = lambda i: -torch.log_softmax(logits[i - 1], -1)[ids[0, i]].item()   # noqa: E731
    expected = (nll(2) + nll(3) + nll(5) / 0.25) / 6     # plan CE + masked body CE / t, over |Y| = 6 positions
    assert math.isclose(per_seq.item(), expected, rel_tol=1e-5)
    assert rec["plan_tokens"] == 2 and rec["masked"] == 1
    with pytest.raises(ValueError):
        planned_loss(model.hidden, model.head, ids, types, t, torch.tensor([[0, 0, 1, 0, 0, 0, 0, 0]]).bool(),
                     mask_id=2, attention_mask=None, position_ids=None)


@pytest.fixture(scope="module")
def long_dream(tiny, tmp_path_factory):
    """The tiny diffusion model with 2,048 positions (character-level tags make long sequences)."""
    from conftest import make_dream
    return make_dream(tmp_path_factory.mktemp("pd") / "dream", tiny["tokenizer"], seed=3, positions=2048)


def dream_runtime(path):
    from sdrl.runtime import load
    return load("diffusion", path, {"device": "cpu", "dtype": "bfloat16", "cpu_dtype": "float32"},
                lora_cfg={"targets": ["q_proj", "v_proj"], "rank": 2, "alpha": 4}, adapter_seed=1, task="gsm8k")


def test_training_step_on_tiny_dream(long_dream):
    """One planned SFT step (train.SFTRun objective "planned") on the tiny diffusion model: finite loss, gradients
    only in the adapter."""
    from sdrl.planned import Codec, build_example
    from sdrl.train import SFTRun
    from sdrl.util import sha256_file, write_jsonl
    import tempfile
    rt = dream_runtime(long_dream)
    codec = Codec(rt.encode, rt.fill_id, rt.mask_id)
    its = [[{"topic": "add apples", "text": "He has 2 + 3 = 5."}], [{"topic": "final answer", "text": "#### 5"}]]
    ex = build_example(its, codec, seed=1, pid="x")
    p = rt.prompt_ids({"question": "2+3?"})
    with tempfile.TemporaryDirectory() as d:
        rows = [{"pid": "x", "source": "r", "prompt_ids": p, "target_ids": ex["ids"], "types": ex["types"],
                 "iters": ex["iters"], "chunks": ex["chunks"]}] * 2
        write_jsonl(Path(d) / "data.jsonl", rows)
        plan = {"kind": "sft", "objective": "planned", "seed": 1, "adapter_seed": 1, "lr": 1e-3, "clip": 1.0,
                "micro_batch": 1, "dense": True, "data": {"file": str(Path(d) / "data.jsonl"),
                                                          "sha256": sha256_file(Path(d) / "data.jsonl")},
                "steps": [[0, 1], [1, 0]], "checkpoint_every": 1}
        before = rt.policy_hash()
        res = SFTRun(rt, plan, Path(d) / "run").run()
        assert res["updates"] == 2 and math.isfinite(res["loss_last"]) and rt.policy_hash() != before


# ---------------------------------------------------------------- sampler
def scripted(rt, plans):
    """plan_draw that writes plans[iteration] token by token (the same for every row)."""
    ids = [rt.encode(p) for p in plans]

    def draw(r, row):
        return ids[row.iteration][len(row.plan_ids)]
    return draw


@pytest.mark.parametrize("dense", [True, False])
def test_sampler_two_iterations_on_tiny_dream(long_dream, dense):
    from sdrl.planned import BODY, PLAN, TAG, Codec, PlannedSampler, build_example
    rt = dream_runtime(long_dream)
    plans = ["<promise><topic>add apples</topic>1</promise><promise><topic>check sum</topic>2</promise><sync/>",
             "<promise><topic>final answer</topic>1</promise><eos/>"]
    sampler = PlannedSampler(rt, plan_draw=scripted(rt, plans))
    prompts = [rt.prompt_ids({"question": "2+3?"}), rt.prompt_ids({"question": "What is 12 + 30 in total?"})]
    torch.manual_seed(0)
    outs = sampler.sample(prompts, [5, 6], max_new=400, plan_temperature=1.0, content_temperature=0.6, dense=dense,
                          batch_seqs=2)
    for o in outs:
        assert o["finished"] and o["iterations"] == 2 and o["chunks"] == 3 and o["plan"] == plans, o["reason"]
        assert rt.mask_id not in o["tagged_ids"]
        # the sampled layout is the training layout of the same plan (types per position)
        its = [[{"topic": "add apples", "text": "x"}, {"topic": "check sum", "text": "y" * 15}],
               [{"topic": "final answer", "text": "z"}]]
        ex = build_example(its, Codec(rt.encode, rt.fill_id, rt.mask_id), seed=0, pid="p")
        assert o["types"] == ex["types"]
        assert o["types"].count(BODY) == 40 and set(o["types"]) == {PLAN, TAG, BODY}
        assert rt.fill_id not in o["response_ids"]


def test_sampler_unparsable_plan_is_unfinished(long_dream):
    from sdrl.planned import PlannedSampler
    rt = dream_runtime(long_dream)
    sampler = PlannedSampler(rt)          # random tiny model: no valid plan
    outs = sampler.sample([rt.prompt_ids({"question": "1+1?"})] * 3, [1, 2, 3], max_new=60, plan_temperature=1.0,
                          content_temperature=0.2, plan_tokens=20, batch_seqs=3)
    assert all(not o["finished"] and o["reason"] for o in outs)
    bad = PlannedSampler(rt, plan_draw=scripted(rt, ["<promise><topic>x</topic>99</promise><eos/>"]))
    o = bad.sample([rt.prompt_ids({"question": "1+1?"})], [1], max_new=300, plan_temperature=1.0,
                   content_temperature=0.2)[0]
    assert not o["finished"] and o["reason"] == "plan does not parse"     # N outside 1..20


# ---------------------------------------------------------------- triggers and queue
@pytest.fixture
def ctx(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


def fresh(c):
    return type(c)(c.cfg, root=c.root)


def write(c, tid, value):
    from sdrl.util import write_json
    write_json(c.runs / "sdrl" / tid / "COMPLETE.json", value)


def main_queue(c):
    """The queue without the sft-diffusion-v0.3, v0.4 and v0.5 additions (v03/..., v04/..., v05/..., v06/...;
    tests/test_v03.py, tests/test_v04.py, tests/test_v05.py)."""
    from sdrl.grid import build_queue
    return [t for t in build_queue(c) if not t["id"].startswith(("v03/", "v04/", "v05/", "v06/", "v07/", "v08/", "v10/", "v12/", "v13/", "v14/"))]


def test_no_trigger_no_change_then_t1(ctx):
    from sdrl.grid import planned_trigger
    build_queue = main_queue
    base = build_queue(ctx)
    assert len(base) == 3150 and not any(t["id"].startswith("planned/") for t in base)
    assert planned_trigger(ctx)["fired"] is False
    write(ctx, "pilot/decide", {"decision": {"gate": {"passed": False}, "ar_prime": {"chosen": "ar-t1.2"}}})
    write(ctx, "pilot/final", {"final": {"diffusion": "dream-entropy-at0-t1", "negative": False}})
    c2 = fresh(ctx)
    q2 = build_queue(c2)
    assert not planned_trigger(c2)["fired"] and not any(t["id"].startswith("planned/") for t in q2)
    # T1: the gate failed twice -> the PD tasks are appended; every earlier task is unchanged
    write(ctx, "pilot/final", {"final": {"diffusion": "dream-entropy-at0-t1", "negative": True,
                                         "outcome": "gate failed twice"}})
    c3 = fresh(ctx)
    q3 = build_queue(c3)
    trig = planned_trigger(c3)
    assert trig["fired"] and trig["triggers"] == ["T1"]
    assert q3[:len(q2)] == q2
    pd = q3[len(q2):]
    ids = {t["id"] for t in q3}
    assert all(t["id"].startswith("planned/") for t in pd) and all(d in ids for t in pd for d in t["deps"])
    by = {t["id"]: t for t in pd}
    assert by["planned/trigger"]["deps"] == []
    assert len([t for t in pd if t["kind"] == "pd_annotate"]) == 15
    assert {t["params"]["key"] for t in pd if t["kind"] == "pd_gen" and t["params"]["on"] == "pilot"} == {
        "pd-pt0.6-ct0.2", "pd-pt0.6-ct0.6", "pd-pt1-ct0.2", "pd-pt1-ct0.6", "pd-pt1.2-ct0.2", "pd-pt1.2-ct0.6"}
    assert "pilot/decide" in by["planned/pilot/decide"]["deps"]
    sel = by["planned/select/math/g1"]["deps"]
    assert {d.split("/")[1] for d in sel if d.startswith("gen/")} == {"diffusion", "ar", "ar-div"}
    assert any(d.startswith("planned/gen/math/") for d in sel)
    sft = [t for t in pd if t["kind"] == "sft"]
    assert len(sft) == 4 * 8 and {t["params"]["condition"] for t in sft} == {"B", "Cp", "D", "B_PD"}
    assert all(t["params"]["study"] == "primary-pd" and t["params"]["match"] == "B_PD" for t in sft)
    assert by["planned/sft/qwen2.5-1.5b/math/B_PD/s11"]["deps"] == ["data/math", "planned/select/math/g1"]
    assert "planned/grpo/qwen2.5-1.5b/math/D/s88/eval/judge" in by and not any(t["kind"] == "track" for t in pd)
    assert {t["block"] for t in pd} == {"pd-prep", "pd-pilot", "pd-generate", "pd-students"}


def eval_values(c, values):
    """GRPO evaluations of the primary study: values[cond] = list of pass@1 (one per seed)."""
    from sdrl.grid import grpo_id
    st = next(s for s in c.cfg["studies"] if s["name"] == "primary")
    for cond, vals in values.items():
        for seed, v in zip(st["seeds"], vals):
            write(c, grpo_id(st, cond, seed) + "/eval", {"pass@1": v})


def test_t2_fires_only_when_h1_or_h2_not_supported(ctx):
    from sdrl.grid import planned_trigger
    build_queue = main_queue
    base = [t["id"] for t in build_queue(ctx)]
    up = [0.30 + 0.01 * k for k in range(8)]
    eval_values(ctx, {"B": [v + 0.05 + 0.001 * k for k, v in enumerate(up)], "D": up})
    c = fresh(ctx)
    assert "not finished" in planned_trigger(c)["T2"]["state"] and not planned_trigger(c)["fired"]
    eval_values(ctx, {"Cp": up})
    c = fresh(ctx)
    trig = planned_trigger(c)
    assert trig["T2"]["H1"]["supported"] is True and trig["T2"]["H2"]["supported"] is True and not trig["fired"]
    assert [t["id"] for t in build_queue(c)] == base
    # B no better than C' on half the seeds: H2 not supported -> T2 fires
    eval_values(ctx, {"Cp": [v + (0.10 if k % 2 else 0.0) for k, v in enumerate(up)]})
    c = fresh(ctx)
    trig = planned_trigger(c)
    assert trig["fired"] and trig["triggers"] == ["T2"] and trig["T2"]["H2"]["supported"] is False, trig
    ids = [t["id"] for t in build_queue(c)]
    assert ids[:len(base)] == base and len(ids) > len(base)
    # the same test as the report: analysis.primary_family on the same files
    from sdrl.analysis import collect, primary_family
    values = {k: v for k, v in collect(c).items() if k[0] == "primary"}
    fam = primary_family(values, "primary", c.cfg["studies"][0]["seeds"])
    assert fam["H2"]["p_holm"] == trig["T2"]["H2"]["p_holm"]


def test_recorded_trigger_persists_and_disabled_means_never(ctx):
    from sdrl.grid import Context, build_queue, planned_trigger
    write(ctx, "planned/trigger", {"triggers": ["T1"]})
    c = fresh(ctx)
    assert planned_trigger(c)["fired"] and any(t["id"] == "planned/trigger" for t in build_queue(c))
    cfg = dict(c.cfg)
    cfg["planned"] = {**cfg["planned"], "enabled": False}
    c2 = Context(cfg, root=ROOT)
    c2.runs = c.runs
    assert not planned_trigger(c2)["fired"] and len(main_queue(c2)) == 3150


def test_annotation_kept_below_half_stops_with_a_message(ctx):
    from sdrl.grid import PlannedStop, annotate_shards, build_queue, run_pd_gen_sft
    from sdrl.planned import PROMPT_VERSION
    from sdrl.util import write_json, write_jsonl
    n = len(annotate_shards(ctx, "math"))
    for kk in range(n):
        d = ctx.runs / "sdrl" / f"planned/annotate/math/shard{kk:02d}"
        d.mkdir(parents=True, exist_ok=True)
        write_jsonl(d / "annotations.jsonl", [{"pid": f"p{kk}-{i}", "ok": i < 4, "reason": None if i < 4 else
                                               "text changed", "iterations": None, "prompt_version": PROMPT_VERSION}
                                              for i in range(10)])
        write_json(d / "COMPLETE.json", {"prompt_version": PROMPT_VERSION})
    t = {"id": "planned/gen-sft/math", "params": {"task": "math"}}
    with pytest.raises(PlannedStop, match="40.0%"):
        run_pd_gen_sft(ctx, t, ctx.runs / "x")


def test_status_shows_pd_stages(ctx):
    from sdrl.grid import format_status, status
    from sdrl.lease import Leases
    write(ctx, "pilot/final", {"final": {"negative": True}})
    c = fresh(ctx)
    screen = format_status(status(c, Leases(c.runs)), gpus=[], host="here", width=140)
    assert any(l.startswith(" PD ") for l in screen.splitlines()) and "screen counts disagree" not in screen and "does not add up" not in screen
    lines = screen.rstrip("\n").splitlines()
    assert lines[1] == "counts: one = one experiment run"


# ---------------------------------------------------------------- pd-annotate-v2 (2026-12-19)
V2_SOLUTION = ("We need $f(2)$ where $f(x) = x^2 + 1$. Substituting gives\n$$f(2) = 2^2 + 1 = 5.$$\n"
               "Check: $4 + 1 = 5$ holds. The answer is $\\boxed{5}$.")


def test_v2_units_rejoin_to_the_original_and_keep_math_whole():
    from sdrl.planned import norm_space, split_units
    units = split_units(V2_SOLUTION)
    assert norm_space(" ".join(units)) == norm_space(V2_SOLUTION)
    assert any(u.startswith("$$") and u.endswith("$$") for u in units)
    assert all(u.count("$") % 2 == 0 for u in units)


def test_v2_answer_is_rendered_from_the_original_text():
    from sdrl.planned import render_annotation, split_units, validate
    n = len(split_units(V2_SOLUTION))
    answer = f"1-{n - 1}: evaluate polynomial\nSYNC\n{n}: final answer"
    its, reason = validate(V2_SOLUTION, render_annotation(V2_SOLUTION, answer), lambda t: len(t.split()))
    assert reason is None and its[-1][0]["topic"] == "final answer"


def test_v2_rejects_gaps_and_keeps_topic_rule():
    import pytest
    from sdrl.planned import render_annotation, split_units, validate
    n = len(split_units(V2_SOLUTION))
    with pytest.raises(ValueError):
        render_annotation(V2_SOLUTION, f"1: start\n3-{n}: rest")
    its, reason = validate(V2_SOLUTION, render_annotation(V2_SOLUTION, f"1-{n}: evaluate the given polynomial"),
                           lambda t: 5)
    assert its is None and reason.startswith("topic with 4 words")


def test_v2_prompt_numbers_every_sentence_and_v1_markup_passes_through():
    from sdrl.planned import annotate_messages, render_annotation, split_units
    text = annotate_messages("Find f(2).", V2_SOLUTION)[0]["content"]
    assert f"[{len(split_units(V2_SOLUTION))}]" in text and "Copy the solution" not in text
    markup = '<async topic="x y">a b c d e</async>'
    assert render_annotation("a b c d e", markup) == markup


# ---------------------------------------------------------------- pd-render-v2 (2026-12-20): repairs in code
R_SOLUTION = ("First we write the equation as $x^2 - 5x + 6 = 0$. It factors as $(x-2)(x-3) = 0$. "
              "Ok. So the two roots are $2$ and $3$ here. Their product is $6$ in the end. The answer is $\\boxed{6}$.")


def _words(text):
    return len(text.split())


def test_tidy_render_repairs_format_labels_and_short_pieces_but_never_the_text():
    from sdrl.planned import norm_space, split_units, tidy_render, validate
    n = len(split_units(R_SOLUTION))
    assert n == 6
    answer = ("Answer:\n- **1-2**: Rewrite the quadratic equation in factored form\nSYNC.\n"
              "3: note\n4-5: multiply the two roots together\n6: final answer")
    markup, repairs = tidy_render(R_SOLUTION, answer)
    its, reason = validate(R_SOLUTION, markup, _words)
    assert reason is None, reason
    pieces = [c for it in its for c in it]
    assert norm_space(" ".join(c["text"] for c in pieces)) == norm_space(R_SOLUTION)
    assert [c["topic"] for c in pieces] == ["Rewrite quadratic equation", "multiply two roots", "final answer"]
    assert pieces[1]["text"].startswith("Ok.")          # the one-word sentence joined the next piece
    assert {"skipped line", "label", "short piece"} <= set(repairs)


def test_tidy_render_fills_small_gaps_and_overlaps_and_rejects_large_ones():
    import pytest
    from sdrl.planned import tidy_render, validate
    markup, repairs = tidy_render(R_SOLUTION, "1-2: factor quadratic\n4-5: multiply roots")    # 3 skipped, 6 left
    its, reason = validate(R_SOLUTION, markup, _words)
    assert reason is None and {"gap", "tail"} <= set(repairs)
    markup, repairs = tidy_render(R_SOLUTION, "1-3: factor quadratic\n2-6: multiply roots")
    assert "overlap" in repairs and validate(R_SOLUTION, markup, _words)[1] is None
    with pytest.raises(ValueError):
        tidy_render(R_SOLUTION, "1: factor quadratic")                    # 5 sentences uncovered
    with pytest.raises(ValueError):
        tidy_render(R_SOLUTION, "1: factor quadratic\n6: final answer")   # gap of 4
    with pytest.raises(ValueError):
        tidy_render(R_SOLUTION, "1-2 factor quadratic")                   # no separator


def test_tidy_render_generic_label_still_rejected():
    from sdrl.planned import tidy_render, validate
    markup, _ = tidy_render(R_SOLUTION, "1-6: step 1")
    assert validate(R_SOLUTION, markup, _words)[1].startswith("generic")


def test_short_piece_alone_between_syncs_joins_the_next_and_drops_the_sync():
    from sdrl.planned import parse_annotation, tidy_render
    markup, repairs = tidy_render(R_SOLUTION, "1-2: factor quadratic\nSYNC\n3: note\nSYNC\n4-6: multiply roots")
    its = parse_annotation(markup)
    assert len(its) == 2 and its[1][0]["text"].startswith("Ok.") and repairs == ["short piece"]


def test_stored_answers_are_read_again(ctx, monkeypatch):
    import sdrl.grid as grid
    from sdrl.planned import RENDER_VERSION

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return text.split()
    monkeypatch.setattr(grid, "dream_tokenizer", lambda c: Tok())
    pids = [ctx.dataset.pids("math", "train")[k] for k in range(3)] if hasattr(ctx.dataset, "pids") else None
    if pids is None:
        problems = {f"q{k}": {"question": "Find it.", "solution": R_SOLUTION} for k in range(3)}
        monkeypatch.setattr(ctx.dataset, "problem", lambda pid: problems[pid])
        pids = list(problems)
    else:
        monkeypatch.setattr(ctx.dataset, "problem", lambda pid: {"question": "Find it.", "solution": R_SOLUTION})
    ann = [{"pid": pids[0], "ok": True, "iterations": [[{"topic": "x y", "text": "a"}]], "raw": "kept"},
           {"pid": pids[1], "ok": False, "reason": "topic with 6 words",
            "raw": "1-2: Rewrite the quadratic equation in factored form\n3-6: multiply roots"},
           {"pid": pids[2], "ok": False, "reason": "malformed: x", "raw": "1: only the first"}]
    reread, gained = grid.recheck_annotations(ctx, ann)
    assert (reread, gained) == (2, 1)
    assert ann[0]["iterations"] == [[{"topic": "x y", "text": "a"}]] and "render_version" not in ann[0]
    assert ann[1]["ok"] and ann[1]["rejected_before"] == "topic with 6 words" and ann[1]["render_version"] == RENDER_VERSION
    assert not ann[2]["ok"] and ann[2]["reason"].startswith("malformed")
    assert grid.recheck_annotations(ctx, ann) == (0, 0)


# ---------------------------------------------------------------- early stop of annotation (2026-12-20)
def test_wilson_upper_bound():
    from sdrl.grid import wilson_upper
    assert wilson_upper(0, 0) == 1.0
    assert 0.36 < wilson_upper(28, 100) < 0.39          # 28.3% after 100 rows cannot reach 50%
    assert wilson_upper(45, 100) > 0.5                  # 45% might still reach 50%: no stop


def test_early_stop_needs_enough_rows_and_a_clear_shortfall():
    from sdrl.grid import EARLY_MIN_ROWS, early_annotation_stop
    bad = [{"ok": i % 10 < 3, "reason": None if i % 10 < 3 else "topic with 6 words"} for i in range(EARLY_MIN_ROWS)]
    assert early_annotation_stop(bad[:EARLY_MIN_ROWS - 1], 0.5) is None
    message = early_annotation_stop(bad, 0.5)
    assert message and "30 of the first 100" in message and "topic with 6 words 70" in message
    near = [{"ok": i % 100 < 45, "reason": None if i % 100 < 45 else "x"} for i in range(EARLY_MIN_ROWS)]
    assert early_annotation_stop(near, 0.5) is None


def test_annotate_shard_stops_after_the_first_blocks(ctx, monkeypatch):
    import pytest
    import sdrl.grid as grid
    from sdrl.util import write_jsonl

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return text.split()
    monkeypatch.setattr(grid, "dream_tokenizer", lambda c: Tok())
    pids = [f"q{k}" for k in range(300)]
    monkeypatch.setattr(grid, "annotate_shards", lambda c, task: [pids])
    monkeypatch.setattr(ctx.dataset, "problem", lambda pid: {"question": "Find it.", "solution": R_SOLUTION})
    gen = ctx.runs / "sdrl" / "gen-sft/diffusion/math"
    gen.mkdir(parents=True, exist_ok=True)
    write_jsonl(gen / "sft-data.jsonl", [{"pid": p} for p in pids])
    calls = []

    def annotate(items, seeds, feedback=None):
        calls.append(len(items))
        return ["1-6: step 1"] * len(items)               # generic label: always rejected
    ctx.annotator_factory = lambda: annotate
    out = ctx.runs / "sdrl" / "planned/annotate/math/shard00"
    out.mkdir(parents=True, exist_ok=True)
    with pytest.raises(grid.PlannedStop, match="stopped early"):
        grid.run_pd_annotate(ctx, {"params": {"task": "math", "shard": 0}}, out)
    assert sum(calls) < 300 * 2


# Answers in the shapes Qwen3-14B was seen to break the v2 format (12-20 counts: malformed 35.6%, topic 4-9 words
# 31.3%, short pieces ~4.8%). Every one must be kept after tidy_render, with the original text.
MESSY_ANSWERS = [
    "1-2: Rewrite the quadratic equation in factored form\n3-6: Multiply the two roots to get the product",
    "Answer:\n1-2: factor quadratic\nSYNC\n3-6: multiply roots",
    "- 1-2: factor quadratic\n- SYNC\n- 3-6: multiply roots",
    "**1-2**: factor quadratic\n**SYNC**\n**3-6**: multiply roots",
    "[1]-[2]: factor quadratic\n<sync/>\n[3]-[6]: multiply roots",
    "1–2: \"factor quadratic\"\nSYNC.\n3–6: 'multiply roots'.",
    "1-2: factor quadratic\n2-6: multiply roots",
    "1-2: factor quadratic\n4-6: multiply roots",
    "1-2: factor quadratic\n3: note\n4-6: multiply roots",
    "1-2: factor quadratic\n3-4: multiply roots",
    "1-2 | factor quadratic\n3-6 | multiply roots",
    "1 to 2: factor quadratic\n3 to 6: multiply roots",
]


def test_messy_answers_are_all_kept_with_the_original_text():
    from sdrl.planned import norm_space, tidy_render, validate
    for answer in MESSY_ANSWERS:
        markup, _ = tidy_render(R_SOLUTION, answer)
        its, reason = validate(R_SOLUTION, markup, _words)
        assert reason is None, (answer, reason)
        assert norm_space(" ".join(c["text"] for it in its for c in it)) == norm_space(R_SOLUTION)


def test_report_prints_kept_share_before_the_code_repairs():
    """Regression (report of 2026-12-21): the report printed only the kept share after pd-render-v2 (73.1%), not
    how many annotations passed as answered, so the manuscript could not say that the share depends on repairs."""
    from sdrl.analysis import planned_text
    g = {"kept": 4991, "annotated": 6828, "kept_share": 4991 / 6828, "examples": 4575,
         "dropped_longer_than_generation_length": 416, "updates": 641, "loss_first": 1.881, "loss_last": 0.463,
         "attention": "dense", "kept_before_reread": 1929, "reread": 4899, "kept_by_reread": 3062,
         "kept_with_repairs": 3100, "repairs": {"label_cut": 2000, "short_joined": 900}}
    text = "\n".join(planned_text({"trigger": {"fired": True, "triggers": ["T2"]}, "generator": g}))
    assert "annotation kept 4991 of 6828 (73.1%)" in text
    assert "kept as answered 1929 (28.3%)" in text and "read again 4899" in text and "repair 3100" in text
    old = dict(g)
    for k in ("kept_before_reread", "reread", "kept_by_reread", "kept_with_repairs", "repairs"):
        old.pop(k)
    assert "kept as answered" not in "\n".join(planned_text({"trigger": {"fired": True, "triggers": ["T2"]},
                                                              "generator": old}))
