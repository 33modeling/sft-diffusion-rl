"""sft-diffusion-v0.5 (src/sdrl/v05.py, docs/DESIGN-v0.5-additions-2026-12-16.md, configs/v05.json) on the real
configs and on Dream's own sampling loop (tests/fixtures/dream_generation_utils.py, the pinned revision): the queue
additions and their isolation, left-to-right decoding through Dream's hooks, the rationale and approach prompts, the
generator-level record (H12a, H12b, H13), the trigger and plan of the student stage, the cross-generator counts, the
power table and the registration. The end-to-end run on tiny CPU models is
tests/test_e2e_tiny.py::test_v05_controls_and_baselines."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_v04 import FIRST, Toy, _Bound, dream_module, plant

ROOT = Path(__file__).resolve().parents[1]
FINAL = {"final": {"diffusion": "dream-entropy-at0-t1", "diffusion_mode": "standard", "ar": "ar-t1",
                   "ar_prime": "ar-different-t1", "outcome": "gate passed", "negative": False}}


@pytest.fixture
def ctx(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0},
                                 "v07": {"enabled": False}, "v08": {"enabled": False},
                                 "v10": {"enabled": False}, "v12": {"enabled": False}, "v13": {"enabled": False}, "v14": {"enabled": False}})   # v0.7, v0.8, v1.0 are listed after v0.5 (tests/test_v07.py, test_v10.py)
    return Context(cfg, root=ROOT)


def test_config_is_its_own_file_and_main_json_is_as_registered():
    from sdrl.grid import load_config
    from sdrl.util import read_json, sha256_file
    main = read_json(ROOT / "configs" / "main.json")
    assert "v05" not in main
    pre = read_json(ROOT / "configs" / "prereg.json")
    assert sha256_file(ROOT / "configs" / "main.json") == pre["config_sha256"]["configs/main.json"]
    cfg = load_config()
    assert cfg["v05"] == read_json(ROOT / "configs" / "v05.json")["v05"]
    later = ("v05", "v06", "v07", "v08", "v10", "v11", "v12", "v13", "v14", "model_revisions")       # v1.0 adds its section and the pins of its models
    assert cfg["tasks"].pop("knights") == cfg["v14"]["task_settings"]                         # v1.4 adds its task
    assert {k: v for k, v in cfg.items() if k not in later} == {k: v for k, v in main.items() if k not in later}   # nothing else of the config changes
    assert cfg["model_revisions"] == {**main["model_revisions"], **read_json(ROOT / "configs" / "v10.json")["model_revisions"]}
    off = load_config(overrides={"v05": {"enabled": False}})
    assert off["v05"]["enabled"] is False


def test_queue_v05_last_and_everything_else_unchanged(ctx):
    from sdrl.grid import Context, build_queue
    q = build_queue(ctx)
    off = Context({**ctx.cfg, "v05": {**ctx.cfg["v05"], "enabled": False}}, root=ROOT)
    off.runs = ctx.runs
    base = build_queue(off)
    v05 = [t for t in q if t["id"].startswith("v05/")]
    assert q[:len(base)] == base and q[len(base):] == v05                   # appended; nothing else changes
    assert not any(t["id"].startswith("v05/") for t in base)
    assert len(base) - sum(t["id"].startswith(("v03/", "v04/", "v06/")) for t in base) == 3150
    ids = {t["id"] for t in q}
    assert len(ids) == len(q) and all(d in ids for t in v05 for d in t["deps"])
    assert {t["block"] for t in v05} == {"v05-cross", "v05-pilot", "v05-olmo"}     # the stage is not listed yet
    gens = [t for t in v05 if t["kind"] == "v05_pilot_gen"]
    assert len(gens) == 7 * 8 and sum(t["kind"] == "judge" and t["block"] == "v05-pilot" for t in v05) == 7
    dream = sum(t["hours"] for t in gens if t["params"]["generator"] == "diffusion")
    assert abs(dream - 3 * 200 * 16 * 3.9 / 1000) < 0.01                        # 37.44 GPU-h
    assert not any("pilot/decide" in t["deps"] for t in gens)                   # the settings need no decision
    d = next(t for t in v05 if t["id"] == "v05/pilot/decide")
    assert sum(x.startswith("pilot/judge/") for x in d["deps"]) == 25 and "pilot/final" in d["deps"]
    assert sum(x.startswith("v04/pilot/judge/") for x in d["deps"]) == 13
    olmo = [t for t in v05 if t["block"] == "v05-olmo"]
    assert {t["params"]["study"] for t in olmo} == {"rep-olmo-math"}
    runs = [t for t in olmo if t["kind"] == "grpo"]
    assert len(runs) == 4 * 5 and all(t["params"]["track"] is True and t["params"]["task"] == "math" for t in runs)
    assert sum(t["kind"] == "track" for t in olmo) == 20                        # held-out tracking for every run
    sft_b = next(t for t in olmo if t["id"] == "v05/sft/olmo-2-0425-1b/math/B/s11")
    assert "select/math/g1" in sft_b["deps"] and "select" not in sft_b["params"]   # the main study's selection
    cross = next(t for t in v05 if t["id"] == "v05/cross/judge")
    assert cross["deps"] == ["select/math/g1"]
    hours = {b: sum(t["hours"] * t["gpus"] for t in v05 if t["block"] == b) for b in ("v05-cross", "v05-pilot", "v05-olmo")}
    assert abs(hours["v05-pilot"] - 40.12) < 0.01 and abs(hours["v05-cross"] - 2.27) < 0.01, hours
    assert abs(hours["v05-olmo"] - 50.42) < 0.01, hours


class Shift(Toy):
    """Token 1 mildly preferred everywhere; the token of generation position q (after Dream's shift) is forced to
    2 + (q mod 2) when the position before it is no longer masked, so a decode that does not go left to right is
    visible in the tokens."""
    def forward(self, x, attention_mask=None, tok_idx=None):
        b, n = x.shape
        logits = torch.zeros(b, n, self.vocab)
        logits[..., 1] = 0.5
        self.seen.append((x[0, self.width:] == 5).sum().item())
        return SimpleNamespace(logits=logits)


def dream_left_to_right(mod, *, steps, length=8, temperature=1.0, limit=2, seed=0, toy=None, alg="entropy"):
    from sdrl.v05 import left_to_right
    vocab, width, mask = 6, 3, 5
    toy = toy or Toy(vocab, width, length, sure=5)
    order = []

    def generate(ids, generation_config=None, attention_mask=None, **hooks):
        tokens_hook = hooks["generation_tokens_hook_func"]

        done = set()

        def spy(step, x, logits):
            out = tokens_hook(step, x, logits)
            if step is not None:
                now = {int(i) for i in (out[0, width:] != mask).nonzero().flatten()}
                order.append(sorted(now - done))
                done.update(now)
            return out
        cfg = SimpleNamespace(output_history=False, return_dict_in_generate=True, max_length=width + length,
                              mask_token_id=mask, steps=steps, eps=1e-3, alg=alg, alg_temp=0.0,
                              temperature=temperature, top_p=None, top_k=None)
        torch.manual_seed(seed)
        return mod.DreamGenerationMixin._sample(_Bound(toy), ids, None, cfg, spy, hooks["generation_logits_hook_func"])
    model = SimpleNamespace(diffusion_generate=generate)
    with left_to_right(model, mask, temperature=temperature, top_p=None, limit=limit) as state:
        result = model.diffusion_generate(torch.ones(2, width, dtype=torch.long))
    assert model.diffusion_generate is generate            # the model's own method is back
    return result.sequences[:, width:], state, order


def test_left_to_right_inside_dreams_own_loop():
    """Dream's own _sample would commit the confident position (sure + 1 = 6) first; under left_to_right the
    positions are committed 0, 1, 2, ... with Dream's own number per step, and the committed tokens are drawn from
    that step's logits at those positions."""
    mod = dream_module()
    seq, state, order = dream_left_to_right(mod, steps=8)
    flat = [i for step in order for i in step]
    assert flat == list(range(8)) and state["steps"] == [len(s) for s in order]
    assert state["steps"][0] == 0 and state["steps"][-1] == 2 and set(state["steps"][1:-1]) == {1}
    assert not bool((seq == 5).any()) and state["calls"] == 1
    assert int(seq[0, 6]) == 2 and int(seq[1, 6]) == 2      # the forced token sits at its position, drawn in its turn
    greedy, *_ = dream_left_to_right(mod, steps=8, temperature=0.0)
    assert greedy[0].tolist() == [1, 1, 1, 1, 1, 1, 2, 1]   # temperature 0: the argmax of every position
    a, *_ = dream_left_to_right(mod, steps=8, seed=3)
    b, *_ = dream_left_to_right(mod, steps=8, seed=3)
    assert a.tolist() == b.tolist()                         # the batch seed decides the sample
    with pytest.raises(RuntimeError, match="positions committed in step"):
        dream_left_to_right(mod, steps=2)                   # 4 positions per step: not a left-to-right decode
    # Dream's schedule at the registered lengths: one position per step, none at the first, two at the last
    for length in (256, 512):
        ts = torch.linspace(1, 1e-3, length + 1)
        left, per = length, []
        for i in range(length):
            n = int(torch.tensor(float(left)) * (1 - ts[i + 1] / ts[i])) if i < length - 1 else left
            per.append(n)
            left -= n
        assert left == 0 and max(per) == 2 and per.count(1) == length - 2 and per[-1] == 2


def test_left_to_right_needs_the_per_step_hook_and_takes_no_other_hook():
    from sdrl.v05 import LeftToRight, left_to_right
    model = SimpleNamespace(diffusion_generate=lambda inputs, **kw: SimpleNamespace(sequences=inputs))
    with pytest.raises(RuntimeError, match="per-step hook"):
        with left_to_right(model, 5, temperature=1.0, top_p=None):
            model.diffusion_generate(torch.ones(1, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="cannot be combined"):
        with left_to_right(model, 5, temperature=1.0, top_p=None):
            model.diffusion_generate(torch.ones(1, 3, dtype=torch.long), generation_logits_hook_func=lambda *a: a[2])
    rt = SimpleNamespace(model=model, mask_id=5)
    with pytest.raises(ValueError, match="no infilling suffix"):
        LeftToRight(rt).sample([[1]], [1], max_new=4, steps=4, temperature=1.0, top_p=None, suffixes=[[2]])
    with pytest.raises(ValueError, match="no infilling suffix"):
        LeftToRight(rt).sample([[1]], [1], max_new=4, steps=4, temperature=1.0, top_p=None, early_steps=2)


def test_left_to_right_through_the_runtime(tiny):
    """LeftToRight around a DreamRuntime: the runtime's own sample (chunks, seeds, cut) with the order replaced."""
    from sdrl.runtime import load
    from sdrl.v05 import LeftToRight
    rt = load("diffusion", tiny["dream"], {"device": "cpu", "dtype": "float32", "gradient_checkpointing": False},
              lora_cfg={"targets": ["q_proj", "v_proj"], "rank": 2, "alpha": 4}, adapter_seed=1, task="gsm8k")
    prompts = [rt.prompt_ids({"question": "Tom has 2 apples and buys 3 more. How many?"})] * 3
    kw = dict(max_new=12, steps=12, temperature=1.0, top_p=0.95, alg="entropy", alg_temp=0.0, batch_seqs=2)
    a = LeftToRight(rt).sample(prompts, [5, 6, 7], **kw)
    b = LeftToRight(rt).sample(prompts, [5, 6, 7], **kw)
    assert [o["response_ids"] for o in a] == [o["response_ids"] for o in b] and len(a) == 3
    assert rt.chunk_sizes[-2:] == [2, 1]
    plain = rt.sample(prompts, [5, 6, 7], **kw)
    assert len(plain) == 3 and "diffusion_generate" not in vars(rt.model)       # nothing left on the model


def test_prompts_and_plan_parsing(tiny):
    from sdrl.prompts import STRATEGIES
    from sdrl.runtime import load
    from sdrl.v05 import (ApproachPrompt, RationalePrompt, all_prompts, parse_plan, plan_messages,
                          rationale_messages)
    p = {"id": "q1", "question": "What is 3 + 4?", "gold": "7"}
    text = rationale_messages(p, "math")[0]["content"]
    assert text.startswith("What is 3 + 4?\n\nSolve the problem step by step.") and "final answer to this problem is 7" in text
    assert "List 8 different approaches" in plan_messages(p, 8)[0]["content"]
    plan = ("Here are approaches:\n1. Add the two numbers directly. (probability: 0.6)\n"
            "2) Count up from three by four steps (probability 0.3)\n- **Use a number line and move right.** [probability: 10%]\n"
            "3. Add the two numbers directly. (probability: 0.1)\nshort\n4. ok\n5. Subtract from ten.")
    assert parse_plan(plan, 8) == ["Add the two numbers directly.", "Count up from three by four steps",
                                   "Use a number line and move right.", "Subtract from ten."]
    assert parse_plan(plan, 2) == ["Add the two numbers directly.", "Count up from three by four steps"]
    assert parse_plan("no list here", 8) == []
    rt = load("ar", tiny["ar"], {"device": "cpu", "dtype": "float32", "gradient_checkpointing": False},
              lora_cfg={"targets": ["q_proj", "v_proj"], "rank": 2, "alpha": 4}, adapter_seed=1, chat=True, task="gsm8k")
    plain = rt.decode(rt.prompt_ids(p))
    r = rt.decode(RationalePrompt(rt).prompt_ids(p))
    squeeze = lambda x: x.replace(" ", "")   # noqa: E731  (the tiny tokenizer decodes without spaces)
    assert r.startswith(plain[:30]) and squeeze("final answer to this problem is 7") in squeeze(r)
    ap = ApproachPrompt(rt, {"q1": ["first way", "second way", "third way"], "q2": ["only one"]})
    got = [rt.decode(ap.prompt_ids(p, strategy=STRATEGIES[j % 8])) for j in range(8)]
    assert [squeeze("Use this approach: " + x) in squeeze(g)
            for x, g in zip(["first way", "second way", "third way"] * 3, got)] == [True] * 8
    assert rt.decode(ap.prompt_ids({**p, "id": "q2"}, strategy=STRATEGIES[0])) == plain     # no usable plan: plain
    assert rt.decode(ap.prompt_ids({**p, "id": "q3"}, strategy=STRATEGIES[0])) == plain
    assert set(all_prompts()) == {"rationale", "plan", "approach"}


def plant_all(c, counts, acc):
    """Rows and judge clusters of every setting the v0.5 decision reads (test_v04.plant_pilot for three prefixes)."""
    from sdrl.grid import pilot_ids, pilot_shards
    from sdrl.measure import write_rows
    from sdrl.util import write_json
    from sdrl.v05 import families, prefix_of
    fam = families(c.cfg)
    ids = pilot_ids(c)
    for key in dict.fromkeys(fam["dream"] + fam["any_order"] + fam["l2r"] + fam["ar"]):
        pre = prefix_of(c.cfg, key)
        a, n = acc.get(key, 0.5), counts.get(key, lambda i: 2)
        for kk, part in enumerate(pilot_shards(c)):
            rows = [{"pid": i, "j": j, "correct": int(j < 16 * a), "verified": int(j < 16 * a), "finished": True,
                     "text": "x"} for i in part for j in range(16)]
            write_rows(c.runs / "sdrl" / f"{pre}/gen/{key}/shard{kk:02d}" / "samples.jsonl.gz", rows)
        write_json(c.runs / "sdrl" / f"{pre}/judge/{key}" / "clusters.json",
                   {"pilot": {i: {"count": n(i), "groups": [[0, 1]] * n(i)} for i in ids}})


def h(i):
    return int(i.split(":")[-1]) if i.split(":")[-1].isdigit() else sum(map(ord, i))


def test_generator_level_record_h12_h13(ctx):
    from sdrl.grid import pilot_ids
    from sdrl.util import draw, read_json
    from sdrl.v05 import families, run_decide
    fam = families(ctx.cfg)
    assert len(fam["any_order"]) == 21 and len(fam["l2r"]) == 3 and len(fam["dream"]) == 28 and len(fam["ar"]) == 14
    assert fam["rationale"] == ["ar-rationale-t0.6", "ar-rationale-t1"]
    counts = {"dream-entropy-at1-t1": lambda i: 4 + h(i) % 2,      # the any-order choice
              "dream-maskgit_plus-at1-t1.2": lambda i: 7,           # more approaches, below the floor
              "dream-l2r-t1": lambda i: 3, "dream-l2r-t1.2": lambda i: 2 + h(i) % 2,
              "dream-entropy-at0-t0.6": lambda i: 2 + h(i) % 3,
              "ar-rationale-t1": lambda i: 4, "ar-approach-t0.6": lambda i: 3 + h(i) % 2,
              "ar-t1": lambda i: 2 + h(i) % 2}
    acc = {"dream-maskgit_plus-at1-t1.2": 0.25}
    plant_all(ctx, counts, acc)
    plant(ctx, "pilot/decide", FIRST)
    plant(ctx, "pilot/final", FINAL)
    rec = run_decide(ctx, {"params": {}}, ctx.runs)
    ids = pilot_ids(ctx)
    sel = set(draw(ids, 100, ctx.cfg["v05"]["split_seed"], "v04-split"))
    assert sel == set(draw(ids, 100, ctx.cfg["v04"]["split_seed"], "v04-split"))     # the halves of H9
    test_ids = sorted(set(ids) - sel)
    ch = rec["choices"]
    assert ch["any_order"]["chosen"] == "dream-entropy-at1-t1" and ch["l2r"]["chosen"] == "dream-l2r-t1"
    assert "dream-maskgit_plus-at1-t1.2" not in ch["any_order"]["eligible"]
    assert ch["ar"]["chosen"] == "ar-rationale-t1" and ch["rationale"]["chosen"] == "ar-rationale-t1"
    assert ch["approach"]["chosen"] == "ar-approach-t0.6" and ch["dream"]["chosen"] == "dream-entropy-at1-t1"
    a, b = rec["H12"]["H12a"], rec["H12"]["H12b"]
    assert a["comparison"] == "dream-entropy-at1-t1 - dream-l2r-t1" and a["problems"] == 100
    assert abs(a["mean"] - sum(1 + h(i) % 2 for i in test_ids) / 100) < 1e-9 and a["supported"] is True
    assert b["comparison"] == "dream-entropy-at1-t1 - dream-entropy-at0-t0.6" and b["p_holm"] >= b["p"]
    assert abs(b["mean"] - sum(4 + h(i) % 2 - 2 - h(i) % 3 for i in test_ids) / 100) < 1e-9
    h13 = rec["H13"]
    assert h13["comparison"] == "dream-entropy-at1-t1 - ar-rationale-t1" and "p_holm" not in h13
    assert abs(h13["mean"] - sum(h(i) % 2 for i in test_ids) / 100) < 1e-9
    w = rec["weights"]["dream-l2r-t1"]
    assert w["comparison"] == "dream-l2r-t1 - ar-t1" and w["problems"] == 200 and w["alternative"] == "two-sided"
    assert set(rec["weights"]) == {"dream-l2r-t0.6", "dream-l2r-t1", "dream-l2r-t1.2"}
    assert read_json(ctx.runs / "sdrl" / "v05" / "decision.json")["choices"] == ch
    # the rule chooses the unperturbed setting itself: H12b is not a test, H12a stands alone
    counts["dream-entropy-at0-t0.6"] = lambda i: 9
    plant_all(ctx, counts, acc)
    rec2 = run_decide(ctx, {"params": {}}, ctx.runs)
    assert rec2["choices"]["any_order"]["chosen"] == "dream-entropy-at0-t0.6"
    assert rec2["H12"]["H12b"] is None and "unperturbed" in rec2["H12b_note"]
    assert rec2["H12"]["H12a"]["p_holm"] == rec2["H12"]["H12a"]["p"]


def evals(c, study_task, conds, value):
    """GRPO evaluation records of the primary study: pass@1 = value(cond, seed)."""
    st = next(s for s in c.cfg["studies"] if s["name"] == "primary")
    from sdrl.grid import grpo_id
    for cond in conds:
        for seed in st["seeds"]:
            plant(c, grpo_id(st, cond, seed) + "/eval", {"pass@1": value(cond, seed), "pass@k": [], "pass@k_auc": 1.,
                                                         "study": "primary", "condition": cond, "seed": seed,
                                                         "phase": "grpo"})
    return st


def decision(sources_rationale="ar-rationale-t1", approach="ar-approach-t0.6"):
    return {"choices": {"rationale": {"chosen": sources_rationale}, "approach": {"chosen": approach}}}


def test_stage_listed_only_after_h2_and_planned_from_the_trigger_record(ctx):
    from sdrl.grid import build_queue
    from sdrl.util import write_json
    from sdrl.v05 import run_trigger, stage_trigger
    assert not any(t["block"] in ("v05-generate", "v05-students") for t in build_queue(ctx))
    plant(ctx, "v05/pilot/decide", decision())
    plant(ctx, "pilot/final", FINAL)
    t = stage_trigger(ctx)
    assert t["fired"] is False and "not finished" in t["state"]
    evals(ctx, "math", ("B", "D", "Cp"), lambda c, s: 0.40 + (0.0002 * s if c == "B" else 0.0))
    ctx.__dict__.pop("_complete", None)
    t = stage_trigger(ctx)
    assert t["state"] == "decided" and t["H2"]["supported"] is True and t["fired"] is True
    q = build_queue(ctx)
    stage = [x for x in q if x["block"] in ("v05-generate", "v05-students")]
    assert [x["id"] for x in stage] == ["v05/stage/trigger"] and q[-1]["id"] == "v05/stage/trigger"
    assert stage[0]["deps"] == ["v05/pilot/decide", "select/math/g1"]
    # the trigger task: a seeded draw from the main intersection, the sources and the conditions
    ids = ctx.pool("math")[0]
    inter = ids[:5000]
    write_json(ctx.runs / "sdrl" / "select/math/g1" / "selected.json", {"k": 4, "intersection": inter, "selected": {}})
    rec = run_trigger(ctx, stage[0], ctx.runs)
    assert rec["main_intersection"] == 5000 and len(rec["subset"]) == 3000 and set(rec["subset"]) <= set(inter)
    assert rec["subset"] == sorted(rec["subset"], key=ids.index)
    assert rec["sources"] == {"plain-dream": "dream-entropy-at0-t0.6", "rationale-ar": "ar-rationale-t1",
                              "approach-ar": "ar-approach-t0.6"}
    assert rec["conditions"] == ["B", "Cp", "B_U", "S_R", "S_V"] and rec["H2"]["supported"] is True
    plant(ctx, "v05/stage/trigger", rec)
    ctx.__dict__.pop("_complete", None)
    q = build_queue(ctx)
    stage = [x for x in q if x["block"] in ("v05-generate", "v05-students")]
    gen = [x for x in stage if x["kind"] == "v05_generate"]
    dream = [x for x in gen if x["params"]["source"] == "plain-dream"]
    assert len(dream) == 188 and abs(sum(x["hours"] for x in dream) - 3000 * 16 * 3.9 / 1000) < 0.01    # 187.2 GPU-h
    assert sum(x["params"]["problems"] for x in dream) == 3000
    assert len([x for x in gen if x["params"]["source"] == "rationale-ar"]) == 24
    assert all(x["deps"] == [f"gen-sft/{x['params']['generator']}/math", "v05/stage/trigger"] for x in gen)
    sel = next(x for x in stage if x["kind"] == "v05_select")
    known = {x["id"] for x in q}
    assert all(d in known for d in sel["deps"]) and sum(d.startswith("gen/") for d in sel["deps"]) > 0
    runs = [x for x in stage if x["kind"] == "grpo"]
    assert len(runs) == 5 * 8 and {x["params"]["study"] for x in runs} == {"primary-control"}
    assert all(x["params"]["track"] is True and x["params"]["select"] == sel["id"] and "match" not in x["params"]
               for x in runs)
    assert sum(x["kind"] == "track" for x in stage) == 40
    total = sum(x["hours"] * x["gpus"] for x in stage)
    assert 350 < total < 356, total                      # docs/DESIGN-v0.5-additions-2026-12-16.md cost table
    # the main study already uses the unperturbed setting: no plain-dream source, no B_U
    from sdrl.v05 import stage_sources
    same = stage_sources(ctx.cfg, decision(), {"diffusion": "dream-entropy-at0-t0.6", "diffusion_mode": "standard"})
    assert set(same) == {"rationale-ar", "approach-ar"}


def test_stage_not_listed_when_h2_is_not_supported(ctx):
    from sdrl.grid import build_queue
    from sdrl.v05 import stage_trigger
    plant(ctx, "v05/pilot/decide", decision())
    evals(ctx, "math", ("B", "D", "Cp"), lambda c, s: 0.40 + {"B": 0.0, "D": 0.0002 * s, "Cp": 0.0001 * (s % 3)}[c])
    t = stage_trigger(ctx)
    assert t["state"] == "decided" and t["H2"]["supported"] is False and t["fired"] is False
    assert not any(x["block"] in ("v05-generate", "v05-students") for x in build_queue(ctx))


def test_joint_grouping_counts():
    from sdrl.v05 import group_sides, interleave
    texts, sides = interleave(["a1", "a2", "a3"], ["b1", "b2", "b3"], 0)
    assert texts == ["a1", "b1", "a2", "b2", "a3", "b3"] and sides == [0, 1, 0, 1, 0, 1]
    texts, sides = interleave(["a1", "a2"], ["b1", "b2"], 1)
    assert texts == ["b1", "a1", "b2", "a2"] and sides == [1, 0, 1, 0]
    g = group_sides([[0, 1], [2, 4], [3], [5]], [0, 1, 0, 1, 0, 1])
    assert (g["diffusion_only"], g["ar_only"], g["shared"]) == (1, 2, 1)
    assert g["diffusion_share"] == 2 / 3 and g["ar_share"] == 2 / 3 and g["solutions"] == [3, 3]


def test_power_table_and_seed_counts():
    from sdrl import stats as S
    from sdrl.v05 import power_table, seeds_needed, unit_mde
    assert abs(unit_mde(8, 0.05, 0.8) - S.mde(1.0, 8)) < 2e-3 and abs(unit_mde(5, 0.05, 0.8) - S.mde(1.0, 5)) < 2e-3
    assert 0.95 < unit_mde(8, 0.05, 0.8) < 1.05 and 1.3 < unit_mde(5, 0.05, 0.8) < 1.45
    assert seeds_needed(1.0, unit_mde(8, 0.05, 0.8) + 1e-6) == 8
    assert seeds_needed(1.0, 1.0) in (8, 9) and seeds_needed(1.0, 0.08) > 900 and seeds_needed(None, 1.0) is None
    n = seeds_needed(1.0, 0.5)
    assert unit_mde(n, 0.05, 0.8) <= 0.5 < unit_mde(n - 1, 0.05, 0.8)
    cfg = {"v05": {"power": {"effects_points": [0.08, 1.0], "power": 0.8}}}
    result = {"alpha": 0.05, "studies": {"primary": {"H1": {"n": 8, "sd": 1.0, "mean": 0.3}, "H2": {"n": 8, "sd": None}}},
              "v05": {"stage": {"H14": {"n": 8, "sd": 0.5}, "H15": {}}, "olmo_math": None}}
    t = power_table(result, cfg)
    assert [r["test"] for r in t["tests"]] == ["primary H1", "primary-control H14"]
    h1 = t["tests"][0]
    assert h1["mde_holm_first"] > h1["mde"] and h1["seeds_needed"]["0.08"] > 1000 and h1["seeds_needed"]["1.0"] >= 8
    assert t["tests"][1]["mde_holm_first"] == t["tests"][1]["mde"]       # H14 is a family of one


def test_prereg_v05_registered():
    from sdrl.util import read_json, sha256_file
    pre = read_json(ROOT / "configs" / "prereg.json")
    v = pre["v05"]
    assert v["registered_before_any_v05_run"] is True
    for path, digest in v["files_sha256"].items():
        assert sha256_file(ROOT / path) == digest, path
    assert set(v["hypotheses"]) == {"H11a", "H11b", "H12a", "H12b", "H13", "H14", "H15a", "H15b"}
    assert any("sft-diffusion-v0.5" in x for x in pre["registration_history"])
    for path, digest in {**pre["config_sha256"], **pre["v04"]["files_sha256"]}.items():   # earlier registrations
        assert sha256_file(ROOT / path) == digest, path


def test_status_names_the_new_blocks_in_ascii():
    from sdrl import status
    text = (ROOT / "src" / "sdrl" / "v05.py").read_text() + (ROOT / "configs" / "v05.json").read_text()
    assert text.isascii()
    blocks = [b for b, _, _ in status.BLOCKS]
    assert blocks[-2:] == ["v14-generate", "v14-students"] and all(status.BLOCK_WHAT[b].isascii() for b in blocks[-2:])
    blocks = blocks[:-2]
    assert blocks[-3:] == ["v13-select", "v13-students", "v13-record"] and all(status.BLOCK_WHAT[b].isascii() for b in blocks[-3:])
    blocks = blocks[:-3]
    assert blocks[-1] == "v12-students" and status.BLOCK_WHAT["v12-students"].isascii()
    blocks = blocks[:-1]
    assert blocks[-4:] == ["v11-pilot", "v11-generate", "v11-students", "v11-tests"]
    assert all(status.BLOCK_WHAT[b].isascii() and status.BLOCK_LABEL[b].isascii() for b in blocks[-4:])
    blocks = blocks[:-4]
    assert blocks[-14:-6] == ["v05-cross", "v05-pilot", "v05-olmo", "v05-generate", "v05-students", "v07-pilot",
                              "v08-select", "v08-students"]
    assert blocks[-6:] == ["v10-check", "v10-pilot", "v10-generate", "v10-select", "v10-students", "v10-record"]
    assert all(status.BLOCK_WHAT[b].isascii() and status.BLOCK_LABEL[b].isascii() for b in blocks[-12:])
    assert status._study("v05-olmo") == "v0.5" and status._study("v04-pilot") == "v0.4"
    m = status.EXP_RE.match("v05/grpo/olmo-2-0425-1b/math/B/s11/eval")
    assert m and m.group(1) == "v05" and m.group(4) == "B"
