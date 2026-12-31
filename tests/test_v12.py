"""sft-diffusion-v1.2 (src/sdrl/v12.py): the TailSFT rule against hand-made cases, the training step against SFTRun, stop and
resume, the queue additions and the registration. The end-to-end run on tiny CPU models is
tests/test_e2e_tiny.py::test_v12_tailsft."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_share_rises_to_the_fraction_and_never_leaves_out_all():
    from sdrl.v12 import left_out
    assert [left_out(16, s, 5, .5) for s in range(5)] == [0, 2, 4, 6, 8]         # 0, 1/8, 1/4, 3/8, 1/2 of 16
    assert left_out(1, 4, 5, .5) == 0 and left_out(3, 4, 5, .5) == 2 and left_out(2, 4, 5, .9) == 1
    assert left_out(16, 0, 1, .5) == 8


def test_tail_leaves_out_the_examples_learned_best():
    from sdrl.v12 import dropped
    now, base = [.25, .75, .25, .5], [1., 1., .5, 1.5]                               # margins -.75, -.25, -.25, -1
    assert dropped("tail", now, base, 2, key=()) == [0, 3]
    assert dropped("tail", now, base, 3, key=()) == [0, 1, 3]                        # a tie: the earlier position
    assert dropped("tail", now, base, 0, key=()) == []
    a = dropped("random", now, base, 2, key=(11, 7, 3, 0))
    assert a == dropped("random", base, now, 2, key=(11, 7, 3, 0)) and len(set(a)) == 2  # the seed only, not the losses
    draws = {tuple(dropped("random", now, base, 2, key=(11, 7, s, 0))) for s in range(60)}
    assert len(draws) == 6                                                           # every pair occurs
    with pytest.raises(RuntimeError):
        dropped("tail", [float("nan"), 1.], [1., 1.], 1, key=())


def plan_of(tmp, tokenizer_rt, rule, fraction, steps):
    from sdrl.util import sha256_file, write_jsonl
    rows = [{"pid": f"p{i}", "source": "ref" if i % 2 else "ar-div", "prompt_ids": tokenizer_rt.encode(f"q{i} ="),
             "target_ids": tokenizer_rt.encode(f"{i} plus {i * 3} gives {i * 4}"[:8 + i])} for i in range(8)]
    write_jsonl(tmp / "data.jsonl", rows)
    p = {"kind": "sft", "objective": "ce", "model": "tiny", "seed": 11, "adapter_seed": 5, "lr": 1e-2, "clip": 1., "micro_batch": 4,
         "checkpoint_every": 1, "data": {"file": str(tmp / "data.jsonl"), "sha256": sha256_file(tmp / "data.jsonl")}, "steps": steps}
    return {**p, "drop": {"rule": rule, "fraction": fraction, "batch": 4}} if rule else p


STEPS = [[0, 1, 2, 3, 4, 5, 6, 7], [7, 5, 3, 1, 0, 2], [4, 1, 6, 3, 2, 0, 5, 7], [0, 7, 1, 6, 2, 5, 3, 4]]


@pytest.fixture
def rt(tiny):
    from sdrl.runtime import load
    return load("ar", tiny["student"], {"device": "cpu", "dtype": "bfloat16", "cpu_dtype": "float32", "vocab_chunk": 5},
                lora_cfg={"targets": ["q_proj", "v_proj"], "rank": 4, "alpha": 8}, adapter_seed=5)


def test_nothing_left_out_is_the_standard_run(rt, tmp_path):
    import torch
    from sdrl import lora
    from sdrl.train import SFTRun
    from sdrl.v12 import DropRun
    (tmp_path / "x").mkdir()
    a = SFTRun(rt, plan_of(tmp_path, rt, None, 0, STEPS), tmp_path / "x" / "std").run()
    std = {k: v.clone() for k, v in lora.adapter_state(rt.model).items()}
    b = DropRun(rt, plan_of(tmp_path, rt, "tail", 1e-9, STEPS), tmp_path / "x" / "none").run()
    got = lora.adapter_state(rt.model)
    assert b["left_out"] == 0 and b["kept_tokens"] == b["tokens"] == a["tokens"]
    assert abs(a["loss_last"] - b["loss_last"]) < 1e-5
    assert all(torch.allclose(std[k], got[k], atol=2e-5) for k in std)


def test_base_loss_rule_and_record_of_a_run(rt, tmp_path):
    from sdrl.util import read_json, read_jsonl
    from sdrl.v12 import DropRun
    run = DropRun(rt, plan_of(tmp_path, rt, "tail", .5, STEPS), tmp_path / "tail")
    done = run.run()
    rows = read_jsonl(tmp_path / "tail" / "updates.jsonl")
    base = read_json(tmp_path / "tail" / "base-loss.json")["loss"]
    rt.reset_adapter(5)
    assert run.losses(run.examples)[1] == pytest.approx(base, abs=1e-5)               # the untrained adapter
    # batches of 4, 4 | 4, 2 | 4, 4 | 4, 4 at shares 0, 1/6, 1/3, 1/2
    assert [len(r["left_out"]) for r in rows] == [0, 1, 2, 4] and done["left_out"] == 7
    assert all(set(r["left_out"]) <= set(s) for r, s in zip(rows, STEPS))
    last = rows[-1]
    assert last["margin"]["left_out"] < last["margin"]["kept"]
    size = [len(x["target_ids"]) for x in run.examples]
    assert last["kept_tokens"] == sum(size) - sum(size[i] for i in last["left_out"]) < last["tokens"]
    assert sum(done["left_out_sources"].values()) == 7


@pytest.mark.parametrize("rule", ("tail", "random"))
def test_a_stopped_run_continues_to_the_same_adapter(rt, tmp_path, rule):
    from sdrl.v12 import DropRun
    plan = plan_of(tmp_path, rt, rule, .5, STEPS)
    whole = DropRun(rt, plan, tmp_path / "whole").run()

    class Stop(DropRun):
        def step(self, optimizer, index, spec):
            if index == 2:
                raise KeyboardInterrupt("node stops")
            return super().step(optimizer, index, spec)
    with pytest.raises(KeyboardInterrupt):
        Stop(rt, plan, tmp_path / "cut").run()
    rt.reset_adapter(99)
    calls = []
    again = DropRun(rt, plan, tmp_path / "cut", report=lambda **k: calls.append(k["stage"]))
    cut = again.run()
    assert cut["final_policy_hash"] == whole["final_policy_hash"] and "base-model loss" not in calls


@pytest.fixture
def ctx(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


def test_queue_adds_24_runs_and_changes_no_other_task(ctx):
    from sdrl.grid import Context, build_queue
    q = build_queue(ctx)
    off = Context({**ctx.cfg, "v12": {**ctx.cfg["v12"], "enabled": False}}, root=ROOT)
    off.runs = ctx.runs
    mine = [t for t in q if t["id"].startswith("v12/")]
    assert q[:-len(mine)] == build_queue(off) and q[-len(mine):] == mine
    ids = {t["id"] for t in q}
    assert len(ids) == len(q) and all(d in ids for t in mine for d in t["deps"])
    sft = [t for t in mine if t["kind"] == "sft"]
    assert len(sft) == sum(t["kind"] == "grpo" for t in mine) == sum(t["kind"] == "track" for t in mine) == 24
    assert {t["params"]["seed"] for t in sft} == set(ctx.cfg["studies"][0]["seeds"])
    assert all(t["deps"] == ["data/math", "select/math/g1"] for t in sft)              # no new generation
    t = next(t for t in sft if t["id"] == "v12/sft/qwen2.5-1.5b/math/T_A/s11")
    assert t["params"]["data_of"] == ["primary", "Cp"] and t["params"]["drop"] == {"rule": "tail", "fraction": .5, "batch": 16}
    assert 85 < sum(t["hours"] * t["gpus"] for t in mine) < 105


def test_a_bad_setting_becomes_one_error_task(ctx):
    from sdrl.grid import Context, build_queue
    bad = Context({**ctx.cfg, "v12": {**ctx.cfg["v12"], "fraction": 1.5}}, root=ROOT)
    bad.runs = ctx.runs
    assert [t["id"] for t in build_queue(bad) if t["id"].startswith("v12/")] == ["v12/queue-error"]


def test_registration_and_status_names():
    from sdrl import status
    from sdrl.util import read_json, sha256_file
    pre = read_json(ROOT / "configs" / "prereg-v12.json")
    assert set(pre["hypotheses"]) == {"H22", "H23"}
    for path, digest in pre["files_sha256"].items():
        assert sha256_file(ROOT / path) == digest, path
    assert (ROOT / "src" / "sdrl" / "v12.py").read_text().isascii()
    assert status._study("v12-students") == "v1.2" and status.EXP_RE.match("v12/grpo/qwen2.5-1.5b/math/T_A/s11/eval").group(1) == "v12"


def test_status_row_is_told_apart_from_the_main_study(ctx):
    from sdrl.grid import format_status, status
    from sdrl.lease import Leases
    screen = format_status(status(ctx, Leases(ctx.runs)), gpus=[], host="here", width=150)
    row = next(x for x in screen.splitlines() if x.startswith(" v1.2 qwen2.5-1.5b math"))
    assert "0/24" in row and " qwen2.5-1.5b math               0/48" in screen
