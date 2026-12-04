"""Regression tests of the second 2026-12-04 review: Dream rows per call capped by width (and split on out of memory),
pinned commits under <name>@<rev12> seen by the scheduler and status, AR' shards of one AR batch, length-sorted SFT /
log-probability micro-batches, a failing worker leaves its failed tasks to other workers and parks, training progress
in the task's own record, worker output off the terminal."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_fixes_20261204 import CPU, ROOT, real_ctx

LORA = {"targets": ["q_proj", "v_proj"], "rank": 2, "alpha": 4}


# ---------------------------------------------------------------- 1. Dream memory cap
def test_dream_rows_cap_fits_80gb():
    from sdrl.runtime import dream_rows_cap
    dream = SimpleNamespace(vocab_size=152064, hidden_size=3584)
    total, weights = 80 * 2 ** 30, int(15.2e9)
    assert dream_rows_cap(dream, total, weights, 200, 512, 64) == 64       # ordinary prompts: unchanged
    for width in (1100, 1500, 2000):
        rows = dream_rows_cap(dream, total, weights, width, 512, 64)
        assert 1 <= rows < 64
        logits = 2 * rows * (width + 512) * 152064 * 2                       # the logits and their shifted copy
        assert logits + weights < 0.9 * total


def fake_generate(rt, calls, fail_above=None):
    def generate(inputs, generation_config=None, attention_mask=None, **kwargs):
        if fail_above is not None and inputs.shape[0] > fail_above:
            raise torch.OutOfMemoryError("CUDA out of memory (fake)")
        calls.append(tuple(inputs.shape))
        n = generation_config.max_new_tokens
        return SimpleNamespace(sequences=torch.cat([inputs, torch.full((inputs.shape[0], n), rt.fill_id)], 1))
    return generate


def test_dream_sample_groups_by_length_and_caps_wide_calls(tiny, monkeypatch):
    from sdrl.runtime import load
    rt = load("diffusion", tiny["dream"], CPU, lora_cfg=None, adapter_seed=1, task="gsm8k")
    short, long_ = rt.encode("Q: one plus one?"), rt.encode("Q: " + "seven " * 40 + "?")
    prompts = [short] * 6 + [long_] * 2 + [short] * 4
    calls = []
    rt.model.diffusion_generate = fake_generate(rt, calls)
    monkeypatch.setattr(rt, "rows_cap", lambda width, max_new, b: 1 if width > 30 else b)
    out = rt.sample(prompts, list(range(len(prompts))), max_new=8, steps=8, temperature=1.0, top_p=None,
                    alg="entropy", alg_temp=0.0, batch_seqs=4)
    assert all(o is not None for o in out) and len(out) == len(prompts)
    widths = [w for _, w in calls]
    assert [b for b, w in calls if w > len(short) + 8] == [1, 1]          # the long prompt does not widen short rows
    assert all(b <= 4 for b, _ in calls) and sum(b for b, _ in calls) == len(prompts)
    assert rt.chunk_sizes == [b for b, _ in calls] and widths == sorted(widths)
    # out of memory past the cap: the same rows in halves
    calls.clear()
    rt.chunk_sizes = []
    monkeypatch.setattr(rt, "rows_cap", lambda width, max_new, b: b)
    rt.model.diffusion_generate = fake_generate(rt, calls, fail_above=2)
    out2 = rt.sample(prompts, list(range(len(prompts))), max_new=8, steps=8, temperature=1.0, top_p=None,
                     alg="entropy", alg_temp=0.0, batch_seqs=4)
    assert all(b <= 2 for b, _ in calls) and sum(b for b, _ in calls) == len(prompts)
    assert [o["response_ids"] for o in out2] == [o["response_ids"] for o in out]
    assert any(c < 0 for c in rt.chunk_sizes)


# ---------------------------------------------------------------- 2. pinned commit under <name>@<rev12>
def test_pinned_commit_under_rev_key_is_missing_until_downloaded(tmp_path, monkeypatch):
    from sdrl import grid, status
    import sdrl.models as m
    monkeypatch.setenv("SDRL_FETCH", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.delenv("SDRL_LOCAL_MODELS", raising=False)
    repo, old, pin = "Qwen/Qwen3-14B", "a" * 40, "40c069824f4251a91eefaf281ebe4c544efd3e18"
    d = m.state_dir()
    (d / f"{m._name(repo)}.ok").write_text(json.dumps({"repo": repo, "revision": old}))
    key = m.pin_key(repo, pin)
    (d / f"{key}.progress").write_text(json.dumps({"repo": repo, "key": key, "revision": pin, "gb": 3.0,
                                                    "total_gb": 28.0, "host": "node2", "time": time.time()}))
    assert m.ready(repo) == old and not m.have(repo, pin) and m.have(repo)
    assert [r["key"] for r in m.downloads()] == [key]                     # in flight, shown by status
    ctx = real_ctx(tmp_path)
    ctx.cfg["model_revisions"] = {repo: pin}
    T = grid.task
    queue = [T("needs-judge", "judge", "judge", models=[repo]), T("other", "judge", "judge", models=[])]
    assert grid.next_task(ctx, queue)["id"] == "other"                    # ready work first
    text = "\n".join(status.model_lines(ctx, 200))
    assert "downloading 3.0 / 28.0 GB" in text
    (d / f"{key}.progress").unlink()
    assert "pinned 40c069824f42 missing" in "\n".join(status.model_lines(ctx, 200))
    (d / f"{key}.ok").write_text(json.dumps({"repo": repo, "revision": pin}))
    assert m.have(repo, pin) and grid.next_task(ctx, queue)["id"] == "needs-judge"
    assert "downloaded (revision 40c069824f42)" in "\n".join(status.model_lines(ctx, 200))


# ---------------------------------------------------------------- 3. AR' shards
def test_ar_div_shards_fill_one_ar_batch(tmp_path):
    from sdrl import grid
    ctx = real_ctx(tmp_path)
    batch = ctx.cfg["generators"]["ar"]["batch"]
    queue = grid.build_queue(ctx)
    for tn in ("math", "gsm8k"):
        ids = ctx.pool(tn)[0]
        div = grid.shards(ctx, tn, "ar-div")
        assert max(map(len, div)) == batch and [i for s in div for i in s] == ids
        assert grid.shards(ctx, tn) == grid.shards(ctx, tn, "ar") == grid.shards(ctx, tn, "diffusion")
        gen = [t for t in queue if t["id"].startswith(f"gen/ar-div/{tn}/")]
        assert len(gen) == len(div) and [t["params"]["problems"] for t in gen] == list(map(len, div))
        sel = next(t for t in queue if t["id"].startswith(f"select/{tn}/"))
        assert sorted(d for d in sel["deps"] if d.startswith("gen/ar-div/")) == sorted(t["id"] for t in gen)
        assert sum(d.startswith("gen/ar/") for d in sel["deps"]) == len(grid.shards(ctx, tn))


# ---------------------------------------------------------------- 4. length-sorted micro-batches
def test_token_values_sorted_by_length_and_restored(tiny):
    from sdrl.runtime import load
    rt = load("ar", tiny["student"], {**CPU, "vocab_chunk": 7}, lora_cfg=LORA, adapter_seed=1)
    base = getattr(rt.model, rt.model.base_model_prefix)
    widths = []
    hook = base.register_forward_pre_hook(lambda mod, args, kw: widths.append(kw["input_ids"].shape[1]),
                                          with_kwargs=True)
    pairs = [(rt.encode("a " * n), rt.encode("b " * (n % 3 + 1))) for n in (9, 1, 8, 2, 7, 3)]
    with torch.no_grad():
        batched = rt.token_logprobs(pairs, micro_batch=2)
        hook.remove()
        alone = [rt.token_logprobs([p])[0] for p in pairs]
    for a, b, (_, r) in zip(batched, alone, pairs):
        assert len(a) == len(r) and torch.allclose(a, b, atol=1e-5)
    seqs = sorted(len(p) + len(r) for p, r in pairs)
    assert widths == [seqs[1], seqs[3], seqs[5]]                          # each micro-batch of similar lengths


def test_sft_step_micro_batches_by_length(tiny):
    from sdrl.runtime import load
    from sdrl.train import SFTRun
    rt = load("ar", tiny["student"], {**CPU, "vocab_chunk": 7}, lora_cfg=LORA, adapter_seed=1)
    examples = [{"pid": f"p{n}", "source": "ref", "prompt_ids": rt.encode("a " * n), "target_ids": rt.encode("b c")}
                for n in (9, 1, 8, 2)]
    run = SFTRun(rt, {"objective": "ce", "micro_batch": 2, "lr": 1e-3, "clip": 1.0}, "/nonexistent")
    run.examples = examples
    seen = []
    original = rt.token_logprobs
    rt.token_logprobs = lambda pairs, micro_batch: seen.append([len(p) for p, _ in pairs]) or original(
        pairs, micro_batch=micro_batch)
    run.step(rt.optimizer(1e-3), 0, [0, 1, 2, 3])
    lengths = sorted(len(x["prompt_ids"]) for x in examples)
    assert seen == [lengths[:2], lengths[2:]]


# ---------------------------------------------------------------- 5. one bad GPU does not STOP tasks
def test_failing_worker_leaves_tasks_to_others_and_parks(tmp_path, monkeypatch):
    from sdrl import grid
    from sdrl.lease import Leases
    ctx = real_ctx(tmp_path)
    T = grid.task
    queue = [T(f"k{f}/s{s}", "sft-eval", "eval", student=f"m{f}", task="math") for f in range(5) for s in range(3)]
    queue.append(T("after", "grpo", "grpo", deps=["k0/s0"]))
    monkeypatch.setattr(grid, "build_queue", lambda ctx: queue)
    calls = []

    def execute(ctx, t):
        calls.append(t["id"])
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    monkeypatch.setattr(grid, "execute", execute)
    monkeypatch.setattr(grid, "device_check", lambda: None)              # the small matmul still fits
    other = Leases(ctx.runs, worker="nodeB:gpu1:pid7")
    other.beat_worker("running", gpus=1, task="elsewhere")                # a healthy worker is live
    stop = tmp_path / "STOP"
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) >= 5:
            stop.write_text("")
    monkeypatch.setattr(grid.time, "sleep", sleep)
    leases = Leases(ctx.runs, worker="nodeA:gpu0:pid1", max_failures=2)
    logs = []
    try:
        grid.run_queue(ctx, leases=leases, wait=True, poll=0.01, gpus=1, stop_file=stop, log=logs.append)
    finally:
        other.beat_worker("stopped")
    assert len(calls) == len(set(calls)) == 3                            # never the same task twice here
    assert not any(leases.failed(t) for t in queue)                       # nothing STOPPED by one GPU
    assert any("parked" in x for x in logs)
    rec = json.loads(leases.failure_path(queue[0]).read_text())
    assert rec["workers"] == ["nodeA:gpu0:pid1"]


def test_worker_survives_a_dead_stdout(tmp_path, monkeypatch):
    from sdrl import grid
    from sdrl.lease import Leases
    ctx = real_ctx(tmp_path)
    T = grid.task
    queue = [T("one", "sft", "sft")]
    monkeypatch.setattr(grid, "build_queue", lambda ctx: queue)

    def execute(ctx, t):
        ctx.log("inside the task")
        ctx.dir(t).mkdir(parents=True, exist_ok=True)
        (ctx.dir(t) / "COMPLETE.json").write_text("{}")
    monkeypatch.setattr(grid, "execute", execute)

    def broken(message):
        raise BrokenPipeError(32, "Broken pipe")
    leases = Leases(ctx.runs, worker="nodeA:gpu0:pid1")
    assert grid.run_queue(ctx, leases=leases, log=broken) == 1
    assert not leases.held(queue[0])
    run = (ROOT / "scripts" / "run.sh").read_text()
    assert "queue worker --wait ) \\\n      >>\"$logf\" 2>&1 &" in run and "tee -a" not in run
    assert "--pid=" in run


# ---------------------------------------------------------------- 6. training progress
def test_training_progress_reaches_the_task_record(tiny, tmp_path):
    from sdrl.runtime import load
    from sdrl.train import GRPORun, save_adapter
    rt = load("ar", tiny["student"], {**CPU, "vocab_chunk": 7}, lora_cfg=LORA, adapter_seed=1)
    start = save_adapter(tmp_path / "start.pt", rt)
    problems = {f"p{i}": {"id": f"p{i}", "question": f"{i}+1?", "gold": str(i + 1)} for i in range(2)}
    reports = []
    sampling = lambda done, total: reports.append({"stage": "sampling", "done": done, "total": total})  # noqa: E731
    rt.on_batch = sampling
    plan = {"kind": "grpo", "seed": 1, "start": {"adapter": str(tmp_path / "start.pt"), "sha256": start}, "lr": 1e-2,
            "clip": 1.0, "group": 2, "temperature": 1.0, "top_p": 1.0, "max_new": 4, "clip_eps": 0.2, "kl_beta": 0.0,
            "minibatches": 1, "sample_batch": 8, "logprob_batch": 4, "curve_every": 1, "checkpoint_every": 1,
            "steps": [{"problems": ["p0", "p1"], "cycle": 0}] * 3}
    GRPORun(rt, plan, tmp_path / "run", problems=problems, score=lambda t, g: {"correct": len(t) % 2},
            report=lambda **info: reports.append(info)).run()
    assert [r["stage"] for r in reports] == ["train"] * 4                 # no per-call "done == total" records
    assert [r["done"] for r in reports] == [0, 1, 2, 3] and reports[-1]["total"] == 3
    assert rt.on_batch is sampling
