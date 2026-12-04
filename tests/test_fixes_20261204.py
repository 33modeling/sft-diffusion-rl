"""Regression tests of the 2026-12-04 review fixes: Dream infilling with mixed suffix lengths, gen-sft model list and
tokenizer order, AR engine, tracking reuse of the final evaluation, prefetch / ensure pins, worker stop rule."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CPU = {"device": "cpu", "dtype": "bfloat16", "cpu_dtype": "float32"}


def dream_batch_average(model, calls):
    """A diffusion_generate with Dream's own transfer rule (generation_utils._sample): per step it unmasks
    mask_index.sum() / batch positions in EVERY row (top-k over confidences that are -inf off the masks)."""
    def generate(inputs, generation_config=None, attention_mask=None, **kwargs):
        g = generation_config
        mask_id = g.mask_token_id
        b = inputs.shape[0]
        x = F.pad(inputs, (0, g.max_new_tokens), value=mask_id)
        hook = kwargs.get("generation_tokens_hook_func")
        if hook is not None:
            x = hook(None, x, None)
        for i in range(g.steps):
            masked = x == mask_id
            avg = masked.sum() / b
            frac = 1 - (g.steps - i - 1) / (g.steps - i)
            n = int(avg * frac) if i < g.steps - 1 else int(avg)
            if n == 0:
                continue
            logits = model(x, None, None).logits.float()
            logits[..., mask_id] = -float("inf")
            probs = F.softmax(logits, -1)
            draw = probs.argmax(-1)
            conf = probs.gather(-1, draw[..., None]).squeeze(-1).masked_fill(~masked, -float("inf"))
            top = conf.topk(n, -1).indices
            x.scatter_(1, top, draw.gather(1, top))
        calls.append((inputs.clone(), x.clone()))
        return SimpleNamespace(sequences=x)
    return generate


def test_dream_infill_mixed_suffix_lengths(tiny):
    from sdrl.runtime import load
    rt = load("diffusion", tiny["dream"], CPU, lora_cfg=None, adapter_seed=1, task="gsm8k")
    calls = []
    rt.model.diffusion_generate = dream_batch_average(rt.model, calls)
    prompts = [rt.encode("Q: one plus one?"), rt.encode("Q: 100 times 12 plus 34?")] * 3
    short, long_ = rt.encode(" 2") + [rt.end_id], rt.encode(" 1234567890 and more") + [rt.end_id]
    assert len(short) != len(long_)
    suffixes = [short, long_, short, long_, long_, short]
    out = rt.sample(prompts, list(range(6)), max_new=24, steps=6, temperature=1.0, top_p=None, alg="entropy",
                    alg_temp=0.0, batch_seqs=4, suffixes=suffixes)
    assert len(calls) == 2                      # one call per suffix length
    for inputs, x in calls:
        w = inputs.shape[1]
        assert bool((x[:, :w] == inputs).all())                  # the prompt is never re-sampled
        assert int((x[:, w:] == rt.mask_id).sum()) == 0          # nothing is left masked
    for o, sfx in zip(out, suffixes):
        assert o["response_ids"][-len(sfx):] == sfx and rt.mask_id not in o["body_ids"]


def test_infill_body_refuses_leftover_mask():
    from sdrl.runtime import infill_body
    with pytest.raises(RuntimeError):
        infill_body([10, 7, 11, 2], [2], {0}, mask_id=7)
    assert infill_body([10, 0, 11, 2, 7], [2], {0}, mask_id=7) == [10, 11]


def real_ctx(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


def test_gen_sft_lists_both_generators_and_resolves_the_other_first(tmp_path, monkeypatch):
    from sdrl import grid
    from sdrl.models import ModelWait
    ctx = real_ctx(tmp_path)
    G = ctx.cfg["generators"]
    both = {G["diffusion"]["model"], G["ar"]["model"]}
    gen = [t for t in grid.build_queue(ctx) if t["kind"] == "gen_sft"]
    assert gen and all(set(t["params"]["models"]) == both for t in gen)
    calls = []

    def revision(model):
        calls.append(("revision", model))
        raise ModelWait("being downloaded elsewhere")
    monkeypatch.setattr(ctx, "revision", revision)
    monkeypatch.setattr(ctx, "runtime", lambda *a, **k: calls.append(("runtime",)) or pytest.fail("loaded first"))
    t = next(t for t in gen if t["params"]["generator"] == "diffusion")
    with pytest.raises(ModelWait):
        grid.run_gen_sft(ctx, t, tmp_path / "out")
    assert calls == [("revision", G["ar"]["model"])]


def test_ar_generator_uses_hf_engine_even_with_vllm(tmp_path, monkeypatch):
    import sys
    from sdrl import grid, measure
    ctx = real_ctx(tmp_path)
    assert ctx.cfg["generators"]["ar"]["engine"] == "hf"
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0"))
    rt = SimpleNamespace(stop_ids=[1])
    monkeypatch.setattr(grid, "load_generator", lambda *a: rt)
    seen = {}
    monkeypatch.setattr(measure, "generate_shard", lambda r, *a, engine=None, **k: (seen.update(engine=engine) or [], 1.))
    rows, engine, _, _ = grid.sample_source(ctx, None, tmp_path, generator="ar", task_name="math", problems=[],
                                            settings={"temperature": 1.0}, seed_name="ar", n=1, gen_seed=1)
    assert engine == "hf" and seen["engine"] is None


def test_merged_copy_keeps_small_lora_update(tiny, tmp_path):
    from sdrl import lora
    from sdrl.runtime import load, merged_copy
    rt = load("ar", tiny["ar"], CPU, lora_cfg={"targets": ["q_proj"], "rank": 2, "alpha": 4}, adapter_seed=1)
    mod = next(m for m in rt.model.modules() if isinstance(m, lora.LoRALinear))
    with torch.no_grad():
        mod.base.to(torch.bfloat16)          # the H100 setting: bf16 base weights, float32 adapter
        mod.base.weight.normal_(0, 0.02)
        mod.lora_B.fill_(1e-4)
    want = mod.base.weight.float() + (mod.lora_B.float() @ mod.lora_A.float()) * mod.scale
    out = merged_copy(rt, tmp_path / "merged")
    from safetensors.torch import load_file
    weights = {}
    for f in out.glob("*.safetensors"):
        weights.update(load_file(f))
    got = next(v for k, v in weights.items() if k.endswith("q_proj.weight") and v.shape == want.shape)
    assert got.dtype == torch.float32
    assert any(torch.allclose(v.float(), want, atol=1e-7) for k, v in weights.items() if k.endswith("q_proj.weight"))


def test_track_final_point_reuses_eval_rows(tiny, tmp_path):
    from sdrl.runtime import load
    from sdrl.measure import evaluate, read_rows, reuse_rows
    rt = load("ar", tiny["student"], {**CPU, "vocab_chunk": 7},
              lora_cfg={"targets": ["q_proj", "v_proj"], "rank": 2, "alpha": 4}, adapter_seed=1)
    probs = [{"id": f"p{i}", "question": f"Tom has {i} apples and buys 2 more?", "gold": str(i + 2)} for i in range(5)]
    kw = dict(eval_seed=20261202, set_name="math500", pass1_samples=2, temperature=0.6, top_p=1.0, max_new=12)
    evaluate(rt, probs, samples=6, out_dir=tmp_path / "eval", batch_seqs=16, auc_k=0, **kw)
    track = [probs[3], probs[1]]
    sampled = evaluate(rt, track, samples=4, out_dir=tmp_path / "track", batch_seqs=16, auc_k=0,
                       rows_name="u.rows.jsonl.gz", summary_name="u.json", **kw)
    reused = reuse_rows(read_rows(tmp_path / "eval" / "eval.rows.jsonl.gz"), ["p3", "p1"], samples=4,
                        pass1_samples=2, out_dir=tmp_path / "reuse", rows_name="u.rows.jsonl.gz",
                        summary_name="u.json")
    a = read_rows(tmp_path / "track" / "u.rows.jsonl.gz")
    b = read_rows(tmp_path / "reuse" / "u.rows.jsonl.gz")
    assert [(r["id"], r["j"], r["text"]) for r in a] == [(r["id"], r["j"], r["text"]) for r in b]
    for key in ("pass@1", "pass@k", "unfinished", "mean_tokens"):
        assert sampled[key] == reused[key]
    assert reused["entropy"] == pytest.approx(sampled["entropy"], rel=1e-4)


def test_track_queue_reuses_final_eval_and_its_judge(tmp_path):
    from sdrl import grid
    ctx = real_ctx(tmp_path)
    by = {t["id"]: t for t in grid.build_queue(ctx)}
    tracks = [t for i, t in by.items() if i.endswith("/track")]
    assert tracks
    for t in tracks:
        rid = t["id"][:-len("/track")]
        assert t["deps"] == [rid, f"{rid}/eval"]
        judge = by.get(f"{rid}/track/judge")
        if judge is not None and f"{rid}/eval/judge" in by:
            assert f"{rid}/eval/judge" in judge["deps"]


def test_prefetch_and_ensure_use_the_pinned_commit(tmp_path, monkeypatch):
    import subprocess
    import sys
    from sdrl.grid import load_config
    hub, pins = tmp_path / "hub", tmp_path / "pins.json"
    monkeypatch.setenv("SDRL_FETCH", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("SDRL_PINS", str(pins))
    monkeypatch.delenv("SDRL_LOCAL_MODELS", raising=False)
    import sdrl.models as m
    snaps = tmp_path / "snaps"
    snaps.mkdir()
    child = ("import sys, json, pathlib\nrev = sys.argv[2] or 'b' * 40\n"
             f"pathlib.Path({str(snaps)!r}, rev).touch()\nprint(json.dumps({{'revision': rev}}))")
    monkeypatch.setattr(m, "CHILD", child)
    monkeypatch.setattr(m, "_complete", lambda repo, rev: (snaps / rev).exists())
    monkeypatch.setattr(m, "_total_gb", lambda *a: 1.0)
    repo, pin = "Qwen/Qwen3-1.7B-Base", load_config(str(ROOT / "configs" / "h100.json"))["model_revisions"][
        "Qwen/Qwen3-1.7B-Base"]
    # an old prefetch (no revision) left main's commit in .ok and the pins file
    pins.write_text('{"model_revisions": {}}')
    m.download(repo, log=lambda *a: None, tick=0.01)
    assert m.ready(repo) == "b" * 40
    # committed pins win over the pins file in run.sh's config order
    order = (ROOT / "scripts" / "run.sh").read_text()
    assert "CONFIG=configs/main.json,$PINS,configs/h100.json" in order
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{pins},{ROOT / 'configs' / 'h100.json'}")
    assert cfg["model_revisions"][repo] == pin
    # a worker with the pin fetches the pinned commit instead of failing
    assert m.ensure(repo, pin, log=lambda *a: None) == pin and (snaps / pin).exists()
    assert m.ready(repo) == "b" * 40                     # the first download's state is left as it was
    # the prefetch passes repo=pin pairs
    new = "Qwen/Qwen2.5-1.5B"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    code = ("import sys, sdrl.models as m, pathlib; m.CHILD = sys.argv[1]; "
            f"m._complete = lambda r, v: pathlib.Path({str(snaps)!r}, v).exists(); m._total_gb = lambda *a: 1.0; "
            "sys.argv = ['x', sys.argv[2]]; exec(open(m.__file__).read().split('if __name__ == \"__main__\":', 1)[1]"
            ".replace('\\n    ', '\\n'), vars(m))")
    subprocess.run([sys.executable, "-c", code, child, f"{new}=" + "c" * 40], env=env, check=True,
                   capture_output=True, timeout=120)
    assert m.ready(new) == "c" * 40


def test_worker_waits_on_shared_cause_but_stops_on_device_error(tmp_path, monkeypatch):
    from sdrl import grid
    from sdrl.lease import Leases
    ctx = real_ctx(tmp_path)
    T = grid.task
    students = (("Qwen/Qwen2.5-1.5B", "math"), ("Qwen/Qwen2.5-1.5B", "gsm8k"), ("Qwen/Qwen3-1.7B-Base", "math"))
    queue = [T(f"sft/{st}/{tn}/eval", "sft-eval", "eval", student=st, task=tn) for st, tn in students]
    queue.append(T("late", "grpo", "grpo", deps=["gate"]))
    queue.append(T("gate", "sft", "sft"))
    monkeypatch.setattr(grid, "build_queue", lambda ctx: queue)
    message = {"text": "cannot load embedder"}
    ran = []

    def execute(ctx, t):
        if t["kind"] == "eval":
            raise OSError(message["text"])
        ran.append(t["id"])
        ctx.dir(t).mkdir(parents=True, exist_ok=True)
        (ctx.dir(t) / "COMPLETE.json").write_text("{}")
    monkeypatch.setattr(grid, "execute", execute)
    other = Leases(ctx.runs, worker="nodeB:gpu3:pid9")
    held = other.acquire(queue[-1])         # the gate runs on another node, then finishes
    logs = []

    def log(text):
        logs.append(text)
        if "shared cause" in text and held is not None and not ctx.done(queue[-1]):
            ctx.dir(queue[-1]).mkdir(parents=True, exist_ok=True)
            (ctx.dir(queue[-1]) / "COMPLETE.json").write_text("{}")
            held.release()
    grid.run_queue(ctx, leases=Leases(ctx.runs, worker="nodeA:gpu0:pid1", max_failures=1), wait=True, poll=0.01,
                   log=log, max_tasks=1)
    assert ran == ["late"] and not any("stopping this worker" in x for x in logs)
    # a device error stops the worker
    ctx2 = real_ctx(tmp_path / "b")
    monkeypatch.setattr(grid, "build_queue", lambda ctx: queue[:3])
    message["text"] = "CUDA error: an illegal memory access was encountered"
    logs.clear()
    grid.run_queue(ctx2, leases=Leases(ctx2.runs, worker="nodeA:gpu0:pid2", max_failures=1), wait=True, poll=0.01,
                   log=log, max_tasks=5)
    assert any("stopping this worker" in x for x in logs)
