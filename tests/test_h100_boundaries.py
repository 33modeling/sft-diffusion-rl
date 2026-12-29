"""CPU reproductions of lost workers and interrupted or mismatched input streams."""
import errno
import multiprocessing
import os
from pathlib import Path
import random
import signal
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sdrl import grid, h100_recovery as rec, measure, operations, recovery, runtime, train
from sdrl.lease import Leases
from sdrl.util import read_json, read_jsonl, write_json, write_jsonl
from test_h100_recovery import Steps, context, task


class RandomSteps(Steps):
    def step(self, optimizer, index, spec):
        row = super().step(optimizer, index, spec)
        row["draws"] = [random.random(), float(np.random.random()), float(torch.rand(()))]
        with torch.no_grad():
            self.runtime.model.lora_weight.add_(sum(row["draws"]))
        return row


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cut_during_save(folder, boundary):
    seed_all(781)
    save, replace, write = torch.save, Path.replace, train.write_json

    def stop(point):
        if point == boundary:
            os.kill(os.getpid(), signal.SIGKILL)

    def save_torch(data, stream, *args, **kwargs):
        if data.get("step") == 4 and "optimizer" in data and boundary == "write":
            stream.write(b"torn")
            stream.flush()
            stop("write")
        return save(data, stream, *args, **kwargs)

    def replace_file(path, target):
        result = replace(path, target)
        if target.name == "latest.pt" and read_json(folder / "latest.next.json")["step"] == 4:
            stop("weights")
        if target.name == "previous.pt" and read_json(folder / "latest.json")["step"] == 3:
            stop("rotation")
        return result

    def write_record(path, data):
        result = write(path, data)
        if data.get("step") == 4:
            stop(path.name)
        return result

    torch.save, Path.replace, train.write_json = save_torch, replace_file, write_record
    RandomSteps(folder).run()


@pytest.mark.parametrize("cut,restart", [("write", 3), ("rotation", 3), ("latest.next.json", 3),
                                          ("weights", 4), ("latest.json", 4)])
def test_forced_kill_preserves_rng_optimizer_and_input_order(tmp_path, cut, restart):
    ref, task = tmp_path / "ref", tmp_path / "task"
    original = recovery.rng_state()
    try:
        seed_all(781)
        expected = RandomSteps(ref).run()
        child = multiprocessing.get_context("fork").Process(target=cut_during_save, args=(task, cut))
        child.start()
        child.join(20)
        if child.is_alive():
            child.kill()
            child.join(5)
            pytest.fail("checkpoint child did not exit")
        assert child.exitcode == -signal.SIGKILL and not (task / "COMPLETE.json").exists()
        seed_all(321)
        resumed = RandomSteps(task)
        assert resumed.run()["final_policy_hash"] == expected["final_policy_hash"]
        assert resumed.seen == list(range(restart, 6))
        def trace(folder):
            return [(r["step"], r["draws"]) for r in read_jsonl(folder / "updates.jsonl")]
        assert trace(ref) == trace(task)
    finally:
        recovery.restore_rng(original)


def test_nonfinite_or_wrong_batch_never_committed(tmp_path):
    run = Steps(tmp_path)
    row = dict(step=0, rewards=[0., 1.], reward_mean=.5, responses=2)
    for invalid in ({"loss": float("nan")}, {"gradient_norm": float("inf")}, {"problems": [3]}, {"cycle": 7}):
        with pytest.raises(ValueError):
            recovery.check_rows([{**row, **invalid}], 1, run.plan)


def test_inference_retry_preserves_decisions_without_replaying_training(tiny, tmp_path, monkeypatch):
    from test_resume import student
    rt = student(tiny, tmp_path)
    prompts = [rt.encode(f"what is {x} plus 2?") for x in range(4)]
    pairs = [(p, [1, 2]) for p in prompts]
    original = rt.model.get_submodule(rt.model.base_model_prefix)
    forward = original.forward
    with torch.no_grad():
        expected = rt.token_logprobs(pairs, micro_batch=4)
        logits = rt.choice_logits(prompts, [1, 2], micro_batch=4)
    seen = []
    def capped(*args, **kwargs):
        seen.append(len(kwargs["input_ids"]))
        if seen[-1] > 2:
            raise torch.cuda.OutOfMemoryError("simulated allocation")
        return forward(*args, **kwargs)
    monkeypatch.setattr(original, "forward", capped)
    with torch.no_grad():
        got = rt.token_logprobs(pairs, micro_batch=4)
        assert seen == [4, 2, 2]
        for a, b in zip(got, expected):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(rt.choice_logits(prompts, [1, 2], micro_batch=4), logits)
    seen.clear()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        rt.token_logprobs(pairs, micro_batch=4)
    assert seen == [4]
    rt.model.train()
    with torch.no_grad(), pytest.raises(torch.cuda.OutOfMemoryError):
        rt.token_logprobs(pairs, micro_batch=4)
    assert seen == [4, 4]


def test_oom_one_row_and_unrelated_errors_propagate():
    model = torch.nn.Linear(1, 1).eval()
    for error in (torch.cuda.OutOfMemoryError("one row"), RuntimeError("model error")):
        seen = []
        def fail(size):
            seen.append(size)
            raise error
        with torch.no_grad(), pytest.raises(type(error)):
            runtime._inference_batch(model, fail, 4)
        assert seen == ([4, 2, 1] if isinstance(error, torch.cuda.OutOfMemoryError) else [4])


def test_duplicate_sample_index_cannot_hide_missing_eval_response(tmp_path):
    with pytest.raises(ValueError, match="lack"):
        measure.reuse_rows([{"id": "q", "j": 0}] * 2, ["q"], samples=2, pass1_samples=1,
                           out_dir=tmp_path, rows_name="rows", summary_name="summary")
    assert not list(tmp_path.iterdir())


def test_shard_conflicts_do_not_silently_change_registered_inputs(tmp_path):
    from test_resume import _EvalRuntime
    rt = _EvalRuntime()
    kw = dict(generator="ar", task="math", gen_seed=100, n=2, max_new=3,
              settings={"kind": "ar", "temperature": 1., "batch": 2}, out_dir=tmp_path)
    problems = [{"id": "q", "gold": "1", "question": "1"}]
    original, _ = measure.generate_shard(rt, problems, **kw)
    partial = tmp_path / "partial.jsonl"
    assert len(original) == 2
    with pytest.raises(ValueError, match="different generator"):
        measure.generate_shard(rt, problems, **{**kw, "gen_seed": 20})
    write_jsonl(partial, original + [dict(original[0], text="another")])
    with pytest.raises(ValueError, match="conflicting"):
        measure.generate_shard(rt, problems, **kw)
    write_jsonl(partial, [dict(original[0], j=7)])
    with pytest.raises(ValueError, match="outside"):
        measure.generate_shard(rt, problems, **kw)


@pytest.mark.parametrize("lose", [True, False])
def test_transient_partial_checkpoint_rechecks_ownership_before_retry(tmp_path, monkeypatch, lose):
    save = torch.save
    interrupted = []
    def glitch(data, stream, *args, **kwargs):
        if data.get("step") == 3 and "optimizer" in data and not interrupted:
            interrupted.append(True)
            stream.write(b"partial checkpoint")
            raise OSError(errno.ESTALE, "stale file handle")
        return save(data, stream, *args, **kwargs)
    def guard():
        if interrupted and lose:
            raise grid.LeaseLost("another worker took over")
    monkeypatch.setattr(torch, "save", glitch)
    run = Steps(tmp_path, guard=guard)
    if lose:
        with pytest.raises(grid.LeaseLost):
            run.run()
        assert read_json(tmp_path / "latest.json")["step"] == 2
        assert not (tmp_path / "COMPLETE.json").exists()
    else:
        assert run.run()["updates"] == 6 and run.seen == list(range(6))
    assert interrupted and not list(tmp_path.glob("*.tmp"))


def test_collective_deadline_requires_stalled_progress_and_a_distributed_frame(monkeypatch):
    watch = SimpleNamespace()
    frame = SimpleNamespace(f_back=None, f_lineno=72,
                            f_code=SimpleNamespace(co_filename="/opt/torch/distributed/api.py", co_name="all_reduce"))
    clock = [0.]
    monkeypatch.setenv("H100_COMM_TIMEOUT_SECONDS", "90")
    monkeypatch.setattr(operations.time, "monotonic", lambda: clock[0])
    assert not operations.communication_stalled(watch, frame, 200)
    clock[0] = 91.
    assert not operations.communication_stalled(watch, frame, 1)
    assert not operations.communication_stalled(watch, frame, 91)
    clock[0] = 181.
    assert operations.communication_stalled(watch, frame, 91)
    frame.f_code.co_filename = "/opt/unrelated.py"
    assert not operations.communication_stalled(watch, frame, 300)


def test_loaded_model_preference_respects_deadline_and_block_order(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    ctx._runtime[("ar", "warm")] = object()
    cold, warm = task("first", .05), task("second", 1.)
    cold["params"]["models"] = ["cold"]
    warm["params"]["models"] = ["warm"]
    cold["block"] = warm["block"] = "first"
    assert grid.next_task(ctx, [cold, warm]) == warm
    warm["block"] = "later"
    assert grid.next_task(ctx, [cold, warm]) == cold
    warm["block"] = "first"
    monkeypatch.setattr(operations.ops, "remaining_seconds", lambda: 300)
    assert grid.next_task(ctx, [cold, warm]) == cold


def test_deterministic_failure_does_not_burn_another_worker(tmp_path):
    leases = Leases(tmp_path / "runs", worker="host:gpu:worker", max_failures=4)
    bad, oom = task("wrong_plan"), task("too_large")
    leases.code = "same"
    leases.record_failure(bad, ValueError("plan hash differs"))
    assert leases.failed(bad) and leases.failure_count(bad) == 1
    for n in range(2):
        leases.record_failure(oom, RuntimeError("CUDA out of memory"))
        assert leases.failed(oom) == (n == 1)
    assert leases.restart_failures()["retried"] == 2
    assert not leases.failed(bad) and not leases.failed(oom)


def test_transient_failure_record_read_does_not_repeat_a_stopped_task(tmp_path, monkeypatch):
    leases = Leases(tmp_path / "runs", worker="host:gpu:worker")
    t = task("wrong_plan")
    leases.record_failure(t, ValueError("plan hash differs"))
    read = Path.read_text
    attempts = []
    def glitch(path, *args, **kwargs):
        attempts.append(path)
        if len(attempts) == 1:
            raise OSError(errno.ESTALE, "stale file handle")
        return read(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", glitch)
    assert leases.failed(t) and len(attempts) == 2


def test_local_speed_and_measured_saves_reach_the_worker_record(tmp_path):
    ctx = context(tmp_path)
    t = task("learn", .1)
    t.update(kind="grpo")
    with operations.task(ctx, t):
        Steps(ctx.dir(t) / "run").run()
    path, = (tmp_path / ".h100-ops/workers").glob("*.json")
    cost = read_json(path)
    assert cost["save_count"] == 6 and cost["save_bytes"] > 0 and cost["save_time"] > 0
    rec.observe_speed(tmp_path, {"state": "done", "gpus": 1, "elapsed": 180, "estimated_seconds": 360})
    assert operations.time_rank(ctx, t, 275)[0] == 0


def test_collective_timeout_is_reported_before_restart(tmp_path):
    ctx = context(tmp_path)
    with operations.task(ctx, task("stuck")):
        operations.record_stall(ctx, "distributed collective timeout: all_reduce")
    path, = (tmp_path / ".h100-ops/workers").glob("*.json")
    last = read_json(path)["last"]
    assert last["state"] == "failed" and last["cause"] == "collective_timeout"


def test_published_evidence_preserves_first_result_and_marks_budget_or_table_gaps(tmp_path):
    ctx = context(tmp_path)
    ctx.cfg["grpo"] = {"updates": 6}
    training, evaluation = task("learn"), task("score")
    training.update(kind="grpo", params=dict(study="student", student="tiny", task="math", seed=2, condition="A"))
    result = Steps(ctx.dir(training) / "run").run()
    scores = {"pass@1": .25, "samples": 2, "items": 3, "responses": 6}
    write_json(ctx.dir(training) / "COMPLETE.json", result)
    write_json(ctx.dir(evaluation) / "COMPLETE.json", scores)
    model = {"records": [dict(task=t, id=t["id"], state="done") for t in (training, evaluation)]}
    operations.publish(ctx, model)
    folder = tmp_path / ".h100-ops"
    baseline = read_json(folder / "reproduction.json")["baseline"]
    assert read_json(folder / "summary.json")["complete"]
    ctx = context(tmp_path)
    ctx.cfg["grpo"] = {"updates": 7}
    write_json(ctx.dir(evaluation) / "COMPLETE.json", {**scores, "pass@1": None})
    operations.publish(ctx, model)
    evidence = read_json(folder / "reproduction.json")
    assert not read_json(folder / "summary.json")["complete"] and evidence["baseline"] == baseline
    assert any("prior result conflict" in issue for issue in evidence["issues"])
    assert any("budgets differ" in issue for issue in evidence["issues"])
    assert any("missing table value" in issue for issue in evidence["issues"])
