"""CPU-only restart and scheduling checks. No result here is a model-quality measurement."""
import os
import signal
import time

import pytest
import torch

from sdrl import grid, lora, operations, resume, train
from sdrl.lease import Leases
from sdrl.util import read_json, read_jsonl, sha256_file, write_json, write_jsonl


class CPU:
    on_batch = None

    def __init__(self):
        self.model = torch.nn.Module()
        self.model.register_parameter("lora_weight", torch.nn.Parameter(torch.zeros(2)))

    def parameters(self):
        return lora.adapter_parameters(self.model)

    def reset_adapter(self, seed):
        with torch.no_grad():
            self.model.lora_weight.fill_(seed)

    def optimizer(self, lr):
        return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0)

    def policy_hash(self):
        return lora.policy_hash(self.model)


class Steps(train.Run):
    """Use the production training loop with two optimizer mutations per completed update."""
    def __init__(self, path, *, every=1, seed=1, **kwargs):
        plan = dict(kind="grpo", lr=.01, adapter_seed=seed, group=2, checkpoint_every=every, snapshot_every=2,
                    steps=[{"problems": [i]} for i in range(6)])
        super().__init__(CPU(), plan, path, **kwargs)
        self.seen, self.hook = [], None

    def step(self, optimizer, index, spec):
        self.seen.append(index)
        for j in range(2):
            self.runtime.model.lora_weight.grad = torch.tensor([j + .1, index + .2])
            self._finish(optimizer)
            if j == 0 and self.hook:
                self.hook(index)
        return {"rewards": [0., 1.], "reward_mean": .5, "responses": 2}

    def summarize(self, rows):
        return {"train_rewards": [{"update": i, "reward_mean": r["reward_mean"]} for i, r in enumerate(rows, 1)]}


def interrupted(path):
    def stop(**info):
        if info["done"] == 4:
            raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        Steps(path, report=stop).run()


@pytest.mark.parametrize("file", ["latest.pt", "latest.json", "updates.jsonl"])
def test_fallback_restores_exact_optimizer_history_and_snapshots(tmp_path, file):
    ref = Steps(tmp_path / "reference").run()
    folder = tmp_path / "task"
    interrupted(folder)
    assert [read_json(folder / f"{name}.json")["step"] for name in ("latest", "previous")] == [4, 3]
    (folder / file).write_bytes(b"interrupted")
    run = Steps(folder)
    result = run.run()
    assert result["final_policy_hash"] == ref["final_policy_hash"]
    assert run.seen == ([3, 4, 5] if file == "latest.pt" else [4, 5])
    assert [r["step"] for r in read_jsonl(folder / "updates.jsonl")] == list(range(6))
    assert [r["sha256"] for r in result["snapshots"]] == [r["sha256"] for r in ref["snapshots"]]
    for name, step in (("latest", 6), ("previous", 5)):
        meta = read_json(folder / f"{name}.json")
        assert meta["step"] == step and meta["sha256"] == sha256_file(folder / f"{name}.pt")


def test_two_bad_copies_or_changed_plan_never_restart_at_zero(tmp_path):
    interrupted(tmp_path)
    original = (tmp_path / "plan.json").read_bytes()
    with pytest.raises(ValueError, match="plan hash"):
        Steps(tmp_path, seed=2).run()
    assert (tmp_path / "plan.json").read_bytes() == original
    for slot in ("latest", "previous"):
        (tmp_path / f"{slot}.pt").write_bytes(b"broken")
    run = Steps(tmp_path)
    with pytest.raises(ValueError, match="no verified checkpoint"):
        run.run()
    assert not run.seen
    assert all((tmp_path / f"{slot}.pt").read_bytes() == b"broken" for slot in ("latest", "previous"))


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_real_signal_during_optimizer_update_commits_only_complete_state(tmp_path, sig):
    old = signal.getsignal(sig)
    ref = Steps(tmp_path / "reference", every=25).run()
    run = Steps(tmp_path / "task", every=25)
    run.hook = lambda index: os.kill(os.getpid(), sig) if index == 2 else None
    with pytest.raises(KeyboardInterrupt):
        run.run()
    assert signal.getsignal(sig) == old and read_json(run.out / "latest.json")["step"] == 3
    assert not (run.out / "COMPLETE.json").exists()
    resumed = Steps(run.out, every=25)
    assert resumed.run()["final_policy_hash"] == ref["final_policy_hash"]
    assert resumed.seen == [3, 4, 5]


def test_interrupted_half_update_rolls_back_to_the_last_boundary(tmp_path):
    ref = Steps(tmp_path / "reference").run()
    run = Steps(tmp_path / "task")
    def cut(index):
        if index == 2:
            raise KeyboardInterrupt("incomplete optimizer mutation")
    run.hook = cut
    with pytest.raises(KeyboardInterrupt):
        run.run()
    assert read_json(run.out / "latest.json")["step"] == 2
    assert Steps(run.out).run()["final_policy_hash"] == ref["final_policy_hash"]


def test_time_pressure_shortens_checkpoint_and_evaluation_sync(tmp_path, monkeypatch):
    monkeypatch.setenv("H100_DEADLINE_EPOCH", str(time.time() + 20))
    saved = []
    Steps(tmp_path, every=25, report=lambda **r: saved.append(r["done"]) if r["saved"] else None).run()
    assert saved == [1, 2, 3, 4, 5, 6]
    saver = resume.Saver(tmp_path / "eval.partial.jsonl")
    saver.add([{"i": 0}])
    assert saver.handle is None


def test_partial_eval_repeats_only_the_damaged_response(tmp_path):
    runtime = CPU()
    calls = []
    def sample(prompts, seeds, **settings):
        calls.extend(seeds)
        return [{"response_ids": [seed]} for seed in seeds]
    runtime.sample = sample
    path = tmp_path / "answers.jsonl"
    def evaluate():
        return resume.ar_sample(runtime, [[1], [2]], [7, 8], path=path, batch_seqs=2)
    original = evaluate()
    rows = read_jsonl(path)
    rows[0]["out"]["response_ids"] = [100]
    write_jsonl(path, rows)
    assert evaluate() == original and calls == [7, 8, 7]


def test_rebuilds_mismatched_reward_export_from_verified_history(tmp_path):
    result = Steps(tmp_path).run()
    path = tmp_path / "COMPLETE.json"
    write_json(path, {**result, "train_rewards": [{"update": i, "reward_mean": .1} for i in range(1, 7)]})
    run = Steps(tmp_path)
    assert run.run()["final_policy_hash"] == result["final_policy_hash"] and not run.seen
    assert read_json(path)["train_rewards"] == result["train_rewards"]


def test_lost_lease_does_not_publish_an_update(tmp_path):
    lost = False
    def guard():
        if lost:
            raise grid.LeaseLost("taken over")
    def change(index):
        nonlocal lost
        lost = index == 2
    run = Steps(tmp_path, guard=guard)
    run.hook = change
    with pytest.raises(grid.LeaseLost):
        run.run()
    assert read_json(tmp_path / "latest.json")["step"] == 2
    assert not (tmp_path / "COMPLETE.json").exists()


def context(tmp_path):
    return grid.Context({"paths": {"runs": str(tmp_path / "runs")}})


def task(name, hours=1):
    return dict(pair="sdrl", id=name, kind="eval", gpus=1, hours=hours, deps=[], params={})


def test_deadline_uses_saved_progress_prefers_short_work_and_stops(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    long, short = task("long"), task("short", .01)
    monkeypatch.setenv("H100_DEADLINE_EPOCH", str(time.time() + 180))
    assert grid.next_task(ctx, [long, short]) == short
    write_json(ctx.dir(long) / "progress.json", {"done": 99, "total": 100})
    assert grid.next_task(ctx, [long, short]) == long
    monkeypatch.setenv("H100_DEADLINE_EPOCH", str(time.time() + 30))
    assert grid.next_task(ctx, [long, short]) is None and ctx.time_deferred


def test_retry_is_taken_by_another_live_node_before_fresh_work(tmp_path):
    ctx = context(tmp_path)
    a = Leases(ctx.runs, worker="one:gpu0:pid1")
    b = Leases(ctx.runs, worker="two:gpu0:pid2")
    new, failed = task("new"), task("retry")
    b.beat_worker("running", gpus=1)
    a.record_failure(failed, RuntimeError("fault"))
    assert grid.next_task(ctx, [new, failed], b) == failed
    assert grid.next_task(ctx, [failed], a) is None


def test_reward_audit_rejects_substitution_gaps_and_bad_measurements():
    training = {"updates": 50, "train_rewards": [{"update": i, "reward_mean": .1} for i in range(1, 51)],
                "snapshots": [{"step": 25}]}
    heldout = [{"step": 25, "pass@1": .5}, {"step": 50, "pass@1": .6}]
    operations.check_rewards(training, heldout)
    for bad in (heldout[:1], [heldout[0], heldout[0]], [{"step": 25, "reward_mean": .2}, heldout[1]]):
        with pytest.raises(ValueError):
            operations.check_rewards(training, bad)
    with pytest.raises(ValueError):
        operations.check_rewards({**training, "snapshots": []}, heldout[1:])
    with pytest.raises(ValueError):
        operations.check_rewards({**training, "train_rewards": training["train_rewards"][:-1]}, heldout)


def test_task_monitor_records_loss_and_real_progress_and_publishes(tmp_path, monkeypatch):
    ctx, t = context(tmp_path), task("test")
    def lose(c, _):
        c.report(stage="train", done=2, total=4, saved=True)
        raise grid.LeaseLost("other worker")
    monkeypatch.setattr(grid, "_execute", lose)
    with pytest.raises(grid.LeaseLost):
        grid.execute(ctx, t)
    record, = (tmp_path / ".h100-ops/attempts").glob("*/*/*.json")
    row = read_json(record)
    assert row["state"] == "lost" and row["saved_step"] == 2
    operations.publish(ctx, {"records": [dict(state="done"), dict(state="retrying", id="test", est=.5)]})
    summary = read_json(tmp_path / ".h100-ops/summary.json")
    assert not summary["complete"] and summary["remaining_gpu_hours"] == .5 and summary["failed"] == 1
    operations.publish(ctx, {"records": [dict(state="done")]})
    assert read_json(tmp_path / ".h100-ops/summary.json")["complete"]


def test_tampered_result_cannot_unlock_dependent_work(tmp_path):
    ctx, t = context(tmp_path), task("test")
    result = {"pass@1": .75, "task": t["id"], "phase": "sft"}
    path = ctx.dir(t) / "COMPLETE.json"
    sealed = {**result, **operations.seal(t, result)}
    write_json(path, sealed)
    assert ctx.done(t)
    write_json(path, {**sealed, "pass@1": .9})
    fresh = context(tmp_path)
    assert not fresh.done(t) and fresh.complete(t["id"]) is None


def test_replaced_evaluation_file_is_rechecked_even_at_same_size(tmp_path):
    ctx, t = context(tmp_path), task("eval")
    folder = ctx.dir(t)
    folder.mkdir(parents=True)
    data = folder / "eval.rows.jsonl.gz"
    data.write_bytes(b"sample")
    result = {"task": t["id"], "rows_sha256": sha256_file(data)}
    write_json(folder / "COMPLETE.json", {**result, **operations.seal(t, result, folder)})
    assert ctx.done(t)
    data.write_bytes(b"broken")
    os.utime(data, (1, 1))
    fresh = context(tmp_path)
    assert not fresh.done(t) and fresh.complete(t["id"]) is None
