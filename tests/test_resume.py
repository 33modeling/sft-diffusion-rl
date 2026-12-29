"""A task killed part-way continues from what it saved and gives the rows of a run that was never killed."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from conftest import smoke_config  # noqa: F401  (puts src on the path)


class Killed(RuntimeError):
    pass


LORA = {"rank": 2, "alpha": 4, "targets": ["q_proj", "v_proj"]}


def settings(tiny, tmp_path):
    from sdrl.grid import load_config  # noqa: F401
    cfg = smoke_config(tiny, tmp_path)
    return cfg


def problems(n):
    return [{"id": f"p{i}", "question": f"Tom has {i} apples and buys {i * i} more. How many?" + " Why?" * (i % 3),
             "gold": str(i + i * i), "solution": f"{i + i * i}"} for i in range(n)]


def dream(tiny, tmp_path):
    from sdrl.runtime import load
    cfg = settings(tiny, tmp_path)
    return load("diffusion", tiny["dream"], cfg["runtime"], lora_cfg=cfg["runtime"].get("lora") or LORA, adapter_seed=1,
                task="math", chat=True)


def student(tiny, tmp_path):
    from sdrl.runtime import load
    cfg = settings(tiny, tmp_path)
    return load("ar", tiny["student"], cfg["runtime"], lora_cfg=cfg["runtime"].get("lora") or LORA, adapter_seed=1,
                task="math", chat=False)


def shard(rt, out, **kw):
    from sdrl.measure import generate_shard
    s = {"kind": "diffusion", "batch": 4, "steps": 8, "temperature": 1.0, "top_p": 0.95, "alg": "entropy",
         "alg_temp": 0.5}
    return generate_shard(rt, problems(6), generator="diffusion", task="math", gen_seed=1, n=2, max_new=8,
                          settings=s, out_dir=out, **kw)[0]


@pytest.mark.parametrize("stop", [1, 2])
def test_killed_dream_shard_keeps_its_finished_batches(tiny, tmp_path, monkeypatch, stop):
    rt = dream(tiny, tmp_path)
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    reference = shard(rt, tmp_path / "a", block=4)
    assert not (tmp_path / "a" / "chunks.jsonl").exists()
    real, calls = type(rt)._sample_chunk, []

    def counted(self, index, *a, limit=None):
        if len(calls) >= limit[0]:
            raise Killed()
        calls.append(len(index))
        return real(self, index, *a)
    limit = [stop]
    monkeypatch.setattr(type(rt), "_sample_chunk", lambda self, *a: counted(self, *a, limit=limit))
    with pytest.raises(Killed):
        shard(rt, tmp_path / "b", block=4)
    for name in ("chunks.jsonl", "partial.jsonl"):
        path = tmp_path / "b" / name
        if path.exists():
            with open(path, "a") as handle:
                handle.write('{"pid": "p0", "j"')            # a write cut by the kill
    calls.clear()
    limit[0] = 99
    assert shard(rt, tmp_path / "b", block=4) == reference
    assert len(calls) == 3 - stop


def test_generation_time_of_a_restarted_shard_covers_every_attempt(tiny, tmp_path, monkeypatch):
    """The time of a shard is the sum over its saved blocks, not the time of the last attempt."""
    import sdrl.measure as M
    from sdrl.measure import generate_shard, generation_time
    rt = dream(tiny, tmp_path)
    now, limit, drawn = [0.], [1], []
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    real = type(rt)._sample_chunk

    def slow(self, index, *a):
        if len(drawn) >= limit[0]:
            raise Killed()
        drawn.append(len(index))
        now[0] += 10.                              # every batch of 4 rows takes 10 s
        return real(self, index, *a)
    monkeypatch.setattr(type(rt), "_sample_chunk", slow)
    s = {"kind": "diffusion", "batch": 4, "steps": 8, "temperature": 1.0, "top_p": 0.95, "alg": "entropy", "alg_temp": 0.5}

    def go(out):
        return generate_shard(rt, problems(6), generator="diffusion", task="math", gen_seed=1, n=2, max_new=8, settings=s,
                              out_dir=out, block=4)
    for stop in (1, 2):                            # killed inside the first block, and after it
        out = tmp_path / f"s{stop}"
        out.mkdir()
        drawn.clear()
        limit[0] = stop
        with pytest.raises(Killed):
            go(out)
        limit[0] = 99
        assert go(out)[1] == 30. and generation_time(out) == (30., 12)
    assert M.TIMING == "timing.jsonl"


def test_dream_block_cut_while_its_rows_were_written_is_drawn_the_same(tiny, tmp_path):
    rt = dream(tiny, tmp_path)
    for d in "ab":
        (tmp_path / d).mkdir()
    reference = shard(rt, tmp_path / "a", block=4)
    lines = (tmp_path / "a" / "partial.jsonl").read_text().splitlines()
    (tmp_path / "b" / "partial.jsonl").write_text("\n".join(lines[:3]) + "\n" + lines[3][:20])
    assert shard(rt, tmp_path / "b", block=4) == reference
    rows = [json.loads(x) for x in (tmp_path / "b" / "partial.jsonl").read_text().splitlines()
            if x.endswith("}")]
    assert {(r["pid"], r["j"]) for r in rows} == {(f"p{i}", j) for i in range(6) for j in range(2)}


def test_saved_dream_batch_of_another_policy_is_not_used(tiny, tmp_path, monkeypatch):
    monkeypatch.setenv("SDRL_SAVE_SECONDS", "0")
    from sdrl.resume import dream_chunks
    rt = dream(tiny, tmp_path)
    path, kw = tmp_path / "c.jsonl", dict(max_new=8, steps=8, temperature=1.0, top_p=0.95, alg="entropy", alg_temp=0.5)
    prompts = [rt.prompt_ids(p) for p in problems(3)]
    with dream_chunks(rt, path):
        rt.sample(prompts, [1, 2, 3], batch_seqs=2, **kw)
    assert len(path.read_text().splitlines()) == 2
    rt.reset_adapter(5)
    with dream_chunks(rt, path):
        rt.sample(prompts, [1, 2, 3], batch_seqs=2, **kw)
    assert len(path.read_text().splitlines()) == 4
    assert "_sample_chunk" not in vars(rt)


def evaluation(rt, out):
    from sdrl.measure import evaluate, read_rows
    s = evaluate(rt, problems(5), eval_seed=3, set_name="x", samples=4, pass1_samples=2, temperature=0.6, top_p=1.0,
                 max_new=12, out_dir=out, batch_seqs=4, auc_k=0)
    return {k: v for k, v in s.items() if k not in ("seconds", "generation_s")}, read_rows(out / "eval.rows.jsonl.gz")


def test_killed_evaluation_continues_and_equals_the_uninterrupted_one(tiny, tmp_path, monkeypatch):
    rt = student(tiny, tmp_path)
    for d in "ab":
        (tmp_path / d).mkdir()
    reference = evaluation(rt, tmp_path / "a")
    real, calls, limit = type(rt).sample, [], [3]

    def sample(self, prompts, *a, **k):
        if len(calls) >= limit[0]:
            raise Killed()
        calls.append(len(prompts))
        return real(self, prompts, *a, **k)
    monkeypatch.setattr(type(rt), "sample", sample)
    with pytest.raises(Killed):
        evaluation(rt, tmp_path / "b")
    partial = tmp_path / "b" / "eval.json.partial.jsonl"
    assert len(partial.read_text().splitlines()) == 12
    with open(partial, "a") as handle:
        handle.write('{"key": "x')
    calls.clear(); limit[0] = 99
    assert evaluation(rt, tmp_path / "b") == reference
    assert calls == [4, 4] and not partial.exists()


def test_kill_between_checkpoint_and_its_record_keeps_the_state(tmp_path):
    source = (Path(__file__).resolve().parents[1] / "src" / "sdrl" / "train.py").read_text()
    a, b, c = (source.index(x) for x in ('write_json(self.out / "latest.next.json", meta)', "tmp.replace(path)\n        write_json",
                                         'write_json(self.out / "latest.json", meta)'))
    assert a < b < c


def test_batches_visible_immediately_and_synced_once_per_interval_and_at_a_stop(tmp_path, monkeypatch):
    from sdrl import resume
    now, syncs = [0.], []
    monkeypatch.delenv("SDRL_SAVE_SECONDS", raising=False)
    monkeypatch.setattr(resume.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(resume.os, "fsync", lambda fd: syncs.append(now[0]))
    path = tmp_path / "x.jsonl"
    saver = resume.Saver(path)
    for k in range(9):                       # a row every 10 minutes: one fsync after an hour
        now[0] += 600
        saver.add([{"k": k}])
        assert len(resume.read_lines(path)) == k + 1
        assert syncs == ([3600.] if k >= 5 else [])
    saver.close()
    assert syncs == [3600., 5400.]
    assert [r["k"] for r in resume.read_lines(path)] == list(range(9))


class _EvalRuntime:
    def __init__(self):
        self.draws = []
        self.stop_after = None
        self.adapter = "a"

    def policy_hash(self):
        return self.adapter

    def prompt_ids(self, p):
        return [ord(c) for c in p["question"]]

    def sample(self, prompts, seeds, **kwargs):
        if self.stop_after == len(self.draws):
            raise KeyboardInterrupt("simulated preemption")
        self.draws.extend(seeds)
        return [{"response_ids": [s % 9], "finished": True} for s in seeds]

    def decode(self, ids):
        return "\\boxed{" + str(ids[0]) + "}"


def test_process_killed_before_first_sync_keeps_the_previous_batch(tmp_path):
    from sdrl import resume
    path = tmp_path / "eval.partial.jsonl"
    script = """
import os, signal, sys
from sdrl.resume import ar_sample
class Draw:
    def policy_hash(self):
        return "a"
    def sample(self, prompts, seeds, **kwargs):
        if seeds[0] == 3:
            os.kill(os.getpid(), signal.SIGKILL)
        return [{"response_ids": [s], "finished": True} for s in seeds]
ar_sample(Draw(), [[1], [2], [3], [4]], [1, 2, 3, 4], path=sys.argv[1], batch_seqs=2)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"), SDRL_SAVE_SECONDS="3600")
    child = subprocess.run([sys.executable, "-c", script, str(path)], env=env, timeout=10)
    assert child.returncode == -signal.SIGKILL and len(resume.read_lines(path)) == 2
    rt = _EvalRuntime()
    out = resume.ar_sample(rt, [[1], [2], [3], [4]], [1, 2, 3, 4], path=path, batch_seqs=2)
    assert [row["response_ids"] for row in out] == [[1], [2], [3], [4]]
    assert rt.draws == [3, 4] and len(resume.read_lines(path)) == 4


def test_dream_restart_after_generation_before_scoring(tiny, tmp_path, monkeypatch):
    from sdrl import measure, resume
    rt = dream(tiny, tmp_path)
    reference = shard(rt, tmp_path / "reference", block=8)
    root = tmp_path / "stopped"
    with monkeypatch.context() as patch:
        def stop(*args):
            raise KeyboardInterrupt("after generation")
        patch.setattr(measure, "sample_row", stop)
        with pytest.raises(KeyboardInterrupt):
            shard(rt, root, block=8)
    assert len(resume.read_lines(root / "chunks.jsonl")) == 3
    def fail(*args):
        pytest.fail("completed Dream batch was generated again")
    monkeypatch.setattr(type(rt), "_sample_chunk", fail)
    assert shard(rt, root, block=8) == reference
    assert not (root / "chunks.jsonl").exists()


def test_failed_fsync_does_not_duplicate_the_final_batch(tmp_path, monkeypatch):
    from sdrl import resume
    path = tmp_path / "rows.jsonl"
    def fail(fd):
        raise OSError("volume unavailable")
    with monkeypatch.context() as patch:
        patch.setenv("SDRL_SAVE_SECONDS", "0")
        patch.setattr(resume.os, "fsync", fail)
        with pytest.raises(OSError, match="volume unavailable"):
            resume.ar_sample(_EvalRuntime(), [[1], [2]], [1, 2], path=path, batch_seqs=2)
    assert len(resume.read_lines(path)) == 2


def test_shutdown_while_scoring_saves_the_last_sampling_batch(tmp_path, monkeypatch):
    from sdrl import measure
    rt = _EvalRuntime()
    reference = evaluation(rt, tmp_path / "a")
    with monkeypatch.context() as patch:
        def stop(*args, **kwargs):
            raise KeyboardInterrupt("after sampling, before summary")
        patch.setattr(measure, "summarize", stop)
        with pytest.raises(KeyboardInterrupt):
            evaluation(rt, tmp_path / "b")
    rt.draws.clear()
    assert evaluation(rt, tmp_path / "b") == reference
    assert not rt.draws and not (tmp_path / "b/eval.json.partial.jsonl").exists()


def test_three_test_sets_resume_across_nodes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from sdrl import grid, measure, train, v11
    cfg = {"eval": {"eval_seed": 3, "pass1_samples": 2, "temperature": 0.6, "top_p": 1.0, "sample_batch": 2},
           "tasks": {"math": {"student_length": 12}}, "v11": {"tests": {"samples": 2}}}
    params = {"adapter": "task", "student": "tiny", "task": "math", "seed": 11, "study": "v10-primary", "condition": "HI"}
    saved = {"adapter": "adapter.pt", "adapter_sha256": "fake", "final_policy_hash": "a"}
    ctx = SimpleNamespace(cfg=cfg, complete=lambda _: saved)
    sets = {key: problems(2) for key in ("amc23", "aime24", "aime25")}
    monkeypatch.setattr(v11, "test_sets", lambda _: sets)
    monkeypatch.setattr(train, "load_adapter", lambda *args, **kwargs: None)

    def run(rt, root):
        monkeypatch.setattr(grid, "student_runtime", lambda *args: rt)
        return v11.run_tests(ctx, {"params": params}, root)

    node1, node2, uninterrupted = _EvalRuntime(), _EvalRuntime(), _EvalRuntime()
    root = tmp_path / "restarted"
    node1.stop_after = 6  # all 4 responses of AMC, then the first half of AIME 2024
    with pytest.raises(KeyboardInterrupt):
        run(node1, root)
    assert run(node2, root) == run(uninterrupted, tmp_path / "reference")
    assert node1.draws + node2.draws == uninterrupted.draws and len(node2.draws) == 6
    for key in sets:
        name = key + ".rows.jsonl.gz"
        assert measure.read_rows(root / name) == measure.read_rows(tmp_path / "reference" / name)
    node2.draws.clear()
    (root / "aime24.rows.jsonl.gz").write_bytes(b"cut")
    (root / "aime25.json").write_text("{}")
    run(node2, root)
    assert node2.draws == uninterrupted.draws[4:]
    node2.draws.clear()
    node2.adapter = "b"
    run(node2, root)
    assert node2.draws == uninterrupted.draws
    node2.draws.clear()
    cfg["eval"]["temperature"] = 0.8
    run(node2, root)
    assert node2.draws == uninterrupted.draws


def test_torn_utf8_generation_and_judge_restart(tmp_path):
    from sdrl import judge, measure, resume
    cache = tmp_path / "judgments.jsonl"
    judge.Cache(cache).add([{"key": "one", "same": True}])
    with cache.open("ab") as handle:
        handle.write(b'{"key": "two", "sa')
    judge.Cache(cache).add([{"key": "two", "same": False}])
    assert set(judge.Cache(cache).data) == {"one", "two"}

    path = tmp_path / "partial.jsonl"
    resume.append(path, [{"pid": "p0", "j": 0, "text": "기존 응답"}])
    with path.open("ab") as handle:
        handle.write(b'{"pid": "p1", "j":0, "text":"' + "한".encode()[:2])
    rt = _EvalRuntime()
    rows, _ = measure.generate_shard(rt, problems(2), generator="ar", task="math", gen_seed=1,
                                     n=1, max_new=8, settings={"kind": "ar"}, out_dir=tmp_path, engine=rt.sample)
    assert len(rt.draws) == 1 and rows[0]["text"] == "기존 응답" and resume.read_lines(path) == rows


def test_short_sampling_result_cannot_become_a_completed_evaluation(tmp_path):
    rt = _EvalRuntime()
    rt.sample = lambda *args, **kwargs: []
    with pytest.raises(ValueError, match="returned 0 rows"):
        evaluation(rt, tmp_path)
    assert not (tmp_path / "eval.json").exists()
