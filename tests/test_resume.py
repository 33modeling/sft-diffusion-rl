"""A task killed part-way continues from what it saved and gives the rows of a run that was never killed."""
import json
from pathlib import Path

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


def test_rows_are_written_once_per_interval_and_at_a_stop(tmp_path, monkeypatch):
    from sdrl import resume
    now = [0.]
    monkeypatch.setattr(resume.time, "monotonic", lambda: now[0])
    path = tmp_path / "x.jsonl"
    saver = resume.Saver(path)
    for k in range(9):                       # a row every 10 minutes: one save after an hour
        now[0] += 600
        saver.add([{"k": k}])
        assert len(resume.read_lines(path)) == (6 if k >= 5 else 0)
    saver.close()
    assert [r["k"] for r in resume.read_lines(path)] == list(range(9))
