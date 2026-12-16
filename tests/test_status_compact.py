"""Default status screen: counts line, what the total is made of, live nodes only, every step with what it is."""
import time

from sdrl import status as st


def test_compact_status(tmp_path):
    """Counts experiments (model x task x source x seed), not tasks; generation and judging are preparation."""
    now = time.time()

    def rec(tid, block, state, host=None, why=None):
        return {"id": tid, "block": block, "state": state, "host": host, "why": why, "gpus": 1}
    recs = [rec(f"gen/diffusion/math/g1/shard{i:03d}", "generate", "done" if i < 6 else "running",
                "n01" if i >= 6 else None) for i in range(8)]
    e1 = "qwen2.5-1.5b/math/B/s11"
    recs += [rec(f"sft/{e1}", "sft", "done"), rec(f"sft/{e1}/eval", "sft-eval", "done"),
             rec(f"grpo/{e1}", "grpo", "done"), rec(f"grpo/{e1}/eval", "grpo-eval", "done"),
             rec(f"grpo/{e1}/track", "track", "done")]
    e2 = "qwen2.5-1.5b/math/D/s11"
    recs += [rec(f"sft/{e2}", "sft", "done"), rec(f"sft/{e2}/eval", "sft-eval", "done"),
             rec(f"grpo/{e2}", "grpo", "running", "n01"), rec(f"grpo/{e2}/eval", "grpo-eval", "waiting"),
             rec(f"grpo/{e2}/track", "track", "waiting")]
    e3 = "olmo-2-0425-1b/gsm8k/A/s22"
    recs += [rec(f"sft/{e3}", "sft", "waiting"), rec(f"grpo/{e3}", "grpo", "waiting")]
    recs += [rec(f"sft/{e3.replace('/A/', '/B/')}", "sft", "person", "n02",
                 "failed 2 times, no more automatic retries · last error: CUDA out of memory")]
    recs += [rec(f"v03/grpo/{e1}", "v03-rl", "waiting"), rec(f"v03/grpo/{e1}/eval", "v03-rl", "waiting"),
             rec("v03/judge2/calibration", "v03-judge", "waiting")]
    workers = [{"host": "n01", "state": "running", "age": 5, "gpus": 4},
               {"host": "n02", "state": "idle", "age": 5, "gpus": 4},
               {"host": "dead9", "state": "gone", "age": 9000, "gpus": 4}]
    model = {"now": now, "runs": tmp_path, "records": recs, "workers": workers, "measured": [],
             "eta": {"low": 3600., "high": 7200.}}
    model["eta"].update(low_ends={}, high_ends={})
    text = st.compact(model, root=tmp_path, width=150)
    print(text)
    lines = text.splitlines()
    assert lines[0].startswith("sft-diffusion-rl status · code ")
    assert lines[1] == "counts: one = one experiment run"
    assert lines[2] == "preparation (shared tasks, not experiments): 6 of 9 done, 2 running"
    assert lines[-2] == "┃ LEFT 4 of 5   RUNNING 1 + 2 preparation tasks   DONE 1   FAILED 1   WAITING 2"
    assert lines[-1].endswith("· 1 node, 4 GPUs working · preparation 6 of 9 done (66.7%)")
    assert " nodes 1 working · 1 idle (n02)" in lines
    assert "   n01   3 tasks running: 2 preparation (generation), 1 qwen2.5-1.5b math (RL)" in lines
    assert "dead9" not in text
    head = next(i for i, l in enumerate(lines) if l.startswith(" experiments "))
    assert lines[head + 1].split()[:6] == ["olmo-2-0425-1b", "gsm8k", "0/2", "0", "2", "1"]
    assert lines[head + 2].split()[:6] == ["qwen2.5-1.5b", "math", "1/2", "1", "1", "0"]
    assert lines[head + 3].split()[:7] == ["v0.3", "qwen2.5-1.5b", "math", "0/1", "0", "1", "0"]
    assert lines[head + 4].split()[:5] == ["total", "1/5", "1", "4", "1"]
    assert "   sft/olmo-2-0425-1b/gsm8k/B/s22 · n02 · STOPPED · CUDA out of memory" in lines


def test_compact_status_shows_running_preparation_next_to_running(tmp_path):
    """12-15: nodes ran only shared preparation. First fix counted every experiment downstream of it as RUNNING
    (139 of 139 with a pilot everything waits on); now RUNNING counts experiments with their own task on a GPU and
    the preparation tasks running stand next to it."""
    def rec(tid, block, state, deps=(), host=None):
        return {"id": tid, "block": block, "state": state, "host": host, "why": None, "gpus": 1, "deps": list(deps)}
    recs = [rec("gen/diffusion/math/g1/shard000", "generate", "running", host="n01"),
            rec("select/math", "select", "waiting", ["gen/diffusion/math/g1/shard000"]),
            rec("gen/ar/math/g1/shard000", "generate", "waiting")]
    for s, dep in (("s11", "select/math"), ("s22", "select/math"), ("s33", "gen/ar/math/g1/shard000")):
        e = f"qwen2.5-1.5b/math/B/{s}"
        recs += [rec(f"sft/{e}", "sft", "waiting", [dep]), rec(f"grpo/{e}", "grpo", "waiting", [f"sft/{e}"])]
    model = {"now": time.time(), "runs": tmp_path, "records": recs, "measured": [], "eta": None,
             "workers": [{"host": "n01", "state": "running", "age": 5, "gpus": 4}]}
    lines = st.compact(model, root=tmp_path, width=150).splitlines()
    assert lines[2] == "preparation (shared tasks, not experiments): 0 of 3 done, 1 running"
    assert lines[-2] == "┃ LEFT 3 of 3   RUNNING 0 + 1 preparation tasks   DONE 0   FAILED 0   WAITING 3", lines[-2]
    assert "no node is working" not in lines[-1]
    assert lines[-1].endswith(" · preparation 0 of 3 done (0.0%)")      # 12-16: the box says how far preparation is


def test_compact_status_shows_speed_and_stuck(tmp_path):
    now = time.time()
    base = {"block": "generate", "state": "running", "why": None, "gpus": 1, "frac": 0.2, "est": 1.0}
    recs = [dict(base, id="generate/a", host="n01", elapsed=2 * 3600., quiet=60.),
            dict(base, id="generate/b", host="n01", elapsed=4 * 3600., quiet=60.),
            dict(base, id="generate/c", host="n02", elapsed=2 * 3600., quiet=3 * 3600.)]
    model = {"now": now, "runs": tmp_path, "records": recs, "measured": [], "eta": None,
             "workers": [{"host": "n01", "state": "running", "age": 5, "gpus": 4}],
             "speed": {"generate-diffusion": (3.4, 4.0, 120), "sft": (0.9, 1.1, 10), "grpo": None}}
    text = "\n".join(st.speed_lines(model, recs, 160))   # on status --full
    print(text)
    text.encode("ascii")
    assert "SPEED measured/planned (finished tasks): generate-diffusion x3.4 (n 120)  sft x0.9 (n 10)" in text
    assert "STUCK 1 of 3 running" in text and "generate/c @n02" in text
    assert "SLOW 1 of 3 running" in text and "generate/b @n01 ran" in text
    assert "PROBLEM: 1 running tasks show no progress" in text
    model["records"] = recs[:2]
    assert "NO FAULT FOUND: generate-diffusion runs 3.4x slower than planned" in "\n".join(
        st.speed_lines(model, recs[:2], 160))


def test_compact_status_says_where_the_preparation_chain_stands_and_why_nodes_are_idle(tmp_path):
    """12-15: every node was idle with 'RUNNING 0' and the screen gave no reason. Each open preparation stage has a
    line (done, running, can start, waiting, STOPPED with its error, or the stage it waits for), and idle nodes show
    the reason their workers recorded."""
    def rec(tid, block, state, deps=(), host=None, why=None):
        return {"id": tid, "block": block, "state": state, "host": host, "why": why, "gpus": 1, "deps": list(deps)}
    shards = [f"pilot/gen/dream-a/shard{i:02d}" for i in range(4)]
    recs = [rec(shards[0], "pilot", "done"), rec(shards[1], "pilot", "done"), rec(shards[2], "pilot", "done"),
            rec(shards[3], "pilot", "person", host="n01",
                why="failed 2 times, no more automatic retries · last error: TypeError: sequence item 3"),
            rec("pilot/judge/dream-a", "pilot", "waiting", shards),
            rec("pilot/final", "pilot", "waiting", ["pilot/judge/dream-a"]),
            rec("gen/diffusion/math/g1/shard000", "generate", "waiting", ["pilot/final"]),
            rec("select/math", "select", "waiting", ["gen/diffusion/math/g1/shard000"])]
    e = "qwen2.5-1.5b/math/B/s11"
    recs += [rec(f"sft/{e}", "sft", "waiting", ["select/math"]), rec(f"grpo/{e}", "grpo", "waiting", [f"sft/{e}"])]
    reason = "waiting for work: 5 wait for an earlier step, 1 STOPPED after failures"
    model = {"now": time.time(), "runs": tmp_path, "records": recs, "measured": [], "eta": None,
             "workers": [{"host": "n01", "state": "idle", "age": 5, "gpus": 4, "reason": reason},
                         {"host": "n02", "state": "idle", "age": 5, "gpus": 4, "reason": reason}]}
    text = st.compact(model, root=tmp_path, width=150)
    print(text)
    lines = text.splitlines()
    assert "  generator pilot  3 of 6 done · 2 waiting · 1 STOPPED · error: TypeError: sequence item 3" in lines
    assert "  generation       0 of 1 done · 1 waiting · waits for generator pilot" in lines
    assert "  selection        0 of 1 done · 1 waiting · waits for generation" in lines
    assert f"idle (2 nodes): {reason}" in lines
    assert any(l.startswith("  1 tasks STOPPED after failures (") for l in lines)
