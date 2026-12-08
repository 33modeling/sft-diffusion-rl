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
    text = st.compact(model, root=tmp_path, width=150)
    print(text)
    text.encode("ascii")
    lines = text.splitlines()
    assert lines[1] == "EXPERIMENTS 5 = main study 4 + v0.3 1"
    assert lines[3] == "DONE 1 | RUNNING 1 | WAITING 2 | FAILED 1 | LEFT 4/5"
    assert "PREPARATION (shared, needed before the experiments): 6/9 pieces done" in lines
    assert any(l.split() == ["generation", "6/8", "pieces", "done"] for l in lines)
    assert "dead9" not in text
    assert any(l.startswith("n01") and "generation x2" in l and "GRPO x1" in l for l in lines)
    row = next(l for l in lines if l.startswith("qwen2.5-1.5b math") and "RL" in l)
    assert row.split()[2:6] == ["1/2", "1", "0", "0"] and row.endswith("RL 1")
    olmo = next(l for l in lines if l.startswith("olmo-2-0425-1b gsm8k"))
    assert olmo.split()[2:6] == ["0/2", "0", "1", "1"] and olmo.endswith("SFT 2")
    assert "-- main study" in lines and "-- v0.3" in lines
    assert any("CUDA out of memory" in l for l in lines)


def test_compact_status_shows_speed_and_stuck(tmp_path):
    now = time.time()
    base = {"block": "generate", "state": "running", "why": None, "gpus": 1, "frac": 0.2, "est": 1.0}
    recs = [dict(base, id="generate/a", host="n01", elapsed=2 * 3600., quiet=60.),
            dict(base, id="generate/b", host="n01", elapsed=4 * 3600., quiet=60.),
            dict(base, id="generate/c", host="n02", elapsed=2 * 3600., quiet=3 * 3600.)]
    model = {"now": now, "runs": tmp_path, "records": recs, "measured": [], "eta": None,
             "workers": [{"host": "n01", "state": "running", "age": 5, "gpus": 4}],
             "speed": {"generate-diffusion": (3.4, 4.0, 120), "sft": (0.9, 1.1, 10), "grpo": None}}
    text = st.compact(model, root=tmp_path, width=160)
    print(text)
    text.encode("ascii")
    assert "SPEED measured/planned (finished tasks): generate-diffusion x3.4 (n 120)  sft x0.9 (n 10)" in text
    assert "STUCK 1 of 3 running" in text and "generate/c @n02" in text
    assert "SLOW 1 of 3 running" in text and "generate/b @n01 ran" in text
    assert "PROBLEM: 1 running tasks show no progress" in text
    model["records"] = recs[:2]
    assert "NO FAULT FOUND: generate-diffusion runs 3.4x slower than planned" in st.compact(model, root=tmp_path)
