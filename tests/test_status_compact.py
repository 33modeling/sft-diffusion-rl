"""Default status screen: counts line, what the total is made of, live nodes only, every step with what it is."""
import time

from sdrl import status as st


def test_compact_status(tmp_path):
    now = time.time()
    recs = [{"id": f"generate/t{i}", "block": "generate", "state": "done" if i < 6 else "running",
             "host": "n01" if i >= 6 else None, "why": None, "gpus": 1} for i in range(8)]
    recs += [{"id": f"v03-rl/t{i}", "block": "v03-rl", "state": "waiting", "host": None, "why": None, "gpus": 1}
             for i in range(3)]
    recs += [{"id": "grpo/t0", "block": "grpo", "state": "person", "host": "n02", "gpus": 1,
              "why": "failed 2 times, no more automatic retries · last error: CUDA out of memory"}]
    workers = [{"host": "n01", "state": "running", "age": 5, "gpus": 4},
               {"host": "n02", "state": "idle", "age": 5, "gpus": 4},
               {"host": "dead9", "state": "gone", "age": 9000, "gpus": 4}]
    model = {"now": now, "runs": tmp_path, "records": recs, "workers": workers, "measured": [],
             "eta": {"low": 3600., "high": 7200.}}
    text = st.compact(model, root=tmp_path, width=140)
    print(text)
    text.encode("ascii")
    lines = text.splitlines()
    assert lines[1] == "NODES 2 live | RUN 2 READY 0 WAIT 3 RETRY 0 DONE 6 FAIL 1"
    assert lines[2] == "TOTAL 12 tasks = main study 9 + v0.3 3"
    assert lines[3].startswith("LEFT 6/12 tasks | ETA ")
    assert "dead9" not in text
    assert any(l.startswith("n01") and "generation x2" in l for l in lines)
    assert "-- main study" in lines and "-- v0.3" in lines
    gen = next(l for l in lines if l.startswith("generation"))
    assert gen.split()[1:6] == ["6/8", "2", "2", "0", "0"] and "generate the SFT data" in gen
    assert any("grpo/t0 @n02: CUDA out of memory" in l for l in lines)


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
