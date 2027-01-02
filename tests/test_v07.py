"""sft-diffusion-v0.7 (src/sdrl/v07.py, docs/DESIGN-v0.7-noise-placement-2026-12-17.md) on the real configs and on
Dream's own sampling loop: the queue addition and its isolation, the settings built on the first pilot decision, the
shifted window inside Dream's _sample, the fields passed by measure, and the placement tests on planted records. The
end-to-end run on tiny CPU models is tests/test_e2e_tiny.py::test_v07_noise_placement."""
from pathlib import Path

import pytest

from test_v04 import FIRST, dream_module, plant, run_dream

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ctx(tmp_path):
    from sdrl.grid import Context, load_config
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    return Context(cfg, root=ROOT)


def test_queue_v07_is_last_and_changes_no_other_task(ctx):
    from sdrl.grid import Context, build_queue
    q = build_queue(ctx)
    off = Context({**ctx.cfg, "v07": {**ctx.cfg["v07"], "enabled": False}}, root=ROOT)
    off.runs = ctx.runs
    base = build_queue(off)
    added = [t for t in q if t["id"].startswith("v07/")]
    assert [t for t in q if not t["id"].startswith("v07/")] == base          # ids, dependencies, parameters, hours
    later = [t for t in q if t["id"].startswith(("v08/", "v10/", "v12/", "v13/", "v14/"))]           # v0.8 and v1.0 are listed after v0.7 (test_v08.py, test_v10.py)
    assert q[len(base) - len(later):len(q) - len(later)] == added and not any(t["id"].startswith("v07/") for t in base)
    gens = [t for t in added if t["kind"] == "v07_pilot_gen"]
    assert len(gens) == 6 * 8 and len([t for t in added if t["kind"] == "judge"]) == 6       # 6 settings x 8 shards
    test = added[-1]
    assert test["id"] == "v07/pilot/test" and "v04/pilot/judge/dream-early-f0.25-t1.5" in test["deps"]
    assert "v04/pilot/judge/dream-early-f0.25-t2" in test["deps"] and "pilot/decide" in test["deps"]
    assert all(t["block"] == "v07-pilot" for t in added)
    hours = sum(t["hours"] for t in gens)
    assert abs(hours - 6 * 200 * 16 * 3.9 / 1000) < 1e-6                                     # 74.9 GPU-hours


def test_settings_keep_the_amount_of_noise_and_move_the_window(ctx):
    from sdrl import v07
    keys = [s["key"] for s in v07.settings(ctx.cfg)]
    assert keys == ["dream-window-mid-f0.25-t1.5", "dream-window-late-f0.25-t1.5", "dream-window-all-t1.5",
                    "dream-window-mid-f0.25-t2", "dream-window-late-f0.25-t2", "dream-window-all-t2"]
    late = v07.resolve(ctx.cfg, "dream-window-late-f0.25-t2", FIRST["decision"])
    assert (late["early_fraction"], late["early_start_fraction"], late["early_temperature"]) == (0.25, 0.75, 2.0)
    assert late["base_key"] == "dream-entropy-at0-t1" and late["alg"] == "entropy" and "place" not in late
    mid = v07.resolve(ctx.cfg, "dream-window-mid-f0.25-t1.5", FIRST["decision"])
    assert mid["early_start_fraction"] == 0.375
    every = v07.resolve(ctx.cfg, "dream-window-all-t1.5", FIRST["decision"])
    assert every["early_fraction"] == 1.0 and "early_start_fraction" not in every
    assert v07.keys_by_place(ctx.cfg, 2.0)["early"] == "dream-early-f0.25-t2"
    assert v07.prefix_of("dream-early-f0.25-t2") == "v04/pilot" and v07.prefix_of("dream-entropy-at0-t1") == "pilot"


def test_shifted_window_inside_dreams_own_loop_and_unchanged_record_without_a_shift():
    mod = dream_module()
    seen, _ = run_dream(mod, early={"steps": 3, "temperature": 2.0, "order": None, "base": 1.0, "start": 4})
    assert [round(r, 6) for _, r, _ in seen] == [1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0]     # steps 4-6 at T 2
    first, _ = run_dream(mod, early={"steps": 3, "temperature": 2.0, "order": None, "base": 1.0})
    assert [round(r, 6) for _, r, _ in first] == [0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]


def test_measure_passes_the_window_start_only_when_it_is_set():
    from sdrl.measure import _sample
    got = {}

    class RT:
        def sample(self, prompts, seeds, **k):
            got.update(k)
            return [{"response_ids": [1], "finished": True} for _ in prompts]
    base = {"kind": "diffusion", "steps": 40, "temperature": 1.0, "alg": "entropy", "early_fraction": 0.25,
            "early_temperature": 1.5}
    _sample(RT(), [[1]], [1], {**base, "early_start_fraction": 0.75}, 40)
    assert (got["early_steps"], got["early_start"], got["early_temperature"]) == (10, 30, 1.5)
    got.clear()
    _sample(RT(), [[1]], [1], base, 40)
    assert "early_start" not in got                  # v0.4 early settings call the sampler exactly as before


def test_runtime_record_has_a_start_only_for_a_shifted_window():
    import inspect
    from sdrl.runtime import DreamRuntime
    src = inspect.getsource(DreamRuntime.sample)
    assert 'self._early["start"] = int(early_start)' in src and "if self._early and int(early_start or 0)" in src


def plant_place(c, counts, acc):
    from sdrl import v07
    from sdrl.grid import pilot_ids, pilot_shards
    from sdrl.measure import write_rows
    from sdrl.util import write_json
    ids = pilot_ids(c)
    for key in counts:
        pre = v07.prefix_of(key)
        for kk, part in enumerate(pilot_shards(c)):
            rows = [{"pid": i, "j": j, "correct": int(j < 16 * acc[key]), "verified": int(j < 16 * acc[key]),
                     "finished": True, "text": "x"} for i in part for j in range(16)]
            write_rows(c.runs / "sdrl" / f"{pre}/gen/{key}/shard{kk:02d}" / "samples.jsonl.gz", rows)
        n = counts[key]
        write_json(c.runs / "sdrl" / f"{pre}/judge/{key}" / "clusters.json",
                   {"pilot": {i: {"count": n(i), "groups": [[0, 1]] * n(i)} for i in ids}})


def test_placement_tests_on_planted_records(ctx):
    from sdrl import v07
    from sdrl.grid import pilot_ids
    plant(ctx, "pilot/decide", FIRST)
    ids = pilot_ids(ctx)
    odd = {i: k % 2 for k, i in enumerate(ids)}
    counts = {"dream-entropy-at0-t1": lambda i: 1}
    acc = {"dream-entropy-at0-t1": 0.5}
    for t in ("1.5", "2"):
        counts.update({f"dream-early-f0.25-t{t}": lambda i: 3 + odd[i], f"dream-window-mid-f0.25-t{t}": lambda i: 2,
                       f"dream-window-late-f0.25-t{t}": lambda i: 1, f"dream-window-all-t{t}": lambda i: 2})
        acc.update({f"dream-early-f0.25-t{t}": 0.5, f"dream-window-mid-f0.25-t{t}": 0.5,
                    f"dream-window-late-f0.25-t{t}": 0.5, f"dream-window-all-t{t}": 0.25})
    plant_place(ctx, counts, acc)
    r = v07.placement(ctx)
    h18, h19 = r["tests"]["H18"], r["tests"]["H19"]
    assert h18["problems"] == 200 and abs(h18["mean"] - 2.5) < 1e-9 and h18["supported"] is True
    assert h19["status"] == "degenerate" and abs(h19["mean"] - 0.25) < 1e-9 and h19["supported"] is None
    assert r["settings"]["dream-window-all-t2"]["accuracy"] == 0.25 and r["base"] == "dream-entropy-at0-t1"
    assert abs(r["recorded"]["approach count, mid - late"]["mean"] - 1.0) < 1e-9
    text = "\n".join(v07.text({"test": r}))
    assert "H18 approach count, early - late" in text and "dream-window-late-f0.25-t2" in text
    assert v07.text(None)[-1].strip().startswith("disabled") and "not finished" in v07.text({"test": None})[-1]


def test_prereg_v07_registered():
    from sdrl.util import read_json, sha256_file
    pre = read_json(ROOT / "configs" / "prereg.json")
    v = pre["v07"]
    assert v["registered_before_any_v07_run"] is True
    for path, digest in v["files_sha256"].items():
        assert sha256_file(ROOT / path) == digest, path
    assert set(v["hypotheses"]) == {"H18", "H19"}
