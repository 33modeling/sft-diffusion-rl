"""The pre-registered pilot rule (src/sdrl/pilot.py): accuracy floor = AR(T=1.0) - 5 points, most approaches among
eligible settings (ties: accuracy, then grid order), fallback when nothing reaches the floor, the gate (Dream > AR'
in approaches), the infilling pass, and the settings the main study uses in each outcome."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cfg():
    from sdrl.grid import load_config
    return load_config()


def stats(overrides=None):
    from sdrl import pilot
    c = cfg()
    out = {s["key"]: {"accuracy": 0.5, "approaches": 1.5} for s in pilot.settings(c) + pilot.settings(c, infill=True)}
    for k, v in (overrides or {}).items():
        out[k] = {**out[k], **v}
    return out


def test_grid():
    from sdrl import pilot
    c = cfg()
    keys = [s["key"] for s in pilot.settings(c)]
    assert len(keys) == 25 and keys[:4] == ["ar-t0.6", "ar-t1", "ar-t1.2", "ar-different-t1"]
    assert "dream-maskgit_plus-at0.5-t0.6" in keys and "dream-entropy-at1-t1.2" in keys and "dream-origin-at0-t1.2" in keys
    assert not any(k.startswith("dream-origin-at0.5") or k.startswith("dream-origin-at1") for k in keys)
    assert pilot.reference_key(c) == "ar-t1"
    infill = pilot.settings(c, infill=True)
    assert len(infill) == 21 and all(s["infill"] and s["generator"] == "diffusion" for s in infill)
    assert pilot.setting_by_key(c, "ar-different-t1")["prompt"] == "different"
    ids = [f"math:x:{i}" for i in range(1000)]
    assert pilot.problems(c, ids) == pilot.problems(c, list(reversed(ids))) and len(pilot.problems(c, ids)) == 200


def test_selection_rule_and_gate_pass():
    from sdrl import pilot
    s = stats({"ar-t1": {"accuracy": 0.60},
               "ar-t1.2": {"accuracy": 0.54, "approaches": 2.4},           # below the floor (0.55): not eligible
               "ar-different-t1": {"accuracy": 0.56, "approaches": 2.0},   # eligible, most approaches among AR
               "dream-origin-at0-t1": {"accuracy": 0.40, "approaches": 3.0},
               "dream-entropy-at0.5-t1": {"accuracy": 0.55, "approaches": 2.2},   # exactly at the floor: eligible
               "dream-entropy-at0-t1": {"accuracy": 0.70, "approaches": 2.2}})    # tie on approaches: more accurate
    d = pilot.decide(s, cfg())
    assert abs(d["floor"] - 0.55) < 1e-12
    assert d["ar_prime"]["chosen"] == "ar-different-t1" and "ar-t1.2" not in d["ar_prime"]["eligible"]
    assert d["diffusion"]["chosen"] == "dream-entropy-at0-t1"
    assert d["gate"]["passed"] and abs(d["gate"]["difference"] - 0.2) < 1e-12
    f = pilot.final(d)
    assert f == {**f, "diffusion": "dream-entropy-at0-t1", "diffusion_mode": "standard", "ar": "ar-t1",
                 "ar_prime": "ar-different-t1", "negative": False}


def test_gate_fail_then_infilling():
    from sdrl import pilot
    s = stats({"ar-t1": {"accuracy": 0.6, "approaches": 2.5}})      # AR' = ar-t1 (most approaches), Dream all 1.5
    d = pilot.decide(s, cfg())
    assert d["ar_prime"]["chosen"] == "ar-t1" and not d["gate"]["passed"]       # 1.5 is not > 2.5
    # equal approaches also fail ("not larger")
    eq = pilot.decide(stats({"ar-t1": {"accuracy": 0.6, "approaches": 1.5}}), cfg())
    assert not eq["gate"]["passed"]
    s2 = {**s, "dream-infill-origin-at0-t0.6": {"accuracy": 0.58, "approaches": 2.6}}
    infill = pilot.decide_infill(s2, cfg(), d)
    assert infill["diffusion"]["chosen"] == "dream-infill-origin-at0-t0.6" and infill["gate"]["passed"]
    f = pilot.final(d, infill)
    assert f["diffusion"] == "dream-infill-origin-at0-t0.6" and f["diffusion_mode"] == "infill" and not f["negative"]
    bad = pilot.decide_infill(s, cfg(), d)
    f2 = pilot.final(d, bad)
    assert f2["negative"] and f2["diffusion"] == d["diffusion"]["chosen"] and f2["diffusion_mode"] == "standard"
    assert "follow-up" in f2["outcome"]


def test_no_setting_reaches_the_floor():
    from sdrl import pilot
    over = {k: {"accuracy": 0.1, "approaches": 3.0} for k in stats() if k.startswith("dream-") and "infill" not in k}
    over["dream-maskgit_plus-at0-t0.6"] = {"accuracy": 0.3, "approaches": 1.0}
    d = pilot.decide(stats({**over, "ar-t1": {"accuracy": 0.9}}), cfg())
    assert d["diffusion"]["no_setting_reached_floor"] and d["diffusion"]["chosen"] == "dream-maskgit_plus-at0-t0.6"
