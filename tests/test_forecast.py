"""The ANSWER lines of `run.sh status`: progress, allocated nodes, finish, recent speed, other numbers of nodes. Each
number is checked against a case whose answer is known. An agent repeats these lines, so a wrong one misleads a person."""
from sdrl import status, status_box as sb

NOW = 1_800_000_000.
H = 3600.


def box(total, done, running=0, failed=0):
    return sb.counts(total, done, running, failed)


def text(*a, **k):
    return "\n".join(sb.answer_lines(*a, **k))


def test_pace_counts_the_last_day_and_a_run_younger_than_a_day():
    day = [(NOW - k * H, 1.) for k in range(24)] + [(NOW - 40 * H, 500.)]          # 24 GPU-h in the last 24 h
    got = sb.pace(day, 48., NOW)
    assert got["hours"] == 24 and got["seconds"] == 48 * H                          # the older result does not count
    young = sb.pace([(NOW - 4 * H, 2.), (NOW - H, 2.)], 8., NOW)                    # 4 GPU-h since the first, 4 h ago
    assert young["hours"] == 4 and young["seconds"] == 8 * H
    assert sb.pace([(NOW - 30 * H, 9.)], 8., NOW) is None and sb.pace([], 8., NOW) is None


def test_lines_with_nodes():
    got = text(box(200, 50, 8, 1), NOW, work_done=30., work_left=90., hours=90., lo=10 * H, hi=60 * H,
               working={"n02", "n01"}, idle={"n03"}, silent={"n09"}, gpus=12, plans=[(1, 20 * H), (4, None)])
    assert "progress 50 of 200 experiments done (25%) · 25% of the GPU work · about 90 GPU-hours left · FAILED 1" in got
    assert "nodes 3 allocated (n01 n02 n03) · 2 working, 1 idle · 12 GPUs · 1 silent, not counted (n09)" in got
    assert "KST (in 10 h to 2.5 days) if these 3 nodes stay on" in got
    assert "recent speed unknown: no task finished in the last 24 h" in got
    assert "if the number of 4-GPU nodes were: 1 -> " in got and " 4 -> " not in got
    assert all(x.startswith("┃ ANSWER ") for x in got.splitlines())


def test_no_node_unmeasured_finished_and_never_a_false_100_percent():
    assert "finish unknown: no node is on · start: bash scripts/run.sh" in text(box(9, 1), NOW, lo=H, hi=H,
                                                                                start="bash scripts/run.sh")
    part = text(box(9, 1), NOW, working={"n1"}, gpus=4, least=5 * H, note="3 tasks have no measured time yet",
                plans=[(2, 4 * H)])
    assert "finish not before " in part and "3 tasks have no measured time yet" in part
    assert part.endswith("unmeasured tasks not included")
    assert "(99%)" in text(box(10_000, 9_999), NOW)
    assert text(box(5, 5), NOW, work_left=0).endswith("ANSWER finish all done")


def test_a_failing_forecast_leaves_the_screen_alone():
    got = sb.answer_or_reason(lambda: 1 / 0)
    assert len(got) == 1 and "forecast not available (ZeroDivisionError" in got[0]


def model(n, workers, frac=None):
    """n one-GPU tasks planned and measured at 1 h each; frac: progress of the first one, which runs."""
    recs = [dict(id=f"t{i}", block="b", kind="train", task={"kind": "train"}, state="ready", gpus=1, est=1., deps=[],
                 frac=0., elapsed=None, left_s=None, host=None, dur_low=H, dur_high=H) for i in range(n)]
    if frac is not None:
        recs[0].update(state="running", frac=frac, host="n1", left_s=(1 - frac) * H)
    m = dict(now=NOW, records=recs, index={r["id"]: r for r in recs}, dependents={}, speed={}, overall=(1., 1., 9),
             measured=[], workers=[dict(host=f"n{k}", state="running", gpus=1, age=1.) for k in range(workers)])
    m["eta"] = status.eta(m)
    return m


def test_what_if_matches_hand_counts():
    m = model(40, 4)
    assert dict(status.what_if(m)) == {1: 10 * H, 2: 5 * H, 4: 3 * H, 8: 2 * H}    # 40 one-hour tasks on 4, 8, 16, 32 GPUs
    assert m["eta"]["low"] == 10 * H                                                # and the same as the live estimate
    half = model(5, 4, frac=.5)                                                     # one half-done task goes on from there
    assert dict(status.what_if(half, (1,)))[1] == 1.5 * H and half["records"][0]["state"] == "running"


def test_what_if_with_fewer_nodes_than_running_tasks():
    m = model(8, 8)
    for r in m["records"]:
        r.update(state="running", frac=0., host="n1", left_s=H)
    assert dict(status.what_if(m, (1,)))[1] == 2 * H       # 8 running tasks on one 4-GPU node: two rounds, not one


def test_forecast_lines_from_a_model():
    m = model(40, 4)
    got = "\n".join(status.forecast(m, box(40, 0), (10 * H, 10 * H), {"n0"}, set(), set()))
    assert "about 40 GPU-hours left" in got and "nodes 1 allocated (n0) · 1 working, 0 idle · 4 GPUs" in got
    assert "(in 10 h) if this node stays on" in got and "1 -> " in got and "(10 h) · 2 -> " in got
