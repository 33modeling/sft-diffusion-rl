"""Regression tests of the 2026-12-19 review: the Planned Diffusion sampler denoises a chunk only after a forward that
saw its scaffold, an annotate shard of an older annotation prompt is not a finished dependency (planned/gen-sft waits
for the remade shards), and a torn last line of the annotate partial file does not swallow the next row."""
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- 1. stale hidden state on the first denoise step
class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(4, 300)

    def get_output_embeddings(self):
        return self.head


class _Runtime:
    """hidden channel 0 = number of keys the query attends to."""
    device, pad_id, fill_id, mask_id, stop_ids = "cpu", 0, 1, 2, [1]

    def __init__(self):
        self.model = _Head()

    def encode(self, text):
        return [3 + ord(c) % 250 for c in text]

    def decode(self, ids):
        inv = {3 + ord(c) % 250: c for c in "<>/promisetopicnsyc0123456789 abcdefghijklmnopqrstuvwxyz"}
        return "".join(inv.get(i, "?") for i in ids if i not in (0, 1, 2))

    def hidden(self, ids, att, pos):
        h = torch.zeros(ids.shape[0], ids.shape[1], 4)
        h[..., 0] = att[:, 0].sum(-1).float()
        return h


def test_first_denoise_step_sees_prompt_and_plan(monkeypatch):
    import sdrl.planned as P
    rt = _Runtime()
    plan = "<promise><topic>abc</topic>1</promise><eos/>"
    ids = rt.encode(plan)
    seen, orig = [], P.draw

    def draw(h, head, **k):
        if k.get("neg_entropy"):
            seen.append(h[:, 0].min().item())
        return orig(h, head, **k)
    monkeypatch.setattr(P, "draw", draw)
    sampler = P.PlannedSampler(rt, plan_draw=lambda r, row: ids[len(row.plan_ids)])
    prompt = [5, 6, 7]
    out = sampler.sample([prompt], [1], max_new=100, plan_temperature=1., content_temperature=.5)[0]
    assert out["finished"] and seen
    assert seen[0] >= len(prompt) + len(ids), seen[:3]       # not a slot that attended to itself only


# ---------------------------------------------------------------- 2. older annotate shards are not finished deps
@pytest.fixture
def pd_ctx(tmp_path):
    from sdrl.grid import Context, load_config
    from sdrl.util import write_json
    cfg = load_config(f"{ROOT / 'configs' / 'main.json'},{ROOT / 'configs' / 'h100.json'}",
                      overrides={"paths": {"runs": str(tmp_path / "runs")}, "queue": {"min_free_gb": 0}})
    c = Context(cfg, root=ROOT)
    write_json(c.runs / "sdrl" / "planned/trigger" / "COMPLETE.json", {"triggers": ["T1"]})
    return Context(cfg, root=ROOT)


def test_v1_annotate_complete_is_not_a_finished_dependency(pd_ctx):
    from sdrl.grid import build_queue, next_task
    from sdrl.lease import Leases
    from sdrl.planned import PROMPT_VERSION
    from sdrl.util import write_json
    c = pd_ctx
    tasks = build_queue(c)
    by = {t["id"]: t for t in tasks}
    gen = by["planned/gen-sft/math"]
    shards = [d for d in gen["deps"] if d.startswith("planned/annotate/")]
    assert shards
    for d in gen["deps"]:
        write_json(c.runs / "sdrl" / d / "COMPLETE.json", {} if d in shards else {"ok": True})   # v1: no version
    c2 = type(c)(c.cfg, root=c.root)
    assert all(c2.complete(d) is None for d in shards)
    assert not any(c2.done(by[d]) for d in shards)
    held = Leases(c2.runs, worker="w1")
    for d in shards:
        assert held.acquire(by[d])
    w2 = Leases(c2.runs, worker="w2")
    pick = next_task(c2, [gen], w2, gpus=8)
    assert pick is None or pick["id"] != "planned/gen-sft/math"
    for d in shards:
        write_json(c.runs / "sdrl" / d / "COMPLETE.json", {"prompt_version": PROMPT_VERSION})
    c3 = type(c)(c.cfg, root=c.root)
    assert all(c3.complete(d) for d in shards)


def test_gen_sft_waits_for_older_annotation_rows(pd_ctx):
    from sdrl.grid import NotReady, annotate_shards, run_pd_gen_sft
    from sdrl.planned import PROMPT_VERSION
    from sdrl.util import write_json, write_jsonl
    c = pd_ctx
    n = len(annotate_shards(c, "math"))
    for kk in range(n):
        d = c.runs / "sdrl" / f"planned/annotate/math/shard{kk:02d}"
        write_jsonl(d / "annotations.jsonl", [{"pid": f"p{kk}-{i}", "ok": True, "iterations": None,
                                               **({"prompt_version": PROMPT_VERSION} if kk else {})}
                                              for i in range(4)])
        write_json(d / "COMPLETE.json", {"prompt_version": PROMPT_VERSION})
    with pytest.raises(NotReady, match="not of annotation prompt"):
        run_pd_gen_sft(c, {"id": "planned/gen-sft/math", "params": {"task": "math"}}, c.runs / "x")
    write_json(c.runs / "sdrl" / "planned/annotate/math/shard00" / "COMPLETE.json", {})
    c2 = type(c)(c.cfg, root=c.root)
    with pytest.raises(NotReady, match="shard00 is not finished"):
        run_pd_gen_sft(c2, {"id": "planned/gen-sft/math", "params": {"task": "math"}}, c2.runs / "x")


# ---------------------------------------------------------------- 3. torn partial line
def test_annotate_partial_mends_a_torn_line(pd_ctx, monkeypatch):
    import sdrl.grid as G
    from sdrl.planned import PROMPT_VERSION
    c = pd_ctx
    out = c.runs / "sdrl" / "planned/annotate/math/shard00"
    out.mkdir(parents=True, exist_ok=True)
    (out / "partial.jsonl").write_text('{"pid": "torn", "ok": tr')           # killed mid-line
    ids = ["a", "b"]
    monkeypatch.setattr(G, "annotate_shards", lambda ctx, task: [ids])
    monkeypatch.setattr(G, "dream_tokenizer", lambda ctx: type("T", (), {"encode": lambda s, t, **k: t.split()})())
    import sdrl.util as U
    monkeypatch.setattr(U, "read_jsonl", lambda p: [{"pid": i} for i in ids])
    from types import SimpleNamespace
    cfg = json.loads(json.dumps(c.cfg))
    cfg["planned"]["annotate"]["batch"] = 1
    fake = SimpleNamespace(runs=c.runs, cfg=cfg, check_lease=lambda: None, report=lambda **k: None,
                           dataset=SimpleNamespace(problem=lambda i: {"question": "q", "solution": "s"}))
    monkeypatch.setattr(G, "make_annotator", lambda ctx: (lambda pairs, seeds: [None] * len(pairs)))
    G.run_pd_annotate(fake, {"params": {"task": "math", "shard": 0}}, out)
    rows = []
    for line in (out / "partial.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    assert [r["pid"] for r in rows] == ids and all(r["prompt_version"] == PROMPT_VERSION for r in rows)
