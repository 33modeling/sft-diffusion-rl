"""Approach judge (src/sdrl/judge.py): the grouping rule from pairwise decisions, every pair judged once with the
cache (a rerun judges nothing), equal texts without a call, the approach count over problems with >= 2 correct, the
real judge path (next-token A/B logits) on a tiny chat model, and Dream's float64 token draw."""
import torch

from sdrl import judge as J


def test_grouping_rule():
    same = {(0, 1): True, (0, 2): False, (1, 2): False, (0, 3): True, (1, 3): False, (2, 3): True}
    # 0,1 together; 2 new; 3: same as 0 (1/2 of group {0,1} = 0.5, not above one half) and as 2 (1/1) -> group of 2
    assert J.group(4, same) == [[0, 1], [2, 3]]
    assert J.group(1, {}) == [[0]] and J.group(0, {}) == []
    chain = {(0, 1): True, (1, 2): True, (0, 2): False}
    assert J.group(3, chain) == [[0, 1], [2]]      # no chaining: 2 matches only half of {0, 1}


def test_cluster_with_fake_judge_and_cache(tmp_path):
    texts = ["3 + 4 = 7", "4 + 3 = 7", "7 - 4 = 3", "3 + 4 = 7"]
    problems = [{"id": "p", "problem": "3+4?", "texts": texts}, {"id": "q", "problem": "x", "texts": ["5 = 2 + 3"]},
                {"id": "r", "problem": "y", "texts": []}]
    fake = J.FakeJudge()
    cache = J.Cache(tmp_path / "j.jsonl")
    out = J.cluster_problems(problems, fake, model="fake", cache=cache)
    assert out["p"]["count"] == 2 and out["p"]["groups"] == [[0, 1, 3], [2]] and out["p"]["pairs"] == 6
    assert fake.calls == 5                         # 6 pairs, one of equal texts needs no call
    again = J.FakeJudge()
    out2 = J.cluster_problems(problems, again, model="fake", cache=J.Cache(tmp_path / "j.jsonl"))
    assert again.calls == 0 and out2 == out
    a = J.approach_count(out, 2)
    assert a == {"approaches": 2, "problems": 1}   # q has one correct, r none: left out


def test_llm_judge_path_on_tiny_model(tiny):
    from sdrl.runtime import load
    rt = load("ar", tiny["ar"], {"device": "cpu", "dtype": "bfloat16", "cpu_dtype": "float32"}, lora_cfg=None,
              adapter_seed=0, chat=True)
    judge = J.LLMJudge(rt, max_solution_tokens=20, micro_batch=2)
    res = judge([("1+1?", "1 + 1 = 2", "2 - 1 = 1"), ("1+1?", "two", "two again"), ("2+2?", "4", "four")])
    assert len(res) == 3 and all(isinstance(s, bool) and 0 <= p <= 1 for s, p in res)
    logits = rt.choice_logits([rt.encode("ab"), rt.encode("abc")], judge.choices, micro_batch=1)
    assert logits.shape == (2, 2)
    full = rt.model(input_ids=torch.tensor([rt.encode("abc")])).logits[0, -1, judge.choices]
    assert torch.allclose(logits[1], full.float(), atol=1e-4)


def test_float64_dream_token_draw():
    from sdrl import dream_compat
    torch.manual_seed(0)
    logits = torch.randn(10, 7, dtype=torch.bfloat16)
    conf, x0 = dream_compat.float64_sample_tokens(logits, temperature=0.0)
    assert conf.dtype == torch.float64 and torch.equal(x0, logits.float().argmax(-1))
    conf, x0 = dream_compat.float64_sample_tokens(logits, temperature=1.0, top_p=0.5, chunk=3)
    keep = torch.softmax(logits.double(), -1).sort(-1, descending=True)
    assert x0.shape == (10,) and all(int(t) == int(keep.indices[i, 0]) or float(conf[i]) > 0 for i, t in enumerate(x0))
    c2, _ = dream_compat.float64_sample_tokens(logits, temperature=1.0, neg_entropy=True)
    assert (c2 <= 0).all()

    class Module:
        def sample_tokens(self, *a, **k):
            return None
    m = Module()
    assert dream_compat.patch_sampling(m) and not dream_compat.patch_sampling(m)
    assert m.sample_tokens is dream_compat.float64_sample_tokens


def test_infill_body_verification():
    from sdrl.scoring import verified_body
    assert verified_body("We add 3 and 4 and get 7.", "7", "math")
    assert not verified_body("We add 3 and 4 and get 8.", "7", "math")
    assert not verified_body("so \\boxed{8} hmm and 7", "7", "math")       # a wrong boxed answer in the body fails
    assert not verified_body("7", "7", "gsm8k")                             # too short
