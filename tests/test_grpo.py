"""GRPO math on a toy: group advantages, the clipped objective (no gradient outside the clip range in the direction
of the advantage), k3, and one GRPO update on a tiny model with equal responses per update."""
import torch

from sdrl.train import clipped_objective, group_advantages, k3


def test_group_advantages():
    a = group_advantages([1, 0, 0, 0, 1, 1, 1, 1], 4)
    assert torch.allclose(a[4:], torch.zeros(4))                      # identical rewards: no signal
    first = torch.tensor([1., 0, 0, 0])
    assert torch.allclose(a[:4], (first - first.mean()) / (first.std() + 1e-4))
    assert a[0] > 0 > a[1]


def test_clipping():
    eps = 0.2
    old = torch.zeros(4)
    logp = torch.log(torch.tensor([1.5, 0.5, 1.1, 0.9])).requires_grad_()
    adv = torch.tensor([1., -1., 1., -1.])
    loss, clipped = clipped_objective(logp, old, adv, eps)
    # ratio 1.5 with A>0 and ratio 0.5 with A<0 are clipped: constant loss, zero gradient
    assert clipped.tolist() == [True, True, False, False]
    assert torch.allclose(loss.detach(), torch.tensor([-1.2, 0.8, -1.1, 0.9]))
    loss.sum().backward()
    assert logp.grad[0] == 0 and logp.grad[1] == 0 and logp.grad[2] != 0 and logp.grad[3] != 0
    # ratio below 1 - eps with A > 0 is not clipped (pessimistic min keeps the unclipped term)
    lp = torch.log(torch.tensor([0.5])).requires_grad_()
    l2, c2 = clipped_objective(lp, torch.zeros(1), torch.tensor([1.]), eps)
    assert not c2.item() and torch.isclose(l2, torch.tensor([-0.5])).all()


def test_k3_zero_at_equal_and_positive():
    x = torch.tensor([-1., -2.])
    assert torch.allclose(k3(x, x), torch.zeros(2))
    assert (k3(x, x + 0.5) > 0).all()


def test_one_grpo_update_on_tiny_model(tiny, tmp_path):
    from sdrl.runtime import load
    from sdrl.scoring import score
    from sdrl.train import GRPORun, save_adapter
    rt = load("ar", tiny["student"], {"device": "cpu", "dtype": "bfloat16", "cpu_dtype": "float32", "vocab_chunk": 7},
              lora_cfg={"targets": ["q_proj", "v_proj"], "rank": 2, "alpha": 4}, adapter_seed=1)
    start = save_adapter(tmp_path / "start.pt", rt)
    problems = {f"p{i}": {"id": f"p{i}", "question": f"{i}+1?", "gold": str(i + 1)} for i in range(3)}
    always = lambda text, gold: {"correct": int(len(text) % 2 == 0)}   # noqa: E731 - mixed rewards on random text
    plan = {"kind": "grpo", "seed": 1, "start": {"adapter": str(tmp_path / "start.pt"), "sha256": start}, "lr": 1e-2,
            "clip": 1.0, "group": 4, "temperature": 1.0, "top_p": 1.0, "max_new": 6, "clip_eps": 0.2, "kl_beta": 0.1,
            "minibatches": 2, "sample_batch": 8, "logprob_batch": 4, "curve_every": 1, "checkpoint_every": 1,
            "steps": [{"problems": ["p0", "p1"], "cycle": 0}, {"problems": ["p2", "p0"], "cycle": 0}]}
    result = GRPORun(rt, plan, tmp_path / "run", problems=problems, score=always).run()
    assert result["updates"] == 2 and result["responses"] == 16 and len(result["curve"]) == 2
    assert result["final_policy_hash"] != result["start_policy_hash"]
    assert score("#### 3", "3")["correct"] == 1
