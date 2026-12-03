"""GEM loss of condition E (Li et al., ICLR 2025): per-token value checked by hand on a 3-token vocabulary, gradient
equal to cross-entropy at beta = 1 with h linear, the log-sigmoid weights, and the runtime path on a tiny model."""
import math

import torch

from sdrl.train import gem_token_loss


def test_hand_checked_toy():
    z = torch.tensor([[2., 1., 0.]])
    y = torch.tensor([1])
    # by hand: f = softmax(z), q = softmax(z / 0.5) = softmax([4, 2, 0]); loss = sum_j q_j (log f_j - log f_y)
    #        = q_0 (2 - 1) + q_1 * 0 + q_2 (0 - 1) = q_0 - q_2  (log f_j - log f_y = z_j - z_y)
    e = [math.exp(4), math.exp(2), 1.]
    q = [v / sum(e) for v in e]
    assert abs(float(gem_token_loss(z, y, beta=0.5, h="linear")) - (q[0] - q[2])) < 1e-6
    # log-sigmoid: weights sigmoid(0.01 (z_j - z_y)) = sigmoid(0.01), 0.5, sigmoid(-0.01)
    s = lambda x: 1 / (1 + math.exp(-x))   # noqa: E731
    expected = q[0] * s(0.01) * 1 + q[2] * s(-0.01) * (-1)
    assert abs(float(gem_token_loss(z, y, beta=0.5, h="logsigmoid")) - expected) < 1e-6
    # the target alone (one-hot model) gives zero loss
    assert abs(float(gem_token_loss(torch.tensor([[0., 50., 0.]]), y, beta=0.7))) < 1e-12


def test_beta_one_linear_has_the_cross_entropy_gradient():
    torch.manual_seed(0)
    z = torch.randn(5, 11, requires_grad=True)
    y = torch.randint(0, 11, (5,))
    gem_token_loss(z, y, beta=1.0, h="linear").sum().backward()
    g1 = z.grad.clone()
    z.grad = None
    torch.nn.functional.cross_entropy(z, y, reduction="sum").backward()
    assert torch.allclose(g1, z.grad, atol=1e-6)
    z.grad = None
    gem_token_loss(z, y, beta=0.7, h="linear").sum().backward()
    assert not torch.allclose(g1, z.grad, atol=1e-3)          # beta < 1: a different objective


def test_runtime_gem_losses_and_sft_step(tiny, tmp_path):
    from sdrl.runtime import load
    from sdrl.train import SFTRun
    from sdrl.util import sha256_file, write_jsonl
    rt = load("ar", tiny["student"], {"device": "cpu", "dtype": "bfloat16", "cpu_dtype": "float32", "vocab_chunk": 5},
              lora_cfg={"targets": ["q_proj", "v_proj"], "rank": 2, "alpha": 4}, adapter_seed=1)
    pairs = [(rt.encode("Question: 1+1?\nAnswer:\n"), rt.encode("2 #### 2") + [rt.end_id])]
    losses = rt.token_gem_losses(pairs, beta=0.7, h="logsigmoid")
    assert len(losses) == 1 and losses[0].shape[0] == len(pairs[0][1])
    with torch.no_grad():     # the chunked runtime path equals the loss on the full logits of the model
        ids = torch.tensor([pairs[0][0] + pairs[0][1]])
        logits = rt.model(input_ids=ids).logits[0].float()
        n = len(pairs[0][0])
        direct = gem_token_loss(logits[n - 1:-1], torch.tensor(pairs[0][1]), beta=0.7, h="logsigmoid")
    assert torch.allclose(losses[0].detach(), direct, atol=1e-5)
    rows = [{"pid": "p", "source": "reference", "prompt_ids": pairs[0][0], "target_ids": pairs[0][1]}]
    write_jsonl(tmp_path / "d.jsonl", rows)
    plan = {"kind": "sft", "objective": "gem", "gem": {"beta": 0.7, "h": "logsigmoid"}, "seed": 1, "adapter_seed": 1,
            "lr": 1e-2, "clip": 1.0, "micro_batch": 2, "checkpoint_every": 1,
            "data": {"file": str(tmp_path / "d.jsonl"), "sha256": sha256_file(tmp_path / "d.jsonl")},
            "steps": [[0], [0]]}
    r = SFTRun(rt, plan, tmp_path / "run").run()
    assert r["updates"] == 2 and r["final_policy_hash"] != r["start_policy_hash"]
