"""Masked-diffusion SFT loss: only response positions are masked, weights 1/t, the AR shift, normalization by the
response length, gradients only through masked positions, and the Dream runtime batch on the tiny remote-code model."""
import math

import torch
from torch import nn


class Toy(nn.Module):
    """hidden = embedding of the input token (no attention): makes the loss easy to compute by hand."""
    def __init__(self, vocab=11, h=6):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(vocab, h)
        self.head = nn.Linear(h, vocab, bias=False)
        self.calls = []

    def hidden(self, x, attention, positions):
        self.calls.append(x.clone())
        return self.emb(x)


def test_mask_draws_stay_in_the_response_and_never_empty():
    from sdrl.diffusion import draw_masks
    response = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]]).bool()
    g = torch.Generator().manual_seed(3)
    for _ in range(50):
        t, masked = draw_masks(response, g)
        assert not (masked & ~response).any() and masked.any(1).all()
        assert ((t > 0) & (t <= 1)).all()
    # the share of masked response positions follows t on average
    big = torch.ones(1, 4000).bool()
    t, masked = draw_masks(big, torch.Generator().manual_seed(1))
    assert abs(masked.float().mean().item() - t.item()) < 0.03


def test_loss_matches_hand_computation_with_shift_and_weights():
    from sdrl.diffusion import mdm_loss
    model = Toy()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    response = torch.tensor([[0, 0, 1, 1, 1, 1]]).bool()
    masked = torch.tensor([[0, 0, 0, 1, 0, 1]]).bool()
    t = torch.tensor([0.25])
    per_seq, record = mdm_loss(model.hidden, model.head, ids, response, t, masked, mask_id=0)
    x = model.calls[-1]
    assert x.tolist() == [[1, 2, 3, 0, 5, 0]]          # masked positions replaced, prompt untouched
    logits = model.head(model.emb(x))[0]
    expected = 0.
    for i in (3, 5):                                   # position i is predicted from position i - 1
        expected += -torch.log_softmax(logits[i - 1], -1)[ids[0, i]].item() / 0.25
    expected /= 4                                      # divided by the response length
    assert math.isclose(per_seq.item(), expected, rel_tol=1e-5)
    assert record["masked"] == 2


def test_gradient_only_through_masked_targets_and_prompt_mask_refused():
    import pytest
    from sdrl.diffusion import mdm_loss
    model = Toy()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    response = torch.tensor([[0, 0, 1, 1, 1, 1]]).bool()
    masked = torch.tensor([[0, 0, 0, 1, 0, 0]]).bool()
    per_seq, _ = mdm_loss(model.hidden, model.head, ids, response, torch.tensor([0.5]), masked, mask_id=0)
    per_seq.sum().backward()
    rows = model.emb.weight.grad.abs().sum(1)
    assert rows[3] > 0 and rows[1] == 0 and rows[6] == 0   # only the hidden state at position 2 (token 3) is used
    with pytest.raises(ValueError):
        mdm_loss(model.hidden, model.head, ids, response, torch.tensor([0.5]), torch.tensor([[0, 1, 0, 0, 0, 0]]).bool(),
                 mask_id=0)


def test_dream_runtime_batch_loss_and_generation(tiny):
    from sdrl.diffusion import draw_masks, mdm_loss
    from sdrl.runtime import load
    rt = load("diffusion", tiny["dream"], {"device": "cpu", "dtype": "bfloat16", "cpu_dtype": "float32"},
              lora_cfg={"targets": ["q_proj", "v_proj"], "rank": 2, "alpha": 4}, adapter_seed=1, task="gsm8k")
    p1 = rt.prompt_ids({"question": "1+1?"})
    p2 = rt.prompt_ids({"question": "What is 12 + 30 in total?"})
    ids, response, attention, positions = rt.batch([(p1, rt.target_ids("2")), (p2, rt.target_ids("42"))], 8)
    assert ids.shape[1] == max(len(p1), len(p2)) + 8 and response.sum(1).tolist() == [8, 8]
    assert attention is not None and positions is not None   # left padding -> Dream's 4D mask and position ids
    assert ids[0, -1].item() == rt.fill_id                    # EOS fill up to the generation length
    t, masked = draw_masks(response, torch.Generator().manual_seed(0))
    per_seq, _ = mdm_loss(rt.hidden, rt.model.get_output_embeddings(), ids, response, t, masked, rt.mask_id,
                          attention=attention, position_ids=positions)
    per_seq.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in rt.parameters().values())
    out = rt.sample([p1, p2], [5, 6], max_new=6, steps=6, temperature=1.0, top_p=0.95, alg="entropy", alg_temp=0.)
    assert len(out) == 2 and all(len(o["response_ids"]) <= 6 for o in out)
    again = rt.sample([p1, p2], [5, 6], max_new=6, steps=6, temperature=1.0, top_p=0.95, alg="entropy", alg_temp=0.)
    assert out == again                                       # seeded per batch
