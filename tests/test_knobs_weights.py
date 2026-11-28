"""Checks for analyze_knobs_weights.py (the end state of squared-error networks)."""
import torch

from analyze_knobs_weights import at_the_end, hover, squared_error


def test_all_zero_outputs_score_exactly_one():
    p, H = 5, 8
    idx = torch.arange(p * p)
    loss, acc = squared_error(torch.zeros(2 * p, H), torch.zeros(H, p), idx, p)
    assert loss.item() == 1.0                      # misses only the one target entry, by 1
    assert abs(acc - 0.2) < 1e-6                   # argmax of all-zero outputs is class 0: right for one sum in five


def test_a_hand_built_network_that_outputs_the_target_scores_zero():
    # p = 2: hidden unit (a, b) fires only for that pair: its input weights are 1 from a and 1 from b, and the
    # unit only counts once both are present, which a ReLU gives after subtracting 1; without biases, build it
    # instead from weights of 0.5 + 0.5 = 1 for the right pair and 0.5 - 0.5 = 0 or -1 for the others.
    p = 2
    W_in = torch.tensor([[0.5, 0.5, -0.5, -0.5],     # a = 0
                         [-0.5, -0.5, 0.5, 0.5],     # a = 1
                         [0.5, -0.5, 0.5, -0.5],     # b = 0
                         [-0.5, 0.5, -0.5, 0.5]])    # b = 1     -> units: (0,0), (0,1), (1,0), (1,1)
    W_out = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])       # unit (a, b) -> class (a + b) mod 2
    idx = torch.arange(4)
    row = at_the_end(W_in, W_out, idx[:3], idx[3:], p)
    assert row["train_loss"] == 0.0 and row["test_loss"] == 0.0 and row["train_acc"] == 1.0 and row["test_acc"] == 1.0
    assert row["sq_weights"] == 16 * 0.25 + 4.0


def test_hover_sees_a_network_at_rest_and_one_that_jitters():
    p = 2
    idx = torch.arange(4)
    # all-zero weights: a ReLU network's gradient is exactly zero there, nothing moves, no sign ever changes
    still = hover(torch.zeros(4, 3), torch.zeros(3, 2), idx, p, lr=1e-3, wd=0.0, betas=(0.9, 0.98), eps=1e-8,
                  steps=40, read_from=20)
    assert still["sign_changes"] == 0.0 and still["loss_min"] == still["loss_max"] == 1.0
    # a small network that fits 20 pairs of p = 5: Adam with a fixed learning rate does not come to rest in the
    # valley, it steps across the floor again and again, so most gradients flip sign from one step to the next
    p = 5
    torch.manual_seed(0)
    wild = hover(torch.randn(2 * p, 32) * 0.3, torch.randn(32, p) * 0.3, torch.arange(20), p, lr=0.03, wd=0.0,
                 betas=(0.9, 0.98), eps=1e-8, steps=600, read_from=400)
    assert wild["sign_changes"] > 0.3 and wild["loss_max"] > wild["loss_min"]
    assert wild["balance"] is None                 # no weight decay: nothing to balance against
