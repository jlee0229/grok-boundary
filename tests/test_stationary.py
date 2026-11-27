"""Checks for analyze_stationary.py: the penalty whose stationary points are AdamW's fixed points."""
import torch

from analyze_stationary import measure, penalty, penalty_slope
from grokpred.model import BatchedMLP
from grokpred.optim import BatchedAdamW
from grokpred.data import batched_split
from grokpred.losses import training_loss


def test_penalty_slope_is_the_derivative_of_the_penalty():
    w = torch.tensor([-0.9, -0.3, -0.01, 0.02, 0.5, 0.8], dtype=torch.float64, requires_grad=True)
    for wd, eps in ((1.0, 1e-8), (0.3, 1e-8), (1.0, 1e-6)):
        (grad,) = torch.autograd.grad(penalty(w, wd, eps).sum(), w)
        assert torch.allclose(grad, penalty_slope(w.detach(), wd, eps), rtol=1e-10, atol=0)


def test_penalty_is_l2_for_small_weights_and_infinite_at_the_bound():
    wd, eps = 2.0, 1e-8
    small = torch.tensor([1e-4, -3e-4], dtype=torch.float64)
    assert torch.allclose(penalty(small, wd, eps), eps * wd * small ** 2 / 2, rtol=1e-3)
    # the bound is 1 / wd = 0.5: the penalty is infinite there, and already far above the L2 value just below it
    assert torch.isinf(penalty(torch.tensor([0.5], dtype=torch.float64), wd, eps))
    near = torch.tensor([0.4999], dtype=torch.float64)
    assert penalty(near, wd, eps) > 10 * eps * wd * near ** 2 / 2
    # beyond the bound it stays infinite (a network trained with a smaller weight decay, scored with this one)
    assert torch.isinf(penalty(torch.tensor([0.7, -0.7], dtype=torch.float64), wd, eps)).all()


def test_measure_reports_test_accuracy_on_the_pairs_not_trained_on():
    # A network that computes (a + b) mod p exactly: with one-hot-like weights this needs p * p neurons, so use
    # a lookup network: neuron (i, j) fires only for a = i, b = j, and writes to output (i + j) mod p.
    p = 5
    W_in = torch.full((2 * p, p * p), -1.0, dtype=torch.float64)
    W_out = torch.zeros(p * p, p, dtype=torch.float64)
    for i in range(p):
        for j in range(p):
            W_in[i, i * p + j] = 0.5
            W_in[p + j, i * p + j] = 0.5
            W_out[i * p + j, (i + j) % p] = 1.0
    assert measure(W_in, W_out, 0, 10, 1.0, 1e-8)["test_acc"] == 1.0
    assert measure(W_in, W_out.roll(1, dims=1), 0, 10, 1.0, 1e-8)["test_acc"] == 0.0      # every answer off by one


def _train(model, D, lr, wd, eps, steps):
    opt = BatchedAdamW(model.parameters(), lr=[lr], weight_decay=[wd], eps=[eps])
    for _ in range(steps):
        opt.zero_grad()
        training_loss("margin", model(D["a_tr"], D["b_tr"]), D["y_tr"]).sum().backward()
        opt.step()


def test_full_batch_adamw_stops_where_the_gradient_equals_the_penalty_slope():
    # A tiny problem in float64 with a large eps, so that it settles within a few thousand steps. Then:
    # the output weights satisfy -g = R'(w); the same network scored with another weight decay does not;
    # and going on with a third of the learning rate (and fresh moments) leaves the weights where they are,
    # because the learning rate is not in the condition.
    p, width, wd, eps = 7, 12, 1.0, 1e-3
    D = batched_split(p, 0.6, [0])
    n = D["y_tr"].shape[1]
    model = BatchedMLP(p, width, [0], dtype=torch.float64)
    _train(model, D, 3e-3, wd, eps, 6000)
    W_in, W_out = model.W_in[0].detach().clone(), model.W_out[0].detach().clone()
    here = measure(W_in, W_out, 0, n, wd, eps)
    assert here["err_out"] < 0.01
    assert measure(W_in, W_out, 0, n, 0.3, eps)["err_out"] > 0.3

    _train(model, D, 1e-3, wd, eps, 2000)
    moved = max((model.W_in[0] - W_in).abs().max().item(), (model.W_out[0] - W_out).abs().max().item())
    assert moved < 1e-2 * W_out.abs().max().item()
    after = measure(model.W_in[0].detach(), model.W_out[0].detach(), 0, n, wd, eps)
    assert after["err_out"] < 0.01 and abs(after["J"] - here["J"]) < 1e-3 * here["J"]


def test_a_settled_adamw_step_points_down_the_objective():
    # With m = g and sqrt(v) = |g|, one step moves a weight by -lr (wd w + g / (|g| + eps)). For any gradient
    # and any weight inside the bound, that must have the sign of -(g + R'(w)), the downhill direction of J.
    torch.manual_seed(0)
    for wd, eps in ((1.0, 1e-8), (0.3, 1e-8), (3.0, 1e-6)):
        w = (torch.rand(20000, dtype=torch.float64) * 2 - 1) * 0.99 / wd
        size = 10 ** torch.empty(20000, dtype=torch.float64).uniform_(-11, -4)      # gradients from far below eps to far above
        g = torch.randn(20000, dtype=torch.float64).sign() * size
        step = -(wd * w + g / (g.abs() + eps))
        downhill = -(g + penalty_slope(w, wd, eps))
        assert (torch.sign(step) == torch.sign(downhill)).all()
