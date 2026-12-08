"""shrink_fork.py against the plain cut experiment (shrink.py's replicas trained side by side from step 0).

Both tests train in float64: the two ways add the per-pair losses up in a different order (one holds every
training pair, the other only the kept ones), which in float32 is a rounding difference that training then
amplifies. In float64 the two stay within 1e-9 over a few hundred steps."""
import numpy as np
import torch

from grokpred.train import train_batch
from shrink_fork import run_more, run_new

P, WIDTH, FROM, AT, STEPS = 11, 16, 0.6, 100, 300
TARGETS = [0.4, 0.3]
KW = dict(device="cpu", log_every=50, save_every=100, verbose=False)
BASE = dict(init_seed=0, lr=1e-3, wd=1.0, eps=1e-8)
SHARED = dict(p=P, width=WIDTH, frac=FROM, betas=[0.9, 0.98], init_scale=1.0, loss="margin", dtype="float64")


def side_by_side(masks, steps, out, **more):
    """shrink.py's batch: per mask a base run and one copy per target, all from step 0."""
    reps = []
    for m in masks:
        base = dict(BASE, mask_seed=m)
        reps.append(base)
        reps += [dict(base, shrink_at=AT, shrink_to=f, shrink_keep=int(f * P * P), base=len(reps) - 1 - i)
                 for i, f in enumerate(TARGETS)]
    train_batch(dict(SHARED, steps=steps), reps, out, **KW, **more)
    return reps


def test_new_gives_the_same_copies_as_training_them_side_by_side(tmp_path):
    a = str(tmp_path / "side")
    reps = side_by_side([0, 1], STEPS, a)
    b = run_new(P, WIDTH, FROM, [0, 1], [0], TARGETS, AT, STEPS, str(tmp_path), "_t", device="cpu", log_every=50,
                dtype="float64")
    A, B = torch.load(a + ".final.pt"), torch.load(b + ".final.pt")
    copies = [k for k, rep in enumerate(reps) if "shrink_to" in rep]        # positions of the cut copies in batch a
    assert B["W_in"].shape[0] == len(copies) == 4
    for name in ("W_in", "W_out"):
        assert torch.allclose(A[name][copies], B[name], atol=1e-9, rtol=0), name
    LA, LB = np.load(a + ".npz"), np.load(b + ".npz")
    assert list(LA["step"]) == list(LB["step"])
    assert np.allclose(LA["test_acc"][:, copies], LB["test_acc"])
    assert np.allclose(LA["test_loss"][:, copies], LB["test_loss"], atol=1e-9)
    # the copies really were cut: after the cut a copy differs from the base run it came from
    assert not np.allclose(LA["test_loss"][-1, 0], LB["test_loss"][-1, 0], atol=1e-6)


def test_more_continues_the_chosen_copies_of_an_unfinished_batch(tmp_path):
    # Batch a runs to step 500 in one go. Batch b is the same batch stopped at step 300 with its checkpoint
    # kept; `more` then continues only its copies at fraction 0.3.
    a, b = str(tmp_path / "straight"), str(tmp_path / "stopped")
    reps = side_by_side([0, 1], 500, a)
    side_by_side([0, 1], 300, b, resume=True, keep_checkpoint=True)
    c = run_more(b, [0.3], 500, str(tmp_path), "_more", device="cpu", log_every=50)
    chosen = [k for k, rep in enumerate(reps) if rep.get("shrink_to") == 0.3]
    A, C = torch.load(a + ".final.pt"), torch.load(c + ".final.pt")
    assert C["W_in"].shape[0] == len(chosen) == 2
    for name in ("W_in", "W_out"):
        assert torch.allclose(A[name][chosen], C[name], atol=1e-9, rtol=0), name
    LA, LC = np.load(a + ".npz"), np.load(c + ".npz")
    assert list(LA["step"]) == list(LC["step"])                  # the log before the checkpoint is carried over
    assert np.allclose(LA["test_loss"][:, chosen], LC["test_loss"], atol=1e-9)
