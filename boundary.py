"""Step 2: where is the grokking boundary in train fraction, and does it move with the step budget?

Setup: the step-1 baseline with the loss step 1 chose. p=97, width 512, no biases, full batch, AdamW
lr 1e-3, betas (0.9, 0.98), weight decay 1, eps 1e-8, float32 weights with the margin form of
cross-entropy (no float32 softmax cliff).

Design (one launch = one train fraction):
  - 8 masks x 8 inits, crossed: every init is trained on every mask, 64 replicas per fraction.
    Step 1 tied the init seed to the split seed, so it could not say which one makes a run slow.
    Crossing them lets the analysis split run-to-run differences into a mask part and an init part.
  - Masks are nested across fractions: mask m at fraction 0.2 is a subset of mask m at 0.3 (see
    grokpred/data.py). So for each (mask, init) pair we can follow its outcome as data is added.
  - Budget 100k steps. Grokking time at fraction 0.4 is ~4.5k steps, so the budget is ~20x that.
    The analysis reports P(grokked by T) for several T up to 100k, which shows whether the boundary
    drifts with the budget.
  - A launch stops early once all 64 replicas have kept test accuracy >= 0.95 for 5,000 steps.
    Nothing a run could still do changes its first-crossing step after that, and it saves most of
    the compute at large fractions. (Step 1 saw no drops below 0.90 after grokking at weight decay 1.)

Usage:
  python boundary.py --frac 0.2 [--steps 100000] [--device cuda] [--out runs/boundary]
  python boundary.py --frac 0.2 --steps 300 --smoke        # 2 masks x 2 inits, for plumbing checks
"""
import argparse

from grokpred.train import train_batch

FRACS = [0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35, 0.40]
N_MASKS, N_INITS = 8, 8
WD, EPS, LR = 1.0, 1e-8, 1e-3
STOP_RULE = {"threshold": 0.95, "patience": 5000}


def replicas_for(n_masks: int, n_inits: int):
    """Crossed design: replica index = mask * n_inits + init."""
    return [dict(init_seed=i, mask_seed=m, lr=LR, wd=WD, eps=EPS)
            for m in range(n_masks) for i in range(n_inits)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--device", default="auto", help="auto = cuda if available, else cpu")
    ap.add_argument("--out", default="runs/boundary")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--smoke", action="store_true", help="2 masks x 2 inits only")
    a = ap.parse_args()

    n_masks, n_inits = (2, 2) if a.smoke else (N_MASKS, N_INITS)
    cfg = dict(p=97, width=512, frac=a.frac, steps=a.steps, betas=[0.9, 0.98], init_scale=1.0,
               experiment="boundary", loss="margin", dtype="float32", n_masks=n_masks, n_inits=n_inits)
    out = f"{a.out}/f{a.frac:.3f}" + ("_smoke" if a.smoke else "")
    meta = train_batch(cfg, replicas_for(n_masks, n_inits), out, device=a.device,
                       log_every=a.log_every, stop_rule=STOP_RULE)
    print(f"done: {out}  ({meta['seconds']} s on {meta['device']} {meta['device_name']}, "
          f"stopped early at {meta['stopped_early_at']})")


if __name__ == "__main__":
    main()
