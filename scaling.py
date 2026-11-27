"""Step 5: how does the grokking boundary move with p?

Step 2 located the boundary at p = 97: grokking time follows a delay law, t95 = A (f - f_c)^(-gamma),
with f_c = 0.188, and "grokked by T steps" is all-or-none at each train fraction f. Theories of the
critical fraction disagree about how it scales with p (constant, p^-1/3, p^-1/2, ln p / p, 1/p; see the
README), and each describes a different threshold. This driver repeats step 2's measurement at other p,
so the same two numbers can be read off at each p: the divergence point f_c of the delay law, and the
boundary f_50(T) at a fixed step budget T.

Same model and training as step 2 unless overridden: one hidden ReLU layer, no biases, full batch, AdamW
lr 1e-3, betas (0.9, 0.98), weight decay 1, eps 1e-8, float32 weights with the margin form of
cross-entropy. One launch = one (p, width, train fraction), with masks crossed with inits as in step 2.

Width. Step 2 used 512 hidden units at p = 97. Two ways to carry that to other p:
  --width 512    the same network at every p. At large p it has few neurons per frequency
                 (p = 401 has 200 frequencies), so capacity may start to matter.
  --width 0      width proportional to p: round(512 * p / 97) (512 at p = 97), about 10.6 neurons per
                 frequency at every p.
Running both at some p shows whether the boundary depends on width.

Usage:
  python scaling.py --p 197 --frac 0.15 [--width 512] [--masks 4 --inits 4] [--steps 100000]
  python scaling.py --p 31 --frac 0.5 --steps 300 --smoke        # 2 masks x 2 inits, for plumbing checks

Two follow-ups reuse this driver with other options:
  long runs (millions of steps, to see where the boundary ends up):
      --steps 3000000 --patience 20000 --log_every 500 --resume --snaps 10000 100000 1000000
  frequency use over time (keep training after grokking, saving the weights on the way):
      --steps 150000 --patience 0 --resume --snaps 18000 36000 75000
--resume keeps a checkpoint, so a job that hits the cluster's time limit or is preempted can be submitted
again and continues where it stopped.

Three knobs move one setting away from step 2's and put it in the file name, so runs with different
settings can share a folder:
  --wd 0.3            another weight decay                                  -> ..._wd0.3
  --loss mse          squared error instead of cross-entropy                -> ..._mse
  --init_scale 0.5    every starting weight multiplied by this number       -> ..._init0.5
                      (both layers, so the starting outputs are scaled by its square)
"""
import argparse

from grokpred.train import train_batch

WD, EPS, LR = 1.0, 1e-8, 1e-3
LOSS = "margin"            # cross-entropy in its margin form (grokpred/losses.py)


def scaled_width(p: int) -> int:
    """Width proportional to p, equal to step 2's 512 at p = 97."""
    return round(512 * p / 97)


def replicas_for(n_masks: int, n_inits: int, wd: float = WD):
    """Crossed design: replica index = mask * n_inits + init (as in boundary.py)."""
    return [dict(init_seed=i, mask_seed=m, lr=LR, wd=wd, eps=EPS)
            for m in range(n_masks) for i in range(n_inits)]


def run_name(p: int, width: int, frac: float, wd: float = WD, loss: str = LOSS, init_scale: float = 1.0) -> str:
    """File name of one batch. A setting left at its default adds nothing, so earlier runs keep their names."""
    return (f"p{p}_w{width}_f{frac:.4f}" + ("" if wd == WD else f"_wd{wd:g}") + ("" if loss == LOSS else f"_{loss}")
            + ("" if init_scale == 1.0 else f"_init{init_scale:g}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--width", type=int, default=512, help="hidden units; 0 = proportional to p (512 at p = 97)")
    ap.add_argument("--masks", type=int, default=4)
    ap.add_argument("--inits", type=int, default=4)
    ap.add_argument("--wd", type=float, default=WD)
    ap.add_argument("--loss", default=LOSS, choices=["margin", "mse"],
                    help="margin = cross-entropy (every run so far); mse = squared error against the one-hot target")
    ap.add_argument("--init_scale", type=float, default=1.0,
                    help="multiply every starting weight by this number (1 = PyTorch's default initialization)")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--patience", type=int, default=5000,
                    help="stop once every run has kept test accuracy >= 0.95 for this many steps; 0 = train to --steps")
    ap.add_argument("--snaps", type=int, nargs="*", default=[], help="also save every run's weights at these steps")
    ap.add_argument("--resume", action="store_true",
                    help="checkpoint every 10,000 steps; start from the checkpoint if there is one")
    ap.add_argument("--device", default="auto", help="auto = cuda if available, else cpu")
    ap.add_argument("--out", default="runs/scaling")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--smoke", action="store_true", help="2 masks x 2 inits only")
    a = ap.parse_args()

    width = a.width or scaled_width(a.p)
    n_masks, n_inits = (2, 2) if a.smoke else (a.masks, a.inits)
    cfg = dict(p=a.p, width=width, frac=a.frac, steps=a.steps, betas=[0.9, 0.98], init_scale=a.init_scale,
               experiment="scaling", loss=a.loss, dtype="float32", n_masks=n_masks, n_inits=n_inits)
    out = f"{a.out}/{run_name(a.p, width, a.frac, a.wd, a.loss, a.init_scale)}" + ("_smoke" if a.smoke else "")
    meta = train_batch(cfg, replicas_for(n_masks, n_inits, a.wd), out, device=a.device, log_every=a.log_every,
                       stop_rule={"threshold": 0.95, "patience": a.patience} if a.patience > 0 else None,
                       snapshot_steps=a.snaps, resume=a.resume)
    print(f"done: {out}  ({meta['seconds']} s on {meta['device']} {meta['device_name']}, "
          f"stopped early at {meta['stopped_early_at']})")


if __name__ == "__main__":
    main()
