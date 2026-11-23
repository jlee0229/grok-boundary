"""Step 6, part 2: does the number of frequencies a network ends up using depend on the activation
and on how weight decay is applied?

Part 1 (analyze_freq.py, on weights steps 1-3 had saved) found that the ReLU network trained with AdamW
uses all (p - 1) / 2 frequencies, and that more training and more weight decay make their use more even.
The literature review predicted the opposite for plain L2 weight decay, a few frequencies (about log p),
from an argument written for a quadratic activation: there a neuron's output grows like the cube of its
weight scale while the L2 penalty grows like the square, so one large neuron is cheaper than several
small ones. For a ReLU neuron output and penalty both grow like the square, and that argument gives no
preference. Two things therefore differ between the prediction and part 1's networks: the activation,
and the optimizer (AdamW shrinks weights outside Adam's rescaling; L2 in the loss does not). This
driver separates them. Four arms, each one batch of runs with its own hyperparameter grid:

  relu_adamw   ReLU, AdamW lr 1e-3, weight decay 0.3 / 1 / 3                       (4 seeds each)
  quad_adamw   h = pre^2, AdamW lr 1e-3, weight decay 0.1 / 0.3 / 1 / 3             (4 seeds each)
  relu_sgd     ReLU, SGD with momentum 0.9 and an L2 penalty: lr x weight-decay grid (2 seeds each)
  quad_sgd     h = pre^2, the same SGD grid
  quad_sgd_p   h = pre^2, a 2 x 3 corner of that grid, for p up to 401: the prediction is about how the
               number of frequencies grows with p (like log p, against (p - 1) / 2 for "all of them")

No early stop: every run trains for the full budget, and weights are also saved part-way, so the
frequency count can be followed over training time. analyze_freq2.py then measures each network the way
part 1 did (K_eff, clean neurons, balance).

  python freq.py --p 97 --arm quad_adamw [--frac 0.5] [--steps 100000] [--out runs/freq]
  python freq.py --p 31 61 97 --arm relu_adamw quad_adamw relu_sgd quad_sgd      # one batch after another
  python freq.py --p 31 --arm relu_sgd --steps 300 --smoke

The SGD grid comes from a probe at p = 31 (4,000 steps): learning rates 1-10 fit and generalize with
both activations, 30 and above diverge for some weight decays (those runs end as NaN and are reported).
"""
import argparse

from grokpred.train import train_batch

SGD_GRID = [(lr, wd) for lr in (1.0, 3.0, 10.0, 30.0) for wd in (1e-4, 3e-4, 1e-3, 3e-3)]
ARMS = {
    "relu_adamw": dict(activation="relu", optimizer="adamw", grid=[(1e-3, wd) for wd in (0.3, 1.0, 3.0)], seeds=4),
    "quad_adamw": dict(activation="quad", optimizer="adamw", grid=[(1e-3, wd) for wd in (0.1, 0.3, 1.0, 3.0)], seeds=4),
    "relu_sgd": dict(activation="relu", optimizer="sgd", grid=SGD_GRID, seeds=2),
    "quad_sgd": dict(activation="quad", optimizer="sgd", grid=SGD_GRID, seeds=2),
    # for larger p. The largest weight decay a quadratic network survives falls with p (1e-3 at p = 31, 3e-4
    # at p = 61, 1e-4 at p = 97: above it every weight decays to zero before learning starts), so this grid
    # reaches further down. One seed per setting; the two learning rates serve as replicates (at p <= 97
    # the learning rate changed how fast a network got there, not how many frequencies it kept).
    "quad_sgd_p": dict(activation="quad", optimizer="sgd", seeds=1,
                       grid=[(lr, wd) for lr in (3.0, 10.0) for wd in (3e-6, 1e-5, 3e-5, 1e-4)]),
}


def replicas_for(arm, n_seeds=None):
    A = ARMS[arm]
    return [dict(init_seed=s, mask_seed=s, lr=lr, wd=wd, eps=1e-8)
            for lr, wd in A["grid"] for s in range(n_seeds or A["seeds"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, nargs="+", required=True)
    ap.add_argument("--arm", choices=list(ARMS), nargs="+", required=True)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/freq")
    ap.add_argument("--smoke", action="store_true", help="1 seed per setting")
    a = ap.parse_args()

    for p in a.p:
        for arm in a.arm:
            A = ARMS[arm]
            cfg = dict(p=p, width=a.width, frac=a.frac, steps=a.steps, betas=[0.9, 0.98], init_scale=1.0,
                       experiment="freq", arm=arm, activation=A["activation"], optimizer=A["optimizer"], momentum=0.9,
                       loss="margin", dtype="float32")
            snaps = [s for s in (1_000, 3_000, 10_000, 30_000) if s < a.steps]
            out = f"{a.out}/p{p}_{arm}" + ("_smoke" if a.smoke else "")
            meta = train_batch(cfg, replicas_for(arm, 1 if a.smoke else None), out, device=a.device,
                               snapshot_steps=snaps, verbose=False)
            print(f"done: {out}  ({meta['seconds']} s on {meta['device']} {meta['device_name']}; "
                  f"non-finite loss first seen at log step {meta['nonfinite_loss_at_log_step']})", flush=True)


if __name__ == "__main__":
    main()
