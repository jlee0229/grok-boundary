"""Step 3: what sets a run's grokking time at a fixed fraction: its mask, its init, or noise?

Step 2 found that, with weight decay 1, the outcome "grokked by T" is all-or-none at every fraction
tested: it is set by the fraction through a delay law, t95 ~ A (f - 0.19)^-1.8. What varies between
runs at a fixed fraction is the grokking time t95, by about 5% (sd of ln t95), and that spread is real:
a one-float-step nudge moves t95 by ~0.3%. "Will this run grok by T?" for T near the median t95 is
then a question about where the run falls in that 5% spread. So step 3 studies t95 directly, at a
fraction where every run groks and runs are short: f = 0.3 (median t95 ~14k steps).

Same model and training as step 2 (p=97, width 512, AdamW lr 1e-3, eps 1e-8, float32 margin loss).
Three parts, each split into blocks that run as separate jobs:

  grid   (4 blocks)  16 masks x 16 inits, crossed, weight decay 1: 256 runs. Splits the spread of
                     log t95 into mask, init and mask-x-init parts with 16 levels each (step 2 had 8).
                     Masks 0-7 x inits 0-7 repeat step 2's f=0.3 runs: they should match exactly.

  forks  (4 blocks)  32 (mask, init) cells from the grid, each trained 11 times in one batch:
                     base   unperturbed
                     ulp    one input weight moved by one float32 step after k = 0, 100, 1000, 10000
                            steps: how late can rounding-sized noise still move t95?
                     noise  Gaussian noise of relative size 1e-6, 1e-4, 1e-2 added to every weight at
                            step 0: how does t95 respond as the init moves further from the original?
                     swap   1, 16 or 256 training pairs exchanged with test pairs at step 0: how does t95
                            respond as the mask moves further from the original? (Adding 5% more data,
                            ~470 pairs, left no trace of a pair's rank in step 2.)
                     A response that saturates at the full between-run spread even for the smallest
                     change means t95 depends on the mask (or init) too sensitively to predict from
                     smooth statistics of it.

  hyper  (2 blocks)  masks 0-7 x inits 0-7 again, with weight decay 0.5 (block 0) and 2 (block 1).
                     In step 1 the same seed was the slowest of four at every weight decay and eps.
                     Here: is a pair's rank at weight decay 1 kept at 0.5 and 2?

Every fork records how far it was from its base just before the perturbation (should be exactly 0).

Usage:
  python variance.py --frac 0.3 --part grid --block 0 [--steps 100000] [--out runs/variance]
  python variance.py --frac 0.3 --part forks --block 0 --steps 300 --smoke
"""
import argparse

import numpy as np

from grokpred.train import train_batch

N_MASKS, N_INITS = 16, 16
BLOCKS = {"grid": 4, "forks": 4, "hyper": 2}
FORK_CELLS = 32
ULP_STEPS = [0, 100, 1000, 10_000]
NOISE_SIGMAS = [1e-6, 1e-4, 1e-2]
SWAP_NS = [1, 16, 256]
HYPER_WDS = [0.5, 2.0]
WD, EPS, LR = 1.0, 1e-8, 1e-3
STOP_RULE = {"threshold": 0.95, "patience": 5000}


def grid_replicas(block, n_masks=N_MASKS, n_inits=N_INITS, n_blocks=BLOCKS["grid"]):
    per = n_masks // n_blocks
    return [dict(init_seed=i, mask_seed=m, lr=LR, wd=WD, eps=EPS)
            for m in range(block * per, (block + 1) * per) for i in range(n_inits)]


def fork_cells(n_masks=N_MASKS, n_inits=N_INITS, n_cells=FORK_CELLS):
    """The same cells every time: a fixed random draw from the grid."""
    order = np.random.default_rng(0).permutation(n_masks * n_inits)[:n_cells]
    return [(int(c // n_inits), int(c % n_inits)) for c in order]


def fork_replicas(block, cells, n_blocks=BLOCKS["forks"]):
    per = len(cells) // n_blocks
    reps = []
    for c, (m, i) in enumerate(cells[block * per:(block + 1) * per]):
        cell = block * per + c
        base = dict(init_seed=i, mask_seed=m, lr=LR, wd=WD, eps=EPS, cell=cell)
        b = len(reps)
        reps.append(dict(base, kind="base"))
        seed = 1_000_000 + 100 * cell       # each fork's own perturbation seed
        for j, k in enumerate(ULP_STEPS):
            reps.append(dict(base, kind="ulp", dose=k, ulp_at=k, ulp_seed=seed + j, base=b))
        for j, s in enumerate(NOISE_SIGMAS):
            reps.append(dict(base, kind="noise", dose=s, noise_at=0, noise_sigma=s, noise_seed=seed + 10 + j, base=b))
        for j, n in enumerate(SWAP_NS):
            reps.append(dict(base, kind="swap", dose=n, swap_at=0, swap_n=n, swap_seed=seed + 20 + j, base=b))
    return reps


def hyper_replicas(block, n=8):
    return [dict(init_seed=i, mask_seed=m, lr=LR, wd=HYPER_WDS[block], eps=EPS)
            for m in range(n) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--part", choices=list(BLOCKS), required=True)
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--device", default="auto", help="auto = cuda if available, else cpu")
    ap.add_argument("--out", default="runs/variance")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--smoke", action="store_true", help="tiny version of each part, for plumbing checks")
    a = ap.parse_args()
    assert 0 <= a.block < BLOCKS[a.part], f"{a.part} has blocks 0-{BLOCKS[a.part] - 1}"

    if a.part == "grid":
        reps = grid_replicas(a.block, n_masks=8 if a.smoke else N_MASKS, n_inits=2 if a.smoke else N_INITS)
    elif a.part == "forks":
        reps = fork_replicas(a.block, fork_cells(n_cells=4 if a.smoke else FORK_CELLS))
    else:
        reps = hyper_replicas(a.block, n=2 if a.smoke else 8)
    cfg = dict(p=97, width=512, frac=a.frac, steps=a.steps, betas=[0.9, 0.98], init_scale=1.0,
               experiment="variance", part=a.part, block=a.block, loss="margin", dtype="float32")
    out = f"{a.out}/{a.part}{a.block}" + ("_smoke" if a.smoke else "")
    meta = train_batch(cfg, reps, out, device=a.device, log_every=a.log_every, stop_rule=STOP_RULE)
    bad = [c for c in meta["fork_check"] if c["max_abs_diff_before"] != 0]
    print(f"done: {out}  ({meta['seconds']} s on {meta['device']} {meta['device_name']}; "
          f"{len(meta['fork_check'])} forks, {len(bad)} not identical to their base before perturbation)")


if __name__ == "__main__":
    main()
