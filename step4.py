"""Step 4: can one run's grokking time be predicted, and which training pairs set it?

Step 3 found that at fraction 0.30 the ~5% spread in grokking time (t95) is ~95% deterministic, but
that swapping a single training pair already costs ~30% of a run's place in the spread. Statistics of
the split at step 0 barely change when one pair moves, so step 4 tries two other routes:

  early  (4 blocks)  (a) Predict from early training. Replays the 256 step-3 grid runs (16 masks x 16
                     inits, weight decay 1) for their first 3,000 steps (~20% of the way to t95) and
                     saves every run's weights at steps 0, 500, 1000, 2000 and 3000. Training on the
                     same GPU type is bit-reproducible, so these are the very trajectories whose t95
                     step 3 measured: analyze_early.py checks the replayed logs against step 3's and
                     then asks how early the weights predict t95 for masks and inits held out of the fit.

  pairs  (4 blocks)  (b) Which training pairs matter? One (mask, init) cell per block (the first 4 fork
                     cells of step 3: masks 5, 5, 15, 3 with inits 9, 11, 5, 6; the two mask-5 cells remove
                     the same pairs, so a pair's effect can be compared across inits), trained 101 times
                     in one batch:
                       base       unperturbed
                       ulp        4 copies with one weight moved by one float step at step 0: the
                                  rounding-noise floor for this cell
                       drop       64 copies, each with one training pair left out from step 0
                                  (32 pairs whose mirror (b, a) is also a training pair, 32 whose mirror is
                                  not; pairs with a = b are skipped since they are their own mirror)
                       drop_ulp   the first 16 of those removals again, plus a one-float-step nudge: is a
                                  pair's effect a stable property of the pair, or rounding noise that the
                                  removal sets off?
                       drop2      16 copies with two pairs left out (removals 32-63, taken two at a time):
                                  do the effects of two removals add up?
                     A removed pair gets weight 0 in the training loss and stays out of the test set, so
                     every copy is scored on the same test pairs. The base run's weights are saved at
                     steps 0-8000, to ask whether pairs the network finds hard early are the ones that matter.

Usage:
  python step4.py --frac 0.3 --part early --block 0 --steps 3000
  python step4.py --frac 0.3 --part pairs --block 0 [--steps 100000]
  python step4.py --frac 0.3 --part pairs --block 0 --steps 300 --smoke
"""
import argparse

import numpy as np

from grokpred.data import split_indices
from grokpred.train import train_batch
from variance import EPS, LR, STOP_RULE, WD, fork_cells, grid_replicas

P = 97
BLOCKS = {"early": 4, "pairs": 4}
SNAPSHOT_STEPS = [0, 500, 1000, 2000, 3000]
BASE_SNAPSHOT_STEPS = [0, 250, 500, 1000, 2000, 4000, 8000]   # pairs: the unperturbed run only
N_ULP, N_DROP, N_REPEAT, N_DOUBLE = 4, 64, 16, 16


def pair_choices(mask_seed, frac, n_drop=N_DROP):
    """n_drop training pairs of this mask, half with their mirror (b, a) also in training and half
    without, in a fixed random order (so any run of consecutive entries mixes the two kinds)."""
    tr, _ = split_indices(P, frac, mask_seed)
    a, b = (tr // P).tolist(), (tr % P).tolist()
    train = set(zip(a, b))
    off_diag = [(x, y) for x, y in zip(a, b) if x != y]
    mirrored = [q for q in off_diag if (q[1], q[0]) in train]
    single = [q for q in off_diag if (q[1], q[0]) not in train]
    rng = np.random.default_rng([4, mask_seed])
    chosen = [mirrored[i] for i in rng.choice(len(mirrored), n_drop // 2, replace=False)] + \
             [single[i] for i in rng.choice(len(single), n_drop // 2, replace=False)]
    return [list(map(int, chosen[i])) for i in rng.permutation(len(chosen))]


def pair_replicas(block, frac, n_ulp=N_ULP, n_drop=N_DROP, n_repeat=N_REPEAT, n_double=N_DOUBLE):
    m, i = fork_cells()[block]
    base = dict(init_seed=i, mask_seed=m, lr=LR, wd=WD, eps=EPS, cell=block)
    seed = 2_000_000 + 1000 * block            # perturbation seeds, distinct from step 3's
    pairs = pair_choices(m, frac, n_drop)
    reps = [dict(base, kind="base")]
    reps += [dict(base, kind="ulp", ulp_at=0, ulp_seed=seed + j, base=0) for j in range(n_ulp)]
    reps += [dict(base, kind="drop", pair=j, drop_at=0, drop_pairs=[pairs[j]], base=0) for j in range(n_drop)]
    reps += [dict(base, kind="drop_ulp", pair=j, drop_at=0, drop_pairs=[pairs[j]], ulp_at=0, ulp_seed=seed + 100 + j, base=0)
             for j in range(n_repeat)]
    first = n_drop // 2                         # doubles use removals the drop_ulp copies do not repeat
    reps += [dict(base, kind="drop2", pair=[first + 2 * j, first + 2 * j + 1], drop_at=0,
                  drop_pairs=[pairs[first + 2 * j], pairs[first + 2 * j + 1]], base=0) for j in range(n_double)]
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--part", choices=list(BLOCKS), required=True)
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--device", default="auto", help="auto = cuda if available, else cpu")
    ap.add_argument("--out", default="runs/step4")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--smoke", action="store_true", help="tiny version of each part, for plumbing checks")
    a = ap.parse_args()
    assert 0 <= a.block < BLOCKS[a.part], f"{a.part} has blocks 0-{BLOCKS[a.part] - 1}"
    if a.smoke:
        a.steps = min(a.steps, 600)             # keep CPU dry runs short

    if a.part == "early":
        # Same replicas, in the same order, as step 3's grid block: the replay must match it exactly.
        reps = [dict(r, kind="grid") for r in grid_replicas(a.block, n_masks=8 if a.smoke else 16,
                                                             n_inits=2 if a.smoke else 16)]
        snaps, stop = [s for s in SNAPSHOT_STEPS if s <= a.steps], None
        if a.smoke:
            snaps = [0, a.steps // 2, a.steps]
    else:
        reps = pair_replicas(a.block, a.frac, *((1, 4, 2, 1) if a.smoke else ()))
        snaps, stop = [s for s in BASE_SNAPSHOT_STEPS if s <= a.steps], STOP_RULE
    cfg = dict(p=P, width=512, frac=a.frac, steps=a.steps, betas=[0.9, 0.98], init_scale=1.0,
               experiment="step4", part=a.part, block=a.block, loss="margin", dtype="float32")
    out = f"{a.out}/{a.part}{a.block}" + ("_smoke" if a.smoke else "")
    meta = train_batch(cfg, reps, out, device=a.device, log_every=a.log_every, stop_rule=stop, snapshot_steps=snaps,
                       snapshot_replicas=[0] if a.part == "pairs" else None)
    bad = [c for c in meta["fork_check"] if c["max_abs_diff_before"] != 0]
    print(f"done: {out}  ({meta['seconds']} s on {meta['device']} {meta['device_name']}; {len(reps)} runs; "
          f"{len(meta['fork_check'])} forks, {len(bad)} not identical to their base before perturbation)")


if __name__ == "__main__":
    main()
