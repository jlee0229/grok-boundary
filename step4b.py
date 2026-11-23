"""Step 4, follow-up: the two questions step 4 left open.

Step 4 (b) removed single training pairs from four (mask, init) cells. Each removal moved grokking time
(t95) by ~3% around a cell-specific shift, repeatably, and nothing about the pair predicted the size or
the sign: about 35% of the between-run spread behaves like a deterministic scramble of the exact
training set. Step 4 (a) found that how periodic the neurons have become early in training predicts t95
across runs (R^2 0.59 at step 3,000). Two things were left open:

  replay (4 blocks)  Can early training also see the scrambled part? Replays step 4's four pair-removal
                     batches (same 101 copies per cell, same order) for their first 3,000 steps, this time
                     saving every copy's weights at steps 0, 500, 1000, 2000 and 3000. Training on the same
                     GPU type is bit-reproducible, so these are the first 3,000 steps of runs whose t95
                     step 4 already measured; analyze_step4b.py checks the logs against step 4's. It then
                     asks whether the early-training predictor tells a run apart from its one-pair
                     neighbours, which differ only in the scrambled part.

  late   (4 blocks)  How late does the training set still matter? The same four cells, each trained 97
                     times in one batch:
                       base   unperturbed
                       drop   the first 16 of step 4's removed pairs, each left out of the loss from step
                              k = 100, 300, 1000, 3000 or 10000 onward (80 copies). Step 4 has k = 0 for
                              the same pairs. Until step k a copy is identical to the base run.
                       ulp    3 copies per k with one weight moved by one float step at step k: the
                              rounding-noise floor at that time, in the same cell (15 copies)
                       twin   one more unperturbed copy, placed last in the batch. It must end identical
                              to the base run: a check that a copy's place in the batch does not matter.
                              (On this Mac's CPU it does: the last of 7 identical copies drifts from the
                              others within 40 steps, while 8 copies stay identical. The fork checks of
                              steps 3 and 4 found no such effect on the T4, but never for the last copy.)
                     If a removal's effect on t95 shrinks to the nudge's by some step, the scrambled part
                     is settled by then and only the smooth part of the training set still acts.

On another GPU type a replay would not reproduce step 4's runs (rounding differs, and training is
chaotic at that level), so there the same two questions are asked of fresh runs:
  full   (4 blocks)  the pair-removal batches of step 4 again, trained until every copy has grokked, with
                     every copy's weights saved at steps 0-3,000: weights and t95 come from the same runs.
  late --zero        also includes k = 0 (the same 16 removals and 3 nudges at step 0).

Usage:
  python step4b.py --frac 0.3 --part replay --block 0 --steps 3000
  python step4b.py --frac 0.3 --part full --block 0
  python step4b.py --frac 0.3 --part late --block 0 --zero
  python step4b.py --frac 0.3 --part late --block 0 [--steps 100000]
  python step4b.py --frac 0.3 --part late --block 0 --smoke
"""
import argparse

from grokpred.train import train_batch
from step4 import P, SNAPSHOT_STEPS, pair_choices, pair_replicas
from variance import EPS, LR, STOP_RULE, WD, fork_cells

BLOCKS = {"replay": 4, "full": 4, "late": 4}
LATE_STEPS = [100, 300, 1000, 3000, 10_000]
N_LATE_PAIRS, N_LATE_ULP = 16, 3


def late_replicas(block, frac, late_steps=LATE_STEPS, n_pairs=N_LATE_PAIRS, n_ulp=N_LATE_ULP):
    """The base run of step 4's cell `block`, plus copies that lose one pair, or get one nudge, at step k."""
    m, i = fork_cells()[block]
    base = dict(init_seed=i, mask_seed=m, lr=LR, wd=WD, eps=EPS, cell=block)
    seed = 3_000_000 + 1000 * block            # perturbation seeds, distinct from steps 3 and 4
    pairs = pair_choices(m, frac)[:n_pairs]    # the same pairs, in the same order, as step 4's removals 0-15
    reps = [dict(base, kind="base")]
    for k in late_steps:
        reps += [dict(base, kind="drop", at=k, pair=j, drop_at=k, drop_pairs=[pairs[j]], base=0)
                 for j in range(len(pairs))]
        reps += [dict(base, kind="ulp", at=k, ulp_at=k, ulp_seed=seed + k + j, base=0) for j in range(n_ulp)]
    reps.append(dict(base, kind="twin", base=0))
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--part", choices=list(BLOCKS), required=True)
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--device", default="auto", help="auto = cuda if available, else cpu")
    ap.add_argument("--out", default="runs/step4b")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--zero", action="store_true", help="late: also remove / nudge at step 0 (when step 4's runs "
                    "cannot serve as k = 0, i.e. on another GPU type)")
    ap.add_argument("--smoke", action="store_true", help="tiny version of each part, for plumbing checks")
    a = ap.parse_args()
    assert 0 <= a.block < BLOCKS[a.part], f"{a.part} has blocks 0-{BLOCKS[a.part] - 1}"
    if a.smoke:
        a.steps = min(a.steps, 600)             # keep CPU dry runs short

    if a.part in ("replay", "full"):
        # The same replicas, in the same order, as step 4's pair-removal block. A replay must match it
        # exactly and stops at --steps; "full" trains on until every copy has grokked.
        reps = pair_replicas(a.block, a.frac, *((1, 4, 2, 1) if a.smoke else ()))
        snaps, stop, keep = [s for s in SNAPSHOT_STEPS if s <= a.steps], (STOP_RULE if a.part == "full" else None), None
        if a.smoke:
            snaps = [0, a.steps // 2, a.steps]
    else:
        late_steps = ([0] if a.zero else []) + ([100, 300] if a.smoke else LATE_STEPS)
        reps = late_replicas(a.block, a.frac, late_steps, *((2, 1) if a.smoke else ()))
        snaps, stop, keep = [], STOP_RULE, None
    cfg = dict(p=P, width=512, frac=a.frac, steps=a.steps, betas=[0.9, 0.98], init_scale=1.0,
               experiment="step4b", part=a.part, block=a.block, loss="margin", dtype="float32")
    out = f"{a.out}/{a.part}{a.block}" + ("_smoke" if a.smoke else "")
    meta = train_batch(cfg, reps, out, device=a.device, log_every=a.log_every, stop_rule=stop,
                       snapshot_steps=snaps, snapshot_replicas=keep)
    bad = [c for c in meta["fork_check"] if c["max_abs_diff_before"] != 0]
    print(f"done: {out}  ({meta['seconds']} s on {meta['device']} {meta['device_name']}; {len(reps)} runs; "
          f"{len(meta['fork_check'])} forks, {len(bad)} not identical to their base before perturbation)")


if __name__ == "__main__":
    main()
