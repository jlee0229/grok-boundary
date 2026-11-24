"""Step 5 follow-up: "ungrokking". Does a network that has grokked keep generalizing on less data?

The long runs (analyze_long.py) show that just below the boundary test accuracy levels off under 0.95
instead of slowly getting there. That leaves two readings of "the boundary":
  (a) it is about what the data allow: below it, the generalizing solution is not what training settles
      on, wherever training starts;
  (b) it is about finding the solution: a network that already has it would keep it on less data.
The literature review proposed the test (after Varma et al., who call it ungrokking): let a network grok
on plenty of data, then take training pairs away and keep training.

Here every run first trains at --from_frac (well above the boundary), and at step --at its training set
is cut to a smaller fraction f. Masks are nested (data.py), so the pairs left are exactly the training set
this mask has at fraction f in the from-scratch runs, and the two can be compared run for run. The pairs
taken away are not added to the test set: test accuracy is always measured on pairs never trained on.

One batch holds, for every (mask, init): a base run that is never cut, and one copy per target fraction.
All copies are bit-identical to their base run until the cut (recorded in the output's "fork_check").

  python shrink.py --p 97 --from_frac 0.2955 --to 0.2099 0.1993 0.1866 0.174 0.16 0.14 0.12 0.10 0.08
  python shrink.py --p 31 --from_frac 0.6 --to 0.4 0.3 --at 300 --steps 900 --masks 1 --inits 2 --device cpu    # plumbing check
"""
import argparse
import json
import os

from grokpred.train import train_batch
from scaling import EPS, LR, WD, scaled_width


def replicas_for(p, n_masks, n_inits, targets, at):
    """Base run first, then its copies: [base, copy to targets[0], copy to targets[1], ...] per (mask, init)."""
    reps = []
    for m in range(n_masks):
        for i in range(n_inits):
            base = dict(init_seed=i, mask_seed=m, lr=LR, wd=WD, eps=EPS)
            base_index = len(reps)
            reps.append(base)
            for f in targets:
                reps.append(dict(base, shrink_at=at, shrink_to=f, shrink_keep=int(f * p * p), base=base_index))
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--width", type=int, default=512, help="hidden units; 0 = proportional to p (512 at p = 97)")
    ap.add_argument("--from_frac", type=float, required=True, help="train fraction before the cut")
    ap.add_argument("--to", type=float, nargs="+", required=True, help="train fractions after the cut")
    ap.add_argument("--at", type=int, default=30_000, help="step of the cut (after every run has grokked)")
    ap.add_argument("--steps", type=int, default=1_030_000)
    ap.add_argument("--masks", type=int, default=2)
    ap.add_argument("--inits", type=int, default=4)
    ap.add_argument("--snaps", type=int, nargs="*", default=None, help="steps at which to save weights (default: the cut, +100k, +500k)")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/shrink")
    a = ap.parse_args()

    width = a.width or scaled_width(a.p)
    targets = sorted(a.to, reverse=True)
    assert all(f < a.from_frac for f in targets), "every target fraction must be below --from_frac"
    cfg = dict(p=a.p, width=width, frac=a.from_frac, steps=a.steps, betas=[0.9, 0.98], init_scale=1.0,
               experiment="shrink", loss="margin", dtype="float32", n_masks=a.masks, n_inits=a.inits,
               shrink_at=a.at, shrink_to=targets)
    snaps = a.snaps if a.snaps is not None else [s for s in (a.at, a.at + 100_000, a.at + 500_000) if s < a.steps]
    out = f"{a.out}/p{a.p}_w{width}_from{a.from_frac:.4f}"
    if os.path.exists(out + ".json") and json.load(open(out + ".json")).get("complete"):
        print(f"already complete: {out}")            # a follow-on job submitted in case the first ran out of time
        return
    # No early stop: the question is what happens long after the cut. resume=True: the run outlasts one cluster job.
    meta = train_batch(cfg, replicas_for(a.p, a.masks, a.inits, targets, a.at), out, device=a.device,
                       log_every=a.log_every, snapshot_steps=snaps, resume=True)
    worst = max((c["max_abs_diff_before"] for c in meta["fork_check"]), default=None)
    print(f"done: {out}  ({meta['seconds']} s on {meta['device']} {meta['device_name']}; "
          f"largest difference from the base run just before the cut: {worst})")


if __name__ == "__main__":
    main()
