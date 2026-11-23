"""Step 5 pilot: for one p and width, find the train fractions at which grokking takes 1,000-20,000 steps.

The critical fraction at other p is not known in advance (the candidate scalings put it anywhere between
0.05 and 0.19 at p = 401, and between 0.19 and 0.59 at p = 31), and a fraction below it costs a full
step budget without telling much. So before the real sweep, this pilot walks down a ladder of fractions
with only 2 masks x 2 inits and a short budget, and stops at the first fraction where fewer than half
of the runs grok in time. Its grokking times give a first delay-law fit, from which plan_scaling.py
picks the fractions for the full sweep (scaling.py).

  python scaling_pilot.py --p 197 [--width 512] [--steps 20000] [--out runs/scaling_pilot]
  python scaling_pilot.py --p 31 43 61 --width 512 0        # several ladders, one after another

Writes one run per fraction (<out>/p<p>_w<width>_f<frac>.{json,npz,final.pt}) and a summary
<out>/p<p>_w<width>.pilot.json with every run's t95.
"""
import argparse
import json

import numpy as np

from analyze_boundary import crossing
from grokpred.train import train_batch
from scaling import replicas_for, run_name, scaled_width

LADDER = [round(0.85 * 0.88 ** j, 4) for j in range(27)]      # 0.85, 0.748, ... down to 0.031


def ladder(p, width, a):
    """Walk down the ladder for one (p, width); returns nothing, writes the runs and the summary."""
    reps = replicas_for(a.masks, a.inits)
    summary = dict(p=p, width=width, steps=a.steps, fracs=[])
    for frac in LADDER[:a.max_fracs]:
        cfg = dict(p=p, width=width, frac=frac, steps=a.steps, betas=[0.9, 0.98], init_scale=1.0,
                   experiment="scaling_pilot", loss="margin", dtype="float32", n_masks=a.masks, n_inits=a.inits)
        out = f"{a.out}/{run_name(p, width, frac)}"
        # patience 300: the pilot only needs each run's first crossing of 0.95
        meta = train_batch(cfg, reps, out, device=a.device, verbose=False, stop_rule={"threshold": 0.95, "patience": 300})
        L = np.load(out + ".npz")
        t95 = [crossing(L["step"], L["test_acc"][:, r]) for r in range(len(reps))]
        t_fit = [crossing(L["step"], L["train_acc"][:, r], 0.99) for r in range(len(reps))]
        summary["fracs"].append(dict(frac=frac, n_train=int(frac * p * p), t95=t95, t_fit=t_fit,
                                     max_test=L["test_acc"].max(0).tolist(), seconds=meta["seconds"],
                                     device=meta["device_name"]))
        with open(f"{a.out}/p{p}_w{width}.pilot.json", "w") as f:
            json.dump(summary, f, indent=1)
        n_grok = sum(t is not None for t in t95)
        show = lambda ts: "/".join("-" if t is None else f"{t:,.0f}" for t in ts)
        print(f"p={p} width={width} frac={frac:.4f}: grokked {n_grok}/{len(reps)}  t95 {show(t95)}  "
              f"(train fit by {show(t_fit)})  {meta['seconds']:.0f}s", flush=True)
        if n_grok < len(reps) / 2:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, nargs="+", required=True)
    ap.add_argument("--width", type=int, nargs="+", default=[512],
                    help="hidden units; 0 = proportional to p (512 at p = 97)")
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--masks", type=int, default=2)
    ap.add_argument("--inits", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/scaling_pilot")
    ap.add_argument("--max_fracs", type=int, default=len(LADDER), help="stop after this many fractions (for tests)")
    a = ap.parse_args()
    for p in a.p:
        for width in dict.fromkeys(w or scaled_width(p) for w in a.width):     # drops a repeated width (p = 97)
            ladder(p, width, a)


if __name__ == "__main__":
    main()
