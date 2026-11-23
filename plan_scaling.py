"""Step 5: choose the train fractions of the full sweep from the pilot's grokking times.

    python plan_scaling.py runs/orcd_step5/scaling_pilot      -> one line of fractions per (p, width)

For each pilot (scaling_pilot.py) it fits the delay law  ln t95 = ln A - gamma ln(f - f_c)  to the
pilot's runs, using only fractions whose median t95 is at least MIN_T steps (at larger fractions the
network generalizes almost as soon as it fits, and the power law no longer describes the time).

The pilot only reaches t95 of about 15,000 steps, and its f_c comes out too high: at p = 97 it gives
0.212, where step 2's fit to slower runs (t95 up to 42,000) gave 0.188. The law's exponent drifts with
the range of times it is fit to. So the pilot's law is used only where it was measured, and the slow
end of the sweep is placed relative to the pilot's f_c instead:
  fast end   fractions the pilot law puts at t95 = 2,500, 4,000, 6,500, 10,000 and 16,000 steps
  slow end   pilot f_c times 0.88, 0.94, 0.99, 1.04, 1.09, 1.16, 1.23. At p = 97 step 2's law puts these at
             "never", 790k, 270k, 139k, 85k, 49k and 32k steps: several fractions on either side of
             any budget between 25,000 and 300,000 steps, and one below the critical fraction.
Fractions closer than 1.5% to a neighbour are dropped, and a gap of more than 12% between neighbours
below the 16,000-step fraction is filled with evenly (log-)spaced fractions, so the slow part of the
curve is covered whatever the pilot's bias at that p. The full sweep's own fit is the measurement; this
only places its fractions.
"""
import json
import pathlib
import sys

import numpy as np

from analyze_boundary import fit_delay_law

MIN_T = 1500
FAST_T = [2_500, 4_000, 6_500, 10_000, 16_000]
SLOW_FACTORS = [0.88, 0.94, 0.99, 1.04, 1.09, 1.16, 1.23]


def plan(pilot_json):
    S = json.load(open(pilot_json))
    f, lt, used, censored = [], [], [], []
    for row in S["fracs"]:
        t = [x for x in row["t95"] if x is not None]
        if len(t) < len(row["t95"]):
            censored.append(row["frac"])
        if len(t) == len(row["t95"]) and np.median(t) >= MIN_T:
            used.append(row["frac"])
            f += [row["frac"]] * len(t)
            lt += list(np.log(t))
    out = dict(p=S["p"], width=S["width"], used=used, censored=censored, budget=S["steps"])
    if len(used) < 3 or not censored:
        return dict(out, error=f"{len(used)} usable fractions; pilot " + ("finished" if censored else "still running"))
    fc, gamma, a, rms = fit_delay_law(np.array(f), np.array(lt))
    fast = [fc + np.exp((a - np.log(T)) / gamma) for T in FAST_T]
    fracs = []
    for x in sorted([fc * m for m in SLOW_FACTORS] + fast):
        if x < 0.92 and (not fracs or x > 1.015 * fracs[-1]):
            fracs.append(float(x))
    filled = []
    for lo, hi in zip(fracs, fracs[1:]):
        filled.append(lo)
        if hi <= fast[-1] * 1.001 and hi / lo > 1.12:                      # fast[-1] is the 16,000-step fraction
            n = int(np.ceil(np.log(hi / lo) / np.log(1.12)))                # pieces of at most 12% each
            filled += [lo * (hi / lo) ** (j / n) for j in range(1, n)]
    fracs = [round(x, 4) for x in filled + fracs[-1:]]
    return dict(out, fc=fc, gamma=gamma, lnA=a, rms=rms, fracs=fracs)


def main(pilot_dir):
    plans = [plan(js) for js in sorted(pathlib.Path(pilot_dir).glob("*.pilot.json"))]
    for P in sorted(plans, key=lambda P: (P["p"], P["width"])):
        head = f"p={P['p']:<4} width={P['width']:<5}"
        if "error" in P:
            print(f"{head} NO PLAN: {P['error']}")
            continue
        print(f"{head} pilot fit: f_c={P['fc']:.4f} gamma={P['gamma']:.2f} lnA={P['lnA']:.2f} rms={P['rms']:.3f} "
              f"from {len(P['used'])} fractions; first fraction not grokked by {P['budget']:,}: {P['censored'][0]}")
        print(f"{'':16} sweep: {' '.join(f'{x:.4f}' for x in P['fracs'])}")
    return plans


if __name__ == "__main__":
    main(*sys.argv[1:])
