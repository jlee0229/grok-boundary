"""Step 5 follow-up 2: does the fresh-network boundary move with weight decay?

    python analyze_wd.py runs/orcd_step5/wd runs/orcd_step5/long     -> SUMMARY_wd.md and wd_runs.json in the first folder

The first folder holds fresh runs (scaling_sweep.py --wd 0.3: same masks and inits as the long runs, trained from
scratch with another weight decay), named p<p>_w<width>_f<frac>_wd<wd>.{json,npz}. The second holds the long runs
at weight decay 1 (long_runs.json, written by analyze_long.py), for the same fractions side by side.

Per train fraction: how many runs reach 0.95 test accuracy, the median test accuracy at the end, how much it
changed over the last fifth of the steps (near zero = the runs have stopped moving), and the median step at which
0.95 was first reached. The boundary is the lowest fraction at which the median run reaches 0.95,
read off by straight-line interpolation of the median final test accuracy between neighbouring fractions
(analyze_boundary.crossing, as everywhere else in this repo).

The per-step logs (.npz) are not kept in the repo; wd_runs.json is, and this script reads it when they are absent.
A batch that is still running is reported as far as it has got and marked "so far".
"""
import json
import pathlib
import re
import sys

import numpy as np

from analyze_boundary import crossing

LEVEL = 0.95


def load(run_dir):
    """One row per run: fraction, weight decay, mask, init, final test accuracy, first step at or above LEVEL."""
    run_dir = pathlib.Path(run_dir)
    logs = [js for js in sorted(run_dir.glob("p*_w*_f*_wd*.json")) if js.with_suffix(".npz").exists()]
    if not logs:                                             # the logs are not in the repo: use the saved rows
        return json.load(open(run_dir / "wd_runs.json"))
    rows = []
    for js in logs:
        meta, log = json.load(open(js)), np.load(js.with_suffix(".npz"))
        cfg, steps, test = meta["cfg"], log["step"], log["test_acc"]          # test: [logged steps, runs]
        for r, rep in enumerate(meta["replicas"]):
            above = np.nonzero(test[:, r] >= LEVEL)[0]
            rows.append(dict(p=cfg["p"], width=cfg["width"], frac=cfg["frac"], wd=rep["wd"],
                             mask=rep["mask_seed"], init=rep["init_seed"],
                             final_test=float(test[-1, r]), t95=int(steps[above[0]]) if len(above) else None,
                             tail_change=float(test[-1, r] - test[np.searchsorted(steps, 0.8 * steps[-1]), r]),
                             observed_to=int(steps[-1]), budget=cfg["steps"], complete=bool(meta["complete"]),
                             stopped_early_at=meta.get("stopped_early_at")))
    return rows


def per_fraction(rows):
    """{fraction: summary} for one weight decay."""
    out = {}
    for f in sorted({r["frac"] for r in rows}):
        g = [r for r in rows if r["frac"] == f]
        t = [r["t95"] for r in g if r["t95"] is not None]
        tails = [r["tail_change"] for r in g if r.get("tail_change") is not None]   # the long runs' rows have none
        out[f] = dict(n=len(g), grokked=len(t), final=float(np.median([r["final_test"] for r in g])),
                      lo=min(r["final_test"] for r in g), hi=max(r["final_test"] for r in g),
                      t95=float(np.median(t)) if len(t) > len(g) / 2 else None,          # median only if most runs got there
                      tail=float(np.median(tails)) if tails else None,                   # change over the last fifth of the steps
                      steps=max(r["observed_to"] for r in g), complete=all(r["complete"] for r in g))
    return out


def boundary(summary):
    """Lowest fraction at which the median final test accuracy crosses LEVEL, or None if it never does."""
    fr = sorted(summary)
    return crossing(np.array(fr), np.array([summary[f]["final"] for f in fr]), LEVEL)


def main(run_dir, long_dir):
    rows = load(run_dir)
    json.dump(rows, open(pathlib.Path(run_dir) / "wd_runs.json", "w"))
    p, width = rows[0]["p"], rows[0]["width"]
    long_rows = [r for r in json.load(open(pathlib.Path(long_dir) / "long_runs.json")) if (r["p"], r["width"]) == (p, width)]
    base = per_fraction(long_rows)                                               # weight decay 1, the long runs
    md = [f"# Fresh networks at another weight decay (p = {p}, width {width})\n",
          "Same masks and inits as the long runs at weight decay 1, trained from scratch. \"Reached 0.95\" counts runs whose "
          "test accuracy was at or above 0.95 at some logged step; \"end\" is the median test accuracy at the last step.\n"]
    result = {}
    for wd in sorted({r["wd"] for r in rows}):
        s = per_fraction([r for r in rows if r["wd"] == wd])
        result[str(wd)] = dict(fractions={str(f): v for f, v in s.items()}, boundary=boundary(s))
        md.append(f"\n## Weight decay {wd}\n")
        md.append(f"| train fraction | runs | reached 0.95 | end (lowest – highest) | change over the last fifth | median step to 0.95 | steps run "
                  f"| weight decay 1: reached 0.95 | end | steps run |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for f, v in sorted(s.items(), reverse=True):
            near = min(base, key=lambda g: abs(g - f)) if base else None
            b = base[near] if near is not None and abs(near - f) < 5e-4 else None
            md.append(f"| {f} | {v['n']} | {v['grokked']} | {v['final']:.3f} ({v['lo']:.3f} – {v['hi']:.3f}) | {v['tail']:+.3f} "
                      f"| {'–' if v['t95'] is None else format(v['t95'], ',.0f')} | {v['steps']:,}{'' if v['complete'] else ' so far'} | "
                      + (f"{b['grokked']} of {b['n']} | {b['final']:.3f} | {b['steps']:,} |" if b else "– | – | – |"))
        bw, b1 = result[str(wd)]["boundary"], boundary(base) if base else None
        unfinished = "" if all(v["complete"] for v in s.values()) else " (runs not finished: this will move)"
        md.append(f"\nBoundary (median end test accuracy crosses 0.95): "
                  + ("not inside the fractions run" if bw is None else f"{bw:.4f}") + f" at weight decay {wd}{unfinished}; "
                  + ("not inside the fractions run" if b1 is None else f"{b1:.4f}") + " at weight decay 1 in the long runs.")
    result["wd1_boundary"] = boundary(base) if base else None
    result["wd1_fractions"] = {str(f): v for f, v in base.items()}
    json.dump(result, open(pathlib.Path(run_dir) / "wd_summary.json", "w"), indent=1)
    (pathlib.Path(run_dir) / "SUMMARY_wd.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
