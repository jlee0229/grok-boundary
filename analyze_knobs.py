"""Squared-error loss and initialization scale: do they move the boundary?

    python analyze_knobs.py runs/local_knobs_p31 runs/orcd_step5/scaling     -> SUMMARY_knobs.md, knobs_summary.json
    python analyze_knobs.py runs/orcd_step5/knobs runs/orcd_step5/long runs/orcd_step5/scaling
                                                                                and knobs_runs.json in the first folder

The first folder holds runs of scaling.py with one setting changed (--loss mse, or --init_scale x), named
p<p>_w<width>_f<frac>_mse / _init<x>, and possibly runs with nothing changed (a control: step 5's settings again,
on the machine that ran this folder). The folders after it hold the baseline, cross-entropy with PyTorch's default
initialization: step 5's runs (runs.json, written by analyze_scaling.py; up to 300,000 steps) or the long
runs (long_runs.json, written by analyze_long.py; millions of steps). With several baseline folders, each
fraction is taken from the first folder that has runs at it (so: the long runs where they exist).

Every "arm" (one changed setting) is compared with the baseline at the same train fractions and at the arm's own
step budget T (its --steps), because the baseline ran longer:
  reached 0.95 by T    runs whose test accuracy first reached 0.95 at or before step T
  test accuracy at T   median over runs (a batch that stopped early because every run had grokked keeps its
                       last value)
  median t95           median first step at 0.95, given only when more than half of the runs got there by T
  boundary at T        the fraction at which the median test accuracy at T crosses 0.95, by straight-line
                       interpolation between neighbouring fractions (as everywhere else in this repo)
The baseline is given twice: for the same masks and inits as the arm ("same seeds": the same training pairs and
the same starting weights before scaling), and for every run step 5 made at that fraction.
"Paired" compares each network with its same-seed baseline twin: the median of t95(arm) / t95(baseline) over the
pairs in which both reached 0.95 by T, and in how many of those pairs the arm was sooner.

The per-step logs (.npz) are not kept in the repo; knobs_runs.json is, and this script reads it when they are absent.
"""
import json
import pathlib
import sys

import numpy as np

from analyze_boundary import crossing

LEVEL = 0.95


def arm_name(loss, init_scale):
    """Label of an arm: which setting differs from step 5's."""
    parts = (["squared error"] if loss == "mse" else []) + ([f"init scale {init_scale:g}"] if init_scale != 1.0 else [])
    return ", ".join(parts) or "control (nothing changed)"


def load(run_dir):
    """One row per run of the first folder: the arm, fraction, mask, init, t95 and the test accuracy at the budget."""
    run_dir = pathlib.Path(run_dir)
    logs = [js for js in sorted(run_dir.glob("p*_w*_f*.json")) if js.with_suffix(".npz").exists()]
    if not logs:                                             # the logs are not in the repo: use the saved rows
        return json.load(open(run_dir / "knobs_runs.json"))
    rows = []
    for js in logs:
        meta, log = json.load(open(js)), np.load(js.with_suffix(".npz"))
        cfg, steps, test = meta["cfg"], log["step"], log["test_acc"]          # test: [logged steps, runs]
        for r, rep in enumerate(meta["replicas"]):
            rows.append(dict(arm=arm_name(cfg["loss"], cfg.get("init_scale", 1.0)), p=cfg["p"], width=cfg["width"],
                             frac=cfg["frac"], wd=rep["wd"], mask=rep["mask_seed"], init=rep["init_seed"],
                             t95=crossing(steps, test[:, r]), t_fit=crossing(steps, log["train_acc"][:, r], 0.99),
                             acc_at_T=float(test[-1, r]), budget=cfg["steps"], observed_to=int(steps[-1]),
                             complete=bool(meta["complete"]), seconds=meta["seconds"], device=meta["device_name"]))
    return rows


def baseline_rows(base_dirs, p, width, T):
    """The baseline runs at this p and width, in the same shape, with the test accuracy at step T.
    base_dirs: one folder or a list of them; a fraction is taken from the first folder that has runs at it.
    Both baseline tables keep each run's test accuracy at a list of fixed steps: runs.json under "acc_at",
    long_runs.json under "curve". If T is beyond a run's own budget there is no value at T: a run that had
    reached 0.95 keeps its last value (the same rule as for a batch that stopped early), any other run is
    left out, because its budget ended before T and nobody knows where it would be."""
    if isinstance(base_dirs, (str, pathlib.Path)):
        base_dirs = [base_dirs]
    rows, taken = [], set()                                  # taken: fractions an earlier folder already supplied
    for base_dir in map(pathlib.Path, base_dirs):
        name, key = ("long_runs.json", "curve") if (base_dir / "long_runs.json").exists() else ("runs.json", "acc_at")
        here = []
        for r in json.load(open(base_dir / name)):
            if (r["p"], r["width"]) != (p, width) or round(r["frac"], 4) in taken:
                continue
            acc = r[key].get(str(T))
            if acc is None and r["t95"] is not None:         # grokked within its own, shorter budget
                acc = r.get("final_test")
            if acc is not None:
                here.append(dict(arm="baseline", frac=r["frac"], mask=r["mask"], init=r["init"], t95=r["t95"], acc_at_T=acc))
        rows += here
        taken |= {round(r["frac"], 4) for r in here}
    return rows


def summarize(rows, T):
    """{fraction: summary at budget T} for one arm's rows."""
    out = {}
    for f in sorted({r["frac"] for r in rows}):
        g = [r for r in rows if r["frac"] == f]
        t = [r["t95"] for r in g if r["t95"] is not None and r["t95"] <= T]
        acc = [r["acc_at_T"] for r in g]
        out[f] = dict(n=len(g), reached=len(t), acc=float(np.median(acc)), lo=min(acc), hi=max(acc),
                      t95=float(np.median(t)) if len(t) > len(g) / 2 else None)   # median only if most runs got there
    return out


def boundary(summary):
    """Lowest fraction at which the median test accuracy at T crosses LEVEL (interpolated), or None."""
    fr = sorted(summary)
    return crossing(np.array(fr), np.array([summary[f]["acc"] for f in fr]), LEVEL) if fr else None


def paired(arm, base, T):
    """Networks with the same fraction, mask and init in both: (pairs where both reached 0.95 by T, median of
    t95(arm) / t95(baseline) over them, pairs where the arm was sooner)."""
    twin = {(r["frac"], r["mask"], r["init"]): r["t95"] for r in base}
    ratios = []
    for r in arm:
        b = twin.get((r["frac"], r["mask"], r["init"]))
        if b is not None and r["t95"] is not None and b <= T and r["t95"] <= T:
            ratios.append(r["t95"] / b)
    return len(ratios), (float(np.median(ratios)) if ratios else None), sum(x < 1 for x in ratios)


def fmt_t(x):
    return "–" if x is None else format(x, ",.0f")


def fmt_b(x):
    return "not inside the fractions run" if x is None else f"{x:.4f}"


def main(run_dir, *base_dirs):
    rows = load(run_dir)
    json.dump(rows, open(pathlib.Path(run_dir) / "knobs_runs.json", "w"))
    p, width = rows[0]["p"], rows[0]["width"]
    md = [f"# One setting changed: squared-error loss, initialization scale (p = {p}, width {width})\n",
          f"Baseline: the runs in {' and '.join(pathlib.Path(b).name + '/' for b in base_dirs)} (cross-entropy, default initialization) at the same "
          "fractions, read at the same step budget T. \"Same seeds\": the baseline networks with the same training "
          "pairs and starting weights.\n"]
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        mine = [r for r in rows if r["arm"] == arm]
        T = max(r["budget"] for r in mine)
        seeds = {(r["mask"], r["init"]) for r in mine}
        fracs = {r["frac"] for r in mine}
        base_all = [r for r in baseline_rows(base_dirs, p, width, T) if any(abs(r["frac"] - f) < 5e-5 for f in fracs)]
        base_same = [r for r in base_all if (r["mask"], r["init"]) in seeds]
        s, sb, sa = summarize(mine, T), summarize(base_same, T), summarize(base_all, T)
        unfinished = not all(r["complete"] for r in mine)
        md.append(f"\n## {arm[0].upper() + arm[1:]} (budget T = {T:,} steps{', runs not finished' if unfinished else ''})\n")
        md.append("| train fraction | runs | reached 0.95 by T | test accuracy at T (lowest – highest) | median t95 "
                  "| baseline, same seeds: reached | test accuracy at T | median t95 | baseline, all runs: reached "
                  "| paired: both reached | median t95 ratio | sooner |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        per_frac = {}
        for f, v in sorted(s.items(), reverse=True):
            b, a = sb.get(f), sa.get(f)
            n_pair, ratio, sooner = paired([r for r in mine if r["frac"] == f], base_same, T)
            per_frac[str(f)] = dict(v, base_same=b, base_all=a, pairs=n_pair, ratio=ratio, sooner=sooner)
            md.append(f"| {f} | {v['n']} | {v['reached']} | {v['acc']:.3f} ({v['lo']:.3f} – {v['hi']:.3f}) | {fmt_t(v['t95'])} | "
                      + (f"{b['reached']} of {b['n']} | {b['acc']:.3f} | {fmt_t(b['t95'])} | " if b else "– | – | – | ")
                      + (f"{a['reached']} of {a['n']} | " if a else "– | ")
                      + (f"{n_pair} | {ratio:.2f} | {sooner} |" if n_pair else "0 | – | – |"))
        shared = {f: v for f, v in s.items() if f in sb}                       # the baseline has no runs below its lowest fraction
        result[arm] = dict(T=T, fractions=per_frac, boundary=boundary(s), boundary_shared=boundary(shared),
                           baseline_same=boundary(sb), baseline_all=boundary(sa), complete=not unfinished)
        md.append(f"\nBoundary at T (median test accuracy crosses 0.95): {fmt_b(result[arm]['boundary'])} for this arm; "
                  f"baseline {fmt_b(result[arm]['baseline_same'])} with the same seeds, {fmt_b(result[arm]['baseline_all'])} "
                  f"with all runs.")
    json.dump(result, open(pathlib.Path(run_dir) / "knobs_summary.json", "w"), indent=1)
    (pathlib.Path(run_dir) / "SUMMARY_knobs.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
