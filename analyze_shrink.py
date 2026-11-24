"""Step 5 follow-up: what happens to a grokked network when its training set shrinks ("ungrokking")?

    python analyze_shrink.py runs/orcd_step5/shrink [runs/orcd_step5/long]    -> SUMMARY_shrink.md, shrink.png, shrink_runs.json

Input: one batch per (p, width) from shrink.py. Every (mask, init) has a base run that keeps its training
set, and one copy per target fraction whose training set is cut to that fraction at step `shrink_at`.
With the long runs given as second folder, each target fraction is set beside the runs that trained at
that fraction from the start (same masks and inits, so the comparison is run for run).

Reported per target fraction, as medians over the copies:
  test accuracy just before the cut and at set times after it;
  how many copies are still at or above 0.95 at the end;
  the from-scratch runs' test accuracy at the same fraction after the same total number of steps.
If the two columns agree, where training ends up depends on the data and not on where it started; if the
cut copies stay high where from-scratch runs stay low, a grokked network keeps what a fresh one cannot find.

The per-step logs are not kept in the repo; shrink_runs.json (one line per copy, with its test accuracy
on a coarse grid of steps after the cut) is, and this script reads it when the logs are absent.
"""
import json
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVEL = 0.95
AFTER = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 500_000, 1_000_000]     # steps after the cut, for the table
GRID = sorted({int(round(x, -3)) for x in np.geomspace(1_000, 1_000_000, 37)} | set(AFTER))


def load(run_dir):
    """One row per run (base runs have target None), from the logs if present, else from shrink_runs.json."""
    run_dir = pathlib.Path(run_dir)
    logs = sorted(run_dir.glob("p*_w*_from*.json"))
    if not logs:
        return json.load(open(run_dir / "shrink_runs.json"))
    rows = []
    for js in logs:
        meta, L = json.load(open(js)), np.load(js.with_suffix(".npz"))
        cfg, steps = meta["cfg"], L["step"]
        at, last = cfg["shrink_at"], int(steps[-1])
        index = {T: int(np.searchsorted(steps, at + T, side="right")) - 1 for T in GRID if at + T <= last}
        i_cut = int(np.searchsorted(steps, at, side="right")) - 1
        worst = max((c["max_abs_diff_before"] for c in meta["fork_check"]), default=None)
        for r, rep in enumerate(meta["replicas"]):
            acc = L["test_acc"][:, r]
            rows.append(dict(p=cfg["p"], width=cfg["width"], from_frac=cfg["frac"], at=at, target=rep.get("shrink_to"),
                             mask=rep["mask_seed"], init=rep["init_seed"], before=float(acc[i_cut]), observed_to=last,
                             complete=bool(meta.get("complete")), final=float(acc[-1]), fork_check_worst=worst,
                             # training accuracy counts the pairs taken away too, so after the cut it mixes kept and removed pairs
                             train_acc_final=float(L["train_acc"][-1, r]), seconds=meta["seconds"],
                             curve={str(T): round(float(acc[i]), 5) for T, i in index.items()}))
    return rows


def med(rows, T):
    vals = [r["curve"].get(str(T)) for r in rows]
    return None if not vals or any(v is None for v in vals) else float(np.median(vals))


def fmt(x):
    return "–" if x is None else f"{x:.3f}"


def scratch_at(long_rows, key, f, masks, inits, total_steps):
    """Median test accuracy of the from-scratch runs at fraction f (same masks and inits) after total_steps."""
    sub = [r for r in long_rows if (r["p"], r["width"]) == key and abs(r["frac"] - f) < 1e-9 and r["mask"] in masks and r["init"] in inits]
    if not sub:
        return None, 0
    usable = [T for T in map(int, sub[0]["curve"]) if T <= total_steps and all(str(T) in r["curve"] for r in sub)]
    if not usable:
        return None, 0
    T = max(usable)
    return (float(np.median([r["curve"][str(T)] for r in sub])), T), len(sub)


def main(run_dir, long_dir=None):
    out = pathlib.Path(run_dir)
    rows = load(out)
    long_rows = json.load(open(pathlib.Path(long_dir) / "long_runs.json")) if long_dir else []
    md = ["# Step 5 follow-up: shrinking the training set under a grokked network", "",
          "Every run trains at the starting fraction until the cut, then on the first part of its training set only (the set its mask has "
          "at the target fraction). Test accuracy is on pairs never trained on. Medians over the copies of each target.", ""]
    keys = sorted({(r["p"], r["width"], r["from_frac"]) for r in rows})
    fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 4.2), squeeze=False)
    for ax, key in zip(axes[0], keys):
        sub = [r for r in rows if (r["p"], r["width"], r["from_frac"]) == key]
        at, to = sub[0]["at"], sub[0]["observed_to"]
        base = [r for r in sub if r["target"] is None]
        targets = sorted({r["target"] for r in sub if r["target"] is not None}, reverse=True)
        masks, inits = {r["mask"] for r in sub}, {r["init"] for r in sub}
        shown = [T for T in AFTER if at + T <= to]
        end = max(T for T in GRID if at + T <= to)
        md += [f"## p = {key[0]}, width {key[1]:,}: grokked at fraction {key[2]:.4f}, cut at step {at:,}", "",
               f"{len(base)} (mask, init) pairs; trained to step {to:,}{'' if sub[0]['complete'] else ' so far'} "
               f"({to - at:,} steps after the cut). Largest weight difference between a copy and its base run just before the cut: "
               f"{sub[0]['fork_check_worst']}. Base runs (never cut): test accuracy {np.median([r['before'] for r in base]):.3f} at the cut, "
               f"{np.median([r['final'] for r in base]):.3f} at the end.", "",
               "| fraction after the cut | copies | test acc before the cut | " + " | ".join(f"+{T:,}" for T in shown) +
               f" | copies ≥ 0.95 at +{end:,} | from scratch at this fraction, same total steps | (step) |", "|---" * (len(shown) + 6) + "|"]
        colors = plt.cm.viridis(np.linspace(0.0, 0.92, len(targets)))
        for f, c in zip(targets, colors):
            cs = [r for r in sub if r["target"] == f]
            scratch, n_s = scratch_at(long_rows, key[:2], f, masks, inits, to)
            md.append(f"| {f:.4f} | {len(cs)} | {np.median([r['before'] for r in cs]):.3f} | " + " | ".join(fmt(med(cs, T)) for T in shown) +
                      f" | {sum(r['curve'][str(end)] >= LEVEL for r in cs)}/{len(cs)} | "
                      f"{'–' if scratch is None else f'{scratch[0]:.3f} ({n_s} runs)'} | {'–' if scratch is None else f'{scratch[1]:,}'} |")
            T = [t for t in GRID if all(str(t) in r["curve"] for r in cs)]
            A = np.array([[r["curve"][str(t)] for t in T] for r in cs])
            ax.fill_between(T, A.min(0), A.max(0), color=c, alpha=0.18, lw=0)
            ax.plot(T, np.median(A, 0), color=c, lw=1.6, label=f"{f:.4f}")
        ax.axhline(LEVEL, color="0.5", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("steps after the cut")
        ax.set_ylabel("test accuracy (median; band = all copies)")
        ax.set_title(f"p = {key[0]}, width {key[1]:,}: grokked at {key[2]:.4f}, then cut to", fontsize=10)
        ax.legend(title="train fraction", fontsize=7, title_fontsize=7, ncol=2, loc="lower left")
        md.append("")
    fig.tight_layout()
    fig.savefig(out / "shrink.png", dpi=130)
    plt.close(fig)
    (out / "SUMMARY_shrink.md").write_text("\n".join(md) + "\n")
    json.dump(rows, open(out / "shrink_runs.json", "w"))
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
