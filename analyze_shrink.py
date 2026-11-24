"""Step 5 follow-up: what happens to a grokked network when its training set shrinks ("ungrokking")?

    python analyze_shrink.py runs/orcd_step5/shrink [runs/orcd_step5/long]    -> SUMMARY_shrink.md, shrink.png, shrink_runs.json, shrink_fits.json, shrink_by_p.json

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

Last section, with the long runs given: both boundaries per p side by side ("finding" = where from-scratch
runs end at 0.95 or 0.5, "keeping" = down to where cut networks stay there), the slopes against p, and how
well each of step 5's candidate scalings fits each one.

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
        grid = sorted(set(GRID) | {last - at})                 # the run's own last step too, so "the end" is its end
        index = {T: int(np.searchsorted(steps, at + T, side="right")) - 1 for T in grid if at + T <= last}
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


def crossing_fraction(med_by_f, level):
    """med_by_f: {fraction: median test accuracy}. The fraction at which the median crosses `level`, by linear
    interpolation between the lowest fraction at or above it (with all larger ones above too) and the next one down."""
    fracs = sorted(med_by_f)
    hi = None
    for f in reversed(fracs):
        if med_by_f[f] >= level:
            hi = f
        else:
            break
    if hi is None or hi == fracs[0]:
        return None
    lo = fracs[fracs.index(hi) - 1]
    return lo + (level - med_by_f[lo]) / (med_by_f[hi] - med_by_f[lo]) * (hi - lo), lo, hi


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


def across_p(cuts, long_dir):
    """Both boundaries side by side per p, and how each falls with p.

    cuts: this script's summary rows (one per p). The from-scratch boundary is read from analyze_long.py's
    long_fits.json at the longest budget it has for that p. Returns markdown lines and the rows as dicts."""
    from analyze_scaling import CANDIDATES, scaling_fit            # the candidate scalings step 5 scored
    fits = pathlib.Path(long_dir) / "long_fits.json" if long_dir else None
    LF = json.load(open(fits)) if fits and fits.exists() else {}
    cut_by_p = {c["p"]: c for c in cuts}
    table = []
    for key in sorted(LF, key=lambda k: LF[k]["p"]):
        R, c = LF[key], cut_by_p.get(LF[key]["p"])
        if c is not None and c["width"] != R["width"]:
            c = None
        last = lambda name: max(((int(T), b) for T, b in R[name].items() if b), default=(None, None))
        (T95, b95), (T50, b50) = last("boundary"), last("boundary_half")
        table.append(dict(p=R["p"], width=R["width"], budget=T95, find95=b95 and b95[0], find50=b50 and b50[0],
                          keep95=c and c["cross95"] and c["cross95"][0], keep50=c and c["cross50"] and c["cross50"][0],
                          after=c and c["after"], complete=c and c["complete"]))
    if not table:
        return [], []
    f4 = lambda x: "–" if x is None else f"{x:.4f}"
    md = ["## Both boundaries against p", "",
          "\"Finding\" = the fraction at which from-scratch runs end at the level (analyze_long.py, at the longest budget run at that p). "
          "\"Keeping\" = the fraction down to which networks that grokked on more data stay at the level after a cut (above). "
          "– = not run, or the level is not bracketed by two fractions.", "",
          "| p | width | from-scratch budget | finding, 0.95 | finding, 0.5 | steps after the cut | keeping, 0.95 | keeping, 0.5 | keeping / finding, 0.95 |",
          "|---" * 9 + "|"]
    for t in table:
        ratio = None if t["find95"] is None or t["keep95"] is None else t["keep95"] / t["find95"]
        md.append(f"| {t['p']} | {t['width']:,} | {'–' if t['budget'] is None else format(t['budget'], ',')} | {f4(t['find95'])} | {f4(t['find50'])} | "
                  f"{'–' if t['after'] is None else format(t['after'], ',') + ('' if t['complete'] else ' so far')} | {f4(t['keep95'])} | {f4(t['keep50'])} | "
                  f"{'–' if ratio is None else f'{ratio:.2f}'} |")
    names = [("find95", "finding, 0.95"), ("find50", "finding, 0.5"), ("keep95", "keeping, 0.95"), ("keep50", "keeping, 0.5")]
    md += ["", "Slope of ln fraction against ln p between neighbouring p, then over every p that has the measure, with each candidate "
           "scaling's rms miss in ln fraction at its best constant (0.03 is about 3%):", "",
           "| measure | p used | neighbour slopes | slope over all | " + " | ".join(f"{n}: rms" for n in CANDIDATES) + " | best |",
           "|---" * (len(CANDIDATES) + 5) + "|"]
    for k, name in names:
        pts = [(t["p"], t[k]) for t in table if t[k] is not None]
        if len(pts) < 2:
            continue
        ps, vs = np.array([q[0] for q in pts], float), np.array([q[1] for q in pts], float)
        nb = ", ".join(f"{np.log(vs[i + 1] / vs[i]) / np.log(ps[i + 1] / ps[i]):+.2f}" for i in range(len(pts) - 1))
        S = scaling_fit(ps, vs)
        best = min(S["cand"], key=lambda n: S["cand"][n][1])
        const = S["cand"][best][0]                                   # the best candidate's constant: fraction = const * g(p)
        many = len(pts) >= 3                                         # two points cannot tell the candidates apart
        md.append(f"| {name} | {', '.join(str(int(q)) for q in ps)} | {nb} | {S['slope']:+.2f} | " +
                  " | ".join(f"{S['cand'][n][1]:.3f}" if many else "–" for n in CANDIDATES) +
                  (f" | {best} (c = {const:.3g}) |" if many else " | – |"))
    md.append("")
    return md, table


def main(run_dir, long_dir=None):
    out = pathlib.Path(run_dir)
    rows = load(out)
    long_rows = json.load(open(pathlib.Path(long_dir) / "long_runs.json")) if long_dir else []
    md = ["# Step 5 follow-up: shrinking the training set under a grokked network", "",
          "Every run trains at the starting fraction until the cut, then on the first part of its training set only (the set its mask has "
          "at the target fraction). Test accuracy is on pairs never trained on. Medians over the copies of each target.", ""]
    keys = sorted({(r["p"], r["width"], r["from_frac"]) for r in rows})
    summary_rows = []                                # one entry per (p, width): where the cut copies end up
    fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 4.2), squeeze=False)
    for ax, key in zip(axes[0], keys):
        sub = [r for r in rows if (r["p"], r["width"], r["from_frac"]) == key]
        at, to = sub[0]["at"], sub[0]["observed_to"]
        base = [r for r in sub if r["target"] is None]
        targets = sorted({r["target"] for r in sub if r["target"] is not None}, reverse=True)
        masks, inits = {r["mask"] for r in sub}, {r["init"] for r in sub}
        shown = [T for T in AFTER if at + T <= to]
        end = max(int(T) for T in sub[0]["curve"])               # steps after the cut at the last logged step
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
            T = [t for t in sorted(int(k) for k in cs[0]["curve"]) if all(str(t) in r["curve"] for r in cs)]
            A = np.array([[r["curve"][str(t)] for t in T] for r in cs])
            ax.fill_between(T, A.min(0), A.max(0), color=c, alpha=0.18, lw=0)
            ax.plot(T, np.median(A, 0), color=c, lw=1.6, label=f"{f:.4f}")
        # Where the cut copies' median crosses 0.95 and 0.5 at the end. The starting fraction counts as a point (base runs).
        at_end = {f: float(np.median([r["curve"][str(end)] for r in sub if r["target"] == f])) for f in targets}
        at_end[key[2]] = float(np.median([r["curve"][str(end)] for r in base]))
        cross = {lv: crossing_fraction(at_end, lv) for lv in (LEVEL, 0.5)}
        md += ["", f"At +{end:,} steps the median of the cut copies crosses " + " and ".join(
            f"{lv} at fraction " + ("(not bracketed)" if c is None else f"{c[0]:.4f} (between {c[1]:.4f} and {c[2]:.4f})") for lv, c in cross.items()) + "."]
        summary_rows.append(dict(p=key[0], width=key[1], from_frac=key[2], at=at, after=end, complete=bool(sub[0]["complete"]), n_base=len(base),
                                 cross95=cross[LEVEL], cross50=cross[0.5], at_end={f"{f:.4f}": a for f, a in at_end.items()},
                                 n_above={f"{f:.4f}": sum(r["curve"][str(end)] >= LEVEL for r in sub if r["target"] == f) for f in targets}))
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
    md_p, by_p = across_p(summary_rows, long_dir)
    md += md_p
    (out / "SUMMARY_shrink.md").write_text("\n".join(md) + "\n")
    json.dump(rows, open(out / "shrink_runs.json", "w"))
    json.dump(summary_rows, open(out / "shrink_fits.json", "w"), indent=1)
    json.dump(by_p, open(out / "shrink_by_p.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
