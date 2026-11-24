"""Step 5 follow-up: where does the boundary end up after millions of steps?

    python analyze_long.py runs/orcd_step5/long runs/orcd_step5/scaling    -> SUMMARY_long.md, long.png, long_runs.json

Step 5 stopped at 300,000 steps (150,000 for p = 197 and 401). Just above the boundary, test accuracy was
still creeping up when the budget ran out, so the fitted critical fraction f_c could only be called a rough
lower end. Here the fractions nearest the boundary are trained 7-20 times longer (scaling.py with
--steps 1,000,000 to 3,000,000 --resume), with the same masks and inits as in step 5, so each long run is
the continuation of a step-5 run.

Questions:
  1. Do runs that had not grokked at step 5's budget grok later? When, compared with the time the delay law
     fitted in step 5 predicted for them? (Those predictions are in fits.json, written before these runs.)
  2. Where is the boundary (median test accuracy 0.95) at 1, 2 and 3 million steps?
  3. Does f_c move when the law is refitted with the slow runs included?
  4. Below the boundary, is test accuracy still rising at the end, or has it levelled off?

Input: p<p>_w<width>_f<frac>.{json,npz} from scaling.py in the first folder, and step 5's fits.json and
runs.json in the second. The per-step logs are not kept in the repo; long_runs.json is (one line per run,
with its test accuracy on a coarse grid of steps), and this script reads that when the logs are absent.
A batch that is still running is analyzed as far as it has got and marked "so far".
"""
import json
import pathlib
import re
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_boundary import crossing
from analyze_scaling import MIN_T, fit_delay_law

LEVEL = 0.95
# Steps at which each run's test accuracy is kept: about 12 per factor of 10, plus the round budgets.
BUDGETS = [150_000, 300_000, 500_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000]
GRID = sorted({int(round(x, -3)) for x in np.geomspace(1_000, 3_000_000, 43)} | set(BUDGETS))


# ---------- loading ----------

def load_long(run_dir):
    """One row per run, from the logs if they are there, else from long_runs.json."""
    run_dir = pathlib.Path(run_dir)
    logs = [js for js in sorted(run_dir.glob("p*_w*_f*.json")) if re.fullmatch(r"p\d+_w\d+_f[\d.]+", js.stem)]
    if not logs:
        return json.load(open(run_dir / "long_runs.json"))
    rows = []
    for js in logs:
        meta, L = json.load(open(js)), np.load(js.with_suffix(".npz"))
        cfg, steps = meta["cfg"], L["step"]
        done = bool(meta.get("complete"))
        # A batch that stopped early (every run grokked and held it for the patience) keeps its last
        # accuracy from then on, so a complete batch counts as observed to its full budget.
        observed_to = cfg["steps"] if done else int(steps[-1])
        at = {T: int(np.searchsorted(steps, T, side="right")) - 1 for T in GRID if T <= observed_to}
        for r, rep in enumerate(meta["replicas"]):
            acc = L["test_acc"][:, r]
            rows.append(dict(
                p=cfg["p"], width=cfg["width"], frac=cfg["frac"], mask=rep["mask_seed"], init=rep["init_seed"],
                t95=crossing(steps, acc), t50=crossing(steps, acc, 0.5), t_fit=crossing(steps, L["train_acc"][:, r], 0.99),
                final_test=float(acc[-1]), observed_to=observed_to, budget=cfg["steps"], complete=done,
                stopped_early_at=meta.get("stopped_early_at"), seconds=meta["seconds"], device=meta["device_name"],
                curve={str(T): round(float(acc[i]), 5) for T, i in at.items()}))
    return rows


def median_at(rows, T):
    """Median test accuracy over runs at step T, or None if these runs have not all got that far."""
    vals = [r["curve"].get(str(T)) for r in rows]
    return None if any(v is None for v in vals) else float(np.median(vals))


def n_grokked_by(rows, T):
    return sum(r["t95"] is not None and r["t95"] <= T for r in rows)


def fmt_t(x):
    return "–" if x is None or not np.isfinite(x) else f"{x:,.0f}"


def fmt_a(x):
    return "–" if x is None else f"{x:.3f}"


# ---------- per sweep ----------

def two_way(rows, T):
    """Split the between-run variance of test accuracy at step T into mask, init and the rest (their
    interaction plus anything else), as shares. rows: one fraction's runs, a full masks x inits grid."""
    masks, inits = sorted({r["mask"] for r in rows}), sorted({r["init"] for r in rows})
    A = np.full((len(masks), len(inits)), np.nan)
    for r in rows:
        A[masks.index(r["mask"]), inits.index(r["init"])] = r["curve"][str(T)]
    total = ((A - A.mean()) ** 2).sum()
    if np.isnan(A).any() or total < 1e-12:
        return None
    by_mask = len(inits) * ((A.mean(1) - A.mean()) ** 2).sum() / total
    by_init = len(masks) * ((A.mean(0) - A.mean()) ** 2).sum() / total
    return float(by_mask), float(by_init), float(1 - by_mask - by_init)


def boundary(known, T, level=LEVEL):
    """known: {fraction: median test accuracy at T, or None if unknown}. The boundary at T is between the
    smallest fraction `hi` at or above `level` (with every larger known fraction above it too) and the next
    fraction below it, by linear interpolation in the median accuracy. None if they do not bracket the level."""
    fracs = sorted(known)
    hi = None
    for f in reversed(fracs):
        if known[f] is not None and known[f] >= level:
            hi = f
        else:
            break
    if hi is None or hi == fracs[0]:
        return None
    lo = fracs[fracs.index(hi) - 1]
    if known[lo] is None:
        return None
    return lo + (level - known[lo]) / (known[hi] - known[lo]) * (hi - lo), lo, hi


def analyze_sweep(long_rows, step5_rows, fit):
    """Everything for one (p, width). long_rows: this sweep's long runs. step5_rows: step 5's runs of the
    same sweep (runs.json). fit: step 5's entry in fits.json (f_c, gamma, lnA, budget)."""
    fracs = sorted({r["frac"] for r in long_rows})
    by_f = {f: [r for r in long_rows if r["frac"] == f] for f in fracs}
    budget5 = fit["budget"]
    out = dict(p=long_rows[0]["p"], width=long_rows[0]["width"], fracs=fracs, budget5=budget5, per_frac={})
    for f in fracs:
        rows = by_f[f]
        to = min(r["observed_to"] for r in rows)
        t95 = sorted(np.inf if r["t95"] is None else r["t95"] for r in rows)
        law = float(np.exp(fit["lnA"] - fit["gamma"] * np.log(f - fit["fc"]))) if f > fit["fc"] else np.inf
        # how fast the median is still moving: change over the last third of what has been observed
        ends = [T for T in GRID if T <= to]
        early = max([T for T in ends if T <= to * 2 / 3], default=None)
        out["per_frac"][f] = dict(
            n=len(rows), observed_to=to, complete=all(r["complete"] for r in rows), budget=rows[0]["budget"],
            grok5=n_grokked_by(rows, budget5), grok1m=n_grokked_by(rows, 1_000_000) if to >= 1_000_000 else None,
            grok_end=n_grokked_by(rows, to), median_t95=float(np.median(t95)), t95_lo=float(t95[0]), t95_hi=float(t95[-1]),
            law=law, acc5=median_at(rows, budget5), acc1m=median_at(rows, 1_000_000),
            acc_end=float(np.median([r["curve"][str(ends[-1])] for r in rows])) if ends else None, end_step=ends[-1] if ends else None,
            rise=None if early is None else float(np.median([r["curve"][str(ends[-1])] for r in rows]) - median_at(rows, early)),
            rise_from=early, acc_at=[median_at(rows, T) for T in BUDGETS], n_above_end=sum(r["curve"][str(ends[-1])] >= LEVEL for r in rows) if ends else None,
            stopped=rows[0]["stopped_early_at"], gpu_hours=rows[0]["seconds"] / 3600)
        if ends:                                    # the spread between runs at the end, and whether single runs still move
            last = np.array([r["curve"][str(ends[-1])] for r in rows])
            out["per_frac"][f].update(
                acc_lo=float(last.min()), acc_hi=float(last.max()), acc_sd=float(last.std()), split=two_way(rows, ends[-1]),
                max_run_change=None if early is None else float(np.abs(last - np.array([r["curve"][str(early)] for r in rows])).max()))

    # Boundary at budget T. Known at T: the long-run fractions (if observed that far), and step-5 fractions
    # above them in which every run had grokked (taken to stay above 0.95).
    s5_fracs = sorted({r["frac"] for r in step5_rows})
    s5_grokked = {f: float(np.median([r["final_test"] for r in step5_rows if r["frac"] == f])) for f in s5_fracs
                  if all(r["t95"] is not None for r in step5_rows if r["frac"] == f) and f > fracs[-1]}
    out["boundary"], out["boundary_half"] = {}, {}
    for T in BUDGETS:
        known = {f: median_at(by_f[f], T) for f in fracs}
        known.update({f: (a if T >= budget5 else None) for f, a in s5_grokked.items()})
        out["boundary"][T] = boundary(known, T)
        out["boundary_half"][T] = boundary(known, T, 0.5)       # the same with "test accuracy 0.5" as the line

    # Refit the delay law with the long runs in: step 5's runs, with the long runs replacing the step-5 runs
    # at the same fraction, over every fraction where all runs have now grokked.
    rows = [r for r in step5_rows if r["frac"] not in fracs] + [r for r in long_rows if r["observed_to"] >= r["budget"]]
    all_f = sorted({r["frac"] for r in rows})
    med = {f: np.median([np.inf if r["t95"] is None else r["t95"] for r in rows if r["frac"] == f]) for f in all_f}
    fit_fracs = [f for f in all_f if all(r["t95"] is not None for r in rows if r["frac"] == f) and med[f] >= MIN_T]
    out["refit_fracs"], out["new_fit_fracs"] = fit_fracs, [f for f in fit_fracs if f not in fit["fit_fracs"]]
    if out["new_fit_fracs"]:
        sub = [r for r in rows if r["frac"] in fit_fracs]
        fc, gamma, lnA, rms = fit_delay_law(np.array([r["frac"] for r in sub]), np.log([r["t95"] for r in sub]))
        out["refit"] = dict(fc=fc, gamma=gamma, lnA=lnA, rms=rms)
    return out


# ---------- output ----------

def tables(res, fits, md):
    for key in sorted(res):
        R, fit = res[key], fits[f"p{key[0]}_w{key[1]}"]
        md += [f"## p = {R['p']}, width {R['width']:,}", "",
               f"Step 5: budget {R['budget5']:,} steps, fitted f_c = {fit['fc']:.4f} ({fit['fc_ci'][0]:.4f}–{fit['fc_ci'][1]:.4f}), "
               f"γ = {fit['gamma']:.2f}; boundary at its budget {fit['f50_interp'][str(R['budget5'])]:.4f}.", "",
               f"| fraction | runs | trained to | grokked by {R['budget5']:,} | by 1M | by the end | median t95 (fastest–slowest) | "
               f"step-5 law's t95 | median test acc at {R['budget5']:,} | at 1M | at the end | runs ≥ 0.95 at the end | "
               "change over the last third |", "|---" * 13 + "|"]
        for f in R["fracs"]:
            q = R["per_frac"][f]
            span = "–" if not np.isfinite(q["t95_lo"]) else f"{fmt_t(q['median_t95'])} ({fmt_t(q['t95_lo'])}–{fmt_t(q['t95_hi']) if np.isfinite(q['t95_hi']) else 'not yet'})"
            if np.isfinite(q["t95_lo"]) and not np.isfinite(q["median_t95"]):
                span = f"not yet ({fmt_t(q['t95_lo'])}–not yet)"
            to = f"{q['stopped']:,} (stopped: all grokked)" if q["stopped"] else f"{q['observed_to']:,}{'' if q['complete'] else ' so far'}"
            md.append(f"| {f:.4f} | {q['n']} | {to} | {q['grok5']}/{q['n']} | "
                      f"{'–' if q['grok1m'] is None else str(q['grok1m']) + '/' + str(q['n'])} | {q['grok_end']}/{q['n']} | {span} | "
                      f"{'never' if not np.isfinite(q['law']) else fmt_t(q['law'])} | {fmt_a(q['acc5'])} | {fmt_a(q['acc1m'])} | "
                      f"{fmt_a(q['acc_end'])} | {q['n_above_end']}/{q['n']} | "
                      f"{'–' if q['rise'] is None else f'{q['rise']:+.3f} since step {q['rise_from']:,}'} |")
        # The same medians at every budget: whether accuracy below the boundary is still climbing or has levelled off.
        md += ["", "Median test accuracy at each budget (– = not trained that far yet; a batch that stopped early keeps its last value):", "",
               "| fraction | " + " | ".join(f"{T:,}" for T in BUDGETS) + " |", "|---" * (len(BUDGETS) + 1) + "|"]
        for f in R["fracs"]:
            md.append(f"| {f:.4f} | " + " | ".join(fmt_a(a) for a in R["per_frac"][f]["acc_at"]) + " |")
        md += ["", "Spread between runs at the end, split into mask, init and the rest (two-way, over the masks x inits grid), and the largest "
               "change in any single run's test accuracy over the last third of training:", "",
               "| fraction | lowest | median | highest | sd | from the mask | from the init | rest | largest single-run change over the last third |",
               "|---" * 9 + "|"]
        for f in R["fracs"]:
            q = R["per_frac"][f]
            if q.get("acc_sd") is None:
                continue
            sp = "– | – | –" if q["split"] is None else " | ".join(f"{100 * x:.0f}%" for x in q["split"])
            md.append(f"| {f:.4f} | {q['acc_lo']:.3f} | {fmt_a(q['acc_end'])} | {q['acc_hi']:.3f} | {q['acc_sd']:.3f} | {sp} | "
                      f"{'–' if q['max_run_change'] is None else f'{q['max_run_change']:.4f}'} |")
        md += ["", "Boundary: the fraction at which the median test accuracy reaches 0.95, interpolated between two neighbouring fractions; "
               "and the same for a line at 0.5:", "",
               "| budget | boundary (0.95) | between | boundary (0.5) | between |", "|---|---|---|---|---|"]
        cell = lambda b: "– | –" if b is None else f"{b[0]:.4f} | {b[1]:.4f} and {b[2]:.4f}"
        for T, b in R["boundary"].items():
            h = R["boundary_half"][T]
            if b is not None or h is not None:
                md.append(f"| {T:,} | {cell(b)} | {cell(h)} |")
        if "refit" in R:
            md += ["", f"Delay law refitted with the long runs (fractions added to the fit: {', '.join(f'{f:.4f}' for f in R['new_fit_fracs'])}): "
                   f"f_c = {R['refit']['fc']:.4f}, γ = {R['refit']['gamma']:.2f} (rms {R['refit']['rms']:.3f} in ln t95). "
                   f"Step 5: f_c = {fit['fc']:.4f}, γ = {fit['gamma']:.2f}; slow half only: f_c = {fit.get('fc_slow', float('nan')):.4f}."]
        md.append("")


def figure(rows, res, out):
    keys = sorted(res)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 3.8), squeeze=False)
    for ax, key in zip(axes[0], keys):
        R = res[key]
        colors = plt.cm.viridis(np.linspace(0.0, 0.9, len(R["fracs"])))
        for f, c in zip(R["fracs"], colors):
            sub = [r for r in rows if (r["p"], r["width"], r["frac"]) == (*key, f)]
            T = [t for t in GRID if all(str(t) in r["curve"] for r in sub)]
            A = np.array([[r["curve"][str(t)] for t in T] for r in sub])
            ax.fill_between(T, A.min(0), A.max(0), color=c, alpha=0.2, lw=0)
            ax.plot(T, np.median(A, 0), color=c, lw=1.6, label=f"{f:.4f}")
        ax.axhline(LEVEL, color="0.5", lw=0.8, ls=":")
        ax.axvline(R["budget5"], color="0.5", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(3_000, 3_300_000)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("step")
        ax.set_title(f"p = {key[0]}, width {key[1]:,}", fontsize=10)
        ax.legend(title="train fraction", fontsize=7, title_fontsize=7, loc="upper left")
    axes[0][0].set_ylabel("test accuracy (median; band = all runs)")
    fig.suptitle("Long runs: dashed line = step 5's budget, dotted = 0.95", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "long.png", dpi=130)
    plt.close(fig)


def main(run_dir, step5_dir):
    out, step5_dir = pathlib.Path(run_dir), pathlib.Path(step5_dir)
    rows = load_long(out)
    fits = json.load(open(step5_dir / "fits.json"))["per_p"]
    step5 = json.load(open(step5_dir / "runs.json"))
    res = {}
    for key in sorted({(r["p"], r["width"]) for r in rows}):
        res[key] = analyze_sweep([r for r in rows if (r["p"], r["width"]) == key],
                                 [r for r in step5 if (r["p"], r["width"]) == key], fits[f"p{key[0]}_w{key[1]}"])
    n_batches = len({(r["p"], r["width"], r["frac"]) for r in rows})
    hours = sum({(r["p"], r["width"], r["frac"]): r["seconds"] for r in rows}.values()) / 3600
    md = ["# Step 5 follow-up: the boundary after millions of steps", "",
          f"{len(rows)} runs in {n_batches} batches, {hours:.1f} hours of batch run time (several batches share one GPU, so fewer GPU-hours). Same masks and inits as step 5, trained 7–20 times longer. "
          "\"Grokked\" = test accuracy reached 0.95 at some logged step (logs every 500 steps). A batch stops 20,000 steps after its "
          "last run grokked. \"Step-5 law's t95\" is the grokking time predicted by the delay law fitted in step 5, before these runs.", ""]
    tables(res, fits, md)
    (out / "SUMMARY_long.md").write_text("\n".join(md) + "\n")
    figure(rows, res, out)
    json.dump(rows, open(out / "long_runs.json", "w"))
    json.dump({f"p{k[0]}_w{k[1]}": {a: (b if a != "boundary" else {str(T): v for T, v in b.items()}) for a, b in R.items() if a != "per_frac"}
               | {"per_frac": {str(f): q for f, q in R["per_frac"].items()}} for k, R in res.items()},
              open(out / "long_fits.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
