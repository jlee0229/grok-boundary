"""Summarize step 2: P(grok by T) against train fraction, where it crosses 1/2, and how much of the
spread between runs belongs to the mask (train split) versus the init.

  python analyze_boundary.py runs/boundary     -> SUMMARY.md, replicas.json and figures in that folder

Definitions (time in optimizer steps; logs every 100 steps):
  t95   step at which test accuracy first reaches 0.95, linearly interpolated between the two logs
        around the crossing (logs are 100 steps apart, and seed-to-seed differences at large fractions
        are only a few hundred steps). None = not reached by the end of the run.
  grokked by T   t95 <= T. Runs not grokked by the budget are right-censored, not "never groks".
  f_q(T)   the smallest train fraction at which the share grokked by T reaches q, interpolated
           linearly in log(fraction) between neighbouring fractions. f_50 is the boundary.

Uncertainty: masks and inits are crossed, so runs sharing a mask (or an init) are not independent.
Confidence intervals therefore come from a crossed bootstrap: resample the 8 masks and the 8 inits
with replacement and keep every (mask, init) combination of the resampled sets.

When every fraction is all-or-none (0% or 100% grokked by T), f_50 is not resolved by the grid and
the report gives the bracket (largest fraction with none grokked, smallest with all grokked) instead.

Delay law: ln t95 = ln A - gamma ln(f - f_c), fit to every run at the fractions where all runs grokked
(f_c by grid search, A and gamma by least squares). It predicts the boundary at any budget T as
f_50(T) = f_c + (A / T)^(1/gamma). Intervals come from the same crossed bootstrap; they cover
run-to-run noise, not the choice of this functional form, and f_c is an extrapolation below the
smallest fraction that grokked.

Persistence: with nested masks, is a (mask, init) pair that is slow at one fraction also slow at the
next? Spearman correlations of t95 across fractions, for pairs, and for the init and mask averages.

Mask versus init: at each fraction where every run grokked, log10(t95) on the 8 x 8 grid is split
two-way (row = mask, column = init) into a mask part, an init part and a remainder (interaction plus
numerical noise, which this design cannot separate; step 3 can). Variance components follow the
standard random-effects formulas, e.g. var_mask = (MS_mask - MS_rest) / n_inits. The p-values
permute the 64 values across cells. Where only some runs grokked, the same question is asked of the
0/1 outcome: do some masks (or inits) grok much more often than others?
"""
import json
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(0)
BUDGETS = [10_000, 25_000, 50_000, 100_000]


# ---------- per-replica events ----------

def crossing(step, acc, level=0.95):
    """First step where acc reaches `level`, interpolated between logs; None if never."""
    idx = np.flatnonzero(acc >= level)
    if not len(idx):
        return None
    i = int(idx[0])
    if i == 0:
        return float(step[0])
    s0, s1, a0, a1 = step[i - 1], step[i], acc[i - 1], acc[i]
    return float(s0 + (level - a0) / (a1 - a0) * (s1 - s0))


def load(run_dir):
    """One row per replica, plus the per-job metadata and test-accuracy curves."""
    rows, jobs, curves = [], [], {}
    for js in sorted(pathlib.Path(run_dir).glob("f*.json")):
        meta = json.load(open(js))
        L = np.load(js.with_suffix(".npz"))
        step, frac, budget = L["step"], meta["cfg"]["frac"], meta["cfg"]["steps"]
        # where a censored run's observation ends: the budget if the job finished (or stopped early
        # because everything had grokked), else the last step that was logged before a crash
        observed_to = budget if meta.get("complete") else int(step[-1])
        jobs.append(dict(frac=frac, budget=budget, complete=meta.get("complete"), seconds=meta["seconds"],
                         stopped_early_at=meta.get("stopped_early_at"), n=len(meta["replicas"]),
                         device=f"{meta['device']} {meta['device_name']}", last_step=int(step[-1])))
        curves[frac] = (step, L["test_acc"])
        for r, rep in enumerate(meta["replicas"]):
            te, tr = L["test_acc"][:, r], L["train_acc"][:, r]
            t_first_logged = np.flatnonzero(te >= 0.95)
            rows.append(dict(frac=frac, mask=rep["mask_seed"], init=rep["init_seed"],
                             t95=crossing(step, te), t95_logged=int(step[t_first_logged[0]]) if len(t_first_logged) else None,
                             t_fit=crossing(step, tr, 0.99), final_test=float(te[-1]), max_test=float(te.max()),
                             observed_to=observed_to))
    return rows, sorted(jobs, key=lambda j: j["frac"]), curves


def outcome_grid(rows, frac, T):
    """grokked-by-T as an [n_masks, n_inits] array (NaN where a crash leaves it unknown)."""
    sub = [r for r in rows if r["frac"] == frac]
    masks, inits = sorted({r["mask"] for r in sub}), sorted({r["init"] for r in sub})
    G = np.full((len(masks), len(inits)), np.nan)
    for r in sub:
        if r["t95"] is not None and r["t95"] <= T:
            v = 1.0
        elif r["observed_to"] >= T:
            v = 0.0
        else:
            v = np.nan
        G[masks.index(r["mask"]), inits.index(r["init"])] = v
    return G


def time_grid(rows, frac):
    sub = [r for r in rows if r["frac"] == frac]
    masks, inits = sorted({r["mask"] for r in sub}), sorted({r["init"] for r in sub})
    Y = np.full((len(masks), len(inits)), np.nan)
    for r in sub:
        if r["t95"] is not None:
            Y[masks.index(r["mask"]), inits.index(r["init"])] = np.log10(max(r["t95"], 1.0))
    return Y, masks, inits


# ---------- boundary ----------

def frac_at(fracs, shares, q):
    """Smallest fraction where the share grokked reaches q, interpolated in log(fraction).
    Returns a float, or the strings '<min' / '>max' when q is reached at the first fraction / never."""
    if np.isnan(shares).any():
        return None
    if shares[0] >= q:
        return "<min"
    for j in range(1, len(fracs)):
        if shares[j] >= q:
            x0, x1 = np.log(fracs[j - 1]), np.log(fracs[j])
            w = (q - shares[j - 1]) / (shares[j] - shares[j - 1])
            return float(np.exp(x0 + w * (x1 - x0)))
    return ">max"


def boundary_table(rows, fracs, budgets):
    """f_10, f_50, f_90 for each budget, with crossed-bootstrap 95% intervals for f_50."""
    out = []
    grids = {T: np.stack([outcome_grid(rows, f, T) for f in fracs]) for T in budgets}   # [F, M, I]
    for T in budgets:
        G = grids[T]
        shares = np.nanmean(G, axis=(1, 2)) if not np.isnan(G).all(axis=(1, 2)).any() else np.full(len(fracs), np.nan)
        est = {q: frac_at(fracs, shares, q) for q in (0.1, 0.5, 0.9)}
        boot = []
        M, I = G.shape[1], G.shape[2]
        for _ in range(1000):
            mi, ii = RNG.integers(0, M, M), RNG.integers(0, I, I)
            s = np.nanmean(G[:, mi][:, :, ii], axis=(1, 2))
            boot.append(frac_at(fracs, s, 0.5))
        num = [b for b in boot if isinstance(b, float)]
        ci = (np.percentile(num, 2.5), np.percentile(num, 97.5)) if len(num) >= 950 else None
        none = [f for f, sh in zip(fracs, shares) if sh == 0]
        allg = [f for f, sh in zip(fracs, shares) if sh == 1]
        sharp = not np.isnan(shares).any() and all(sh in (0.0, 1.0) for sh in shares)
        bracket = (max(none) if none else None, min(allg) if allg else None) if sharp else None
        out.append(dict(T=T, shares=shares, f10=est[0.1], f50=est[0.5], f90=est[0.9], f50_ci=ci,
                        boot_outside=1 - len(num) / len(boot), bracket=bracket))
    return out


# ---------- delay law ----------

FC_GRID = np.arange(0.0, 1.0, 0.0005)


def fit_delay_law(f, lt):
    """Least-squares fit of lt = a - gamma * ln(f - f_c) over a grid of f_c (vectorized).
    Returns (f_c, gamma, a, rms)."""
    grid = FC_GRID[FC_GRID < f.min() - 1e-6]
    X = np.log(f[None, :] - grid[:, None])                       # [G, n]
    xm, ym = X.mean(1, keepdims=True), lt.mean()
    slope = ((X - xm) * (lt - ym)).sum(1) / ((X - xm) ** 2).sum(1)
    resid = lt[None, :] - ym - slope[:, None] * (X - xm)
    sse = (resid ** 2).sum(1)
    g = int(np.argmin(sse))
    return float(grid[g]), float(-slope[g]), float(ym - slope[g] * xm[g, 0]), float(np.sqrt(sse[g] / len(lt)))


def delay_law(rows, fracs, budgets):
    full = [f for f in fracs if all(r["t95"] is not None for r in rows if r["frac"] == f)]
    if len(full) < 3:
        return None
    sub = [r for r in rows if r["frac"] in full]
    f, lt = np.array([r["frac"] for r in sub]), np.log([r["t95"] for r in sub])
    fc, gamma, a, rms = fit_delay_law(f, lt)
    predict_T = sorted(set(budgets) | {1_000_000})
    f50 = lambda fc, g, a, T: fc + np.exp((a - np.log(T)) / g)
    masks, inits = sorted({r["mask"] for r in sub}), sorted({r["init"] for r in sub})
    by = {(r["frac"], r["mask"], r["init"]): np.log(r["t95"]) for r in sub}
    boot = []
    for _ in range(300):
        ms, iis = RNG.choice(masks, len(masks)), RNG.choice(inits, len(inits))
        bf = np.array([fr for fr in full for m in ms for i in iis])
        bl = np.array([by[(fr, m, i)] for fr in full for m in ms for i in iis])
        bfc, bg, ba, _ = fit_delay_law(bf, bl)
        boot.append((bfc, bg) + tuple(f50(bfc, bg, ba, T) for T in predict_T))
    boot = np.array(boot)
    lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
    return dict(fracs=full, fc=fc, gamma=gamma, a=a, rms=rms, fc_ci=(lo[0], hi[0]), gamma_ci=(lo[1], hi[1]),
                pred={T: (f50(fc, gamma, a, T), lo[2 + j], hi[2 + j]) for j, T in enumerate(predict_T)},
                fitted={fr: float(np.exp(a - gamma * np.log(fr - fc))) for fr in full})


# ---------- persistence across nested fractions ----------

def persistence(rows, fracs):
    full = [f for f in fracs if all(r["t95"] is not None for r in rows if r["frac"] == f)]
    if len(full) < 2:
        return None
    masks, inits = sorted({r["mask"] for r in rows}), sorted({r["init"] for r in rows})
    by = {(r["frac"], r["mask"], r["init"]): np.log(r["t95"]) for r in rows if r["frac"] in full}
    Y = np.array([[[by[(f, m, i)] for i in inits] for m in masks] for f in full])     # [F, M, I]
    rank = lambda v: np.argsort(np.argsort(v))
    pair = np.corrcoef([rank(y.ravel()) for y in Y])
    init_eff = Y.mean(1) - Y.mean((1, 2))[:, None]
    mask_eff = Y.mean(2) - Y.mean((1, 2))[:, None]
    off = lambda C: C[np.triu_indices(len(C), 1)]
    return dict(fracs=full, pair=pair, init=np.corrcoef(init_eff), mask=np.corrcoef(mask_eff),
                pair_mean=float(off(pair).mean()), init_mean=float(off(np.corrcoef(init_eff)).mean()),
                mask_mean=float(off(np.corrcoef(mask_eff)).mean()), init_eff=init_eff, inits=inits)


# ---------- mask versus init ----------

def two_way(Y):
    """Two-way split of an [M, I] table without replication. Returns sums of squares, variance
    components and F statistics for the mask (row) and init (column) effects."""
    M, I = Y.shape
    grand = Y.mean()
    row, col = Y.mean(1) - grand, Y.mean(0) - grand
    rest = Y - grand - row[:, None] - col[None, :]
    ss = dict(mask=I * (row ** 2).sum(), init=M * (col ** 2).sum(), rest=(rest ** 2).sum())
    ms = dict(mask=ss["mask"] / (M - 1), init=ss["init"] / (I - 1), rest=ss["rest"] / ((M - 1) * (I - 1)))
    var = dict(mask=max((ms["mask"] - ms["rest"]) / I, 0.0), init=max((ms["init"] - ms["rest"]) / M, 0.0),
               rest=ms["rest"])
    F = dict(mask=ms["mask"] / ms["rest"], init=ms["init"] / ms["rest"])
    return ss, var, F, row, col


def permutation_p(Y, stat, n=2000):
    """P(stat of a random reshuffle of Y's cells >= stat of Y)."""
    obs, flat, hits = stat(Y), Y.ravel().copy(), 0
    for _ in range(n):
        RNG.shuffle(flat)
        hits += stat(flat.reshape(Y.shape)) >= obs
    return (hits + 1) / (n + 1)


def mask_vs_init(rows, fracs, budget):
    lines = []
    for f in fracs:
        Y, masks, inits = time_grid(rows, f)
        G = outcome_grid(rows, f, budget)
        if np.isnan(G).any():
            lines.append(f"| {f:.3f} | run incomplete | | | | |")
            continue
        if not np.isnan(Y).any():                                  # every run grokked: use log10 t95
            ss, var, F, row, col = two_way(Y)
            tot = sum(var.values())
            p_m = permutation_p(Y, lambda y: two_way(y)[2]["mask"])
            p_i = permutation_p(Y, lambda y: two_way(y)[2]["init"])
            slow_m, slow_i = masks[int(np.argmax(row))], inits[int(np.argmax(col))]
            lines.append(f"| {f:.3f} | all grokked: log10 t95 | {var['mask'] / tot:.0%} (p={p_m:.3f}) | "
                         f"{var['init'] / tot:.0%} (p={p_i:.3f}) | {var['rest'] / tot:.0%} | "
                         f"slowest mask {slow_m} (+{10 ** row.max() - 1:.0%}), slowest init {slow_i} (+{10 ** col.max() - 1:.0%}) |")
        elif 0 < np.nanmean(G) < 1:                                # partly grokked: 0/1 outcome
            p_m = permutation_p(G, lambda g: g.sum(1).var())
            p_i = permutation_p(G, lambda g: g.sum(0).var())
            lines.append(f"| {f:.3f} | {int(G.sum())}/{G.size} grokked: 0/1 outcome | grokked per mask "
                         f"{G.sum(1).astype(int).tolist()} (p={p_m:.3f}) | per init {G.sum(0).astype(int).tolist()} "
                         f"(p={p_i:.3f}) | – | |")
        else:
            lines.append(f"| {f:.3f} | {int(G.sum())}/{G.size} grokked | – | – | – | |")
    return lines


# ---------- nested masks: does more data ever hurt? ----------

def monotonicity(rows, fracs, budget):
    """For each (mask, init) pair followed across nested fractions: how often does a run grok at a
    fraction but not at a larger one, and how often does a larger fraction grok later (by > 200 steps)?"""
    pairs = sorted({(r["mask"], r["init"]) for r in rows})
    by = {(r["frac"], r["mask"], r["init"]): r for r in rows}
    lost, slower, compared = 0, 0, 0
    for m, i in pairs:
        seq = [by.get((f, m, i)) for f in fracs]
        for a, b in zip(seq, seq[1:]):
            if a is None or b is None:
                continue
            ga, gb = a["t95"] is not None and a["t95"] <= budget, b["t95"] is not None and b["t95"] <= budget
            lost += ga and not gb and b["observed_to"] >= budget
            if ga and gb:
                compared += 1
                slower += b["t95"] > a["t95"] + 200
    return lost, slower, compared


# ---------- figures ----------

def figures(rows, jobs, curves, fracs, budgets, bt, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for b in bt:
        ax.plot(fracs, b["shares"], marker="o", label=f"by {b['T']:,} steps")
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xticks(fracs); ax.set_xticklabels([f"{f:g}" for f in fracs], fontsize=7)
    ax.set_xlabel("train fraction"); ax.set_ylabel("share of runs grokked"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "p_grok.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    pairs = sorted({(r["mask"], r["init"]) for r in rows})
    by = {(r["frac"], r["mask"], r["init"]): r for r in rows}
    for m, i in pairs:
        xs = [f for f in fracs if (f, m, i) in by and by[(f, m, i)]["t95"] is not None]
        ax.plot(xs, [by[(f, m, i)]["t95"] for f in xs], color="#1f77b4", lw=0.5, alpha=0.4)
    for f in fracs:
        n_cens = sum(1 for r in rows if r["frac"] == f and r["t95"] is None)
        if n_cens:
            ax.annotate(f"{n_cens} not\ngrokked", (f, max(budgets)), fontsize=6, ha="center", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(100, 2 * max(budgets))
    ax.set_xticks(fracs); ax.set_xticklabels([f"{f:g}" for f in fracs], fontsize=7)
    ax.set_xlabel("train fraction"); ax.set_ylabel("t95 (steps)")
    ax.set_title("one line per (mask, init) pair, followed across nested masks", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "t95_vs_frac.png", dpi=130); plt.close(fig)

    n = len(fracs)
    cols = min(n, 5)
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(2.6 * cols, 2.5 * ((n + cols - 1) // cols)), squeeze=False)
    grids = [time_grid(rows, f) for f in fracs]
    allY = [g[0] for g in grids]
    finite = np.concatenate([y[np.isfinite(y)] for y in allY]) if any(np.isfinite(y).any() for y in allY) else np.array([3, 5])
    vmin, vmax = finite.min(), finite.max() + 1e-9
    for ax, f, (Y, masks, inits) in zip(axes.flat, fracs, grids):
        cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("#cccccc")
        im = ax.imshow(np.ma.masked_invalid(Y), cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(inits)), inits); ax.set_yticks(range(len(masks)), masks)
        ax.set_title(f"f={f:g}", fontsize=8); ax.set_xlabel("init", fontsize=7); ax.set_ylabel("mask", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, label="log10 t95 (gray = not grokked)")
    fig.savefig(out / "grid.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 2.4), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], fracs):
        step, te = curves[f]
        ax.plot(step, te, color="#1f77b4", lw=0.4, alpha=0.5)
        ax.axhline(0.95, color="k", lw=0.5, ls=":"); ax.set_title(f"f={f:g}", fontsize=8)
        ax.set_xscale("symlog", linthresh=1000); ax.tick_params(labelsize=6)
    axes[0, 0].set_ylabel("test accuracy")
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=130); plt.close(fig)


# ---------- report ----------

def fmt_f(x):
    return "–" if x is None else (x if isinstance(x, str) else f"{x:.3f}")


def main(run_dir, step1="runs/kaggle_v2/runs/audit/replicas.json"):
    out = pathlib.Path(run_dir)
    rows, jobs, curves = load(out)
    fracs = sorted({r["frac"] for r in rows})
    budget = min(j["budget"] for j in jobs)
    budgets = [T for T in BUDGETS if T < budget] + [budget]

    md = ["# Step 2: grokking boundary in train fraction", ""]
    md += [f"- f={j['frac']:.3f}: {j['n']} runs, {j['device']}, {j['seconds']} s, last step {j['last_step']}"
           + (f", stopped early (all grokked and held for the patience window)" if j["stopped_early_at"] else "")
           + ("" if j["complete"] else ", INCOMPLETE") for j in jobs]

    md += ["", "## Share of runs grokked (test accuracy ≥ 0.95) by step T", "",
           "| fraction | " + " | ".join(f"by {T:,}" for T in budgets) + " | median t95 | t95 quartiles | median t_fit | median final test acc |",
           "|---|" + "---|" * (len(budgets) + 4)]
    for f in fracs:
        sub = [r for r in rows if r["frac"] == f]
        cells = []
        for T in budgets:
            G = outcome_grid(rows, f, T)
            cells.append("?" if np.isnan(G).any() else f"{int(G.sum())}/{G.size}")
        t = np.array([np.inf if r["t95"] is None else r["t95"] for r in sub])
        q1, q2, q3 = np.percentile(t, [25, 50, 75])
        show = lambda x: ">budget" if not np.isfinite(x) else f"{x:,.0f}"
        tfit = [r["t_fit"] for r in sub if r["t_fit"] is not None]
        fin = np.median([r["final_test"] for r in sub])
        md.append(f"| {f:.3f} | " + " | ".join(cells) + f" | {show(q2)} | {show(q1)}–{show(q3)} | "
                  + (f"{np.median(tfit):,.0f}" if tfit else "–") + f" | {fin:.3f} |")

    bt = boundary_table(rows, fracs, budgets)
    md += ["", "## Boundary: fraction at which 10% / 50% / 90% of runs have grokked by T", "",
           "| T | f_10 | f_50 (95% CI, crossed bootstrap) | f_90 |", "|---|---|---|---|"]
    for b in bt:
        if b["bracket"]:
            lo, hi = b["bracket"]
            md.append(f"| {b['T']:,} | – | between {fmt_f(lo)} (none grokked) and {fmt_f(hi)} (all grokked); "
                      f"every fraction is all-or-none, so the grid does not resolve it | – |")
            continue
        ci = f" ({b['f50_ci'][0]:.3f}–{b['f50_ci'][1]:.3f})" if b["f50_ci"] else \
             f" (CI not computed: {b['boot_outside']:.0%} of resamples fall outside the grid)"
        md.append(f"| {b['T']:,} | {fmt_f(b['f10'])} | {fmt_f(b['f50'])}{ci} | {fmt_f(b['f90'])} |")

    dl = delay_law(rows, fracs, budgets)
    if dl:
        md += ["", "## Delay law", "",
               f"Fit to every run at fractions {', '.join(f'{f:g}' for f in dl['fracs'])}: "
               f"t95 = A (f − f_c)^(−γ) with f_c = {dl['fc']:.3f} ({dl['fc_ci'][0]:.3f}–{dl['fc_ci'][1]:.3f}), "
               f"γ = {dl['gamma']:.2f} ({dl['gamma_ci'][0]:.2f}–{dl['gamma_ci'][1]:.2f}); "
               f"rms residual of ln t95 = {dl['rms']:.3f} (95% intervals: crossed bootstrap).", "",
               "| fraction | median t95 | fitted |", "|---|---|---|"]
        for f in dl["fracs"]:
            md.append(f"| {f:g} | {np.median([r['t95'] for r in rows if r['frac'] == f]):,.0f} | {dl['fitted'][f]:,.0f} |")
        md += ["", "Boundary the fit predicts, f_50(T) = f_c + (A/T)^(1/γ):", "",
               "| T | predicted f_50 (95% interval) |", "|---|---|"]
        md += [f"| {T:,} | {v:.3f} ({lo:.3f}–{hi:.3f}) |" for T, (v, lo, hi) in dl["pred"].items()]

    ps = persistence(rows, fracs)
    if ps:
        md += ["", "## Does a pair's speed carry over to the next (nested) fraction?", "",
               f"Spearman correlation of t95 between fractions {', '.join(f'{f:g}' for f in ps['fracs'])}, "
               f"averaged over pairs of fractions (0 = no carry-over):", "",
               f"- (mask, init) pairs: {ps['pair_mean']:.2f}",
               f"- init averages: {ps['init_mean']:.2f}",
               f"- mask averages: {ps['mask_mean']:.2f}", "",
               "Init effects (% slower than the fraction's mean; rows = fractions, columns = inits "
               + ", ".join(map(str, ps["inits"])) + "):", ""]
        md += ["    " + f"{f:<6g}" + " ".join(f"{100 * x:+5.1f}" for x in row) for f, row in zip(ps["fracs"], ps["init_eff"])]

    md += ["", "## Mask versus init", "",
           "Share of the variance in log10 t95 from the mask, the init, and the rest (interaction + noise). "
           "With 8 levels and no real effect, a main effect's variance component is ~0%.", "",
           "| fraction | outcome used | mask | init | rest | largest effects |", "|---|---|---|---|---|---|"]
    md += mask_vs_init(rows, fracs, budget)

    lost, slower, compared = monotonicity(rows, fracs, budget)
    md += ["", "## Nested masks: does more data ever hurt?", "",
           f"- Pairs that grokked at one fraction but not at the next larger one: {lost}",
           f"- Pairs that grokked at both but more than 200 steps later at the larger fraction: {slower} of {compared}"]

    step1 = pathlib.Path(step1)
    if step1.exists() and 0.4 in fracs:
        ref = {r["seed"]: r["t_first"] for r in json.load(open(step1))
               if r["variant"] == "margin32" and r["wd"] == 1.0 and r["eps"] == 1e-8}
        now = {r["mask"]: r["t95_logged"] for r in rows if r["frac"] == 0.4 and r["mask"] == r["init"] and r["mask"] in ref}
        if now:
            md += ["", "## Check against step 1 (same mask and init, fraction 0.4, first logged step ≥ 0.95)", "",
                   "| seed | step 1 (margin32) | step 2 |", "|---|---|---|"]
            md += [f"| {s} | {ref[s]} | {now[s]} |" for s in sorted(now)]

    md += ["", "Figures: p_grok.png (share grokked by T against fraction), t95_vs_frac.png (each (mask, init) "
           "pair across nested fractions), grid.png (8 x 8 mask-by-init grid of log10 t95 per fraction), "
           "curves.png (test accuracy of every run).", ""]
    figures(rows, jobs, curves, fracs, budgets, bt, out)
    (out / "SUMMARY.md").write_text("\n".join(md))
    json.dump(rows, open(out / "replicas.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
