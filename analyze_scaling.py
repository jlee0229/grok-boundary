"""Step 5: how the grokking boundary moves with p.

    python analyze_scaling.py runs/orcd_step5/scaling        -> SUMMARY.md, fits.json and figures there

Input: one run per (p, width, train fraction) from scaling.py (masks crossed with inits).

Per (p, width):
  t95        step at which a run's test accuracy first reaches 0.95 (interpolated between logs; see
             analyze_boundary.py). Runs that have not grokked by the budget are censored.
  delay law  ln t95 = ln A - gamma ln(f - f_c), fit by least squares to every run at the fractions where
             all runs grokked and the median t95 is at least MIN_T steps. f_c is where the law says
             grokking time diverges. 95% intervals: crossed bootstrap over masks and inits (they cover
             run-to-run noise, not the choice of this functional form). As a check on the form, the fit
             is repeated on the slower half of those fractions only ("slow half"): if the law held
             exactly, both would give the same f_c.
  f_50(T)    the fraction at which grokking takes T steps, f_c + (A / T)^(1 / gamma): the boundary an
             experiment with a budget of T steps would report. Inside the range of measured t95 this is
             an interpolation; beyond it (T = 1,000,000) an extrapolation.
  check      at fractions where no run grokked, the law's predicted t95 should exceed the budget.

Across p (separately for the fixed-width and the proportional-width networks):
  slope      least-squares slope of ln f_c (and of ln f_50(T)) against ln p, with a bootstrap interval
  candidates each proposed scaling g(p) is given its best constant, f = c * g(p), and scored by the rms
             of ln(measured / fitted): constant, p^-1/3, p^-1/2, ln p / p, p^-2/3, 1/p.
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

RNG = np.random.default_rng(0)
MIN_T = 2000
BUDGETS = [10_000, 25_000, 100_000, 1_000_000]
N_BOOT = 300
CANDIDATES = {
    "constant": lambda p: np.ones_like(p, dtype=float),
    "p^-1/3": lambda p: p ** (-1 / 3),
    "p^-1/2": lambda p: p ** (-1 / 2),
    "ln p / p": lambda p: np.log(p) / p,
    "p^-2/3": lambda p: p ** (-2 / 3),
    "1/p": lambda p: 1.0 / p,
}


# ---------- loading ----------

def load(run_dir):
    """One row per run."""
    rows = []
    for js in sorted(pathlib.Path(run_dir).glob("p*_w*_f*.json")):
        if not re.fullmatch(r"p\d+_w\d+_f[\d.]+", js.stem):
            continue                                            # e.g. runs at another weight decay
        meta = json.load(open(js))
        L = np.load(js.with_suffix(".npz"))
        cfg = meta["cfg"]
        observed_to = cfg["steps"] if meta.get("complete") else int(L["step"][-1])
        for r, rep in enumerate(meta["replicas"]):
            rows.append(dict(p=cfg["p"], width=cfg["width"], frac=cfg["frac"], mask=rep["mask_seed"], init=rep["init_seed"],
                             t95=crossing(L["step"], L["test_acc"][:, r]), t_fit=crossing(L["step"], L["train_acc"][:, r], 0.99),
                             final_test=float(L["test_acc"][-1, r]), observed_to=observed_to, budget=cfg["steps"],
                             seconds=meta["seconds"], device=meta["device_name"], complete=bool(meta.get("complete"))))
    return rows


# ---------- delay law ----------

def fit_delay_law(f, lt):
    """Least squares for lt = a - gamma * ln(f - f_c): f_c by grid search (coarse, then fine around the
    best coarse value), a and gamma in closed form. Returns (f_c, gamma, a, rms)."""
    def best(grid):
        X = np.log(f[None, :] - grid[:, None])                  # [G, n]
        xm, ym = X.mean(1, keepdims=True), lt.mean()
        slope = ((X - xm) * (lt - ym)).sum(1) / ((X - xm) ** 2).sum(1)
        sse = ((lt[None, :] - ym - slope[:, None] * (X - xm)) ** 2).sum(1)
        g = int(np.argmin(sse))
        return float(grid[g]), float(-slope[g]), float(ym - slope[g] * xm[g, 0]), float(np.sqrt(sse[g] / len(lt)))
    top = f.min() - 1e-5
    fc = best(np.arange(0.0, top, 0.002))[0]
    return best(np.arange(max(fc - 0.003, 0.0), min(fc + 0.003, top), 0.00005))


def f50(fc, gamma, a, T):
    return fc + np.exp((a - np.log(T)) / gamma)


def analyze_one(rows):
    """Everything for one (p, width)."""
    fracs = sorted({r["frac"] for r in rows})
    by_f = {f: [r for r in rows if r["frac"] == f] for f in fracs}
    med = {f: np.median([np.inf if r["t95"] is None else r["t95"] for r in by_f[f]]) for f in fracs}
    n_grok = {f: sum(r["t95"] is not None for r in by_f[f]) for f in fracs}
    fit_fracs = [f for f in fracs if n_grok[f] == len(by_f[f]) and med[f] >= MIN_T]
    out = dict(p=rows[0]["p"], width=rows[0]["width"], fracs=fracs, median_t95={f: float(med[f]) for f in fracs},
               n_grok=n_grok, n_runs={f: len(by_f[f]) for f in fracs}, fit_fracs=fit_fracs,
               t_fit={f: float(np.median([r["t_fit"] or np.nan for r in by_f[f]])) for f in fracs},
               final_test={f: float(np.median([r["final_test"] for r in by_f[f]])) for f in fracs},
               sd_ln_t95={f: float(np.std(np.log([r["t95"] for r in by_f[f]]))) for f in fit_fracs},
               budget=min(r["budget"] for r in rows), devices=sorted({r["device"] for r in rows}),
               gpu_hours=sum({(r["frac"]): r["seconds"] for r in rows}.values()) / 3600)
    if len(fit_fracs) < 3:
        return out
    sub = [r for f in fit_fracs for r in by_f[f]]
    f, lt = np.array([r["frac"] for r in sub]), np.log([r["t95"] for r in sub])
    fc, gamma, a, rms = fit_delay_law(f, lt)
    out.update(fc=fc, gamma=gamma, lnA=a, rms=rms, f50={T: float(f50(fc, gamma, a, T)) for T in BUDGETS})
    # the same law on the slower half of the fractions only
    slow = fit_fracs[: max(3, len(fit_fracs) // 2)]
    if len(slow) < len(fit_fracs):
        keep = np.isin(f, slow)
        out["fc_slow"], out["gamma_slow"] = fit_delay_law(f[keep], lt[keep])[:2]
    # crossed bootstrap over masks and inits
    masks, inits = sorted({r["mask"] for r in sub}), sorted({r["init"] for r in sub})
    cell = {(r["frac"], r["mask"], r["init"]): np.log(r["t95"]) for r in sub}
    boot = []
    for _ in range(N_BOOT):
        ms, iis = RNG.choice(masks, len(masks)), RNG.choice(inits, len(inits))
        bf = np.array([fr for fr in fit_fracs for m in ms for i in iis])
        bl = np.array([cell[(fr, m, i)] for fr in fit_fracs for m in ms for i in iis])
        b = fit_delay_law(bf, bl)
        boot.append([b[0], b[1], b[2]] + [f50(b[0], b[1], b[2], T) for T in BUDGETS])
    boot = np.array(boot)
    out["boot"] = boot
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    out.update(fc_ci=(float(lo[0]), float(hi[0])), gamma_ci=(float(lo[1]), float(hi[1])),
               f50_ci={T: (float(lo[3 + j]), float(hi[3 + j])) for j, T in enumerate(BUDGETS)})
    # fractions where nothing grokked: does the law agree that they needed more than the budget?
    out["censored_check"] = {fr: float(np.exp(a - gamma * np.log(fr - fc))) if fr > fc else float("inf")
                             for fr in fracs if n_grok[fr] == 0}
    return out


# ---------- scaling across p ----------

def scaling_fit(ps, values, boots=None):
    """Slope of ln value against ln p, and each candidate's rms misfit with its best constant."""
    ps, values = np.asarray(ps, float), np.asarray(values, float)
    slope, icpt = np.polyfit(np.log(ps), np.log(values), 1)
    res = dict(slope=float(slope), const=float(np.exp(icpt)),
               cand={name: (float(np.exp(np.mean(np.log(values / g(ps))))),
                            float(np.sqrt(np.mean((np.log(values / g(ps)) - np.mean(np.log(values / g(ps)))) ** 2))))
                     for name, g in CANDIDATES.items()})
    if boots is not None:                                       # boots: [n_p, N_BOOT] bootstrap draws of the value
        s = [np.polyfit(np.log(ps), np.log(boots[:, b]), 1)[0] for b in range(boots.shape[1]) if (boots[:, b] > 0).all()]
        res["slope_ci"] = (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)))
    return res


def fmt_t(x):
    return ">budget" if not np.isfinite(x) else f"{x:,.0f}"


def main(run_dir):
    out = pathlib.Path(run_dir)
    rows = load(out)
    groups = sorted({(r["p"], r["width"]) for r in rows})
    res = {g: analyze_one([r for r in rows if (r["p"], r["width"]) == g]) for g in groups}

    md = ["# Step 5: the grokking boundary against p", "",
          f"{len(rows)} runs in {len({(r['p'], r['width'], r['frac']) for r in rows})} batches; devices: "
          f"{', '.join(sorted({r['device'] for r in rows}))}. Fit uses fractions where every run grokked and the "
          f"median t95 is at least {MIN_T:,} steps.", ""]

    md += ["## Delay law at each p", "",
           "| p | width | runs per fraction | fractions in fit | f_c (95% interval) | f_c, slow half | γ (95% interval) | ln A | rms of ln t95 | "
           "f_50 at 10k | f_50 at 25k | f_50 at 100k | f_50 at 1M (extrapolated) |", "|---" * 13 + "|"]
    for (p, w), R in res.items():
        runs = "/".join(sorted({str(n) for n in R["n_runs"].values()}))
        if "fc" not in R:
            md.append(f"| {p} | {w} | {runs} | {len(R['fit_fracs'])} (too few) | | | | | | | | | |")
            continue
        md.append(f"| {p} | {w} | {runs} | {len(R['fit_fracs'])} | {R['fc']:.4f} ({R['fc_ci'][0]:.4f}–{R['fc_ci'][1]:.4f}) | "
                  + (f"{R['fc_slow']:.4f}" if "fc_slow" in R else "–") +
                  f" | {R['gamma']:.2f} ({R['gamma_ci'][0]:.2f}–{R['gamma_ci'][1]:.2f}) | {R['lnA']:.2f} | {R['rms']:.3f} | "
                  + " | ".join(f"{R['f50'][T]:.4f}" for T in BUDGETS) + " |")

    md += ["", "## Runs behind each fit", "",
           "Per fraction: runs grokked / runs, median t95 (steps), median step at which training accuracy reached 0.99.", ""]
    for (p, w), R in res.items():
        md += [f"**p = {p}, width {w}** (budget {R['budget']:,} steps, {R['gpu_hours']:.2f} GPU-hours, {', '.join(R['devices'])})", "",
               "| fraction | training pairs | grokked | median t95 | sd of ln t95 | median t_fit | median final test acc | law's t95 |",
               "|---|---|---|---|---|---|---|---|"]
        for f in R["fracs"]:
            law = fmt_t(np.exp(R["lnA"] - R["gamma"] * np.log(f - R["fc"]))) if "fc" in R and f > R["fc"] else ("never" if "fc" in R else "")
            md.append(f"| {f:.4f} | {int(f * p * p):,} | {R['n_grok'][f]}/{R['n_runs'][f]} | {fmt_t(R['median_t95'][f])} | "
                      + (f"{R['sd_ln_t95'][f]:.3f}" if f in R["sd_ln_t95"] else "–") +
                      f" | {R['t_fit'][f]:,.0f} | {R['final_test'][f]:.3f} | {law} |")
        md.append("")

    # scaling, one table per width rule
    rules = {"width 512 at every p": [g for g in groups if g[1] == 512 and "fc" in res[g]],
             "width proportional to p (512 at p = 97)": [g for g in groups if g[1] == round(512 * g[0] / 97) and "fc" in res[g]]}
    quantities = [("f_c", lambda R: R["fc"], 0)] + [(f"f_50 at {T:,}", (lambda R, T=T: R["f50"][T]), 3 + j) for j, T in enumerate(BUDGETS)]
    fits = {}
    for rule, gs in rules.items():
        if len(gs) < 3:
            continue
        ps = [g[0] for g in gs]
        md += [f"## Scaling with p: {rule}", "", f"p = {', '.join(map(str, ps))}.", "",
               "| quantity | slope of ln f against ln p (95% interval) | " +
               " | ".join(f"{n}: rms" for n in CANDIDATES) + " | best |", "|---" * (len(CANDIDATES) + 3) + "|"]
        for name, get, col in quantities:
            S = scaling_fit(ps, [get(res[g]) for g in gs], np.array([res[g]["boot"][:, col] for g in gs]))
            fits[f"{rule} | {name}"] = S
            best = min(S["cand"], key=lambda n: S["cand"][n][1])
            md.append(f"| {name} | {S['slope']:+.3f} ({S['slope_ci'][0]:+.3f} to {S['slope_ci'][1]:+.3f}) | " +
                      " | ".join(f"{S['cand'][n][1]:.3f}" for n in CANDIDATES) + f" | {best} (c = {S['cand'][best][0]:.3g}) |")
        md += ["", "(rms = root-mean-square of ln(measured / c·g(p)) with the best constant c; 0.05 means the candidate "
               "misses by about 5% on average.)", "",
               "| p | " + " | ".join(name for name, _, _ in quantities) + " | γ | f_c · p^(1/2) | f_c · p / ln p |",
               "|---" * (len(quantities) + 4) + "|"]
        for g in gs:
            R = res[g]
            md.append(f"| {g[0]} | " + " | ".join(f"{get(R):.4f}" for _, get, _ in quantities) +
                      f" | {R['gamma']:.2f} | {R['fc'] * g[0] ** 0.5:.3f} | {R['fc'] * g[0] / np.log(g[0]):.3f} |")
        md.append("")

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = plt.get_cmap("viridis")
    all_p = sorted({g[0] for g in groups})
    for (p, w), R in res.items():
        if "fc" not in R:
            continue
        col, ls = cmap(all_p.index(p) / max(len(all_p) - 1, 1)), ("-" if w == 512 else "--")
        fr = [f for f in R["fracs"] if np.isfinite(R["median_t95"][f])]
        axes[0].plot(fr, [R["median_t95"][f] for f in fr], marker="o", ms=3, ls=ls, color=col, label=f"p={p}, w={w}")
        x = [(f - R["fc"]) / R["fc"] for f in fr if f > R["fc"]]
        axes[1].plot(x, [R["median_t95"][f] for f in fr if f > R["fc"]], marker="o", ms=3, ls=ls, color=col)
    axes[0].set_xscale("log"), axes[0].set_yscale("log"), axes[0].set_xlabel("train fraction f"), axes[0].set_ylabel("median t95 (steps)")
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].set_xscale("log"), axes[1].set_yscale("log"), axes[1].set_xlabel("(f − f_c) / f_c"), axes[1].set_ylabel("median t95 (steps)")
    axes[1].set_title("solid: width 512; dashed: width ∝ p", fontsize=9)
    fig.tight_layout(), fig.savefig(out / "delay.png", dpi=130), plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.4))
    for (rule, gs), mk in zip(rules.items(), ("o", "s")):
        if len(gs) < 3:
            continue
        ps = np.array([g[0] for g in gs], float)
        fc = np.array([res[g]["fc"] for g in gs])
        err = np.array([[res[g]["fc"] - res[g]["fc_ci"][0], res[g]["fc_ci"][1] - res[g]["fc"]] for g in gs]).T
        ax.errorbar(ps, fc, yerr=err, marker=mk, ls="-", capsize=2, label=f"f_c, {rule}")
        ax.plot(ps, [res[g]["f50"][100_000] for g in gs], marker=mk, ls=":", lw=1, label=f"f_50 at 100k steps, {rule}")
    if any(len(gs) >= 3 for gs in rules.values()):
        gs = max(rules.values(), key=len)
        ps = np.array([g[0] for g in gs], float)
        anchor = np.exp(np.mean(np.log([res[g]["fc"] for g in gs])))
        for name, g in CANDIDATES.items():
            y = g(ps) / np.exp(np.mean(np.log(g(ps)))) * anchor
            ax.plot(ps, y, color="gray", lw=0.6)
            ax.annotate(name, (ps[-1], y[-1]), fontsize=6, color="gray", xytext=(3, 0), textcoords="offset points")
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlabel("p"), ax.set_ylabel("train fraction")
    ax.legend(fontsize=6), fig.tight_layout(), fig.savefig(out / "scaling.png", dpi=130), plt.close(fig)

    (out / "SUMMARY.md").write_text("\n".join(md) + "\n")
    strip = lambda R: {k: ({str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in R.items() if k != "boot"}
    json.dump({"per_p": {f"p{p}_w{w}": strip(R) for (p, w), R in res.items()}, "scaling": fits}, open(out / "fits.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
