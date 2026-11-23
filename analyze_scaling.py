"""Step 5: how the grokking boundary moves with p.

    python analyze_scaling.py runs/orcd_step5/scaling [runs/orcd_step5/scaling_pilot]
                                                             -> SUMMARY.md, fits.json and figures in the first folder

Input: one run per (p, width, train fraction) from scaling.py (masks crossed with inits). The per-step
logs are large, so the repo keeps runs.json instead (one line per run: t95, t50, t_fit, final test
accuracy), which this script writes and can also read.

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
  boundary at T   the same boundary without the law, and the number to trust: the fraction at which the
             median test accuracy at step T reaches 0.95, by linear interpolation between the two
             neighbouring fractions on either side (so it lies inside the bracket they form, 4-12% wide).
             It uses every run, grokked or not, and needs no functional form. Reported for T = 10,000,
             25,000, 100,000, 150,000 and 300,000 where the step budget reaches that far. The law's f_c is
             an extrapolation beyond the slowest run, and it comes out too low when the slowest fractions
             are missing from the fit: near the boundary test accuracy creeps up for hundreds of
             thousands of steps, and t95 grows faster than the power law fitted further away.
  check      at fractions where no run grokked, the law's predicted t95 should exceed the budget.

Threshold check. At small p the test accuracy of runs below the boundary is not near zero (0.5-0.9 at
p = 31-43), so where "0.95" falls matters more there than at p = 97. The delay-law and scaling tables
are therefore repeated with t50, the first step with test accuracy >= 0.5, in place of t95.

No-delay threshold. With enough data a network generalizes as soon as it fits; grokking is the delay
between the two. The pilot ladders (scaling_pilot.py, 2 x 2 runs per fraction, from fraction 0.85 down)
cover that end. f_imm(r) is the fraction at which median t95 / median t_fit = r, interpolated between
ladder fractions (r = 1.5, 2, 3): above it, generalization lags fitting by less than that factor.

Partial sweeps. With the pilot folder given, each sweep's fractions are compared with the ones planned
from its pilot (plan_scaling.py; the lowest planned fraction is optional, large p skipped it). A sweep
with planned fractions missing (jobs still running, or lost) is marked "partial" in the tables and left
out of the scaling fits: its slow fractions are usually the missing ones, which biases f_c low.

Across p (separately for the fixed-width and the proportional-width networks):
  slope      least-squares slope of ln f_c (and of ln f_50(T)) against ln p, with a bootstrap interval
  candidates each proposed scaling g(p) is given its best constant, f = c * g(p), and scored by the rms
             of ln(measured / fitted): constant, p^-1/3, p^-1/2, ln p / p, p^-2/3, 1/p.
  one power law?  the slope between each pair of neighbouring p, and the slope and best candidate over the
             lower (p <= SPLIT_P) and upper (p >= SPLIT_P) part of the range. A single power law would give
             the same slope everywhere.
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
from plan_scaling import plan

RNG = np.random.default_rng(0)
MIN_T = 2000
BUDGETS = [10_000, 25_000, 100_000, 1_000_000]
N_BOOT = 300
SPLIT_P = 97            # the p range is also fit in two parts, p <= SPLIT_P and p >= SPLIT_P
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
    """One row per run. Read from the per-step logs (*.npz) when they are there; otherwise from runs.json,
    the per-run table this script writes (the sweep's logs are ~0.5 GB and are not kept in the repo)."""
    table = pathlib.Path(run_dir) / "runs.json"
    if table.exists() and not list(pathlib.Path(run_dir).glob("p*_w*_f*.npz")):
        return json.load(open(table))
    rows = []
    for js in sorted(pathlib.Path(run_dir).glob("p*_w*_f*.json")):
        if not re.fullmatch(r"p\d+_w\d+_f[\d.]+", js.stem):
            continue                                            # e.g. runs at another weight decay
        meta = json.load(open(js))
        L = np.load(js.with_suffix(".npz"))
        cfg = meta["cfg"]
        observed_to = cfg["steps"] if meta.get("complete") else int(L["step"][-1])
        # test accuracy at fixed steps. A batch that stopped early (every run grokked and held it) keeps its
        # last value from then on; a batch whose budget ends before T has no value at T.
        at = {T: (int(np.searchsorted(L["step"], T, side="right")) - 1) if observed_to >= T else None for T in ACC_T}
        for r, rep in enumerate(meta["replicas"]):
            rows.append(dict(p=cfg["p"], width=cfg["width"], frac=cfg["frac"], mask=rep["mask_seed"], init=rep["init_seed"],
                             t95=crossing(L["step"], L["test_acc"][:, r]), t50=crossing(L["step"], L["test_acc"][:, r], 0.5),
                             t_fit=crossing(L["step"], L["train_acc"][:, r], 0.99),
                             acc_at={str(T): (None if i is None else float(L["test_acc"][i, r])) for T, i in at.items()},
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


ACC_T = [10_000, 25_000, 50_000, 100_000, 150_000, 300_000]      # steps at which test accuracy is tabulated
INTERP_T = [10_000, 25_000, 100_000, 150_000, 300_000]            # budgets T for the model-free boundary


def boundary_at(by_f, fracs, T, level):
    """Fraction at which the median test accuracy at step T reaches `level`: the smallest fraction f_hi
    such that it and every larger fraction are at or above the level, interpolated linearly toward its
    lower neighbour. Returns (value, f_lo, f_hi), or None if the fractions do not bracket the level at T."""
    med = {}
    for f in fracs:
        a = [r["acc_at"][str(T)] for r in by_f[f]]
        if any(x is None for x in a):
            return None                                   # this fraction was not run as far as T
        med[f] = float(np.median(a))
    hi = None
    for f in reversed(fracs):
        if med[f] >= level:
            hi = f
        else:
            break
    if hi is None or hi == fracs[0]:
        return None
    lo = fracs[fracs.index(hi) - 1]
    return float(lo + (level - med[lo]) / (med[hi] - med[lo]) * (hi - lo)), lo, hi


def analyze_one(rows, key="t95"):
    """Everything for one (p, width). key: which crossing to use, "t95" (accuracy 0.95) or "t50" (0.5)."""
    level = {"t95": 0.95, "t50": 0.5}[key]
    rows = [dict(r, t95=r[key]) for r in rows]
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
               f50_interp={T: (lambda b: None if b is None else b[0])(boundary_at(by_f, fracs, T, level)) for T in INTERP_T},
               bracket={T: (lambda b: None if b is None else b[1:])(boundary_at(by_f, fracs, T, level)) for T in INTERP_T},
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


# ---------- no-delay threshold ----------

DELAY_RATIOS = [1.5, 2.0, 3.0]


def delay_thresholds(rows):
    """For one (p, width): the fraction at which median t95 / median t_fit crosses each ratio in
    DELAY_RATIOS (log-log interpolation between neighbouring fractions). None if the ratio is already
    above it at the largest fraction, or never reaches it."""
    pts = []
    for f in sorted({r["frac"] for r in rows}, reverse=True):
        sub = [r for r in rows if r["frac"] == f]
        if all(r["t95"] is not None and r["t_fit"] is not None for r in sub):
            pts.append((f, np.median([r["t95"] for r in sub]) / np.median([r["t_fit"] for r in sub])))
    out = {}
    for ratio in DELAY_RATIOS:
        out[ratio] = None
        for (f_hi, r_hi), (f_lo, r_lo) in zip(pts, pts[1:]):        # walking down in fraction, the ratio grows
            if r_hi < ratio <= r_lo:
                w = (np.log(ratio) - np.log(r_hi)) / (np.log(r_lo) - np.log(r_hi))
                out[ratio] = float(np.exp(np.log(f_hi) + w * (np.log(f_lo) - np.log(f_hi))))
                break
    return out, (pts[0] if pts else None)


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


# the two ways width is chosen across p; g = (p, width)
WIDTH_RULES = {"width 512 at every p": lambda g: g[1] == 512,
               "width proportional to p (512 at p = 97)": lambda g: g[1] == round(512 * g[0] / 97)}


def tables(res, groups, md, with_runs, partial=None):
    """Delay-law table, optional per-fraction tables, and the scaling tables. Returns (rules, scaling fits).
    partial: {(p, width): "n of m"} for sweeps with planned fractions missing; they are flagged and not used across p."""
    partial = partial or {}
    md += ["| p | width | runs per fraction | fractions in fit | f_c (95% interval) | f_c, slow half | γ (95% interval) | ln A | rms of ln t | "
           "law's f_50 at 10k | 25k | 100k | 1M (extrapolated) | boundary at 10k | 25k | 100k | 150k | 300k |", "|---" * 18 + "|"]
    for (p, w), R in res.items():
        runs = "/".join(sorted({str(n) for n in R["n_runs"].values()}))
        if (p, w) in partial:
            runs += f" (partial: {partial[(p, w)]} fractions)"
        interp = " | ".join("–" if R["f50_interp"][T] is None else f"{R['f50_interp'][T]:.4f}" for T in INTERP_T)
        if "fc" not in R:
            md.append(f"| {p} | {w} | {runs} | {len(R['fit_fracs'])} (too few) | | | | | | | | | {interp} |")
            continue
        md.append(f"| {p} | {w} | {runs} | {len(R['fit_fracs'])} | {R['fc']:.4f} ({R['fc_ci'][0]:.4f}–{R['fc_ci'][1]:.4f}) | "
                  + (f"{R['fc_slow']:.4f}" if "fc_slow" in R else "–") +
                  f" | {R['gamma']:.2f} ({R['gamma_ci'][0]:.2f}–{R['gamma_ci'][1]:.2f}) | {R['lnA']:.2f} | {R['rms']:.3f} | "
                  + " | ".join(f"{R['f50'][T]:.4f}" for T in BUDGETS) + f" | {interp} |")
    md.append("")
    if with_runs:
        md += ["## Runs behind each fit", "",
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

    usable = [g for g in groups if "fc" in res[g] and g not in partial]
    rules = {rule: [g for g in usable if pick(g)] for rule, pick in WIDTH_RULES.items()}
    quantities = [("f_c", lambda R: R["fc"], 0)] + [(f"f_50 at {T:,}", (lambda R, T=T: R["f50"][T]), 3 + j) for j, T in enumerate(BUDGETS)]
    fits = {}
    for rule, gs in rules.items():
        if len(gs) < 3:
            continue
        ps = [g[0] for g in gs]
        md += [f"### Scaling with p: {rule}", "", f"p = {', '.join(map(str, ps))}.", "",
               "| quantity | slope of ln f against ln p (95% interval) | " +
               " | ".join(f"{n}: rms" for n in CANDIDATES) + " | best |", "|---" * (len(CANDIDATES) + 3) + "|"]
        for name, get, col in quantities:
            S = scaling_fit(ps, [get(res[g]) for g in gs], np.array([res[g]["boot"][:, col] for g in gs]))
            fits[f"{rule} | {name}"] = S
            best = min(S["cand"], key=lambda n: S["cand"][n][1])
            md.append(f"| {name} | {S['slope']:+.3f} ({S['slope_ci'][0]:+.3f} to {S['slope_ci'][1]:+.3f}) | " +
                      " | ".join(f"{S['cand'][n][1]:.3f}" for n in CANDIDATES) + f" | {best} (c = {S['cand'][best][0]:.3g}) |")
        for T in INTERP_T:
            ok = [g for g in gs if res[g]["f50_interp"][T] is not None]
            if len(ok) >= 3:
                S = scaling_fit([g[0] for g in ok], [res[g]["f50_interp"][T] for g in ok])
                fits[f"{rule} | boundary at {T:,}"] = S
                best = min(S["cand"], key=lambda n: S["cand"][n][1])
                note = "" if len(ok) == len(gs) else f", p = {', '.join(str(g[0]) for g in ok)} only"
                md.append(f"| boundary at {T:,}{note} | {S['slope']:+.3f} | " +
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
        # how far above f_c the boundary at each budget sits (in fraction units)
        md += ["Boundary at budget T minus the fitted f_c (how much more of the data a T-step budget needs than the law's limit):", "",
               "| p | " + " | ".join(f"{T:,}" for T in INTERP_T) + " |", "|---" * (len(INTERP_T) + 1) + "|"]
        for g in gs:
            R = res[g]
            md.append(f"| {g[0]} | " + " | ".join("–" if R["f50_interp"][T] is None else f"{R['f50_interp'][T] - R['fc']:.3f}" for T in INTERP_T) + " |")
        md.append("")
        # one power law? slopes between neighbouring p, and fits to the lower and upper part of the range
        rows = [("f_c", {g[0]: res[g]["fc"] for g in gs})]
        rows += [(f"boundary at {T:,}", {g[0]: res[g]["f50_interp"][T] for g in gs if res[g]["f50_interp"][T] is not None})
                 for T in INTERP_T]
        md += [f"Slope of ln f against ln p between neighbouring p, and over p ≤ {SPLIT_P} and p ≥ {SPLIT_P} "
               "(with the best candidate there and its rms; \"–\" = not measured at one of the two p, or fewer than 3 p):", "",
               "| quantity | " + " | ".join(f"{a} → {b}" for a, b in zip(ps, ps[1:])) + f" | p ≤ {SPLIT_P} | p ≥ {SPLIT_P} |",
               "|---" * (len(ps) + 2) + "|"]
        for name, val in rows:
            cells = [f"{np.log(val[b] / val[a]) / np.log(b / a):+.2f}" if a in val and b in val else "–" for a, b in zip(ps, ps[1:])]
            for part in ([q for q in ps if q <= SPLIT_P and q in val], [q for q in ps if q >= SPLIT_P and q in val]):
                if len(part) < 3:
                    cells.append("–")
                    continue
                boots = np.array([res[g]["boot"][:, 0] for g in gs if g[0] in part]) if name == "f_c" else None
                S = scaling_fit(part, [val[q] for q in part], boots)
                best = min(S["cand"], key=lambda n: S["cand"][n][1])
                fits[f"{rule} | {name} | p {part[0]}-{part[-1]}"] = S
                ci = f", 95% interval {S['slope_ci'][0]:+.2f} to {S['slope_ci'][1]:+.2f}" if boots is not None else ""
                cells.append(f"{S['slope']:+.2f} ({best}, {S['cand'][best][1]:.3f}{ci})")
            md.append(f"| {name} | " + " | ".join(cells) + " |")
        md.append("")
    return rules, fits


def main(run_dir, pilot_dir=None):
    out = pathlib.Path(run_dir)
    rows = load(out)
    groups = sorted({(r["p"], r["width"]) for r in rows})
    res = {g: analyze_one([r for r in rows if (r["p"], r["width"]) == g]) for g in groups}
    res50 = {g: analyze_one([r for r in rows if (r["p"], r["width"]) == g], "t50") for g in groups}

    partial = {}
    if pilot_dir:
        for js in sorted(pathlib.Path(pilot_dir).glob("*.pilot.json")):
            P = plan(js)
            g = (P["p"], P["width"])
            if "error" in P or g not in res:
                continue
            have = {round(f, 4) for f in res[g]["fracs"]}
            missing = [f for f in P["fracs"][1:] if f not in have]        # the lowest planned fraction is optional
            if missing:
                partial[g] = f"{len(have)} of {len(P['fracs'])}"

    md = ["# Step 5: the grokking boundary against p", "",
          f"{len(rows)} runs in {len({(r['p'], r['width'], r['frac']) for r in rows})} batches; devices: "
          f"{', '.join(sorted({r['device'] for r in rows}))}. Fit uses fractions where every run grokked and the "
          f"median t95 is at least {MIN_T:,} steps.", "", "## Delay law at each p", ""]
    rules, fits = tables(res, groups, md, with_runs=True, partial=partial)
    md += ["## Threshold check: the same fits with t50 (test accuracy 0.5) in place of t95", ""]
    _, fits50 = tables(res50, groups, md, with_runs=False, partial=partial)

    imm = {}
    if pilot_dir:
        both = rows + load(pilot_dir)                       # the pilot covers large fractions, the sweep the rest
        md += ["## No-delay threshold f_imm", "",
               "Fraction at which median t95 / median t_fit equals r (\">top\" = the ratio is already above r at the largest "
               "fraction run, shown in the last column with its ratio; \"–\" = never reaches r).", "",
               "| p | width | f_imm(1.5) | f_imm(2) | f_imm(3) | largest fraction run: t95 / t_fit |", "|---|---|---|---|---|---|"]
        imm_groups = sorted({(r["p"], r["width"]) for r in both})       # includes sizes that were only piloted
        for g in imm_groups:
            th, top = delay_thresholds([r for r in both if (r["p"], r["width"]) == g])
            imm[g] = th
            show = lambda r: f"{th[r]:.3f}" if th[r] else (">top" if top and top[1] >= r else "–")
            md.append(f"| {g[0]} | {g[1]} | " + " | ".join(show(r) for r in DELAY_RATIOS) +
                      (f" | {top[0]:.2f}: {top[1]:.2f} |" if top else " | |"))
        md.append("")
        for rule, pick in WIDTH_RULES.items():
            for ratio in DELAY_RATIOS:
                ok = [g for g in imm_groups if pick(g) and imm[g].get(ratio)]
                if len(ok) >= 3:
                    S = scaling_fit([g[0] for g in ok], [imm[g][ratio] for g in ok])
                    best = min(S["cand"], key=lambda n: S["cand"][n][1])
                    fits[f"{rule} | f_imm({ratio:g})"] = S
                    md.append(f"- {rule}, f_imm({ratio:g}) over p = {', '.join(str(g[0]) for g in ok)}: slope {S['slope']:+.3f}; "
                              f"closest candidate {best} (rms {S['cand'][best][1]:.3f}).")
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
    if list(out.glob("p*_w*_f*.npz")):
        json.dump(rows, open(out / "runs.json", "w"))
    strip = lambda R: {k: ({str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in R.items() if k != "boot"}
    json.dump({"per_p": {f"p{p}_w{w}": dict(strip(R), partial=partial.get((p, w))) for (p, w), R in res.items()}, "scaling": fits,
               "per_p_t50": {f"p{p}_w{w}": strip(R) for (p, w), R in res50.items()}, "scaling_t50": fits50},
              open(out / "fits.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
