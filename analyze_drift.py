"""Follow-up to step 3: is a swapped training pair just a large perturbation?

    python analyze_drift.py runs/kaggle_step3/runs/variance

Step 3's fork runs perturb a run in three ways (one weight nudged by one float step, Gaussian noise on
every weight, training pairs swapped with test pairs) and measure how much the grokking time moves. If
all three only differ in size, then how far a fork has drifted from its base early in training should
explain how much its t95 moves, whatever the kind of perturbation.

drift(k) = |ln test_loss(fork, step k) - ln test_loss(base, step k)|, a crude distance read from the logs.

Reports, per kind and size: the share of a run's place kept (as in step 3) and the median drift at
several steps; then, over all forks, the Spearman of drift with |d ln t95| and a regression of
ln |d ln t95| on ln drift plus the kind, with a permutation test of the kind effect.
"""
import json
import pathlib
import sys

import numpy as np

from analyze_boundary import crossing

STEPS = (100, 300, 1000, 2000, 4000)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def fork_rows(run):
    rows = []
    for js in sorted(run.glob("forks*.json")):
        if not js.with_suffix(".npz").exists():
            continue
        meta, L = json.load(open(js)), np.load(js.with_suffix(".npz"))
        step = L["step"]
        t95 = np.array([crossing(step, L["test_acc"][:, r]) or np.nan for r in range(L["test_acc"].shape[1])])
        for r, rep in enumerate(meta["replicas"]):
            if rep["kind"] == "base":
                continue
            b = rep["base"]
            drift = {k: abs(np.log(L["test_loss"][np.searchsorted(step, k), r]) - np.log(L["test_loss"][np.searchsorted(step, k), b]))
                     for k in STEPS}
            rows.append(dict(kind=rep["kind"], dose=rep["dose"], d=np.log(t95[r]) - np.log(t95[b]), drift=drift))
    return rows


def grid_var(run):
    lt = []
    for js in sorted(run.glob("grid*.json")):
        L = np.load(js.with_suffix(".npz"))
        lt += [np.log(crossing(L["step"], L["test_acc"][:, r]) or np.nan) for r in range(L["test_acc"].shape[1])]
    return float(np.nanvar(lt))


def kind_effect(rows, k, rng, n_perm=2000):
    """Regress ln|d| on ln drift(k), with and without kind dummies; F statistic and permutation p."""
    x = np.log([r["drift"][k] for r in rows])
    y = np.log(np.abs([r["d"] for r in rows]) + 1e-4)
    kinds = sorted({r["kind"] for r in rows})
    K = np.array([[r["kind"] == q for q in kinds[1:]] for r in rows], float)
    X0 = np.c_[np.ones_like(x), x]
    rss = lambda X: float(np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2))
    F = lambda Kx: ((rss(X0) - rss(np.c_[X0, Kx])) / K.shape[1]) / (rss(np.c_[X0, Kx]) / (len(y) - X0.shape[1] - K.shape[1]))
    f_obs = F(K)
    p = float(np.mean([F(K[rng.permutation(len(K))]) >= f_obs for _ in range(n_perm)]))
    coef = np.linalg.lstsq(np.c_[X0, K], y, rcond=None)[0]
    return kinds, coef, f_obs, p


def main(run_dir):
    run = pathlib.Path(run_dir)
    rows, var = fork_rows(run), grid_var(run)
    lines = ["# Is a swapped pair just a large perturbation?", "",
             f"{len(rows)} forks; sd of ln t95 across the grid = {np.sqrt(var):.4f}.", "",
             "| kind | size | kept | rms d ln t95 | " + " | ".join(f"median drift @{k}" for k in STEPS) + " |",
             "|---" * (4 + len(STEPS)) + "|"]
    for kind, dose in sorted({(r["kind"], r["dose"]) for r in rows}):
        R = [r for r in rows if (r["kind"], r["dose"]) == (kind, dose)]
        d = np.array([r["d"] for r in R])
        lines.append(f"| {kind} | {dose} | {1 - np.mean(d ** 2) / (2 * var):.2f} | {np.sqrt(np.mean(d ** 2)):.4f} | " +
                     " | ".join(f"{np.median([r['drift'][k] for r in R]):.1e}" for k in STEPS) + " |")
    moving = [r for r in rows if not (r["kind"] == "ulp" and r["dose"] >= 1000)]   # nudges that act before step 1000
    lines += ["", f"Over the {len(moving)} forks perturbed before step 1000:", ""]
    rng = np.random.default_rng(0)
    for k in (1000, 2000):
        R = [r for r in moving if r["drift"][k] > 0]
        rho = spearman([r["drift"][k] for r in R], np.abs([r["d"] for r in R]))
        kinds, coef, f_obs, p = kind_effect(R, k, rng)
        lines.append(f"- step {k}: Spearman(drift, |d ln t95|) = {rho:.2f} ({len(moving) - len(R)} forks with zero drift left out). "
                     f"ln|d| = {coef[0]:.2f} + {coef[1]:.2f} ln drift + kind; at equal drift, relative to {kinds[0]}: " +
                     ", ".join(f"{q} x{np.exp(c):.2f}" for q, c in zip(kinds[1:], coef[2:])) +
                     f" (F = {f_obs:.1f}, permutation p = {p:.3f}).")
    out = "\n".join(lines) + "\n"
    (run / "SUMMARY_drift.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
