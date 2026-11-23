"""Step 4 follow-up: can early training see the scrambled part, and how late does a removed pair matter?

    python analyze_step4b.py runs/kaggle_step4b/runs/step4b runs/kaggle_step4/runs/step4 runs/kaggle_step3/runs/variance

Inputs: replay{0..3} and late{0..3} from step4b.py; step 4's pairs{0..3} (the same copies trained to the
end: their t95) and early{0..3} (snapshots of the 256 grid runs); step 3's grid (the grid runs' t95).

Part A (replay). Each cell has 101 copies that differ from the base run by one or two removed training
pairs and/or a one-float-step nudge. Their t95 scatter by ~3% around a common shift: the "scrambled"
part of grokking time. The early-training predictor of step 4 (ridge regression on per-neuron Fourier
concentration, fit on the 256 grid runs) is applied to every copy's weights at steps 500-3,000.
  across runs   what step 4 measured: out-of-fold R^2 and Spearman over the 256 grid runs
  within cell   the same model's predictions against the copies' actual ln t95, both centered within
                their cell. If early training sees the scrambled part, this matches the across-run
                number; if it only sees what one-pair neighbours share, it is ~0.
  refit         a second model fit only on within-cell differences (three cells in, one out), to give
                the features every chance: maybe they carry the scramble in a different combination.
Before any of that, the replayed logs must equal step 4's (same copies, same GPU type).

Part B (late). d = ln t95(copy) - ln t95(base), for copies that lose one pair (16 pairs per cell), or get
one nudge (3 per cell), at step k. Step 4 supplies k = 0 for the same pairs. Reported per k: the spread of
d over pairs (within cell), the same for nudges, and how a pair's effect at step k relates to its effect
at other k. Checks: the base run must equal step 4's, forks must equal the base until their step k, and
the unperturbed twin at the end of each batch must equal the base throughout.
"""
import json
import pathlib
import sys

import numpy as np
import torch

from analyze_boundary import crossing
from analyze_early import ALPHAS, LOGGED, crossed_folds, features, ridge, runs_table, spearman

# Logged metrics: step 4's list without training loss and training accuracy. Those two are computed over
# all original training pairs, the removed one included, and the network stops fitting a pair it no
# longer trains on, so in a copy they mostly measure that one pair (entries 1 and 3 of features()["logged"]).
FEATURE_SETS = {"per-neuron Fourier": lambda f: f["neuron"],
                "logged metrics (test loss, test accuracy, median margin, weight norms)": lambda f: np.delete(f["logged"], [1, 3])}


def log_t95(L, r):
    t = crossing(L["step"], L["test_acc"][:, r])
    return np.nan if t is None else float(np.log(t))


LOSS_KEYS = ("train_loss", "test_loss")      # logged as float64 means over examples


def max_log_difference(A, B, cols_a=None, cols_b=None, keys=None):
    """Largest |A - B| over the logged quantities `keys` (default: all) at the steps both logs have."""
    common = np.intersect1d(A["step"], B["step"])
    ia, ib = np.searchsorted(A["step"], common), np.searchsorted(B["step"], common)
    worst = 0.0
    for k in A.files:
        if k == "step" or (keys is not None and k not in keys):
            continue
        a = A[k][ia] if cols_a is None else A[k][ia][:, cols_a]
        b = B[k][ib] if cols_b is None else B[k][ib][:, cols_b]
        worst = max(worst, float(np.nanmax(np.abs(a - b))))
    return worst, len(common)


# ---------- part A ----------

def copy_features(step4b, step4, blocks, kind):
    """Features of every copy at every snapshot step, plus its cell, kind and ln t95.
    kind "replay": weights from the replay, t95 from step 4's run of the same copy (logs must match).
    kind "full":   weights and t95 from the same run."""
    rows, worst, steps = [], 0.0, None
    for b in blocks:
        meta = json.load(open(step4b / f"{kind}{b}.json"))
        L = np.load(step4b / f"{kind}{b}.npz")
        if kind == "replay":
            O = np.load(step4 / f"pairs{b}.npz")
            old = json.load(open(step4 / f"pairs{b}.json"))["replicas"]
            assert [(r["kind"], r.get("drop_pairs")) for r in meta["replicas"]] == [(r["kind"], r.get("drop_pairs")) for r in old]
            worst = max(worst, max_log_difference(L, O)[0])
        else:
            O = L
        S = torch.load(step4b / f"{kind}{b}.snaps.pt")
        steps = list(S["step"])
        idx = {s: int(np.searchsorted(L["step"], s)) for s in steps}
        for r, rep in enumerate(meta["replicas"]):
            run = dict(logged={s: {k: float(L[k][i, r]) for k in LOGGED} for s, i in idx.items()},
                       W_in={s: S["W_in"][j, r].float().numpy() for j, s in enumerate(steps)},
                       W_out={s: S["W_out"][j, r].float().numpy() for j, s in enumerate(steps)})
            rows.append(dict(cell=b, kind=rep["kind"], lt=log_t95(O, r), feats={s: features(run, s) for s in steps}))
        del S
    return rows, worst, steps


def fit_ridge(X, y, train, folds):
    """Ridge regression on the rows `train`. The penalty is the one with the smallest squared error over
    `folds`, a list of (fit rows, test rows) index arrays taken from inside `train`."""
    sse = np.zeros(len(ALPHAS))
    for fit, test in folds:
        for a, alpha in enumerate(ALPHAS):
            sse[a] += ((ridge(X[fit], y[fit], alpha)(X[test]) - y[test]) ** 2).sum()
    return ridge(X[train], y[train], ALPHAS[int(np.argmin(sse))])


def center_by(values, groups):
    out = np.array(values, float)
    for g in np.unique(groups):
        out[groups == g] -= out[groups == g].mean()
    return out


def r2(y, pred):
    return float(1 - ((y - pred) ** 2).sum() / (y ** 2).sum())


def part_a(step4b, step4, step3, md):
    kind = "full" if list(step4b.glob("full*.snaps.pt")) else "replay"
    blocks = sorted(int(p.name[len(kind):].split(".")[0]) for p in step4b.glob(f"{kind}*.snaps.pt"))
    if not blocks:
        md += ["## Part A: no snapshots found", ""]
        return
    copies, worst, steps = copy_features(step4b, step4, blocks, kind)
    ok = np.array([np.isfinite(c["lt"]) for c in copies])
    if not ok.all():
        md += [f"({(~ok).sum()} copies had not grokked by the end of their batch and are left out.)", ""]
        copies = [c for c, k in zip(copies, ok) if k]
    cell = np.array([c["cell"] for c in copies])
    d = center_by([c["lt"] for c in copies], cell)                 # actual ln t95, centered within cell
    grid = runs_table(step4, step3, sorted(int(p.name[5:].split(".")[0]) for p in step4.glob("early*.snaps.pt")))
    y = np.array([g["lt"] for g in grid])
    masks, inits = np.array([g["mask"] for g in grid]), np.array([g["init"] for g in grid])
    md += ["## Part A: does early training see the scrambled part?", "",
           (f"Replay check, blocks {blocks}: largest difference between the replayed logs and step 4's over all "
            f"copies and logged quantities: {worst:.3g} " + ("(identical)." if worst == 0 else "(NOT identical: treat with care)."))
           if kind == "replay" else
           f"Fresh runs of step 4's pair-removal batches (blocks {blocks}): each copy's early weights and its t95 come from the same run.", "",
           f"{len(copies)} copies in {len(blocks)} cells; sd of ln t95 within cell {d.std():.4f}, across the {len(grid)} grid runs {y.std():.4f}.", "",
           "R² (Spearman in brackets). \"Across runs\" repeats step 4 (out-of-fold over the grid). \"Within cell\" applies the model fit on "
           "the whole grid to the copies. \"Refit\" fits on the within-cell differences of all cells but one and tests on that one.", "",
           "| snapshot step | features | across runs | within cell, grid model | within cell, refit |", "|---|---|---|---|---|"]
    for s in steps:
        if s == 0:
            continue
        gf = [features(g, s) for g in grid]
        for name, pick in FEATURE_SETS.items():
            Xg = np.array([pick(f) for f in gf])
            keep = Xg.std(0) > 0
            Xg, Xc = Xg[:, keep], np.array([pick(c["feats"][s]) for c in copies])[:, keep]
            # across runs: out-of-fold, as in analyze_early.py (penalty chosen by 3 x 3 folds inside the training runs)
            oof = np.empty_like(y)
            for tr, te in crossed_folds(masks, inits):
                oof[te] = fit_ridge(Xg, y, tr, list(crossed_folds(masks, inits, n=3, idx=tr)))(Xg[te])
            across = (1 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum(), spearman(oof, y))
            # within cell: the model fit on all grid runs, applied to the copies
            model = fit_ridge(Xg, y, np.arange(len(y)), list(crossed_folds(masks, inits)))
            pred = center_by(model(Xc), cell)
            within = (r2(d, pred), spearman(pred, d))
            # refit on within-cell differences, leaving one cell out
            Xw = np.column_stack([center_by(Xc[:, j], cell) for j in range(Xc.shape[1])])
            ref = np.empty_like(d)
            for b in blocks:
                tr, te = np.where(cell != b)[0], np.where(cell == b)[0]
                inner = [(tr[cell[tr] != c], tr[cell[tr] == c]) for c in blocks if c != b]
                ref[te] = fit_ridge(Xw, d, tr, inner)(Xw[te])
            refit = (r2(d, center_by(ref, cell)), spearman(center_by(ref, cell), d))
            md.append(f"| {s:,} | {name} | {across[0]:.2f} ({across[1]:+.2f}) | {within[0]:.2f} ({within[1]:+.2f}) | {refit[0]:.2f} ({refit[1]:+.2f}) |")
    # how far apart are one-pair neighbours early on, next to unrelated runs?
    md += ["", "How different are one-pair neighbours early on? Spread (sd) of two early quantities within a cell, as a share of "
           "their spread across the grid runs:", "", "| snapshot step | ln test loss | 75th-percentile neuron periodicity (a) |", "|---|---|---|"]
    for s in steps[1:]:
        tl_c = center_by([c["feats"][s]["logged"][0] for c in copies], cell).std()      # logged[0] is ln(test loss)
        tl_g = np.std([features(g, s)["logged"][0] for g in grid])
        q_c = center_by([c["feats"][s]["neuron"][2] for c in copies], cell).std()
        q_g = np.std([features(g, s)["neuron"][2] for g in grid])
        md.append(f"| {s:,} | {tl_c / tl_g:.2f} | {q_c / q_g:.2f} |")
    md.append("")


# ---------- part B ----------

def part_b(step4b, step4, step3, md):
    files = sorted(step4b.glob("late*.json"))
    if not files:
        md += ["## Part B: no late-removal runs found", ""]
        return
    grid_lt = []
    for js in sorted(step3.glob("grid*.json")):
        G = np.load(js.with_suffix(".npz"))
        grid_lt += [log_t95(G, r) for r in range(G["test_acc"].shape[1])]
    var = float(np.nanvar(grid_lt))
    rows, checks = [], []
    for js in files:
        b = int(js.stem[4:])
        meta, L = json.load(open(js)), np.load(js.with_suffix(".npz"))
        O, old = np.load(step4 / f"pairs{b}.npz"), json.load(open(step4 / f"pairs{b}.json"))["replicas"]
        reps = meta["replicas"]
        lt = np.array([log_t95(L, r) for r in range(len(reps))])
        twin = [r for r, rep in enumerate(reps) if rep["kind"] == "twin"]
        checks.append(dict(cell=b, base_vs_step4=max_log_difference(L, O, [0], [0])[0],
                           twin_vs_base=max(max_log_difference(L, L, [t], [0], [k for k in L.files if k not in LOSS_KEYS])[0]
                                            for t in twin) if twin else np.nan,
                           twin_loss=max(max_log_difference(L, L, [t], [0], LOSS_KEYS)[0] for t in twin) if twin else np.nan,
                           forks_off=sum(c["max_abs_diff_before"] != 0 for c in meta["fork_check"]), n_forks=len(meta["fork_check"]),
                           grokked=int(np.isfinite(lt).sum()), n=len(reps), last_step=int(L["step"][-1])))
        for r, rep in enumerate(reps):
            if rep["kind"] in ("drop", "ulp"):
                rows.append(dict(cell=b, kind=rep["kind"], at=rep["at"], pair=rep.get("pair"), d=lt[r] - lt[0]))
        if any(rep.get("at") == 0 for rep in reps):
            continue                            # this batch has its own k = 0 copies (run on another GPU type)
        # k = 0 from step 4: the same cell, the same first 16 pairs, and its 4 nudges
        lt4 = np.array([log_t95(O, r) for r in range(len(old))])
        for r, rep in enumerate(old):
            if rep["kind"] == "drop" and rep["pair"] < 16:
                rows.append(dict(cell=b, kind="drop", at=0, pair=rep["pair"], d=lt4[r] - lt4[0]))
            if rep["kind"] == "ulp":
                rows.append(dict(cell=b, kind="ulp", at=0, pair=None, d=lt4[r] - lt4[0]))
    md += ["## Part B: how late does a removed pair still matter?", "",
           "| cell | base run against step 4's base (largest difference in any logged quantity) | twin against base: accuracies, margins, "
           "weight norms | twin against base: logged losses | forks identical to base until their step | copies grokked | last step |",
           "|---|---|---|---|---|---|---|"]
    md += [f"| late{c['cell']} | {c['base_vs_step4']:.3g} | {c['twin_vs_base']:.3g} | {c['twin_loss']:.3g} | "
           f"{c['n_forks'] - c['forks_off']}/{c['n_forks']} | {c['grokked']}/{c['n']} | {c['last_step']:,} |" for c in checks]
    md += ["", "The twin is an unperturbed copy placed last in the batch. Its weights follow the base run's exactly (every logged "
           "quantity that depends only on the weights is identical at every step); the logged losses are float64 means over "
           "examples and can differ in their last bits between positions in the batch."]
    ks = sorted({r["at"] for r in rows})
    get = lambda kind, k: [r for r in rows if r["kind"] == kind and r["at"] == k]
    rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if len(v) else np.nan
    md += ["", f"d = ln t95(copy) − ln t95(base). Between-run sd of ln t95 at this fraction: {np.sqrt(var):.4f}. Median base t95 ≈ "
           f"{np.exp(np.nanmedian(grid_lt)):,.0f} steps.", "",
           "| change made at step k | pair removed: n | mean d | sd of d within cell | as share of between-run variance | "
           "one-step nudge: n | rms d | removal sd / nudge rms |", "|---|---|---|---|---|---|---|---|"]
    table = {}
    for k in ks:
        dr, ul = get("drop", k), get("ulp", k)
        cells = np.array([r["cell"] for r in dr])
        dd = np.array([r["d"] for r in dr])
        sd = float(np.sqrt(np.mean(center_by(dd, cells) ** 2))) if len(dd) else np.nan
        nudge = rms([r["d"] for r in ul])
        table[k] = (sd, nudge)
        md.append(f"| {k:,} | {len(dr)} | {dd.mean():+.4f} | {sd:.4f} | {sd ** 2 / var:.2f} | {len(ul)} | {nudge:.4f} | "
                  + (f"{sd / nudge:.1f}" if nudge > 0 else "–") + " |")
    # is a pair's effect at step k related to its effect at other k?
    key = sorted({(r["cell"], r["pair"]) for r in rows if r["kind"] == "drop"})
    M = np.full((len(key), len(ks)), np.nan)
    for r in rows:
        if r["kind"] == "drop":
            M[key.index((r["cell"], r["pair"])), ks.index(r["at"])] = r["d"]
    cells = np.array([c for c, _ in key])
    Mc = np.column_stack([center_by(M[:, j], cells) for j in range(len(ks))])
    C = np.corrcoef(Mc.T)
    md += ["", f"Correlation, over the {len(key)} (cell, pair) combinations, of a pair's effect when removed at step k (rows) and at step k' "
           f"(columns), d centered within cell. For {len(key)} unrelated values, |r| > {1.96 / np.sqrt(len(key) - 1):.2f} happens by chance about 5% of the time.", "",
           "| k | " + " | ".join(f"{k:,}" for k in ks) + " |", "|---" * (len(ks) + 1) + "|"]
    md += [f"| {k:,} | " + " | ".join(f"{C[i, j]:+.2f}" for j in range(len(ks))) + " |" for i, k in enumerate(ks)]
    md.append("")
    return table


def main(step4b_dir, step4_dir, step3_dir):
    step4b, step4, step3 = pathlib.Path(step4b_dir), pathlib.Path(step4_dir), pathlib.Path(step3_dir)
    md = ["# Step 4 follow-up", ""]
    part_b(step4b, step4, step3, md)
    part_a(step4b, step4, step3, md)
    (step4b / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:4])
