"""Step 4 follow-up, part C: do richer early features read the "scrambled" part of grokking time?

    python analyze_step4c.py runs/orcd_step4b runs/kaggle_step4/runs/step4 runs/kaggle_step3/runs/variance
        -> SUMMARY_features.md and features.npz in the first folder

Where this starts. About a third of the run-to-run spread in grokking time (t95) changes whenever a single
training pair changes. The step-4 follow-up (analyze_step4b.py, part A) asked whether the weights at steps
500-3,000 already show which way a run will move: 404 copies in 4 cells, each copy one or two removed
pairs (or a one-float-step nudge) away from its cell's base run. Per-neuron Fourier concentration, the
predictor of step 4, explained 8% / 18% / 22% / 29% of the differences between such one-pair neighbours at
steps 500 / 1,000 / 2,000 / 3,000 (5% / 15% / 20% / 26% when refit on those differences).

Question here: is that the limit of what early weights hold, or only of that one set of features? Four
further families are tried. Every feature is unchanged when neurons are reordered and does not name
particular frequencies, because every run picks its own neurons and frequencies.

  base  per-neuron Fourier concentration, exactly as in step 4 (analyze_early.features()["neuron"]).
  A     per-frequency progress. A neuron counts as committed to frequency k when the a- and b-halves of its
        input weights both peak at k (2% of neurons at step 0, 30% at step 500, 58% at step 3,000). For each
        of the 48 frequencies: how many neurons are committed to it, how many of those also read out at k,
        how many are clearly periodic (top-frequency share >= 0.25 in both halves; the median share at step 0
        is 0.09), and the summed strength of the committed neurons. Then the quantiles of each over the 48
        frequencies (min, 10%, 25%, median, 75%, max) and the number of frequencies with at least one such
        neuron. Idea: grokking may have to wait for the slowest frequency.
  B     the function. The logits for all p^3 (a, b, c) hold the term cos(2 pi k (a + b - c) / p) with
        amplitude alpha_k (analyze_freq.logit_spectrum). Features: the share of logit variance on those
        terms, how many frequencies they effectively use, and how even the alpha_k are (quantiles relative
        to the strongest).
  C     growth. C1 / C2: base / A at step s together with its change since the previous snapshot.
        C3 / C4: base / base + A at every snapshot up to s, used jointly.
  D     phase alignment. A neuron that reads a and b at frequency k helps only if its output pattern has
        phase phi_a + phi_b. For neurons whose three top frequencies agree: how tightly that holds (plain
        and weighted by neuron size), and the share within 45 degrees.
  E     base + A + B + D at step s.   E+: E plus the growth of base and A.
Each of A, B and D is also tried together with base.

Evaluation, the same three numbers as analyze_step4b.py for every feature set and snapshot step:
  across runs   out-of-fold R^2 of ln t95 over the 256 grid runs (mask and init both held out).
  grid model    a model fit on all grid runs, applied to the copies; R^2 of the copies' ln t95, with
                predictions and outcomes centered within each cell (only neighbour differences count).
  refit         a model fit on the within-cell differences of three cells, tested on the fourth.
Ridge regression; the penalty is chosen inside the training runs only. Because the larger sets have up to
270 features for 404 copies, the penalty grid of the earlier scripts (0.01 to 10^4) is extended to 10^6
for every set, the baseline included.

Rule for "better than the baseline", fixed before looking at any result: a set beats the baseline at a
snapshot step, under one of the two neighbour protocols, if its R^2 is higher in each of the four cells
and the 95% interval of the pooled difference excludes zero (paired bootstrap over copies within cells,
predictions held fixed). There are 12 sets x 4 steps x 2 protocols = 96 such comparisons, so a few passes
are expected by chance; only a set that passes at most steps under both protocols would count as a finding.

Ceiling. Moving one weight by one float step changes t95 too, so some of the spread between neighbours
cannot be read off any feature that does not resolve single float steps. With n = rms of
ln t95(nudged copy) - ln t95(base), a run's own share of that noise has variance n^2 / 2 (the difference
of two runs carries it twice), and the explainable share of the within-cell variance is 1 - n^2 / (2 v).
The nudges at step 0 are in the same batches as the copies; nudges at step k = 300, 1,000 and 3,000 come
from the late{0..3} batches, and are the relevant ones for a predictor that reads the weights at step k.

The weight snapshots (*.snaps.pt) are not in the repo. features.npz holds every run's features, and this
script reads it when it is there, so the tables can be rebuilt without the snapshots.
"""
import json
import pathlib
import sys

import numpy as np
import torch

from analyze_early import ALPHAS, LOGGED, P, crossed_folds, features, ridge, runs_table, spearman
from analyze_freq import logit_spectrum, neuron_table
from analyze_step4b import center_by, fit_ridge, log_t95, r2

N_FREQ = (P - 1) // 2
QUANTILES = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
Q_NAMES = ["min", "q10", "q25", "median", "q75", "max"]
STRONG_SHARE = 0.25                       # "clearly periodic": about 3 times the median top-frequency share at step 0
TOLERANCE = np.pi / 4                     # phase mismatch counted as aligned
WIDE = 10.0 ** np.arange(-2, 6.5, 0.5)    # penalty grid: the earlier scripts' ALPHAS, extended upward
N_BOOT = 2000
RNG = np.random.default_rng(0)
PUBLISHED = {"across runs": [0.33, 0.37, 0.51, 0.59], "grid model": [0.08, 0.18, 0.22, 0.29], "refit": [0.05, 0.15, 0.20, 0.26]}


# ---------- features ----------

BASE_NAMES = [f"{part} {m} {q}" for part in ("weights", "learned") for m in ("a", "b", "out")
              for q in ("top1 q25", "top1 q50", "top1 q75", "top1 q90", "IPR")]
BASE_NAMES = BASE_NAMES[:15] + ["weights top freq a = b", "weights top freq a = out"] + \
    BASE_NAMES[15:] + ["learned top freq a = b", "learned top freq a = out"]
A_VECTORS = ["neurons committed", "committed and read out", "clearly periodic", "strength committed", "strength read out"]
A_NAMES = [f"{v}: {q} over freqs" for v in A_VECTORS for q in Q_NAMES] + \
    ["freqs with a committed neuron", "freqs with a read-out neuron", "freqs with a clearly periodic neuron"]
B_NAMES = ["diag share", "ln diag share", "K_eff", "K_10", "ln mean alpha", "ln max alpha", "share of alpha > 0",
           "alpha min / max", "alpha q10 / max", "alpha q25 / max", "alpha median / max", "alpha q75 / max"]
D_NAMES = ["share of neurons with a = b = out", "phase: resultant", "phase: mean cos", "phase: resultant, size-weighted",
           "phase: mean cos, size-weighted", "share within 45° (of agreeing)", "share within 45° (of all neurons)",
           "size share within 45°", "periodic: share of neurons", "periodic: resultant", "periodic: share within 45°"]
NAMES = {"base": BASE_NAMES, "A": A_NAMES, "B": B_NAMES, "D": D_NAMES}


def neuron_size(t):
    """A neuron's contribution scale, as in analyze_freq.run_metrics: |input weights| x |output weights|."""
    return np.sqrt(t["norm_a"] ** 2 + t["norm_b"] ** 2) * t["norm_c"]


def progress_features(t):
    """Family A, from analyze_freq.neuron_table(): per-frequency counts and strengths, summarized over frequencies."""
    size = neuron_size(t)
    committed = t["k_a"] == t["k_b"]                              # both input halves peak at the same frequency
    read_out = committed & (t["k_a"] == t["k_c"])                 # ... and so do the output weights
    periodic = committed & (np.minimum(t["share_a"], t["share_b"]) >= STRONG_SHARE)
    strength = size * np.minimum(t["share_a"], t["share_b"]) / size.sum()
    per_freq = lambda keep, weights=None: np.bincount(t["k_a"][keep], weights=None if weights is None else weights[keep],
                                                     minlength=N_FREQ + 1)[1:]
    vectors = [per_freq(committed), per_freq(read_out), per_freq(periodic), per_freq(committed, strength), per_freq(read_out, strength)]
    feats = [q for v in vectors for q in np.quantile(v, QUANTILES)]
    feats += [float((v > 0).sum()) for v in vectors[:3]]
    return np.array(feats, float)


def function_features(W_in, W_out):
    """Family B, from analyze_freq.logit_spectrum(): how much of the logits is the ideal function, and how evenly."""
    alpha, share = logit_spectrum(W_in, W_out)
    pos, top = np.clip(alpha, 0, None), max(float(alpha.max()), 1e-300)
    return np.array([share, np.log(max(share, 1e-300)), pos.sum() ** 2 / max((pos ** 2).sum(), 1e-300),
                     float((alpha > 0.1 * top).sum()), np.log(max(float(alpha.mean()), 1e-300)), np.log(top),
                     float((alpha > 0).mean()), alpha.min() / top] + list(np.quantile(alpha, [0.1, 0.25, 0.5, 0.75]) / top))


def phase_features(t):
    """Family D: how well neurons satisfy phi_a + phi_b = phi_out (the mismatch is 0 when they do)."""
    size = neuron_size(t)
    agree = (t["k_a"] == t["k_b"]) & (t["k_a"] == t["k_c"])
    periodic = agree & (np.minimum(np.minimum(t["share_a"], t["share_b"]), t["share_c"]) >= STRONG_SHARE)
    mismatch = np.angle(np.exp(1j * (t["phase_a"] + t["phase_b"] - t["phase_c"])))       # wrapped to (-pi, pi]
    aligned = agree & (np.abs(mismatch) < TOLERANCE)

    def resultant(keep, weights=None):
        """Length of the mean unit vector (1 = all mismatches equal) and the mean cosine (1 = all zero)."""
        if not keep.any():
            return 0.0, 0.0
        w = np.ones(keep.sum()) if weights is None else weights[keep]
        z = (w * np.exp(1j * mismatch[keep])).sum() / w.sum()
        return float(np.abs(z)), float(z.real)

    plain, weighted, strong = resultant(agree), resultant(agree, size), resultant(periodic)
    return np.array([agree.mean(), plain[0], plain[1], weighted[0], weighted[1],
                     aligned.sum() / max(agree.sum(), 1), aligned.mean(), size[aligned].sum() / size.sum(),
                     periodic.mean(), strong[0], (periodic & aligned).sum() / max(periodic.sum(), 1)])


def run_features(run, steps):
    """Every family for one run at every snapshot step: {family: [n_steps, n_features]}.
    run: dict with W_in[s], W_out[s] (float32 arrays) and logged[s], as built by analyze_early.runs_table()."""
    out = {k: [] for k in NAMES}
    for s in steps:
        W_in, W_out = run["W_in"][s].astype(np.float64), run["W_out"][s].astype(np.float64)
        t = neuron_table(W_in, W_out)
        out["base"].append(features(run, s)["neuron"])
        out["A"].append(progress_features(t))
        out["D"].append(phase_features(t))
        # at step 0 the function is noise around zero, and B is not used there
        out["B"].append(function_features(W_in, W_out) if s > 0 else np.full(len(B_NAMES), np.nan))
    return {k: np.array(v) for k, v in out.items()}


# ---------- loading ----------

def stack(per_run):
    return {k: np.stack([f[k] for f in per_run]) for k in NAMES}        # [runs, steps, features]


def grid_features(step4, step3):
    """The 256 grid runs of step 4 (a), one block of 64 at a time."""
    blocks = sorted(int(p.name[5:].split(".")[0]) for p in step4.glob("early*.snaps.pt"))
    y, masks, inits, feats, steps = [], [], [], [], None
    for b in blocks:
        runs = runs_table(step4, step3, [b])
        steps = sorted(runs[0]["W_in"])
        for g in runs:
            y.append(g["lt"]), masks.append(g["mask"]), inits.append(g["init"])
            feats.append(run_features(g, steps))
        print(f"grid block {b}: {len(runs)} runs done", flush=True)
    return dict(y=np.array(y), mask=np.array(masks), init=np.array(inits), steps=np.array(steps)), stack(feats)


def copy_features(step4b):
    """The 404 copies of the step-4 follow-up (full{0..3}): weights and t95 from the same run."""
    blocks = sorted(int(p.name[4:].split(".")[0]) for p in step4b.glob("full*.snaps.pt"))
    lt, cell, kind, pair, feats = [], [], [], [], []
    for b in blocks:
        meta, L = json.load(open(step4b / f"full{b}.json")), np.load(step4b / f"full{b}.npz")
        S = torch.load(step4b / f"full{b}.snaps.pt")
        steps = list(S["step"])
        idx = {s: int(np.searchsorted(L["step"], s)) for s in steps}
        for r, rep in enumerate(meta["replicas"]):
            run = dict(logged={s: {k: float(L[k][i, r]) for k in LOGGED} for s, i in idx.items()},
                       W_in={s: S["W_in"][j, r].float().numpy() for j, s in enumerate(steps)},
                       W_out={s: S["W_out"][j, r].float().numpy() for j, s in enumerate(steps)})
            lt.append(log_t95(L, r)), cell.append(b), kind.append(rep["kind"])
            pair.append(rep["pair"] if rep["kind"] in ("drop", "drop_ulp") else -1)     # which pair was removed
            feats.append(run_features(run, steps))
        del S
        print(f"copies, cell {b}: {len(meta['replicas'])} copies done", flush=True)
    return dict(lt=np.array(lt), cell=np.array(cell), kind=np.array(kind), pair=np.array(pair)), stack(feats)


def late_nudges(step4b):
    """rms of ln t95(nudged at step k) - ln t95(base) from the late{0..3} batches: {k: (rms, n)}."""
    d = {}
    for js in sorted(step4b.glob("late*.json")):
        meta, L = json.load(open(js)), np.load(js.with_suffix(".npz"))
        for r, rep in enumerate(meta["replicas"]):
            if rep["kind"] == "ulp":
                d.setdefault(rep["at"], []).append(log_t95(L, r) - log_t95(L, 0))
    return {k: (float(np.sqrt(np.mean(np.square(v)))), len(v)) for k, v in sorted(d.items())}


def load_everything(step4b, step4, step3):
    cache = step4b / "features.npz"
    if cache.exists():
        Z = np.load(cache)
        grid = {k: Z[f"grid_{k}"] for k in ("y", "mask", "init", "steps")}
        copies = {k: Z[f"copy_{k}"] for k in ("lt", "cell", "kind", "pair")}
        return grid, {k: Z[f"gridX_{k}"] for k in NAMES}, copies, {k: Z[f"copyX_{k}"] for k in NAMES}
    grid, Xg = grid_features(step4, step3)
    copies, Xc = copy_features(step4b)
    np.savez_compressed(cache, **{f"grid_{k}": v for k, v in grid.items()}, **{f"gridX_{k}": v for k, v in Xg.items()},
                        **{f"copy_{k}": v for k, v in copies.items()}, **{f"copyX_{k}": v for k, v in Xc.items()})
    return grid, Xg, copies, Xc


# ---------- feature sets ----------

def feature_sets(X, j):
    """Every feature set at snapshot index j (j >= 1; index 0 is step 0). X: {family: [runs, steps, features]}."""
    now = lambda *fams: np.concatenate([X[f][:, j] for f in fams], 1)
    growth = lambda *fams: np.concatenate([X[f][:, j] - X[f][:, j - 1] for f in fams], 1)
    so_far = lambda *fams: np.concatenate([X[f][:, i] for i in range(1, j + 1) for f in fams], 1)
    return {
        "base (step 4's per-neuron features)": now("base"),
        "A  per-frequency progress": now("A"),
        "base + A": now("base", "A"),
        "B  function spectrum": now("B"),
        "base + B": now("base", "B"),
        "D  phase alignment": now("D"),
        "base + D": now("base", "D"),
        "C1 base and its growth": np.concatenate([now("base"), growth("base")], 1),
        "C2 A and its growth": np.concatenate([now("A"), growth("A")], 1),
        "C3 base at every snapshot so far": so_far("base"),
        "C4 base + A at every snapshot so far": so_far("base", "A"),
        "E  base + A + B + D": now("base", "A", "B", "D"),
        "E+ E with the growth of base and A": np.concatenate([now("base", "A", "B", "D"), growth("base", "A")], 1),
    }


# ---------- evaluation ----------

def fit(X, y, train, folds, alphas):
    """analyze_step4b.fit_ridge with the penalty grid as an argument; also returns the penalty chosen."""
    sse = np.zeros(len(alphas))
    for tr, te in folds:
        for a, alpha in enumerate(alphas):
            sse[a] += ((ridge(X[tr], y[tr], alpha)(X[te]) - y[te]) ** 2).sum()
    best = alphas[int(np.argmin(sse))]
    return ridge(X[train], y[train], best), best


def evaluate(Xg, y, masks, inits, Xc, d, cell, alphas=WIDE):
    """The three protocols of analyze_step4b.part_a for one feature set at one snapshot step.
    Returns R^2 and Spearman for each, the neighbour predictions (centered within cell), and the penalties chosen."""
    keep = Xg.std(0) > 0
    Xg, Xc = Xg[:, keep], Xc[:, keep]
    cells, chosen = np.unique(cell), []
    # across runs: out-of-fold over the grid
    oof = np.empty_like(y)
    for tr, te in crossed_folds(masks, inits):
        model, a = fit(Xg, y, tr, list(crossed_folds(masks, inits, n=3, idx=tr)), alphas)
        oof[te] = model(Xg[te])
    across = (float(1 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum()), spearman(oof, y))
    # grid model: fit on every grid run, applied to the copies
    model, a = fit(Xg, y, np.arange(len(y)), list(crossed_folds(masks, inits)), alphas)
    chosen.append(a)
    pred_grid = center_by(model(Xc), cell)
    # refit on within-cell differences, one cell held out
    Xw = np.column_stack([center_by(Xc[:, j], cell) for j in range(Xc.shape[1])])
    pred_refit = np.empty_like(d)
    for b in cells:
        tr, te = np.where(cell != b)[0], np.where(cell == b)[0]
        model, a = fit(Xw, d, tr, [(tr[cell[tr] != c], tr[cell[tr] == c]) for c in cells if c != b], alphas)
        chosen.append(a)
        pred_refit[te] = model(Xw[te])
    pred_refit = center_by(pred_refit, cell)
    by_cell = lambda pred: [r2(d[cell == b], pred[cell == b]) for b in cells]
    return dict(n_features=int(keep.sum()), across=across, chosen=chosen,
                grid=(r2(d, pred_grid), spearman(pred_grid, d), by_cell(pred_grid), pred_grid),
                refit=(r2(d, pred_refit), spearman(pred_refit, d), by_cell(pred_refit), pred_refit))


def paired_interval(d, cell, pred, pred_base):
    """95% interval of R^2(pred) - R^2(pred_base): copies resampled within each cell, predictions held fixed."""
    gain = (d - pred_base) ** 2 - (d - pred) ** 2                 # per copy: squared error saved against the baseline
    rows = [np.where(cell == b)[0] for b in np.unique(cell)]
    diffs = []
    for _ in range(N_BOOT):
        pick = np.concatenate([RNG.choice(r, len(r)) for r in rows])
        diffs.append(gain[pick].sum() / (d[pick] ** 2).sum())
    return tuple(np.percentile(diffs, [2.5, 97.5]))


def reproduce(Xg, grid, Xc, copies, d, steps):
    """The published rows, recomputed with the earlier scripts' own fitting code and penalty grid."""
    y, masks, inits, cell = grid["y"], grid["mask"], grid["init"], copies["cell"]
    rows = {k: [] for k in PUBLISHED}
    for j in range(1, len(steps)):
        G, C = Xg["base"][:, j], Xc["base"][:, j]
        keep = G.std(0) > 0
        G, C = G[:, keep], C[:, keep]
        oof = np.empty_like(y)
        for tr, te in crossed_folds(masks, inits):
            oof[te] = fit_ridge(G, y, tr, list(crossed_folds(masks, inits, n=3, idx=tr)))(G[te])
        rows["across runs"].append(float(1 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
        model = fit_ridge(G, y, np.arange(len(y)), list(crossed_folds(masks, inits)))
        rows["grid model"].append(r2(d, center_by(model(C), cell)))
        Xw = np.column_stack([center_by(C[:, i], cell) for i in range(C.shape[1])])
        ref = np.empty_like(d)
        for b in np.unique(cell):
            tr, te = np.where(cell != b)[0], np.where(cell == b)[0]
            ref[te] = fit_ridge(Xw, d, tr, [(tr[cell[tr] != c], tr[cell[tr] == c]) for c in np.unique(cell) if c != b])(Xw[te])
        rows["refit"].append(r2(d, center_by(ref, cell)))
    return rows


# ---------- report ----------

def ceiling_section(step4b, copies, d, steps, md):
    lt, cell, kind, pair = copies["lt"], copies["cell"], copies["kind"], copies["pair"]
    v = float(np.mean(d ** 2))                                    # within-cell variance of ln t95
    diffs = []                                                    # nudge at step 0: against the same copy without it
    for b in np.unique(cell):
        base = lt[(cell == b) & (kind == "base")][0]
        diffs += list(lt[(cell == b) & (kind == "ulp")] - base)
        for q in np.unique(pair[(cell == b) & (kind == "drop_ulp")]):
            diffs.append(lt[(cell == b) & (kind == "drop_ulp") & (pair == q)][0] - lt[(cell == b) & (kind == "drop") & (pair == q)][0])
    n0 = float(np.sqrt(np.mean(np.square(diffs))))
    md += ["## Ceiling from rounding noise", "",
           f"Within-cell sd of ln t95 over the {len(d)} copies: {np.sqrt(v):.4f}. A one-float-step nudge moves ln t95 by rms n; "
           "the share of the within-cell variance left explainable is 1 − n² / (2 × within-cell variance).", "",
           "| nudge at step | nudged copies | rms n | explainable share |", "|---|---|---|---|",
           f"| 0 (same batches as the copies) | {len(diffs)} | {n0:.4f} | {1 - n0 ** 2 / (2 * v):.2f} |"]
    late = late_nudges(step4b)
    for k, (n, count) in late.items():
        md.append(f"| {k:,} (late batches) | {count} | {n:.4f} | {1 - n ** 2 / (2 * v):.2f} |")
    md += ["", "A predictor reading the weights at step s is limited by nudges made at step s, not at step 0: by then the weights "
           "already show most of what an earlier nudge did. With 12 nudges per step, n is known to about ±20%.", ""]


def main(step4b_dir, step4_dir, step3_dir):
    step4b, step4, step3 = pathlib.Path(step4b_dir), pathlib.Path(step4_dir), pathlib.Path(step3_dir)
    grid, Xg, copies, Xc = load_everything(step4b, step4, step3)
    steps = [int(s) for s in grid["steps"]]
    assert np.isfinite(copies["lt"]).all() and np.isfinite(grid["y"]).all()
    cell = copies["cell"]
    d = center_by(copies["lt"], cell)
    y, masks, inits = grid["y"], grid["mask"], grid["init"]
    md = ["# Step 4 follow-up, part C: richer early features for the scrambled part", "",
          f"{len(d)} copies in {len(np.unique(cell))} cells (sd of ln t95 within cell {d.std():.4f}); {len(y)} grid runs "
          f"(sd {y.std():.4f}). Snapshot steps {', '.join(f'{s:,}' for s in steps[1:])}. Definitions and the rule for "
          "\"beats the baseline\" are at the top of analyze_step4c.py.", ""]

    # 1. the published numbers, with the earlier code path
    rep = reproduce(Xg, grid, Xc, copies, d, steps)
    ok = all(round(v, 2) == p for k in PUBLISHED for v, p in zip(rep[k], PUBLISHED[k]))
    md += ["## Check: the published baseline rows", "",
           "| protocol | " + " | ".join(f"step {s:,}" for s in steps[1:]) + " | published (README, step 4 follow-up) |", "|---" * (len(steps) + 1) + "|"]
    md += [f"| {k} | " + " | ".join(f"{v:.3f}" for v in rep[k]) + " | " + " / ".join(f"{p:.2f}" for p in PUBLISHED[k]) + " |" for k in PUBLISHED]
    md += ["", "Reproduced to the two published decimals." if ok else "**NOT reproduced: stop here.**", ""]
    if not ok:
        (step4b / "SUMMARY_features.md").write_text("\n".join(md) + "\n")
        raise SystemExit("\n".join(md))

    ceiling_section(step4b, copies, d, steps, md)

    # 2. every feature set at every snapshot step
    res = {}
    for j in range(1, len(steps)):
        G, C = feature_sets(Xg, j), feature_sets(Xc, j)
        for name in G:
            res[name, steps[j]] = evaluate(G[name], y, masks, inits, C[name], d, cell)
        print(f"step {steps[j]}: evaluated {len(G)} feature sets", flush=True)
    names = list(feature_sets(Xg, 1))
    base = names[0]
    wins = {}
    for proto, title, note in (("grid", "Between one-pair neighbours, model fit on the grid runs",
                                "R² of the copies' ln t95, centered within cell."),
                               ("refit", "Between one-pair neighbours, model refit on neighbour differences (one cell held out)",
                                "R² over the four held-out cells together.")):
        md += [f"## {title}", "", note + " In brackets: the difference from the baseline with its 95% interval (paired bootstrap over copies). "
               "✓ marks a set that beats the baseline by the rule (higher in all four cells and interval above zero).", "",
               "| feature set | features | " + " | ".join(f"step {s:,}" for s in steps[1:]) + " |", "|---" * (len(steps) + 1) + "|"]
        for name in names:
            cells_txt = []
            for s in steps[1:]:
                R, B = res[name, s][proto], res[base, s][proto]
                if name == base:
                    cells_txt.append(f"**{R[0]:.3f}**")
                    continue
                lo, hi = paired_interval(d, cell, R[3], B[3])
                win = all(a > b for a, b in zip(R[2], B[2])) and lo > 0
                wins[name, s, proto] = win
                cells_txt.append(f"{R[0]:.3f} ({R[0] - B[0]:+.3f}, {lo:+.3f} to {hi:+.3f}){' ✓' if win else ''}")
            n_feat = sorted({res[name, s]["n_features"] for s in steps[1:]})
            md.append(f"| {name} | {n_feat[0] if len(n_feat) == 1 else f'{n_feat[0]}–{n_feat[-1]}'} | " + " | ".join(cells_txt) + " |")
        md += ["", "The same numbers cell by cell (cells 0 / 1 / 2 / 3), to show the scatter:", "",
               "| feature set | " + " | ".join(f"step {s:,}" for s in steps[1:]) + " |", "|---" * len(steps) + "|"]
        md += [f"| {name} | " + " | ".join(" / ".join(f"{v:.2f}" for v in res[name, s][proto][2]) for s in steps[1:]) + " |" for name in names]
        md.append("")
    md += ["## Across unrelated runs (reference)", "", "Out-of-fold R² over the 256 grid runs (Spearman in brackets).", "",
           "| feature set | " + " | ".join(f"step {s:,}" for s in steps[1:]) + " |", "|---" * len(steps) + "|"]
    md += [f"| {name} | " + " | ".join(f"{res[name, s]['across'][0]:.2f} ({res[name, s]['across'][1]:+.2f})" for s in steps[1:]) + " |" for name in names]

    # 3. verdict by the rule
    md += ["", "## Verdict by the rule", ""]
    passed = {name: [(s, proto) for s in steps[1:] for proto in ("grid", "refit") if wins[name, s, proto]] for name in names[1:]}
    total = sum(len(v) for v in passed.values())
    md.append(f"{total} of {len(wins)} comparisons pass (higher than the baseline in all four cells, interval above zero).")
    for name, v in passed.items():
        if v:
            md.append(f"- {name}: " + ", ".join(f"step {s:,} ({'grid model' if proto == 'grid' else 'refit'})" for s, proto in v))
    both = [name for name, v in passed.items() if sum(1 for s in steps[1:] if (s, "grid") in v and (s, "refit") in v) >= 3]
    md += ["", ("Sets that pass under both protocols at three or four of the four steps: " + "; ".join(both) + ".") if both else
           "No set passes under both protocols at three or more of the four steps, so none counts as beating the baseline.", ""]

    # 4. single features
    all_names = [f"{fam}: {n}" for fam in NAMES for n in NAMES[fam]]
    md += ["## Single features", "",
           "Spearman of each feature with ln t95, no fitting: between neighbours (feature and ln t95 centered within cell, 404 copies) and "
           "across the grid runs. The six features with the largest |Spearman| between neighbours at each step.", "",
           "| step | feature | between neighbours | across runs |", "|---|---|---|---|"]
    for j in range(1, len(steps)):
        C = np.concatenate([Xc[f][:, j] for f in NAMES], 1)
        G = np.concatenate([Xg[f][:, j] for f in NAMES], 1)
        rho = np.array([spearman(center_by(C[:, i], cell), d) if np.ptp(C[:, i]) > 0 else 0.0 for i in range(C.shape[1])])
        for i in np.argsort(-np.abs(rho))[:6]:
            md.append(f"| {steps[j]:,} | {all_names[i]} | {rho[i]:+.2f} | {spearman(G[:, i], y) if np.ptp(G[:, i]) > 0 else 0.0:+.2f} |")
    best = {fam: [] for fam in NAMES}
    for j in range(1, len(steps)):
        for fam in NAMES:
            C = Xc[fam][:, j]
            best[fam].append(max(abs(spearman(center_by(C[:, i], cell), d)) for i in range(C.shape[1]) if np.ptp(C[:, i]) > 0))
    md += ["", "Largest |Spearman| between neighbours of any single feature in each family:", "",
           "| family | " + " | ".join(f"step {s:,}" for s in steps[1:]) + " |", "|---" * len(steps) + "|"]
    md += [f"| {fam} ({len(NAMES[fam])} features) | " + " | ".join(f"{v:.2f}" for v in best[fam]) + " |" for fam in NAMES]

    # 5. penalties
    top = sum(a == WIDE[-1] for r in res.values() for a in r["chosen"])
    old_top = sum(a > ALPHAS[-1] for r in res.values() for a in r["chosen"])
    n_fits = sum(len(r["chosen"]) for r in res.values())
    md += ["", "## Penalties", "",
           f"Of the {n_fits} neighbour models (one grid model and four refits per set and step), {old_top} chose a penalty above the "
           f"earlier grid's top (10^4) and {top} chose the top of the extended grid (10^6). The baseline with the extended grid: "
           + ", ".join(f"{res[base, s]['grid'][0]:.3f} / {res[base, s]['refit'][0]:.3f}" for s in steps[1:])
           + " (grid model / refit at each step; compare the check above).", ""]
    (step4b / "SUMMARY_features.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:4])
