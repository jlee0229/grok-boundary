"""Step 4 (a): how early do a run's weights predict its grokking time?

    python analyze_early.py runs/kaggle_step4/runs/step4 runs/kaggle_step3/runs/variance

Inputs: early{0..3}.{json,npz,snaps.pt} from step4.py (replays of step 3's 16 x 16 grid at fraction 0.30,
first 3,000 steps, weights saved at steps 0, 500, 1000, 2000, 3000) and step 3's grid{0..3} (the same
runs trained to the end: their t95, final weights, and logs for the replay check).

1. Replay check. Every logged number of the replay must equal step 3's at the same step; otherwise
   the snapshots are not the trajectories whose t95 we know.
2. Features of each run at each snapshot step s:
     logged    what a training log already shows: train/test loss and accuracy, median train
               margin, weight norms
     fourier (summed)  how the weights' power, summed over neurons, is spread over the 48 nonzero
               frequencies of Z_97, for the a-embedding (rows 0..96 of W_in), the b-embedding (rows
               97..193) and the unembedding (W_out). Each run picks its own frequencies, so only
               permutation-free summaries are used: concentration (inverse participation ratio), share
               in the top 1 and top 3 frequencies, and the sorted top-8 shares. Computed for the weights
               themselves and for their learned part, W_s - (1 - lr*wd)^s W_0 (AdamW shrinks the init by
               that factor).
     fourier (per neuron)  the same question asked of each hidden neuron separately. A grokked network
               here is periodic neuron by neuron (each neuron's embedding sits mostly at one frequency)
               while the neurons together use all 48 frequencies, so the summed spectrum stays nearly
               flat. Features: quantiles over neurons of the share of a neuron's power at its top
               frequency, for the three matrices, and how often a neuron's top frequency agrees between
               its a-embedding, b-embedding and unembedding.
3. Prediction of ln t95 for runs whose mask AND init were both left out of the fit: 4 x 4 crossed
   folds (hold out 4 masks x 4 inits, fit on the 12 x 12 runs that share neither), ridge regression
   with the penalty chosen by the same kind of crossed split inside the training runs. Reported as
   R^2 and Spearman of the out-of-fold predictions over all 256 runs.
   Ceiling: step 3 found rounding noise injected at step k moves t95 by an amount that keeps 95%
   (k = 0), 96% (100), 99% (1000) of a run's place, so no predictor at step s can do better than that.
4. Diagnostic (uses the end state, so it is not a predictor): what share of the learned part's power
   at step s already sits in the frequencies the run ends up using?

Writes SUMMARY.md and early.png into the step-4 run directory.
"""
import json
import pathlib
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_boundary import crossing

P, LR, WD = 97, 1e-3, 1.0
CEILING = {0: 0.95, 100: 0.96, 1000: 0.99, 10_000: 1.00}       # step 3: share of a run's place kept after a nudge at k
ALPHAS = 10.0 ** np.arange(-2, 4.5, 0.5)
LOGGED = ["test_loss", "train_loss", "test_acc", "train_acc", "margin_med", "l2_in", "l2_out"]


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------- loading ----------

def load_block(d, name):
    meta = json.load(open(d / f"{name}.json"))
    return meta, np.load(d / f"{name}.npz")


def replay_check(step4, step3, blocks):
    """Largest |replay - original| over every logged quantity and every step both logged."""
    worst = {}
    for b in blocks:
        _, R = load_block(step4, f"early{b}")
        _, O = load_block(step3, f"grid{b}")
        common = np.intersect1d(R["step"], O["step"])
        ir, io = np.searchsorted(R["step"], common), np.searchsorted(O["step"], common)
        for k in R.files:
            if k == "step":
                continue
            worst[k] = max(worst.get(k, 0.0), float(np.nanmax(np.abs(R[k][ir] - O[k][io]))))
        worst["_steps_compared"] = int(len(common))
    return worst


def runs_table(step4, step3, blocks):
    """One record per run: mask, init, t95 (from step 3), logged values at the snapshot steps,
    snapshot weights and the final weights (from step 3)."""
    runs = []
    for b in blocks:
        meta, L = load_block(step4, f"early{b}")
        _, O = load_block(step3, f"grid{b}")
        S = torch.load(step4 / f"early{b}.snaps.pt")
        F = torch.load(step3 / f"grid{b}.final.pt")
        reps3 = json.load(open(step3 / f"grid{b}.json"))["replicas"]
        for r, rep in enumerate(meta["replicas"]):
            assert (rep["mask_seed"], rep["init_seed"]) == (reps3[r]["mask_seed"], reps3[r]["init_seed"])
            idx = {s: int(np.searchsorted(L["step"], s)) for s in S["step"]}
            runs.append(dict(
                mask=rep["mask_seed"], init=rep["init_seed"], lt=np.log(crossing(O["step"], O["test_acc"][:, r]) or np.nan),
                logged={s: {k: float(L[k][i, r]) for k in LOGGED} for s, i in idx.items()},
                W_in={s: S["W_in"][j, r].float().numpy() for j, s in enumerate(S["step"])},
                W_out={s: S["W_out"][j, r].float().numpy() for j, s in enumerate(S["step"])},
                final_in=F["W_in"][r].numpy(), final_out=F["W_out"][r].numpy()))
    return runs


# ---------- features ----------

def spectrum(W_in, W_out):
    """Power per frequency k = 1..48 for the a-embedding, b-embedding and unembedding: [3, 48].
    rfft along the token axis; frequency k and p - k are the same real frequency."""
    mats = [W_in[:P], W_in[P:], W_out.T]                  # each [97, width]
    return np.stack([(np.abs(np.fft.rfft(M, axis=0)) ** 2).sum(-1)[1:] for M in mats])


def spectral_summary(power):
    """Permutation-free summaries of a [3, 48] power spectrum: 3 x (IPR, top1, top3, 8 sorted shares)."""
    share = power / power.sum(-1, keepdims=True)
    srt = -np.sort(-share, axis=-1)
    feats = [48 * (share ** 2).sum(-1), srt[:, 0], srt[:, :3].sum(-1)]   # IPR x 48: 1 = flat, 48 = one frequency
    return np.concatenate([np.stack(feats, -1), srt[:, :8]], -1).ravel()


def per_neuron(W_in, W_out):
    """Per-neuron Fourier concentration: [3 matrices x (top-1 share at quantiles 25/50/75/90, mean IPR/48)]
    plus agreement of the neurons' top frequency between a and b, and between a and the unembedding."""
    tops, feats = [], []
    for M in (W_in[:P], W_in[P:], W_out.T):              # [97, width]: column n is neuron n
        pw = (np.abs(np.fft.rfft(M, axis=0)) ** 2)[1:]    # [48, width]
        share = pw / pw.sum(0, keepdims=True)
        top1 = share.max(0)
        feats += list(np.quantile(top1, [0.25, 0.5, 0.75, 0.9])) + [float((share ** 2).sum(0).mean())]
        tops.append(share.argmax(0))
    feats += [float(np.mean(tops[0] == tops[1])), float(np.mean(tops[0] == tops[2]))]
    return np.array(feats)


def features(run, s):
    shrink = (1 - LR * WD) ** s
    learned_in = run["W_in"][s] - shrink * run["W_in"][0]
    learned_out = run["W_out"][s] - shrink * run["W_out"][0]
    lg = run["logged"][s]
    logged = [np.log(lg["test_loss"]), np.log(lg["train_loss"]), lg["test_acc"], lg["train_acc"],
              lg["margin_med"], np.log(lg["l2_in"]), np.log(lg["l2_out"])]
    four_w = spectral_summary(spectrum(run["W_in"][s], run["W_out"][s]))
    four_l = spectral_summary(spectrum(learned_in, learned_out)) if s > 0 else np.zeros_like(four_w)
    neur_w = per_neuron(run["W_in"][s], run["W_out"][s])
    neur_l = per_neuron(learned_in, learned_out) if s > 0 else np.zeros_like(neur_w)
    return {"logged": np.array(logged), "fourier": np.concatenate([four_w, four_l]),
            "neuron": np.concatenate([neur_w, neur_l])}


def key_share(run, s, n_key=6):
    """Diagnostic: share of the learned part's power at step s in the n_key frequencies that carry the
    most power in the run's final a-embedding."""
    final = spectrum(run["final_in"], run["final_out"])[0]
    key = np.argsort(-final)[:n_key]
    shrink = (1 - LR * WD) ** s
    pw = spectrum(run["W_in"][s] - shrink * run["W_in"][0], run["W_out"][s] - shrink * run["W_out"][0])
    return float(pw[:, key].sum() / pw.sum()), float(final[key].sum() / final.sum())


# ---------- crossed-fold ridge ----------

def ridge(Xtr, ytr, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd <= 1e-9 * (np.abs(mu) + 1)] = np.inf     # (near-)constant in the training runs: leave the feature out
    Z, ym = (Xtr - mu) / sd, ytr.mean()
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (ytr - ym))
    return lambda X: ((X - mu) / sd) @ w + ym


def crossed_folds(masks, inits, n=4, idx=None):
    """Yield (train, test) index arrays: test = masks in fold i AND inits in fold j; train = runs that
    share neither a mask nor an init with the test block."""
    idx = np.arange(len(masks)) if idx is None else idx
    um, ui = np.unique(masks[idx]), np.unique(inits[idx])
    fm, fi = np.array_split(um, n), np.array_split(ui, n)
    for i in range(n):
        for j in range(n):
            te = idx[np.isin(masks[idx], fm[i]) & np.isin(inits[idx], fi[j])]
            tr = idx[~np.isin(masks[idx], fm[i]) & ~np.isin(inits[idx], fi[j])]
            yield tr, te


def predict_out_of_fold(X, y, masks, inits):
    pred = np.empty_like(y)
    for tr, te in crossed_folds(masks, inits):
        sse = np.zeros(len(ALPHAS))
        for itr, ite in crossed_folds(masks, inits, n=3, idx=tr):       # choose the penalty inside the training runs
            for a, alpha in enumerate(ALPHAS):
                sse[a] += ((ridge(X[itr], y[itr], alpha)(X[ite]) - y[ite]) ** 2).sum()
        pred[te] = ridge(X[tr], y[tr], ALPHAS[int(np.argmin(sse))])(X[te])
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return float(r2), spearman(pred, y)


# ---------- report ----------

def main(step4_dir, step3_dir):
    step4, step3 = pathlib.Path(step4_dir), pathlib.Path(step3_dir)
    blocks = sorted(int(p.name.split(".")[0][5:]) for p in step4.glob("early*.snaps.pt"))
    if not blocks:
        raise SystemExit(f"no early*.snaps.pt in {step4}")
    lines = ["# Step 4 (a): predicting grokking time from early training", ""]
    worst = replay_check(step4, step3, blocks)
    n_cmp = worst.pop("_steps_compared")
    exact = all(v == 0 for v in worst.values())
    lines += ["## Replay check", "",
              f"Blocks {blocks}: largest difference between the replay and step 3 over {n_cmp} logged steps and "
              f"{len(worst)} logged quantities: {max(worst.values()):.3g} " +
              ("(identical: the snapshots are step 3's trajectories)." if exact else
               "(NOT identical: the snapshots are not exactly step 3's runs; treat results with care)."), ""]

    runs = runs_table(step4, step3, blocks)
    y = np.array([r["lt"] for r in runs])
    masks, inits = np.array([r["mask"] for r in runs]), np.array([r["init"] for r in runs])
    steps = sorted(runs[0]["W_in"])
    lines += [f"{len(runs)} runs, fraction 0.30. sd of ln t95 = {y.std():.4f}; median t95 = {np.exp(np.median(y)):,.0f} steps.", ""]

    # single features: Spearman with ln t95, no fitting
    lines += ["## Single logged quantities (Spearman with ln t95, all runs)", "",
              "| step | " + " | ".join(LOGGED) + " |", "|---" * (len(LOGGED) + 1) + "|"]
    for s in steps:
        F = np.array([features(r, s)["logged"] for r in runs])
        lines.append(f"| {s} | " + " | ".join(f"{spearman(F[:, j], y):+.2f}" for j in range(F.shape[1])) + " |")
    lines.append("")
    names = [n for m in ("a", "b", "out") for n in [f"{m} top1 q25", f"{m} top1 q50", f"{m} top1 q75", f"{m} top1 q90", f"{m} IPR"]]
    names += ["top freq a = b", "top freq a = out"]
    lines += ["## Per-neuron Fourier concentration of the weights (Spearman with ln t95, all runs)", "",
              "| step | median top-1 share (a) | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
    for s in steps:
        Fn = np.array([per_neuron(r["W_in"][s], r["W_out"][s]) for r in runs])
        lines.append(f"| {s} | {np.median(Fn[:, 1]):.3f} | " + " | ".join(f"{spearman(Fn[:, j], y):+.2f}" for j in range(Fn.shape[1])) + " |")
    lines.append("")

    # out-of-fold prediction
    sets = {"logged": lambda f: f["logged"], "fourier (summed)": lambda f: f["fourier"],
            "fourier (per neuron)": lambda f: f["neuron"],
            "logged + per neuron": lambda f: np.concatenate([f["logged"], f["neuron"]])}
    feats = {(i, s): features(r, s) for i, r in enumerate(runs) for s in steps}
    res = {}
    for name, pick in sets.items():
        for s in steps:
            X = np.array([pick(feats[i, s]) for i in range(len(runs))])
            X = X[:, X.std(0) > 0]                      # e.g. the learned part is exactly 0 at step 0
            res[name, s] = predict_out_of_fold(X, y, masks, inits) if X.shape[1] else (np.nan, np.nan)
    lines += ["## Predicting ln t95 for held-out masks and inits (ridge, 4 x 4 crossed folds)", "",
              "R² of the out-of-fold predictions (Spearman in brackets). 0 = no better than the mean.", "",
              "| step | " + " | ".join(sets) + " | ceiling (step 3) |", "|---" * (len(sets) + 2) + "|"]
    for s in steps:
        ceil = max((v for k, v in CEILING.items() if k <= s), default=np.nan)
        lines.append(f"| {s} | " + " | ".join(f"{res[n, s][0]:.2f} ({res[n, s][1]:+.2f})" for n in sets) +
                     f" | ≈{ceil:.2f} |")
    lines.append("")

    # diagnostic: is the final circuit already visible?
    lines += ["## Diagnostic: is the final circuit already visible? (uses the end state)", "",
              "Share of the learned part's power at step s that sits in the 6 frequencies carrying most of the "
              "run's final a-embedding power (6 of 48 frequencies = 0.125 if spread evenly), and its Spearman with ln t95.", "",
              "| step | median share | Spearman with ln t95 |", "|---|---|---|"]
    final_share = None
    for s in steps[1:]:
        ks = np.array([key_share(r, s) for r in runs])
        final_share = ks[:, 1]
        lines.append(f"| {s} | {np.median(ks[:, 0]):.3f} | {spearman(ks[:, 0], y):+.2f} |")
    if final_share is not None:
        lines += ["", f"At the end, those 6 frequencies hold a median {np.median(final_share):.2f} of the a-embedding's power.", ""]

    # figure
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name in sets:
        ax.plot(steps, [res[name, s][0] for s in steps], marker="o", label=name)
    ax.plot(steps, [max(v for k, v in CEILING.items() if k <= s) for s in steps], color="gray", lw=1, label="ceiling (rounding noise)")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("training step of the snapshot"), ax.set_ylabel("out-of-fold R² for ln t95")
    ax.set_title(f"Predicting grokking time (median t95 ≈ {np.exp(np.median(y)):,.0f} steps)", fontsize=10)
    ax.legend(fontsize=8), fig.tight_layout(), fig.savefig(step4 / "early.png", dpi=130)

    (step4 / "SUMMARY_early.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:3])
