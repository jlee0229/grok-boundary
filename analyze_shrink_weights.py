"""Step 5 follow-up: at one train fraction, how do the weights of a cut network differ from a from-scratch one?

    python analyze_shrink_weights.py runs/shrink runs/long     -> shrink_weights.json and SUMMARY_shrink_weights.md
                                                                  in the first folder
    python analyze_shrink_weights.py --tables runs/shrink      rebuild the summary from shrink_weights.json

analyze_shrink.py shows that a network which grokked on plenty of data and was then cut to fraction f keeps
generalizing at fractions where a network trained at f from the start levels off far below. Both fit the same
training pairs (masks are nested, and the two use the same mask seeds). This script opens the weights of both
and measures, for every run:

  held-out accuracy   on the pairs neither network ever trained on (the cut network's test set), so the two
                      are scored on the same pairs;
  kept-pair accuracy and smallest margin
                      on the pairs still in the training set. The training logs of a cut run count the removed
                      pairs too, so this is the only place where its fit to the kept pairs is measured;
  removed-pair accuracy (cut networks only): pairs trained on before the cut and not after;
  L2 norm of all weights. Weight decay pulls this down; with both networks fitting the same pairs, the one
                      with the smaller norm is the better solution by the training objective;
  frequency use       clean neurons, the share of the logits on the a + b terms ("diagonal share"), K_eff
                      (analyze_freq.py).

Cut networks are measured at each saved step (the cut, and later) and at the end; from-scratch networks at
the end of their long run. A batch that is still running is read from its checkpoint.

Needs the weight files, which are not in the repo: run it where the runs are (a CPU job on the cluster).
"""
import json
import pathlib
import sys

import numpy as np
import torch

from analyze_freq import run_metrics
from analyze_freq_time import saved_weights
from grokpred.data import split_indices

KEYS = ["held_out_acc", "kept_acc", "kept_margin_min", "removed_acc", "l2", "k_eff", "k_10", "alpha_min_over_max", "k_clean", "n_clean", "top_share", "diag_share"]


def measure(W_in, W_out, perm, n_keep, n_seen):
    """One network. W_in [2p, H], W_out [H, p] (float64 numpy). perm: the mask's shuffle of all p*p pairs.
    The network trains on perm[:n_keep]; perm[n_keep:n_seen] were in its training set earlier (empty for a
    from-scratch run when n_seen == n_keep); perm[n_held:] is scored separately by the caller."""
    p = W_out.shape[1]
    a, b = np.divmod(np.arange(p * p), p)
    logits = np.maximum(W_in[a] + W_in[p + b], 0.0) @ W_out             # [p^2, p], row index a * p + b
    y = (a + b) % p
    correct = logits[np.arange(p * p), y]
    others = logits.copy()
    others[np.arange(p * p), y] = -np.inf
    margin = correct - others.max(1)                                    # > 0 where the answer is right
    # The training loss per pair, as train.py computes it: softplus(-m) with m = correct logit - logsumexp(others).
    top = others.max(1)
    soft = correct - (top + np.log(np.exp(others - top[:, None]).sum(1)))
    loss = np.logaddexp(0.0, -soft)
    m = run_metrics(W_in, W_out)
    out = {k: float(m[k]) for k in ["l2", "k_eff", "k_10", "alpha_min_over_max", "k_clean", "n_clean", "top_share", "diag_share"]}
    out.update(kept_acc=float((margin[perm[:n_keep]] > 0).mean()), kept_margin_min=float(margin[perm[:n_keep]].min()),
               kept_loss=float(loss[perm[:n_keep]].mean()),
               removed_acc=float((margin[perm[n_keep:n_seen]] > 0).mean()) if n_seen > n_keep else None)
    return out, margin


def main(shrink_dir, long_dir):
    out = pathlib.Path(shrink_dir)
    rows = []
    for js in sorted(out.glob("p*_w*_from*.json")):
        meta = json.load(open(js))
        cfg, stem = meta["cfg"], str(js.with_suffix(""))
        p, n_seen = cfg["p"], int(cfg["frac"] * cfg["p"] ** 2)
        perms = {}                                                      # mask seed -> shuffle of the p*p pairs
        for rep in meta["replicas"]:
            if rep["mask_seed"] not in perms:
                tr, te = split_indices(p, cfg["frac"], rep["mask_seed"])
                perms[rep["mask_seed"]] = torch.cat([tr, te]).numpy()
        weights, done = saved_weights(stem)
        for step in sorted(weights):
            W_in, W_out = weights[step]
            for r, rep in enumerate(meta["replicas"]):
                perm = perms[rep["mask_seed"]]
                n_keep = rep.get("shrink_keep", n_seen) if step > cfg["shrink_at"] else n_seen
                m, margin = measure(W_in[r].double().numpy(), W_out[r].double().numpy(), perm, n_keep, n_seen)
                rows.append(dict(kind="base" if rep.get("shrink_to") is None else "cut", p=p, width=cfg["width"], from_frac=cfg["frac"],
                                 frac=rep.get("shrink_to", cfg["frac"]), step=step, after_cut=step - cfg["shrink_at"], complete=done,
                                 mask=rep["mask_seed"], init=rep["init_seed"], held_out_acc=float((margin[perm[n_seen:]] > 0).mean()), **m))
            print(f"{js.stem} step {step:,}: {len(meta['replicas'])} networks measured", flush=True)

        # From-scratch runs at the same fractions, same masks and inits, at the end of their long run.
        pairs = {(rep["mask_seed"], rep["init_seed"]) for rep in meta["replicas"]}
        for f in cfg["shrink_to"]:
            ls = pathlib.Path(long_dir) / f"p{p}_w{cfg['width']}_f{f:.4f}"
            if not (pathlib.Path(f"{ls}.final.pt").exists() or pathlib.Path(f"{ls}.ckpt.pt").exists()):
                continue
            lmeta = json.load(open(f"{ls}.json"))
            n_keep = int(lmeta["cfg"]["frac"] * p * p)
            lw, ldone = saved_weights(str(ls))
            step = max(lw)
            W_in, W_out = lw[step]
            for r, rep in enumerate(lmeta["replicas"]):
                if (rep["mask_seed"], rep["init_seed"]) not in pairs:
                    continue
                perm = perms[rep["mask_seed"]]
                m, margin = measure(W_in[r].double().numpy(), W_out[r].double().numpy(), perm, n_keep, n_keep)
                rows.append(dict(kind="scratch", p=p, width=cfg["width"], from_frac=None, frac=lmeta["cfg"]["frac"], step=step, after_cut=None,
                                 complete=ldone, mask=rep["mask_seed"], init=rep["init_seed"],
                                 held_out_acc=float((margin[perm[n_seen:]] > 0).mean()), **m))
            print(f"{ls.name} step {step:,}: from-scratch networks measured", flush=True)
    json.dump(rows, open(out / "shrink_weights.json", "w"))
    summary(rows, out)


def med(rows, k):
    vals = [r[k] for r in rows if r.get(k) is not None]
    return float(np.median(vals)) if vals else None


def f3(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def summary(rows, out):
    md = ["# Step 5 follow-up: weights of cut networks and from-scratch networks at the same train fraction", "",
          "Medians over runs (same masks and inits on both sides). \"Held-out\" = the pairs neither kind of network ever trained on. "
          "\"Kept pairs\" = the training set at this fraction; margin = correct logit minus the largest other logit; "
          "training loss = the cross-entropy train.py minimizes, averaged over the kept pairs. "
          "A clean neuron has more than half of its input and output weight power on one frequency (analyze_freq.py); "
          "\"diagonal share\" = share of the logit variance carried by the cos(2πk(a + b − c)/p) terms, the part that computes a + b.", ""]
    for key in sorted({(r["p"], r["width"]) for r in rows}):
        sub = [r for r in rows if (r["p"], r["width"]) == key]
        p, w = key
        n = (p - 1) // 2
        cut = [r for r in sub if r["kind"] == "cut"]
        last = max(r["step"] for r in cut)
        fracs = sorted({r["frac"] for r in cut}, reverse=True)
        at_end = {f: [r for r in cut if r["frac"] == f and r["step"] == last] for f in fracs}
        scratch = {f: [r for r in sub if r["kind"] == "scratch" and abs(r["frac"] - f) < 1e-9] for f in fracs}
        g = lambda rs, k, scale=1.0, d=3: f3(None if not rs or med(rs, k) is None else med(rs, k) / scale, d)
        md += [f"## p = {p}, width {w:,}", "",
               f"Cut networks at step {last:,} ({max(r['after_cut'] for r in cut):,} steps after the cut"
               f"{'' if cut[0]['complete'] else ', still running'}); from-scratch networks at the end of their long run.", "",
               "How well each fits and generalizes:", "",
               "| train fraction | held-out acc: cut | from scratch | L2 norm: cut | from scratch | smallest margin on kept pairs: cut | from scratch | "
               "training loss on kept pairs (x 1e-6): cut | from scratch | cut: acc on removed pairs |", "|---" * 10 + "|"]
        for f in fracs:
            c, s = at_end[f], scratch[f]
            md.append(f"| {f:.4f} | {g(c, 'held_out_acc')} | {g(s, 'held_out_acc')} | {g(c, 'l2', 1, 2)} | {g(s, 'l2', 1, 2)} | "
                      f"{g(c, 'kept_margin_min', 1, 2)} | {g(s, 'kept_margin_min', 1, 2)} | "
                      f"{g(c, 'kept_loss', 1e-6, 2)} | {g(s, 'kept_loss', 1e-6, 2)} | {g(c, 'removed_acc')} |")
        md += ["", "What the weights look like:", "",
               "| train fraction | clean neurons: cut | from scratch | top-frequency share of the median neuron: cut | from scratch | "
               "diagonal share: cut | from scratch | K_eff share: cut | from scratch | weakest / strongest α: cut | from scratch |", "|---" * 11 + "|"]
        for f in fracs:
            c, s = at_end[f], scratch[f]
            md.append(f"| {f:.4f} | {g(c, 'n_clean', 1, 0)} | {g(s, 'n_clean', 1, 0)} | {g(c, 'top_share', 1, 2)} | {g(s, 'top_share', 1, 2)} | "
                      f"{g(c, 'diag_share')} | {g(s, 'diag_share')} | {g(c, 'k_eff', n, 2)} | {g(s, 'k_eff', n, 2)} | "
                      f"{g(c, 'alpha_min_over_max')} | {g(s, 'alpha_min_over_max')} |")
        base = [r for r in sub if r["kind"] == "base" and r["step"] == last]
        if base:
            md += ["", f"Never cut (fraction {base[0]['frac']:.4f}), same step: held-out acc {f3(med(base, 'held_out_acc'))}, L2 norm {f3(med(base, 'l2'), 2)}, "
                   f"clean neurons {f3(med(base, 'n_clean'), 0)} of {w}, diagonal share {f3(med(base, 'diag_share'))}, K_eff share {f3(med(base, 'k_eff') / n, 2)}."]

        # From scratch, run by run: does the number of clean neurons say where test accuracy levelled off?
        s_all = [r for f in fracs for r in scratch[f]]
        if len(s_all) > 4:
            rank = lambda v: np.argsort(np.argsort(v))
            x, y = np.array([r["n_clean"] for r in s_all]), np.array([r["held_out_acc"] for r in s_all])
            md += ["", f"From-scratch runs one by one ({len(s_all)} runs): rank correlation between a run's number of clean neurons and its held-out "
                   f"accuracy {np.corrcoef(rank(x), rank(y))[0, 1]:.3f}. Within each fraction:", "",
                   "| train fraction | runs | clean neurons (fewest–most) | held-out acc (lowest–highest) | correlation between the two |", "|---|---|---|---|---|"]
            for f in fracs:
                s = scratch[f]
                if not s:
                    continue
                xs, ys = np.array([r["n_clean"] for r in s]), np.array([r["held_out_acc"] for r in s])
                corr = "–" if ys.std() < 1e-4 else f"{np.corrcoef(xs, ys)[0, 1]:+.2f}"
                md.append(f"| {f:.4f} | {len(s)} | {xs.min():.0f}–{xs.max():.0f} | {ys.min():.3f}–{ys.max():.3f} | {corr} |")

        md += ["", "Cut networks over time (medians):", "",
               "| train fraction | steps after the cut | held-out acc | kept-pair acc | smallest kept-pair margin | removed-pair acc | L2 norm | clean neurons | "
               "top-frequency share of the median neuron | diagonal share | K_eff share |", "|---" * 11 + "|"]
        for f in fracs:
            for step in sorted({r["step"] for r in cut}):
                c = [r for r in cut if r["frac"] == f and r["step"] == step]
                md.append(f"| {f:.4f} | {c[0]['after_cut']:,} | {f3(med(c, 'held_out_acc'))} | {f3(med(c, 'kept_acc'))} | {f3(med(c, 'kept_margin_min'), 2)} | "
                          f"{f3(med(c, 'removed_acc'))} | {f3(med(c, 'l2'), 2)} | {f3(med(c, 'n_clean'), 0)} | {f3(med(c, 'top_share'), 2)} | "
                          f"{f3(med(c, 'diag_share'))} | {f3(med(c, 'k_eff') / n, 2)} |")
        md.append("")
    (out / "SUMMARY_shrink_weights.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "--tables":                  # rebuild the summary from shrink_weights.json, without the weights
        summary(json.load(open(pathlib.Path(sys.argv[2]) / "shrink_weights.json")), pathlib.Path(sys.argv[2]))
    else:
        main(*sys.argv[1:])
