"""Step 5 follow-up: near the boundary, can a run's early weights say where its test accuracy will level off?

    python analyze_long_weights.py runs/long [--min_runs=8]   -> long_weights.json and SUMMARY_long_weights.md there
    python analyze_long_weights.py --tables runs/long         rebuild the summary from long_weights.json

The long runs (analyze_long.py) level off below 0.95 at a test accuracy that differs from run to run (at
p = 97 and fraction 0.1993: 0.32 to 0.64 over 16 runs). analyze_shrink_weights.py found that at the end this
accuracy lines up, run by run, with the number of "clean" neurons (neurons tuned to one frequency). Every
long run also saved its weights at steps 10,000, 30,000, 100,000, 300,000 and 1,000,000. This script measures
every run at every saved step and asks how early the final accuracy can be read off:

  for each fraction and saved step, the rank correlation, across runs, between a measure taken at that step
  and the run's test accuracy at the end. Measures: the number of clean neurons, the share of the logits on
  the a + b terms ("diagonal share"), and the test accuracy at that step itself (the obvious baseline).

Correlations are within one fraction, so they are about telling runs apart, not fractions. A batch that is
still running is read from its checkpoint, with "the end" being the last logged step.

Needs the weight files, which are not in the repo: run it where the runs are (a CPU job on the cluster).
"""
import json
import pathlib
import re
import sys

import numpy as np

from analyze_freq import run_metrics
from analyze_freq_time import saved_weights

MEASURES = [("n_clean", "clean neurons"), ("diag_share", "diagonal share"), ("test_acc", "test accuracy then")]


def main(run_dir, min_runs=8):
    out = pathlib.Path(run_dir)
    rows = []
    for js in sorted(out.glob("p*_w*_f*.json")):
        stem = str(js.with_suffix(""))
        if not re.fullmatch(r"p\d+_w\d+_f[\d.]+", js.stem) or not (pathlib.Path(stem + ".final.pt").exists() or pathlib.Path(stem + ".ckpt.pt").exists()):
            continue
        meta, L = json.load(open(js)), np.load(stem + ".npz")
        if len(meta["replicas"]) < min_runs:
            continue                                   # too few runs at this fraction to correlate anything
        cfg = meta["cfg"]
        weights, done = saved_weights(stem)
        for step in sorted(weights):
            W_in, W_out = weights[step]
            i = min(int(np.searchsorted(L["step"], step, side="right")) - 1, len(L["step"]) - 1)    # last log at or before this step
            for r, rep in enumerate(meta["replicas"]):
                m = run_metrics(W_in[r].double().numpy(), W_out[r].double().numpy())
                rows.append(dict(p=cfg["p"], width=cfg["width"], frac=cfg["frac"], mask=rep["mask_seed"], init=rep["init_seed"], step=step,
                                 complete=done, last_step=int(L["step"][-1]), test_acc=float(L["test_acc"][i, r]), final_acc=float(L["test_acc"][-1, r]),
                                 n_clean=int(m["n_clean"]), diag_share=float(m["diag_share"]), k_eff=float(m["k_eff"]),
                                 top_share=float(m["top_share"]), l2=float(m["l2"])))
            print(f"{js.stem} step {step:,}: {len(meta['replicas'])} networks measured", flush=True)
    json.dump(rows, open(out / "long_weights.json", "w"))
    summary(rows, out)


def rank_corr(x, y):
    """Spearman rank correlation; None when either side does not vary."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def ranks(v):
    """Ranks 0..n-1, with tied values sharing the mean of their ranks (early test accuracies are often tied at 0)."""
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    _, inv = np.unique(v, return_inverse=True)
    return (np.bincount(inv, weights=r) / np.bincount(inv))[inv]


def summary(rows, out):
    md = ["# Step 5 follow-up: how early can a run's final test accuracy be read off its weights?", "",
          "Per fraction: rank correlation across runs between a measure at a saved step and the run's test accuracy at the end. "
          "\"Clean neurons\" = neurons with more than half of their weight power on one frequency; \"diagonal share\" = share of the logit "
          "variance on the a + b terms (analyze_freq.py). \"–\" = the measure or the final accuracy does not vary across these runs.", ""]
    fits = []
    for key in sorted({(r["p"], r["width"]) for r in rows}):
        sub = [r for r in rows if (r["p"], r["width"]) == key]
        md += [f"## p = {key[0]}, width {key[1]:,}", ""]
        for f in sorted({r["frac"] for r in sub}):
            fr = [r for r in sub if r["frac"] == f]
            steps = sorted({r["step"] for r in fr})
            runs = sorted({(r["mask"], r["init"]) for r in fr})
            final = {(r["mask"], r["init"]): r["final_acc"] for r in fr}
            fin = np.array([final[k] for k in runs])
            md += [f"**fraction {f:.4f}**: {len(runs)} runs, trained to step {fr[0]['last_step']:,}{'' if fr[0]['complete'] else ' so far'}; "
                   f"final test accuracy {fin.min():.3f}–{fin.max():.3f} (median {np.median(fin):.3f}).", "",
                   "| saved step | median test acc then | median clean neurons | " + " | ".join(f"corr. of final acc with {name}" for _, name in MEASURES) + " |",
                   "|---" * (3 + len(MEASURES)) + "|"]
            for s in steps:
                at = {(r["mask"], r["init"]): r for r in fr if r["step"] == s}
                cs = {k: rank_corr([at[q][k] for q in runs], fin) for k, _ in MEASURES}
                md.append(f"| {s:,} | {np.median([at[q]['test_acc'] for q in runs]):.3f} | {np.median([at[q]['n_clean'] for q in runs]):.0f} | "
                          + " | ".join("–" if cs[k] is None else f"{cs[k]:+.2f}" for k, _ in MEASURES) + " |")
                fits.append(dict(p=key[0], width=key[1], frac=f, step=s, n=len(runs), final_lo=float(fin.min()), final_hi=float(fin.max()),
                                 final_median=float(np.median(fin)), median_clean=float(np.median([at[q]["n_clean"] for q in runs])),
                                 median_acc=float(np.median([at[q]["test_acc"] for q in runs])), **{f"corr_{k}": cs[k] for k, _ in MEASURES}))
            md.append("")
    (out / "SUMMARY_long_weights.md").write_text("\n".join(md) + "\n")
    json.dump(fits, open(out / "long_weights_fits.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "--tables":
        summary(json.load(open(pathlib.Path(sys.argv[2]) / "long_weights.json")), pathlib.Path(sys.argv[2]))
    else:
        main(sys.argv[1], *(int(a.split("=")[1]) for a in sys.argv[2:] if a.startswith("--min_runs=")))
