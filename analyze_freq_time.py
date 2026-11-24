"""Step 6, part 4: does a large-p network use its frequencies more evenly if it keeps training?

    python analyze_freq_time.py runs/freqtime [runs/long ...] [--runs 4]
                                        -> freq_time.json and SUMMARY_freq_time.md in the first folder

Part 3 measured step 5's networks 2,000 steps after they grokked. At p = 401 they used their 200
frequencies unevenly (the weakest at 1% of the strongest), even with width proportional to p. Part 1 had
found that at p = 97 the use keeps evening out long after grokking (weakest / strongest 0.34 -> 0.56 between
step 9,900 and 100,000). So part 3 could not tell "large p ends up uneven" from "large p had not had time".

Here the same networks train on after grokking (scaling.py --patience 0 --snaps ...), and every run is
measured at each saved step and at the end, the way analyze_freq.py measures a network. Folders after the
first are read the same way: the long runs of the step-5 follow-up sit near the boundary and have weights
saved from step 10,000 to 1,000,000.

A batch that is still running is read from its checkpoint (the snapshots taken so far, plus the weights
at the checkpoint's step).

The logits of all p^3 triples are needed (several GB of memory at p = 401), so this runs where the
weights are: a CPU job on the cluster.
"""
import argparse
import json
import pathlib
import re

import numpy as np
import torch

from analyze_boundary import crossing
from analyze_freq import run_metrics

KEYS = ["diag_share", "k_eff", "k_10", "alpha_min_over_max", "k_clean", "n_clean", "n_dead", "per_freq_med", "balance", "top_share", "l2"]


def saved_weights(stem):
    """{step: (W_in, W_out)} for one batch, each [R, ...]: its snapshots plus its last weights."""
    out = {}
    done = pathlib.Path(f"{stem}.final.pt").exists()
    if done:
        snaps = torch.load(f"{stem}.snaps.pt") if pathlib.Path(f"{stem}.snaps.pt").exists() else {"step": []}
        last = torch.load(f"{stem}.final.pt")
        last_step = int(np.load(f"{stem}.npz")["step"][-1])
    else:
        ck = torch.load(f"{stem}.ckpt.pt", weights_only=False)
        snaps, last, last_step = ck["snaps"], ck, ck["step"]
    for j, s in enumerate(snaps["step"]):
        out[int(s)] = (snaps["W_in"][j], snaps["W_out"][j])
    out[last_step] = (last["W_in"], last["W_out"])
    return out, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--runs", type=int, default=4, help="how many runs of each batch to measure")
    a = ap.parse_args()
    rows = []
    for d in a.run_dirs:
        for js in sorted(pathlib.Path(d).glob("p*_w*_f*.json")):
            stem = str(js.with_suffix(""))
            if not re.fullmatch(r"p\d+_w\d+_f[\d.]+", js.stem) or not (pathlib.Path(stem + ".final.pt").exists() or pathlib.Path(stem + ".ckpt.pt").exists()):
                continue
            meta, L = json.load(open(js)), np.load(stem + ".npz")
            cfg = meta["cfg"]
            weights, done = saved_weights(stem)
            n = min(a.runs, len(meta["replicas"]))
            t95 = [crossing(L["step"], L["test_acc"][:, r]) for r in range(n)]
            for step in sorted(weights):
                W_in, W_out = weights[step]
                ms = [run_metrics(W_in[r].double().numpy(), W_out[r].double().numpy()) for r in range(n)]
                i = min(int(np.searchsorted(L["step"], step, side="right")) - 1, len(L["step"]) - 1)   # last log at or before this step
                row = dict(folder=pathlib.Path(d).name, p=cfg["p"], width=cfg["width"], frac=cfg["frac"], step=step, complete=done,
                           n_freq=(cfg["p"] - 1) // 2, n_measured=n, grokked=sum(t is not None and t <= step for t in t95),
                           median_t95=float(np.median([np.inf if t is None else t for t in t95])),
                           test_acc=float(np.median(L["test_acc"][i, :n])))
                row.update({k: float(np.median([m[k] for m in ms])) for k in KEYS})
                rows.append(row)
                print(f"{row['folder']} p={row['p']} width={row['width']} frac={row['frac']:.4f} step {step:>9,}: test {row['test_acc']:.3f}, "
                      f"K_eff {row['k_eff']:.1f} of {row['n_freq']}, above 10%: {row['k_10']:.0f}, weakest/strongest {row['alpha_min_over_max']:.3f}, "
                      f"clean {row['n_clean']:.0f}", flush=True)
    out = pathlib.Path(a.run_dirs[0])
    json.dump(rows, open(out / "freq_time.json", "w"), indent=1)

    md = ["# Step 6, part 4: frequency use over training time", "",
          f"Medians over the first {a.runs} runs of each batch (fewer if the batch has fewer). Shares are of the (p − 1)/2 frequencies or of "
          "the hidden units. \"above 10%\" = frequencies whose amplitude is more than a tenth of the strongest one's. Definitions: analyze_freq.py.", ""]
    for key in sorted({(r["folder"], r["p"], r["width"], r["frac"]) for r in rows}, key=lambda k: (k[0] != out.name, k[1], k[2], k[3])):
        sub = sorted([r for r in rows if (r["folder"], r["p"], r["width"], r["frac"]) == key], key=lambda r: r["step"])
        n, w = sub[0]["n_freq"], key[2]
        md += [f"## {key[0]}: p = {key[1]} ({n} frequencies), width {w:,}, train fraction {key[3]:.4f}"
               + ("" if sub[0]["complete"] else " (still running)"), "",
               f"Median t95 of the measured runs: {sub[0]['median_t95']:,.0f}." if np.isfinite(sub[0]["median_t95"]) else "Most measured runs have not grokked.", "",
               "| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | "
               "clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |", "|---" * 12 + "|"]
        for r in sub:
            md.append(f"| {r['step']:,} | {r['grokked']}/{r['n_measured']} | {r['test_acc']:.3f} | {r['diag_share']:.3f} | {r['k_eff'] / n:.2f} | "
                      f"{r['k_10'] / n:.2f} | {max(r['alpha_min_over_max'], 0):.3f} | {r['k_clean'] / n:.2f} | {r['n_clean'] / w:.2f} | "
                      f"{r['top_share']:.2f} | {r['balance']:.2f} | {r['l2']:.1f} |")
        md.append("")
    (out / "SUMMARY_freq_time.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
