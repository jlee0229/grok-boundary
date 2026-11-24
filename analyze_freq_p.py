"""Step 6 with step 5's networks: how does the number of frequencies in use change with p and width?

    python analyze_freq_p.py runs/orcd_step5/scaling [--runs 4]     -> freq_by_p.json and SUMMARY_freq_p.md there
    python analyze_freq_p.py runs/orcd_step5/scaling --tables       -> SUMMARY_freq_p.md again, from freq_by_p.json
                                                                       (no weights needed)

Step 5 trained the same architecture at p = 31 ... 401, with 512 hidden units and with a width
proportional to p. Each batch saved its final weights (2,000 steps after its last run grokked, or at the
step budget). This script measures the first few runs of every batch the way analyze_freq.py does and
tabulates the result against p.

The question behind it: p = 401 has 200 frequencies. Part 1 found 7-11 clean neurons per frequency at
p = 97 with 512 neurons. A 512-neuron network cannot give 200 frequencies that many, so at large p a
fixed-width network must either use fewer frequencies or fewer neurons per frequency, which is one way
its grokking boundary could come to depend on width.

The logits of all p^3 triples are needed for the function-level numbers (a 401^3 array is 0.5 GB), so
this is meant to run where the weights are (a CPU job on the cluster is enough).
"""
import argparse
import json
import pathlib
import re

import numpy as np
import torch

from analyze_boundary import crossing
from analyze_freq import run_metrics

KEYS = ["diag_share", "k_eff", "k_10", "alpha_min_over_max", "k_clean", "n_clean", "n_dead", "per_freq_min",
        "per_freq_med", "balance", "phase", "top_share"]


def span(values, fmt="{:.2f}"):
    """'lowest–highest' of a list, or one number if they print the same."""
    lo, hi = fmt.format(min(values)), fmt.format(max(values))
    return lo if lo == hi else f"{lo}–{hi}"


def across_p(rows):
    """One line per (p, width): the range over that sweep's grokked batches, as shares of what is available."""
    md = ["## Across p and width: batches in which every measured run grokked", "",
          "Ranges over the train fractions of each sweep. Shares are of the (p − 1)/2 frequencies, or of the hidden units. "
          "\"above 10%\" counts the frequencies whose amplitude α is more than 10% of the strongest one's (K_10).", "",
          "| p (frequencies) | width | neurons per frequency | batches | K_eff, share of all | above 10%, share | weakest / strongest α | "
          "with a clean neuron, share | clean neurons, share of width | clean per frequency (median) | diag share |",
          "|---" * 11 + "|"]
    groups = {}
    for r in rows:
        if r["grokked"] == r["n_measured"]:
            groups.setdefault((r["p"], r["width"]), []).append(r)
    rules = [("width proportional to p", lambda p, w: w == round(512 * p / 97)),
             ("other widths", lambda p, w: w != round(512 * p / 97))]
    for title, pick in rules:
        md.append(f"| *{title}* |" + " |" * 10)
        for (p, w), v in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            if not pick(p, w):
                continue
            n = v[0]["n_freq"]
            md.append(f"| {p} ({n}) | {w:,} | {w / n:.1f} | {len(v)} | {span([r['k_eff'] / n for r in v])} | "
                      f"{span([r['k_10'] / n for r in v])} | {span([max(r['alpha_min_over_max'], 0) for r in v])} | "
                      f"{span([r['k_clean'] / n for r in v])} | {span([r['n_clean'] / w for r in v])} | "
                      f"{span([r['per_freq_med'] for r in v], '{:.0f}')} | {span([r['diag_share'] for r in v])} |")
    return md + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--runs", type=int, default=4, help="how many runs of each batch to measure")
    ap.add_argument("--tables", action="store_true", help="only rebuild the summary from freq_by_p.json")
    a = ap.parse_args()
    out = pathlib.Path(a.run_dir)
    rows = json.load(open(out / "freq_by_p.json")) if a.tables else []
    n_runs = rows[0]["n_measured"] if a.tables else a.runs
    todo = [] if a.tables else sorted(out.glob("p*_w*_f*.json"))
    for js in todo:
        if not re.fullmatch(r"p\d+_w\d+_f[\d.]+", js.stem) or not js.with_suffix(".final.pt").exists():
            continue
        meta, L = json.load(open(js)), np.load(js.with_suffix(".npz"))
        if not meta.get("complete"):
            continue
        W = torch.load(js.with_suffix(".final.pt"))
        cfg = meta["cfg"]
        ms = []
        for r in range(min(a.runs, len(meta["replicas"]))):
            m = run_metrics(W["W_in"][r].double().numpy(), W["W_out"][r].double().numpy(), cfg.get("activation", "relu"))
            m["t95"] = crossing(L["step"], L["test_acc"][:, r])
            m["final_test"] = float(L["test_acc"][-1, r])
            ms.append(m)
        row = dict(p=cfg["p"], width=cfg["width"], frac=cfg["frac"], n_freq=(cfg["p"] - 1) // 2, last_step=int(L["step"][-1]),
                   n_measured=len(ms), grokked=sum(m["t95"] is not None for m in ms),
                   final_test=float(np.median([m["final_test"] for m in ms])))
        row.update({k: float(np.median([m[k] for m in ms])) for k in KEYS})
        rows.append(row)
        print(f"p={row['p']} width={row['width']} frac={row['frac']:.4f}: grokked {row['grokked']}/{len(ms)}, "
              f"K_eff {row['k_eff']:.1f} of {row['n_freq']}, clean neurons {row['n_clean']:.0f}, per freq median {row['per_freq_med']:.1f}", flush=True)
    if not a.tables:
        json.dump(rows, open(out / "freq_by_p.json", "w"), indent=1)

    md = ["# Step 6 with step 5's networks: frequency use against p and width", "",
          f"Medians over the first {n_runs} runs of each batch. Weights are from the end of each batch: 2,000 steps after its last run "
          "grokked, or the step budget if some run never did. Definitions: analyze_freq.py.", ""]
    md += across_p(rows)
    for p, w in sorted({(r["p"], r["width"]) for r in rows}):
        sub = sorted([r for r in rows if (r["p"], r["width"]) == (p, w)], key=lambda r: r["frac"])
        md += [f"## p = {p} ({sub[0]['n_freq']} frequencies), width {w} ({w / sub[0]['n_freq']:.1f} neurons per frequency)", "",
               "| fraction | trained to | grokked | final test acc | diag share | K_eff | K_10 | α min/max | K_clean | clean neurons | dead | "
               "clean per freq: min | median | balance |", "|---" * 14 + "|"]
        for r in sub:
            md.append(f"| {r['frac']:.4f} | {r['last_step']:,} | {r['grokked']}/{r['n_measured']} | {r['final_test']:.3f} | {r['diag_share']:.3f} | "
                      f"{r['k_eff']:.1f} | {r['k_10']:.0f} | {r['alpha_min_over_max']:.2f} | {r['k_clean']:.0f} | {r['n_clean']:.0f} | "
                      f"{r['n_dead']:.0f} | {r['per_freq_min']:.0f} | {r['per_freq_med']:.1f} | {r['balance']:.2f} |")
        md.append("")
    (out / "SUMMARY_freq_p.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
