"""Step 6, part 2: frequency use by activation (ReLU / quadratic) and optimizer (AdamW / SGD with L2).

    python analyze_freq2.py runs/orcd_step6/freq          -> SUMMARY_freq2.md in that folder

Input: one batch per (p, arm) from freq.py: p<p>_<arm>.{json,npz,final.pt,snaps.pt}. Every run trained
for the full budget; weights were also saved at steps 1,000, 3,000, 10,000 and 30,000.

For each run the network is measured as in part 1 (analyze_freq.py: K_eff = how many frequencies the
logits use if all were equally strong, K_10, clean neurons, balance, ...). Reported per arm:
  - the end state for every hyperparameter setting (median over the seeds that are still networks), with
    how many runs generalized, how many diverged (NaN), and how many collapsed (weight decay shrank every
    weight to zero, which a quadratic network cannot recover from: its gradient vanishes faster than the decay);
  - K_eff over training time, to see whether training thins the frequencies out or evens them out.
"""
import json
import pathlib
import sys

import numpy as np
import torch

from analyze_boundary import crossing
from analyze_freq import run_metrics

SHOW = [("diag share", "diag_share"), ("K_eff", "k_eff"), ("K_10", "k_10"), ("α min/max", "alpha_min_over_max"),
        ("K_clean", "k_clean"), ("clean neurons", "n_clean"), ("dead", "n_dead"), ("balance", "balance"),
        ("phase", "phase"), ("L2 norm", "l2")]


def load_batch(stem):
    """Per run: settings, grokking time, and the step-6 metrics at every saved step."""
    meta, L = json.load(open(f"{stem}.json")), np.load(f"{stem}.npz")
    act = meta["cfg"]["activation"]
    F, S = torch.load(f"{stem}.final.pt"), torch.load(f"{stem}.snaps.pt")
    runs = []
    for r, rep in enumerate(meta["replicas"]):
        finite = bool(np.isfinite(L["train_loss"][-1, r]))
        collapsed = finite and float(L["l2_in"][-1, r]) < 1e-6        # weight decay shrank every weight to zero
        finite = finite and not collapsed
        by_step = {}
        if finite:
            for j, s in enumerate(S["step"]):
                by_step[int(s)] = run_metrics(S["W_in"][j, r].double().numpy(), S["W_out"][j, r].double().numpy(), act)
            by_step[int(L["step"][-1])] = run_metrics(F["W_in"][r].double().numpy(), F["W_out"][r].double().numpy(), act)
        runs.append(dict(lr=rep["lr"], wd=rep["wd"], seed=rep["init_seed"], finite=finite, collapsed=collapsed, by_step=by_step,
                         t95=crossing(L["step"], L["test_acc"][:, r]) if finite else None,
                         final_test=float(L["test_acc"][-1, r]), final_train=float(L["train_acc"][-1, r])))
    return meta, runs


def main(run_dir):
    out = pathlib.Path(run_dir)
    md = ["# Step 6, part 2: frequency use by activation and optimizer", "",
          "Width 512, train fraction 0.5, every run trained for the full budget. Medians over the seeds of each setting. "
          "Column definitions are at the top of analyze_freq.py. \"balance\" is 1 at an L2 stationary point of a ReLU "
          "network and 2 for a quadratic one.", ""]
    stems = sorted(out.glob("p*_*.json"), key=lambda q: (int(q.stem.split("_")[0][1:]), q.stem))
    summary = {}
    for js in stems:
        if js.stem.endswith("_smoke") or not js.with_suffix(".final.pt").exists():
            continue
        meta, runs = load_batch(str(js.with_suffix("")))
        cfg = meta["cfg"]
        n_freq = (cfg["p"] - 1) // 2
        steps = sorted({s for r in runs for s in r["by_step"]})
        last = steps[-1] if steps else None
        md += [f"## p = {cfg['p']} ({n_freq} frequencies), {cfg['activation']} activation, {cfg['optimizer']}", "",
               f"Trained to step {cfg['steps']:,} on {meta['device_name']} ({meta['seconds'] / 60:.0f} min).", "",
               "| lr | weight decay | generalized (test ≥ 0.95) | diverged | collapsed to zero | median t95 | final test acc | " +
               " | ".join(n for n, _ in SHOW) + " |", "|---" * (len(SHOW) + 7) + "|"]
        settings = sorted({(r["lr"], r["wd"]) for r in runs})
        for lr, wd in settings:
            sub = [r for r in runs if (r["lr"], r["wd"]) == (lr, wd)]
            ok = [r for r in sub if r["finite"]]
            t = [r["t95"] for r in ok if r["t95"] is not None]
            n_col = sum(r["collapsed"] for r in sub)
            cells = [f"{lr:g}", f"{wd:g}", f"{len(t)}/{len(sub)}", str(len(sub) - len(ok) - n_col), str(n_col),
                     f"{np.median(t):,.0f}" if t else "–", f"{np.median([r['final_test'] for r in sub]):.3f}"]
            cells += [f"{np.median([r['by_step'][last][k] for r in ok]):.3g}" if ok else "–" for _, k in SHOW]
            md.append("| " + " | ".join(cells) + " |")
            if ok:
                summary[(cfg["p"], meta["cfg"]["arm"], lr, wd)] = dict(
                    k_eff=float(np.median([r["by_step"][last]["k_eff"] for r in ok])), n_freq=n_freq,
                    grokked=len(t), n=len(sub))
        md += ["", "K_eff over training (median over seeds):", "",
               "| lr | weight decay | " + " | ".join(f"step {s:,}" for s in steps) + " |", "|---" * (len(steps) + 2) + "|"]
        for lr, wd in settings:
            ok = [r for r in runs if (r["lr"], r["wd"]) == (lr, wd) and r["finite"]]
            if ok:
                md.append(f"| {lr:g} | {wd:g} | " + " | ".join(f"{np.median([r['by_step'][s]['k_eff'] for r in ok]):.1f}" for s in steps) + " |")
        md.append("")
    (out / "SUMMARY_freq2.md").write_text("\n".join(md) + "\n")
    json.dump({f"p{p}|{arm}|lr{lr:g}|wd{wd:g}": v for (p, arm, lr, wd), v in summary.items()},
              open(out / "freq2.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
