"""Step 5 follow-up: can a stuck network be unstuck? Reads what unstick.py wrote.

    python analyze_unstick.py runs/orcd_step5/unstick [runs/orcd_step5/long]   -> SUMMARY_unstick.md, unstick_f<frac>.png, unstick_runs.json

Input: one batch per source run from unstick.py. Each stuck network of that run was trained further on
its own training pairs, once per condition (control, larger learning rate, other weight decay, other Adam
eps, minibatches, a random kick to the weights).

Reported per condition, as medians over the networks:
  test accuracy at the start and at set times after it;
  how many networks end at or above 0.95, and how many end more than 0.02 above or below their start;
  the lowest training accuracy on the way (did the change break the fit to the training pairs?);
  training loss and weight norm at the end, and how much test accuracy still moved over the last fifth.
With the long runs given as second folder, the start is checked against the last log of the long run the
networks came from (it must be the same network, so the same test accuracy).

Where the weight files are present (<batch>.final.pt here, and the long run's .final.pt in the second
folder), each network's frequency use is measured before and after (analyze_freq.py): the number of
single-frequency ("clean") neurons, and the share of the logits on the a + b terms.

The per-step logs and weights are not kept in the repo; unstick_runs.json (one line per network and
condition, with its test accuracy on a coarse grid of steps and the weight measures) is, and this script
reads it when the logs are absent.
"""
import json
import pathlib
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_freq import run_metrics

LEVEL = 0.95
MOVED = 0.02                # a network "moved" if its test accuracy ends this far from where it started
TABLE = [1_000, 10_000, 100_000]                                   # steps after the start, for the table (plus the end)
GRID = sorted({int(round(x, -3)) for x in np.geomspace(1_000, 1_000_000, 37)} | set(TABLE))


def frequency_use(path):
    """[(clean neurons, diagonal share), ...] for every network in a saved .final.pt; None if the file is absent."""
    if not path.exists():
        return None
    W = torch.load(path, map_location="cpu")
    out = []
    for W_in, W_out in zip(W["W_in"].double().numpy(), W["W_out"].double().numpy()):
        m = run_metrics(W_in, W_out)
        out.append((m["n_clean"], round(m["diag_share"], 4)))
    return out


def load(run_dir, long_dir=None):
    """One row per (network, condition), from the logs if present, else from unstick_runs.json."""
    run_dir = pathlib.Path(run_dir)
    logs = sorted(run_dir.glob("p*_w*_f*_unstick*.json"))
    if not logs:
        return json.load(open(run_dir / "unstick_runs.json"))
    rows = []
    for js in logs:
        meta, L = json.load(open(js)), np.load(js.with_suffix(".npz"))
        cfg, steps = meta["cfg"], L["step"]
        # Where these networks came from: a long run (in long_dir), or for a second stage an earlier batch (in run_dir).
        source = cfg.get("source", js.name.split("_unstick")[0])
        source_dir = js.parent if "source" in cfg else (pathlib.Path(long_dir) if long_dir else None)
        after = frequency_use(js.parent / (js.stem + ".final.pt")) if meta.get("complete") else None
        before = frequency_use(source_dir / (source + ".final.pt")) if source_dir else None
        last = int(steps[-1])
        grid = sorted({T for T in GRID if T < last} | {last})
        index = {T: int(np.searchsorted(steps, T, side="right")) - 1 for T in grid}
        i_tail = int(np.searchsorted(steps, 0.8 * last, side="right")) - 1          # start of the last fifth
        source_final = None
        if source_dir is not None and (source_dir / (source + ".npz")).exists():
            source_final = np.load(source_dir / (source + ".npz"))["test_acc"][-1]       # the source's last log
        for r, rep in enumerate(meta["replicas"]):
            acc = L["test_acc"][:, r]
            l2 = np.hypot(L["l2_in"][:, r], L["l2_out"][:, r])                     # norm of all weights together
            k = rep["start_from"][1]                                                 # position in the source file
            rows.append(dict(
                p=cfg["p"], width=cfg["width"], frac=cfg["frac"], tag=js.stem.split("_unstick")[1],
                came_from=rep.get("came_from"),                                      # second stage: the first-stage condition
                net=rep["net"], mask=rep["mask_seed"], init=rep["init_seed"], setting=rep["condition"],
                # what the table calls this row: the condition, or for a second stage where the network came from
                condition=rep["condition"] if "came_from" not in rep else f"after {rep['came_from']}: {rep['condition']}",
                lr=rep["lr"], wd=rep["wd"], eps=rep["eps"], batch=rep.get("batch"), noise=rep.get("noise_sigma"),
                steps=last, complete=bool(meta.get("complete")), seconds=meta["seconds"],
                start=float(acc[0]), final=float(acc[-1]), tail_change=float(acc[-1] - acc[i_tail]),
                source_final=None if source_final is None else float(source_final[k]),
                train_acc_min=float(L["train_acc"][:, r].min()), train_acc_final=float(L["train_acc"][-1, r]),
                loss_start=float(L["train_loss"][0, r]), loss_final=float(L["train_loss"][-1, r]),
                l2_start=float(l2[0]), l2_final=float(l2[-1]),
                clean_start=before and before[k][0], diag_start=before and before[k][1],
                clean_final=after and after[r][0], diag_final=after and after[r][1],
                curve={str(T): round(float(acc[i]), 5) for T, i in index.items()}))
    return rows


def med(values):
    return float(np.median(values))


def table(rows, out):
    """One block per (p, fraction, batch tag), one line per condition."""
    blocks = sorted({(r["p"], r["width"], r["frac"], r["tag"]) for r in rows})
    for p, width, frac, tag in blocks:
        block = [r for r in rows if (r["p"], r["width"], r["frac"], r["tag"]) == (p, width, frac, tag)]
        nets, steps = sorted({r["net"] for r in block}), block[0]["steps"]
        done = "" if block[0]["complete"] else " (**still running**: numbers are as of this step)"
        out.append(f"\n## p = {p}, width {width}, train fraction {frac}{' ' + tag if tag else ''}\n")
        what = (f"networks {' '.join(map(str, nets))} of the long run, as an earlier batch left them (\"after <its condition>\")"
                if block[0].get("came_from") else f"stuck networks (numbers {' '.join(map(str, nets))} of the long run)")
        out.append(f"{len(nets)} {what}, each continued for {steps:,} steps{done}. Medians over the networks; "
                   f"\"up\" / \"down\" = networks ending more than {MOVED} above / below their start.\n")
        checked = [abs(r["start"] - r["source_final"]) for r in block if r["source_final"] is not None]
        if checked:
            out.append(f"Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most {max(checked):.1e}.\n")
        cols = [T for T in TABLE if T < steps]
        out.append("| condition | start | " + "".join(f"+{T:,} | " for T in cols) + f"end (+{steps:,}) | end, lowest – highest | at or above {LEVEL} | up | down "
                   "| lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |")
        out.append("|" + "---|" * (len(cols) + 11))
        conditions = list(dict.fromkeys(r["condition"] for r in block))             # in the order they were run
        for name in conditions:
            c = [r for r in block if r["condition"] == name]
            ends = [r["final"] for r in c]
            out.append(
                f"| {name} | {med([r['start'] for r in c]):.3f} | "
                + "".join(f"{med([r['curve'][str(T)] for r in c]):.3f} | " for T in cols)
                + f"**{med(ends):.3f}** | {min(ends):.3f} – {max(ends):.3f} | {sum(e >= LEVEL for e in ends)} of {len(c)}"
                f" | {sum(r['final'] - r['start'] > MOVED for r in c)} | {sum(r['final'] - r['start'] < -MOVED for r in c)}"
                f" | {med([r['train_acc_min'] for r in c]):.3f} | {med([r['loss_final'] for r in c]) * 1e6:.2f}"
                f" | {med([r['l2_final'] for r in c]):.1f} | {med([r['tail_change'] for r in c]):+.3f} |")
        start = [r for r in block if r["condition"] == conditions[0]]
        out.append(f"\nAt the start: training loss {med([r['loss_start'] for r in start]) * 1e6:.2f} x 1e-6, "
                   f"weight norm {med([r['l2_start'] for r in start]):.1f} (medians).")
        if all(r.get("clean_final") is not None for r in block):
            out.append(f"\nFrequency use at the end (medians; {width} neurons). Single-frequency neurons: input and output "
                       "weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.\n")
            has_start = all(r.get("clean_start") is not None for r in block)
            out.append("| condition | single-frequency neurons | diagonal share | test accuracy |")
            out.append("|---|---|---|---|")
            if has_start:
                out.append(f"| (the networks at the start) | {med([r['clean_start'] for r in start]):.0f} "
                           f"| {med([r['diag_start'] for r in start]):.2f} | {med([r['start'] for r in start]):.3f} |")
            for name in conditions:
                c = [r for r in block if r["condition"] == name]
                out.append(f"| {name} | {med([r['clean_final'] for r in c]):.0f} | {med([r['diag_final'] for r in c]):.2f} "
                           f"| {med([r['final'] for r in c]):.3f} |")


def figure(rows, run_dir):
    """One picture per (p, fraction): a panel per condition, a line per network, test accuracy against steps."""
    paths = []
    for p, frac, tag in sorted({(r["p"], r["frac"], r["tag"]) for r in rows}):
        block = [r for r in rows if (r["p"], r["frac"], r["tag"]) == (p, frac, tag)]
        conditions = list(dict.fromkeys(r["condition"] for r in block))
        nets = sorted({r["net"] for r in block})
        colour = {k: plt.cm.viridis(i / max(1, len(nets) - 1)) for i, k in enumerate(nets)}
        n_col = 4
        n_row = -(-len(conditions) // n_col)
        fig, axes = plt.subplots(n_row, n_col, figsize=(3.4 * n_col, 2.6 * n_row), sharex=True, sharey=True, squeeze=False)
        for ax, name in zip(axes.flat, conditions):
            for r in (r for r in block if r["condition"] == name):
                T = sorted(int(t) for t in r["curve"])
                # the start is drawn at the left edge (a log axis has no 0)
                ax.plot([300] + T, [r["start"]] + [r["curve"][str(t)] for t in T], color=colour[r["net"]], lw=1.2)
            ax.axhline(LEVEL, color="0.5", lw=0.8, ls="--")
            ax.set_xscale("log")
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(name, fontsize=10)
        for ax in axes.flat[len(conditions):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("steps after the restart")
        for ax in axes[:, 0]:
            ax.set_ylabel("test accuracy")
        fig.suptitle(f"p = {p}, train fraction {frac}: stuck networks trained further, one line per network "
                     f"(left edge = the stuck network; dashed = {LEVEL})", fontsize=11)
        fig.tight_layout()
        path = pathlib.Path(run_dir) / f"unstick_p{p}_f{frac:.4f}{tag}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path.name)
    return paths


def main(run_dir, long_dir=None):
    rows = load(run_dir, long_dir)
    run_dir = pathlib.Path(run_dir)
    json.dump(rows, open(run_dir / "unstick_runs.json", "w"))
    out = ["# Can a stuck network be unstuck?\n",
           "Networks that stopped at a partial test accuracy in the long runs, trained further on the same training "
           "pairs with one optimizer setting changed (unstick.py). The long run used learning rate 1e-3, weight decay 1, "
           "Adam eps 1e-8, full batch; \"control\" keeps all of that. Only the weights were saved, so Adam's moment "
           "estimates start from zero in every condition, the control included."]
    table(rows, out)
    pics = figure(rows, run_dir)
    out.append("\nFigures: " + ", ".join(pics))
    (run_dir / "SUMMARY_unstick.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:3])
