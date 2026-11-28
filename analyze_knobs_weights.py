"""Step 5 follow-up 3: what state is a squared-error network in at the end of training?

    python analyze_knobs_weights.py runs/orcd_step5/knobs     -> SUMMARY_knobs_weights.md, knobs_weights.json

Needs the final weights (<batch>.final.pt), which are not in the repo. Batches without them are skipped.

Two measurements on the squared-error batches (p<p>_w<width>_f<frac>_mse) of the folder.

1. At the end. From the final weights of every network: the training loss itself (the per-step logs only keep a
   cross-entropy-style diagnostic), the same squared error on the test pairs, and the sum of all squared weights.
   Squared error here is the squared distance between the p outputs and the one-hot target, summed over the outputs
   and averaged over the pairs, so a network that outputs all zeros scores exactly 1.

2. Standing still or hovering? Follow-up 2 found that a stuck cross-entropy network is at a fixed point of AdamW:
   the gradient is constant and tiny (about as small as eps), and nothing moves. To see whether that holds here,
   the first grokked and the first stuck network of each batch are trained on for 3,000 steps with the settings
   they were trained with. The optimizer starts with empty running averages, so the first steps are a restart
   transient; only steps 2,000-2,999 are read. Per network:
     loss            mean, lowest and highest training loss over those steps
     sign changes    the share of weights whose gradient has the opposite sign to the step before (a network at
                     rest has none; one that jitters around a valley floor has many)
     balance         AdamW moves a weight by  -lr * (m / (sqrt(v) + eps) + wd * w)  per step, with m and v its
                     running averages of the gradient and of its square. If the weights keep their size on
                     average, m / sqrt(v) = -wd * w for each weight. Given: the correlation between the two
                     sides over the weights with |w| > 0.05.
"""
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

from grokpred.data import split_indices

GROKKED = 0.95
HOVER_STEPS, HOVER_READ_FROM = 3000, 2000


def squared_error(W_in, W_out, idx, p):
    """Mean over the pairs idx (flattened a * p + b) of |outputs - one-hot target|^2, and the accuracy.
    W_in [2p, H]: rows 0..p-1 embed a, rows p..2p-1 embed b. W_out [H, p]."""
    a, b = idx // p, idx % p
    y = (a + b) % p
    out = torch.relu(W_in[a] + W_in[b + p]) @ W_out                         # [n, p]
    loss = ((out - F.one_hot(y, p).to(out.dtype)) ** 2).sum(-1).mean()
    return loss, (out.argmax(-1) == y).to(out.dtype).mean().item()


def at_the_end(W_in, W_out, train, test, p):
    """One network from its final weights (in float64, so that a tiny loss is not rounding)."""
    W_in, W_out = W_in.double(), W_out.double()
    with torch.no_grad():
        train_loss, train_acc = squared_error(W_in, W_out, train, p)
        test_loss, test_acc = squared_error(W_in, W_out, test, p)
    return dict(train_loss=train_loss.item(), train_acc=train_acc, test_loss=test_loss.item(), test_acc=test_acc,
                sq_weights=((W_in ** 2).sum() + (W_out ** 2).sum()).item())


def hover(W_in, W_out, train, p, lr, wd, betas, eps, steps=HOVER_STEPS, read_from=HOVER_READ_FROM):
    """Train one network on from these weights (float32, full batch, as in training) and watch it step by step."""
    W_in = W_in.float().clone().requires_grad_(True)
    W_out = W_out.float().clone().requires_grad_(True)
    opt = torch.optim.AdamW([W_in, W_out], lr=lr, betas=tuple(betas), weight_decay=wd, eps=eps)
    losses, changes, before = [], [], None
    for _ in range(steps):
        opt.zero_grad()
        loss, _ = squared_error(W_in, W_out, train, p)
        loss.backward()
        g = torch.cat([W_in.grad.flatten(), W_out.grad.flatten()])
        if before is not None:
            moving = g != 0                                                # a weight with zero gradient has no sign
            changes.append(((torch.sign(g) != torch.sign(before)) & moving).sum().item() / max(moving.sum().item(), 1))
        before = g.clone()
        losses.append(loss.item())
        opt.step()
    losses, changes = np.array(losses[read_from:]), np.array(changes[read_from - 1:])
    # the optimizer's own running averages after the last step
    m = torch.cat([opt.state[q]["exp_avg"].flatten() for q in (W_in, W_out)])
    v = torch.cat([opt.state[q]["exp_avg_sq"].flatten() for q in (W_in, W_out)])
    w = torch.cat([W_in.detach().flatten(), W_out.detach().flatten()])
    big = w.abs() > 0.05
    drive, pull = (m / (v.sqrt() + eps))[big], (-wd * w)[big]
    return dict(loss_mean=float(losses.mean()), loss_min=float(losses.min()), loss_max=float(losses.max()),
                sign_changes=float(changes.mean()), grad_median=g.abs().median().item(),
                balance=torch.corrcoef(torch.stack([drive, pull]))[0, 1].item()
                if big.sum() > 2 and pull.std() > 0 else None)        # without weight decay there is no pull


def med(rows, key):
    return float(np.median([r[key] for r in rows]))


def main(run_dir):
    run_dir = pathlib.Path(run_dir)
    torch.set_num_threads(4)
    ends, hovers = [], []
    for js in sorted(run_dir.glob("p*_w*_f*_mse.json")):
        weights = js.parent / (js.stem + ".final.pt")
        if not weights.exists():
            continue
        meta, W = json.load(open(js)), torch.load(weights, map_location="cpu")
        cfg = meta["cfg"]
        p, n_train = cfg["p"], int(cfg["frac"] * cfg["p"] ** 2)
        watched = set()                                                     # "grokked" / "stuck": one of each per batch
        for r, rep in enumerate(meta["replicas"]):
            perm = split_indices(p, 1.0, rep["mask_seed"])[0]               # the mask's shuffle of all pairs
            train, test = perm[:n_train], perm[n_train:]
            row = dict(p=p, frac=cfg["frac"], mask=rep["mask_seed"], init=rep["init_seed"],
                       **at_the_end(W["W_in"][r], W["W_out"][r], train, test, p))
            row["state"] = "grokked" if row["test_acc"] >= GROKKED else "stuck"
            ends.append(row)
            if row["state"] not in watched:
                watched.add(row["state"])
                h = hover(W["W_in"][r], W["W_out"][r], train, p, rep["lr"], rep["wd"], cfg["betas"], rep["eps"])
                hovers.append(dict(p=p, frac=cfg["frac"], mask=row["mask"], init=row["init"], state=row["state"],
                                   eps=rep["eps"], **h))
                print(f"  {js.stem} mask {row['mask']} init {row['init']} ({row['state']}): watched", flush=True)

    md = ["# Squared-error networks at the end of training\n",
          "Squared error: |outputs - one-hot target|^2 summed over the outputs, averaged over the pairs (all-zero "
          "outputs score 1). Medians over the networks of a batch that ended grokked (test accuracy 0.95 or more) "
          "or stuck.\n",
          "| p | train fraction | state | networks | training squared error | test squared error | test accuracy "
          "(lowest - highest) | sum of squared weights |", "|---|---|---|---|---|---|---|---|"]
    for p, f in sorted({(r["p"], r["frac"]) for r in ends}, key=lambda t: (t[0], -t[1])):
        for state in ("grokked", "stuck"):
            g = [r for r in ends if (r["p"], r["frac"], r["state"]) == (p, f, state)]
            if g:
                md.append(f"| {p} | {f} | {state} | {len(g)} | {med(g, 'train_loss'):.4f} | {med(g, 'test_loss'):.3f} | "
                          f"{med(g, 'test_acc'):.3f} ({min(r['test_acc'] for r in g):.3f} - {max(r['test_acc'] for r in g):.3f}) | "
                          f"{med(g, 'sq_weights'):,.0f} |")
    md += [f"\n## Standing still or hovering? ({HOVER_STEPS:,} more steps; read over steps {HOVER_READ_FROM:,}-{HOVER_STEPS - 1:,})\n",
           "One grokked and one stuck network per batch, where there is one. Sign changes: share of weights whose "
           "gradient has the opposite sign to the step before. Balance: correlation between m / sqrt(v) and -wd * w "
           "over the weights with |w| > 0.05.\n",
           "| p | train fraction | mask | init | state | training loss: mean | lowest | highest | sign changes "
           "| median gradient size / eps | balance |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in hovers:
        md.append(f"| {h['p']} | {h['frac']} | {h['mask']} | {h['init']} | {h['state']} | {h['loss_mean']:.5f} | {h['loss_min']:.5f} | "
                  f"{h['loss_max']:.5f} | {h['sign_changes']:.2f} | {h['grad_median'] / h['eps']:,.0f} | "
                  + ("–" if h["balance"] is None else f"{h['balance']:.2f}") + " |")
    json.dump(dict(ends=ends, hovers=hovers), open(run_dir / "knobs_weights.json", "w"))
    (run_dir / "SUMMARY_knobs_weights.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
