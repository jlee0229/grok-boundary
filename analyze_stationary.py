"""Step 5 follow-up: is a stuck network at a fixed point of AdamW, and of which objective?

    python analyze_stationary.py runs/orcd_step5/long runs/orcd_step5/shrink [runs/orcd_step5/unstick]
        -> stationary.json and SUMMARY_stationary.md in the last folder given

Needs the final weights (<batch>.final.pt), which are not in the repo.

The idea. One AdamW step on a weight w with gradient g is
    w <- w (1 - lr wd) - lr m / (sqrt(v) + eps),
with m and v running averages of g and g^2. Full batch, the gradient has no noise, so if the weights stop
moving, m = g and sqrt(v) = |g|, and "nothing moves" reads, for every weight,
    g / (|g| + eps) = -wd w        which is the same as        -g = eps wd w / (1 - wd |w|).
Three things follow.
  1. The learning rate is not in the condition. Another learning rate has the same fixed points.
  2. The right-hand side is the slope of a per-weight penalty
         R(w) = (eps / wd) (-wd |w| - ln(1 - wd |w|))  =  eps wd w^2 / 2 + eps wd^2 |w|^3 / 3 + ...
     so a fixed point of full-batch AdamW is a stationary point of  J = loss + sum of R over the weights.
     For small weights R is a plain L2 penalty with the tiny coefficient eps wd; it grows without bound as
     |w| approaches 1 / wd, so no weight can exceed 1 / wd. (That bound is the known "AdamW keeps the largest
     weight below 1 / wd" result; here eps is kept, which gives the penalty inside the bound.)
  3. Every AdamW step moves each weight in the direction that lowers J (the step has the sign of
     -(g + R'(w)), because x / (|x| + eps) increases with x). So J is the quantity that full-batch AdamW
     runs downhill on, and two fixed points on the same training pairs can be compared by their J.

What is measured, per network, on its own training pairs, in float64:
  loss                the training loss (as train.py computes it)
  penalty             the sum of R over all weights, at the optimizer's wd and eps
  J                   loss + penalty
  test accuracy       on all the pairs the network did not train on
  fixed-point error   |(-g) - R'(w)| / |R'(w)| over the output weights (0 = exactly at a fixed point)
  input weights       the same comparison for the input weights: median of (-g) / R'(w), and the share of
                      (pair, neuron) pre-activations within 1e-4 of zero. The loss has a kink wherever a
                      pre-activation is exactly zero (ReLU), the gradient there is not defined, and the
                      weights can rest at such a point with any gradient between the two one-sided ones.
  largest weight x wd how close the largest weight is to the bound 1 / wd (1 = at the bound)
  per neuron          its squared weight norm (input and output weights together) and its penalty divided by what
                      a plain L2 penalty with coefficient eps wd would charge for the same weights (1 = no
                      surcharge; larger weights pay more), separately for single-frequency ("clean") neurons
                      (the rule of analyze_freq.py) and for the others

Compared: (a) the stuck networks of the long runs against the networks that grokked on more data and were
cut to the same training pairs (shrink.py), run for run; (b) the straight line in weight space from each
stuck network to its cut twin: loss, J and accuracy at points along it. A straight line is the crudest
path between two networks (it does not even line up their neurons), so what it shows is an upper limit on
how high the ground between them is; (c) with the unstick folder, every network of those batches before
and after, each at the settings it was trained with.
"""
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

from analyze_freq import CLEAN_SHARE, neuron_table
from grokpred.data import split_indices
from grokpred.losses import margins

KINK = 1e-4


def penalty(w, wd, eps):
    """R(w) per weight: (eps / wd) (-wd |w| - ln(1 - wd |w|)). About eps wd w^2 / 2 for small w; infinite at |w| = 1 / wd."""
    x = wd * w.abs()
    inside = x < 1
    return torch.where(inside, (eps / wd) * (-x - torch.log1p(-x.clamp(max=1 - 1e-12))), torch.full_like(x, float("inf")))


def penalty_slope(w, wd, eps):
    """R'(w) = eps wd w / (1 - wd |w|): what -g must equal at a fixed point of full-batch AdamW."""
    return eps * wd * w / (1 - wd * w.abs())


def measure(W_in, W_out, mask_seed, n_keep, wd, eps):
    """One network on its first n_keep training pairs. W_in [2p, H], W_out [H, p]."""
    p = W_out.shape[1]
    perm = split_indices(p, 1.0, mask_seed)[0]                         # the mask's shuffle of all pairs
    train, rest = perm[:n_keep], perm[n_keep:]                         # trained on the first n_keep; the rest is the test set
    a, b = train // p, train % p
    y = (a + b) % p
    W_in = W_in.double().clone().requires_grad_(True)
    W_out = W_out.double().clone().requires_grad_(True)
    pre = W_in[a] + W_in[b + p]                                        # [n, H]
    loss = F.softplus(-margins((torch.relu(pre) @ W_out)[None], y[None])[0]).mean()
    loss.backward()
    with torch.no_grad():
        ta, tb = rest // p, rest % p
        test_acc = ((torch.relu(W_in[ta] + W_in[tb + p]) @ W_out).argmax(-1) == (ta + tb) % p).double().mean().item()

    w_all = torch.cat([W_in.detach().flatten(), W_out.detach().flatten()])
    R = penalty(w_all, wd, eps).sum().item()
    g_out, slope_out = -W_out.grad.flatten(), penalty_slope(W_out.detach().flatten(), wd, eps)
    g_in, slope_in = -W_in.grad.flatten(), penalty_slope(W_in.detach().flatten(), wd, eps)
    sizeable = W_in.detach().flatten().abs() > 0.01                    # ratios of two near-zero numbers say nothing
    # Per neuron: squared norm and penalty of its own weights (column n of W_in, row n of W_out).
    sq = (W_in.detach() ** 2).sum(0) + (W_out.detach() ** 2).sum(1)
    pen = penalty(W_in.detach(), wd, eps).sum(0) + penalty(W_out.detach(), wd, eps).sum(1)
    t = neuron_table(W_in.detach().numpy(), W_out.detach().numpy())
    size = np.sqrt(t["norm_a"] ** 2 + t["norm_b"] ** 2) * t["norm_c"]
    live = size > 0.01 * size.max()
    clean = torch.from_numpy(live & (t["k_a"] == t["k_b"]) & (t["k_a"] == t["k_c"])
                             & (np.minimum(np.minimum(t["share_a"], t["share_b"]), t["share_c"]) >= CLEAN_SHARE))
    other = torch.from_numpy(live) & ~clean
    middle = lambda x, mask: x[mask].median().item() if mask.any() else None
    surcharge = pen / (eps * wd * sq / 2)
    return dict(loss=loss.item(), penalty=R, J=loss.item() + R, test_acc=test_acc,
                n_clean=int(clean.sum()), clean_sq=middle(sq, clean), other_sq=middle(sq, other),
                clean_surcharge=middle(surcharge, clean), other_surcharge=middle(surcharge, other),
                clean_penalty_share=(pen[clean].sum() / pen.sum()).item(),
                clean_sq_share=(sq[clean].sum() / sq.sum()).item(),          # share of all squared weight in those neurons
                err_out=((g_out - slope_out).norm() / slope_out.norm()).item(),
                ratio_in=(g_in[sizeable] / slope_in[sizeable]).median().item(),
                err_in=((g_in - slope_in).norm() / slope_in.norm()).item(),
                kink_share=(pre.detach().abs() < KINK).double().mean().item(),
                max_w_wd=w_all.abs().max().item() * wd)


LINE = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1]


@torch.no_grad()
def along_the_line(A, B, mask_seed, n_keep, n_seen, wd, eps):
    """Networks (1 - t) A + t B for t in LINE; A, B = (W_in, W_out). Per t: training loss and accuracy on the
    first n_keep pairs of the mask, J, and accuracy on the pairs from n_seen on (never trained on by either)."""
    p = B[1].shape[1]
    perm = split_indices(p, 1.0, mask_seed)[0]
    rows = []
    for t in LINE:
        W_in, W_out = ((1 - t) * A[0] + t * B[0]).double(), ((1 - t) * A[1] + t * B[1]).double()

        def scored(idx):
            a, b = idx // p, idx % p
            logits, y = torch.relu(W_in[a] + W_in[b + p]) @ W_out, (a + b) % p
            return F.softplus(-margins(logits[None], y[None])[0]).mean().item(), (logits.argmax(-1) == y).double().mean().item()

        loss, train_acc = scored(perm[:n_keep])
        R = penalty(torch.cat([W_in.flatten(), W_out.flatten()]), wd, eps).sum().item()
        rows.append(dict(t=t, loss=loss, J=loss + R, train_acc=train_acc, held_out_acc=scored(perm[n_seen:])[1]))
    return rows


def med(rows, key):
    return float(np.median([r[key] for r in rows]))


def stuck_against_cut(long_dir, shrink_dir, out):
    """Every cut network beside the from-scratch network with the same mask and init at the same fraction."""
    rows = []
    for js in sorted(pathlib.Path(shrink_dir).glob("p*_w*_from*.json")):
        meta = json.load(open(js))
        weights = js.with_suffix(".final.pt")
        if not (meta.get("complete") and weights.exists()):
            continue
        cut, cfg = torch.load(weights, map_location="cpu"), meta["cfg"]
        p = cfg["p"]
        for r, rep in enumerate(meta["replicas"]):
            f = rep.get("shrink_to")
            scratch_js = pathlib.Path(long_dir) / f"p{p}_w{cfg['width']}_f{f:.4f}.json" if f else None
            if f is None or not scratch_js.exists() or not scratch_js.with_suffix(".final.pt").exists():
                continue
            scratch_meta = json.load(open(scratch_js))
            k = [i for i, q in enumerate(scratch_meta["replicas"])
                 if (q["mask_seed"], q["init_seed"]) == (rep["mask_seed"], rep["init_seed"])]
            if not k:
                continue
            scratch = torch.load(scratch_js.with_suffix(".final.pt"), map_location="cpu")
            n_keep = rep["shrink_keep"]
            s = measure(scratch["W_in"][k[0]], scratch["W_out"][k[0]], rep["mask_seed"], n_keep, rep["wd"], rep["eps"])
            c = measure(cut["W_in"][r], cut["W_out"][r], rep["mask_seed"], n_keep, rep["wd"], rep["eps"])
            line = along_the_line((scratch["W_in"][k[0]], scratch["W_out"][k[0]]), (cut["W_in"][r], cut["W_out"][r]),
                                  rep["mask_seed"], n_keep, int(cfg["frac"] * p * p), rep["wd"], rep["eps"])
            rows.append(dict(p=p, frac=f, mask=rep["mask_seed"], init=rep["init_seed"], scratch=s, cut=c, line=line))
    if not rows:
        return rows
    out.append("\n## Stuck networks against cut networks, on the same training pairs\n")
    out.append("From scratch = trained at this fraction from the start (the long runs). Cut = grokked on more data, then cut to "
               "the same pairs (same mask and init). Medians over the networks; loss, penalty and J in units of 1e-6.\n")
    out.append("| p | train fraction | networks | from scratch: loss | penalty | J | fixed-point error | cut: loss | penalty | J | fixed-point error "
               "| J, cut minus from scratch | cut lower in |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for p, f in sorted({(r["p"], r["frac"]) for r in rows}, key=lambda t: (t[0], -t[1])):
        g = [r for r in rows if (r["p"], r["frac"]) == (p, f)]
        s, c = [r["scratch"] for r in g], [r["cut"] for r in g]
        d = [r["cut"]["J"] - r["scratch"]["J"] for r in g]
        out.append(f"| {p} | {f} | {len(g)} | {med(s, 'loss') * 1e6:.2f} | {med(s, 'penalty') * 1e6:.1f} | {med(s, 'J') * 1e6:.1f} | {med(s, 'err_out'):.4f} "
                   f"| {med(c, 'loss') * 1e6:.2f} | {med(c, 'penalty') * 1e6:.1f} | {med(c, 'J') * 1e6:.1f} | {med(c, 'err_out'):.4f} "
                   f"| {np.median(d) * 1e6:+.1f} ({100 * np.median(d) / med(s, 'J'):+.0f}%) | {sum(x < 0 for x in d)} of {len(d)} |")
    out.append("\nInput weights and the bound, same networks (medians):\n")
    out.append("| p | train fraction | from scratch: median (-g) / R' on input weights | pre-activations at the kink | largest weight x wd "
               "| cut: median (-g) / R' | at the kink | largest weight x wd |")
    out.append("|---|---|---|---|---|---|---|---|")
    for p, f in sorted({(r["p"], r["frac"]) for r in rows}, key=lambda t: (t[0], -t[1])):
        g = [r for r in rows if (r["p"], r["frac"]) == (p, f)]
        s, c = [r["scratch"] for r in g], [r["cut"] for r in g]
        out.append(f"| {p} | {f} | {med(s, 'ratio_in'):.3f} | {med(s, 'kink_share'):.3f} | {med(s, 'max_w_wd'):.2f} "
                   f"| {med(c, 'ratio_in'):.3f} | {med(c, 'kink_share'):.3f} | {med(c, 'max_w_wd'):.2f} |")
    out.append("\nPer neuron, same networks (medians over the networks of each network's median neuron). Squared norm = a neuron's "
               "input and output weights together; surcharge = its penalty divided by what a plain L2 penalty (eps wd w^2 / 2) would charge:\n")
    out.append("| p | train fraction | from scratch: single-frequency neurons | their squared norm | surcharge | the others: squared norm | surcharge "
               "| share of the penalty on single-frequency neurons | cut: single-frequency neurons | squared norm | surcharge | the others: squared norm | surcharge | share of the penalty |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    num = lambda rs, key, d=1: "–" if any(r[key] is None for r in rs) else f"{med(rs, key):.{d}f}"
    for p, f in sorted({(r["p"], r["frac"]) for r in rows}, key=lambda t: (t[0], -t[1])):
        g = [r for r in rows if (r["p"], r["frac"]) == (p, f)]
        cells = []
        for x in ([r["scratch"] for r in g], [r["cut"] for r in g]):
            cells += [f"{med(x, 'n_clean'):.0f}", num(x, "clean_sq"), num(x, "clean_surcharge", 2), num(x, "other_sq"), num(x, "other_surcharge", 2),
                      f"{med(x, 'clean_penalty_share'):.2f}"]
        out.append(f"| {p} | {f} | " + " | ".join(cells) + " |")
    out.append("\n## The straight line from a stuck network to its cut twin\n")
    out.append("Weights (1 - t) x stuck + t x cut. Medians over the pairs of networks; held-out = pairs neither network "
               "trained on. A straight line is the crudest path, so the rise in between is an upper limit on the barrier.\n")
    for p, f in sorted({(r["p"], r["frac"]) for r in rows}, key=lambda t: (t[0], -t[1])):
        g = [r["line"] for r in rows if (r["p"], r["frac"]) == (p, f)]
        at = lambda j, key: float(np.median([line[j][key] for line in g]))
        top = max(range(len(LINE)), key=lambda j: at(j, "loss"))
        out.append(f"- p = {p}, fraction {f}: training loss {at(0, 'loss'):.1e} at the stuck end, {at(len(LINE) - 1, 'loss'):.1e} at the cut end, "
                   f"highest {at(top, 'loss'):.2f} at t = {LINE[top]} ({at(top, 'loss') / at(0, 'loss'):,.0f} times the stuck end); "
                   f"lowest training accuracy on the line {min(at(j, 'train_acc') for j in range(len(LINE))):.3f}; held-out accuracy "
                   + ", ".join(f"{at(j, 'held_out_acc'):.2f}" for j in (0, 5, 7, 9, 11, 14)) + " at t = 0, 0.3, 0.5, 0.7, 0.9, 1.")
    return rows


def unstick_before_after(unstick_dir, long_dir, out):
    """Every network of the unstick batches at its start and at its end, at the settings it was trained with."""
    rows = []
    for js in sorted(pathlib.Path(unstick_dir).glob("p*_w*_f*_unstick*.json")):
        meta = json.load(open(js))
        weights = js.parent / (js.stem + ".final.pt")
        if not (meta.get("complete") and weights.exists()):
            continue
        cfg = meta["cfg"]
        source = cfg.get("source", js.name.split("_unstick")[0])
        source_pt = (js.parent if "source" in cfg else pathlib.Path(long_dir)) / (source + ".final.pt")
        if not source_pt.exists():
            continue
        after, before = torch.load(weights, map_location="cpu"), torch.load(source_pt, map_location="cpu")
        n_keep = int(cfg["frac"] * cfg["p"] ** 2)
        for r, rep in enumerate(meta["replicas"]):
            k = rep["start_from"][1]
            rows.append(dict(p=cfg["p"], frac=cfg["frac"], tag=js.stem.split("_unstick")[1], net=rep["net"],
                             condition=rep["condition"] if "came_from" not in rep else f"after {rep['came_from']}: {rep['condition']}",
                             wd=rep["wd"], eps=rep["eps"], batch=rep.get("batch"),
                             # the start is scored under the new settings: that is the objective the continued run descends
                             start=measure(before["W_in"][k], before["W_out"][k], rep["mask_seed"], n_keep, rep["wd"], rep["eps"]),
                             end=measure(after["W_in"][r], after["W_out"][r], rep["mask_seed"], n_keep, rep["wd"], rep["eps"])))
    if not rows:
        return rows
    out.append("\n## The unstick batches: each network before and after, at the settings it was continued with\n")
    out.append("J at the start is the network it started from, scored with the condition's own weight decay and eps (the "
               "objective the continued run then descends). \"Beyond the bound\": the starting network has a weight larger "
               "than 1 / wd, where the penalty is infinite. With minibatches the fixed-point condition does not apply (the "
               "gradient is noisy), so a large error there is expected. Medians over the networks; J in units of 1e-6.\n")
    out.append("| p | train fraction | condition | J at the start | J at the end | change | lower in | fixed-point error at the end "
               "| largest weight x wd at the end | test accuracy at the start | at the end |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted({(r["p"], r["frac"], r["tag"]) for r in rows}):
        block = [r for r in rows if (r["p"], r["frac"], r["tag"]) == key]
        for name in dict.fromkeys(r["condition"] for r in block):
            g = [r for r in block if r["condition"] == name]
            s, e = [r["start"] for r in g], [r["end"] for r in g]
            d = [r["end"]["J"] - r["start"]["J"] for r in g]
            if all(np.isfinite(x["J"]) for x in s):
                change = f"{med(s, 'J') * 1e6:.1f} | {med(e, 'J') * 1e6:.1f} | {np.median(d) * 1e6:+.2f} | {sum(x < 0 for x in d)} of {len(d)}"
            else:
                change = f"beyond the bound | {med(e, 'J') * 1e6:.1f} | – | –"
            out.append(f"| {key[0]} | {key[1]}{' ' + key[2] if key[2] else ''} | {name} | {change} | {med(e, 'err_out'):.4f} "
                       f"| {med(e, 'max_w_wd'):.2f} | {med(s, 'test_acc'):.3f} | {med(e, 'test_acc'):.3f} |")
    out.append("\nWhere the weight sits, same batches (medians over the networks; a neuron's squared norm = its input and output "
               "weights together; \"share\" = the part of all squared weight that is in single-frequency neurons; surcharge = a "
               "single-frequency neuron's penalty divided by what a plain L2 penalty would charge, under the condition's settings):\n")
    out.append("| p | train fraction | condition | single-frequency neurons: start | end | their squared norm: start | end "
               "| the others' squared norm: start | end | share: start | end | surcharge at the end | test accuracy at the end |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted({(r["p"], r["frac"], r["tag"]) for r in rows}):
        block = [r for r in rows if (r["p"], r["frac"], r["tag"]) == key]
        for name in dict.fromkeys(r["condition"] for r in block):
            g = [r for r in block if r["condition"] == name]
            s, e = [r["start"] for r in g], [r["end"] for r in g]
            num = lambda rs, k, d=1: "–" if any(r[k] is None or not np.isfinite(r[k]) for r in rs) else f"{med(rs, k):.{d}f}"
            out.append(f"| {key[0]} | {key[1]}{' ' + key[2] if key[2] else ''} | {name} | {med(s, 'n_clean'):.0f} | {med(e, 'n_clean'):.0f} "
                       f"| {num(s, 'clean_sq')} | {num(e, 'clean_sq')} | {num(s, 'other_sq')} | {num(e, 'other_sq')} "
                       f"| {med(s, 'clean_sq_share'):.2f} | {med(e, 'clean_sq_share'):.2f} | {num(e, 'clean_surcharge', 2)} | {med(e, 'test_acc'):.3f} |")
    for key in sorted({(r["p"], r["frac"]) for r in rows}, key=lambda t: (t[0], -t[1])):
        e = [r["end"] for r in rows if (r["p"], r["frac"]) == key]
        rank = lambda x: np.argsort(np.argsort(x))
        out.append(f"\np = {key[0]}, fraction {key[1]}: over all {len(e)} end states, the rank correlation between the share of squared "
                   f"weight in single-frequency neurons and test accuracy is "
                   f"{np.corrcoef(rank([x['clean_sq_share'] for x in e]), rank([x['test_acc'] for x in e]))[0, 1]:+.2f}.")
    # The weight decay series alone (the long runs' settings with only weight decay changed, straight from the
    # stuck network): does one curve, test accuracy against that share, hold across fractions and weight decays?
    series = [r for r in rows if r["tag"] in ("", "_wd") and (r["condition"] == "control" or r["condition"].startswith("wd "))]
    if len({r["wd"] for r in series}) > 3:
        rank = lambda x: np.argsort(np.argsort(x))
        corr = lambda g: np.corrcoef(rank([r["end"]["clean_sq_share"] for r in g]), rank([r["end"]["test_acc"] for r in g]))[0, 1]
        fracs = sorted({r["frac"] for r in series}, reverse=True)
        out.append(f"\nThe weight decay series alone (control and the 'wd' conditions, {len(series)} end states over {len(fracs)} train fractions): "
                   f"rank correlation between that share and test accuracy {corr(series):+.2f} over all of them; inside each fraction "
                   + ", ".join(f"{corr([r for r in series if r['frac'] == fr]):+.2f} ({fr})" for fr in fracs) + ". Medians per fraction and weight decay:\n")
        wds = sorted({r["wd"] for r in series})
        out.append("| train fraction | " + " | ".join(f"wd {w:g}: share, test accuracy" for w in wds) + " |")
        out.append("|---|" + "---|" * len(wds))
        for fr in fracs:
            cells = []
            for w in wds:
                e = [r["end"] for r in series if r["frac"] == fr and r["wd"] == w]
                cells.append(f"{med(e, 'clean_sq_share'):.2f}, {med(e, 'test_acc'):.3f}" if e else "–")
            out.append(f"| {fr} | " + " | ".join(cells) + " |")
    same_objective(rows, out)
    return rows


def same_objective(rows, out):
    """The end states that are fixed points of the long runs' own objective (weight decay 1, eps 1e-8, full batch),
    each beside the stuck network it descends from: is J lower there, and does test accuracy follow?"""
    from scaling import EPS, WD
    stuck = {(r["p"], r["frac"], r["net"]): r["start"] for r in rows if r["tag"] == "" and r["condition"] == "control"}
    ends = [r for r in rows if (r["wd"], r["eps"], r["batch"]) == (WD, EPS, None) and (r["p"], r["frac"], r["net"]) in stuck]
    if not ends:
        return
    out.append("\n## End states under the long runs' own settings, beside the stuck network each came from\n")
    out.append("Only conditions that end under weight decay 1, eps 1e-8, full batch, so every row is scored with the same J "
               "as the stuck network (a learning rate does not enter J). \"after X: control\" = second stage: the network as "
               "condition X left it, continued under the long runs' settings. Medians over the networks; J in units of 1e-6.\n")
    out.append("| p | train fraction | condition | networks | J, end minus stuck | lower in | fixed-point error at the end "
               "| single-frequency neurons, stuck | at the end | test accuracy, stuck | at the end |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    pts = []
    for key in sorted({(r["p"], r["frac"]) for r in ends}, key=lambda t: (t[0], -t[1])):
        block = [r for r in ends if (r["p"], r["frac"]) == key]
        for name in dict.fromkeys(r["condition"] for r in block):
            g = [r for r in block if r["condition"] == name]
            s, e = [stuck[(r["p"], r["frac"], r["net"])] for r in g], [r["end"] for r in g]
            d = [y["J"] - x["J"] for x, y in zip(s, e)]
            pts += [(key, name, y["J"] - x["J"], y["test_acc"] - x["test_acc"], y["err_out"]) for x, y in zip(s, e)]
            out.append(f"| {key[0]} | {key[1]} | {name} | {len(g)} | {np.median(d) * 1e6:+.2f} ({100 * np.median(d) / med(s, 'J'):+.1f}%) "
                       f"| {sum(x < 0 for x in d)} of {len(d)} | {med(e, 'err_out'):.4f} | {med(s, 'n_clean'):.0f} | {med(e, 'n_clean'):.0f} "
                       f"| {med(s, 'test_acc'):.3f} | {med(e, 'test_acc'):.3f} |")
    # Does a lower J go with a higher test accuracy? Pooled over the end states, and inside one condition
    # (where the networks differ only in mask and init, not in how hard they were pushed).
    rank = lambda x: np.argsort(np.argsort(x))
    corr = lambda dj, da: np.corrcoef(rank(dj), rank(da))[0, 1]
    for key in sorted({k for k, *_ in pts}, key=lambda t: (t[0], -t[1])):
        moved = [(name, dj, da) for k, name, dj, da, err in pts if k == key and name != "control" and err < 0.01]
        if len(moved) < 8:
            continue
        dj, da = np.array([m[1:] for m in moved]).T
        out.append(f"\np = {key[0]}, fraction {key[1]}: over the {len(moved)} settled end states other than the control, the rank "
                   f"correlation between the change in J and the change in test accuracy is {corr(dj, da):+.2f} "
                   f"(J lower in {int((dj < 0).sum())}, test accuracy higher in {int((da > 0).sum())}, both in {int(((dj < 0) & (da > 0)).sum())}). "
                   "Inside one condition, over its networks: "
                   + ", ".join(f"{name} {corr(*np.array([m[1:] for m in moved if m[0] == name]).T):+.2f}"
                               for name in dict.fromkeys(m[0] for m in moved)
                               if sum(m[0] == name for m in moved) >= 6 and not name.startswith("lr ")) + ".")


def figure(result, folder):
    """Per train fraction: every end state under the long runs' own settings as one dot. Across: how far its J is
    below the stuck network it came from (percent). Up: its test accuracy (left) and how much test accuracy it
    gained over that stuck network (right). The cut twins, each against its own stuck twin, as crosses."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scaling import EPS, WD
    rows = result["unstick"]
    stuck = {(r["p"], r["frac"], r["net"]): r["start"] for r in rows if r["tag"] == "" and r["condition"] == "control"}
    ends = [r for r in rows if (r["wd"], r["eps"], r["batch"]) == (WD, EPS, None) and (r["p"], r["frac"], r["net"]) in stuck]
    for p, frac in sorted({(r["p"], r["frac"]) for r in ends}):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharex=True)
        block = [r for r in ends if (r["p"], r["frac"]) == (p, frac)]
        cut = [r for r in result["stuck_against_cut"] if (r["p"], r["frac"]) == (p, frac)]
        for ax, gain in zip(axes, (False, True)):
            for i, name in enumerate(dict.fromkeys(r["condition"] for r in block)):
                g = [r for r in block if r["condition"] == name]
                was = [stuck[(p, frac, r["net"])] for r in g]
                ax.scatter([100 * (r["end"]["J"] / w["J"] - 1) for r, w in zip(g, was)],
                           [r["end"]["test_acc"] - gain * w["test_acc"] for r, w in zip(g, was)],
                           s=22, color=plt.cm.tab20(i % 20), label=name)
            ax.scatter([100 * (r["cut"]["J"] / r["scratch"]["J"] - 1) for r in cut],
                       [r["cut"]["test_acc"] - gain * r["scratch"]["test_acc"] for r in cut],
                       marker="x", s=40, color="black", label="grokked on more data, then cut")
            ax.set_xlabel("J at the end, relative to the stuck network it came from (%)")
            ax.set_ylabel("test accuracy gained over that stuck network" if gain else "test accuracy")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7, ncol=2, loc="lower left")
        fig.suptitle(f"p = {p}, train fraction {frac}: resting points of the same objective (weight decay 1, eps 1e-8, full batch)")
        fig.tight_layout()
        fig.savefig(folder / f"fixed_points_p{p}_f{frac:.4f}.png", dpi=130)
        plt.close(fig)


def finite(x):
    """The same nested lists and dicts with infinite or undefined numbers replaced by None (which JSON can hold)."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def main(long_dir, shrink_dir, unstick_dir=None):
    out = ["# Is a stuck network at a fixed point of AdamW, and of which objective?\n",
           "Full-batch AdamW stops where, for every weight, -g = R'(w) with R(w) = (eps / wd) (-wd |w| - ln(1 - wd |w|)): a "
           "stationary point of J = loss + sum of R. The learning rate is not in that condition. \"Fixed-point error\" is "
           "|(-g) - R'| / |R'| over the output weights. (Derivation at the top of analyze_stationary.py.)"]
    result = dict(stuck_against_cut=stuck_against_cut(long_dir, shrink_dir, out))
    if unstick_dir:
        result["unstick"] = unstick_before_after(unstick_dir, long_dir, out)
    target = pathlib.Path(unstick_dir or shrink_dir)
    if unstick_dir:
        figure(result, target)
    json.dump(finite(result), open(target / "stationary.json", "w"))
    (target / "SUMMARY_stationary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:4])
