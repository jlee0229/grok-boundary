"""Step 4 (b): which training pairs move a run's grokking time, and why?

    python analyze_pairs.py runs/kaggle_step4/runs/step4 runs/kaggle_step3/runs/variance

Inputs: pairs{0..3}.{json,npz,snaps.pt} from step4.py (one (mask, init) cell per block: the base run,
4 one-float-step nudges, 64 single-pair removals, 16 of those repeated with a nudge, 16 double removals;
the base run's weights at steps 0-8000) and step 3's grid (for the between-run spread of ln t95).

d = ln t95(copy) - ln t95(base), i.e. roughly the fractional change in grokking time.

1. Size: how big is a single removal's effect, next to rounding noise (the nudges) and next to the
   spread between unrelated runs? ("Keeps x% of its place" = 1 - mean(d^2) / (2 var), as in step 3.)
   Within a cell the removals scatter around a common, cell-specific shift (the base run is itself one
   draw from that scatter), so sizes are also reported within cell: the cell's mean shift, and the sd
   of single removals around it.
2. Repeatability: removal j and removal j + nudge share the pair but not the rounding noise. If the
   outcome is fixed by the resulting training set, d and d' agree. Correlations are within cell (both
   centered on the cell's mean single-removal shift), so the common shift cannot inflate them.
3. Additivity: is the effect of removing two pairs the sum of the two single effects? Again within
   cell; also, do double removals scatter twice as far as single ones (as additive effects would)?
4. What predicts a pair's effect: whether its mirror (b, a) is also trained on, how many training pairs
   share its answer / its a / its b, how hard the base run finds it early (loss, margin, gradient size,
   gradient alignment with the whole training set), and how its removal changes the training set's
   Fourier content at the frequencies the base run ends up using.

Writes SUMMARY_pairs.md into the step-4 run directory.
"""
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

from analyze_boundary import crossing
from grokpred.data import split_indices

P = 97


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    rx, ry = np.argsort(np.argsort(x[ok])), np.argsort(np.argsort(y[ok]))
    return float(np.corrcoef(rx, ry)[0, 1])


def log_t95(step, acc):
    """ln of the interpolated first crossing of test accuracy 0.95; nan if the run never got there."""
    t = crossing(step, acc)
    return np.nan if t is None else float(np.log(t))


def grid_var(step3):
    lts = []
    for js in sorted(step3.glob("grid*.json")):
        L = np.load(js.with_suffix(".npz"))
        lts += [log_t95(L["step"], L["test_acc"][:, r]) for r in range(L["test_acc"].shape[1])]
    return float(np.nanvar(lts))


# ---------- per-pair features from the base run ----------

def margin_loss_and_grad(W_in, W_out, a, b):
    """Per-example margin, loss and loss gradient (flattened) for pairs (a, b), in float64.
    W_in [2p, H], W_out [H, p]; a, b int arrays."""
    Wi = torch.tensor(W_in, dtype=torch.float64, requires_grad=True)
    Wo = torch.tensor(W_out, dtype=torch.float64, requires_grad=True)
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    y = (a + b) % P
    z = F.relu(Wi[a] + Wi[P + b]) @ Wo                                    # [n, p]
    z_y = z.gather(1, y[:, None]).squeeze(1)
    m = z_y - torch.logsumexp(z.scatter(1, y[:, None], float("-inf")), dim=1)
    return m, F.softplus(-m), Wi, Wo


def per_pair_grads(W_in, W_out, a, b):
    """Gradient of each listed pair's loss, flattened: [n, n_params]."""
    out = []
    for ai, bi in zip(a, b):
        _, loss, Wi, Wo = margin_loss_and_grad(W_in, W_out, [ai], [bi])
        gi, go = torch.autograd.grad(loss.sum(), [Wi, Wo])
        out.append(torch.cat([gi.flatten(), go.flatten()]))
    return torch.stack(out)


def full_grad(W_in, W_out, a, b):
    _, loss, Wi, Wo = margin_loss_and_grad(W_in, W_out, a, b)
    gi, go = torch.autograd.grad(loss.mean(), [Wi, Wo])
    return torch.cat([gi.flatten(), go.flatten()])


def spectrum_a(W_in):
    return (np.abs(np.fft.rfft(W_in[:P], axis=0)) ** 2).sum(-1)[1:]          # power at k = 1..48


def pair_features(cell_reps, snaps, final_in, frac):
    """Features of each removed pair (rows of kind "drop", in order)."""
    m = cell_reps[0]["mask_seed"]
    tr, _ = split_indices(P, frac, m)
    A, B = (tr // P).numpy(), (tr % P).numpy()
    Y = (A + B) % P
    train = set(zip(A.tolist(), B.tolist()))
    drops = [r for r in cell_reps if r["kind"] == "drop"]
    pa = np.array([r["drop_pairs"][0][0] for r in drops])
    pb = np.array([r["drop_pairs"][0][1] for r in drops])
    py = (pa + pb) % P
    feats = {
        "mirror_trained": np.array([(y_, x_) in train for x_, y_ in zip(pa, pb)], float),
        "n_same_answer": np.array([(Y == v).sum() for v in py], float),
        "n_same_a": np.array([(A == v).sum() for v in pa], float),
        "n_same_b": np.array([(B == v).sum() for v in pb], float),
    }
    # Fourier: the training set's class-count spectrum C(k) = sum_y n_y w^(k y) is the mask's 2-D
    # spectrum on the diagonal (k, k); its difference-count spectrum D(k) is the (k, -k) line.
    # Removing pair (a, b) subtracts w^(k y) from C(k) and w^(k (a - b)) from D(k).
    key = np.argsort(-spectrum_a(final_in))[:6] + 1
    w = np.exp(-2j * np.pi / P)
    C = np.array([(w ** (k * Y)).sum() for k in key])
    Dd = np.array([(w ** (k * ((A - B) % P))).sum() for k in key])
    dC = np.array([np.mean(np.abs(C - w ** (key * v)) ** 2 - np.abs(C) ** 2) for v in py])
    dD = np.array([np.mean(np.abs(Dd - w ** (key * ((x_ - y_) % P))) ** 2 - np.abs(Dd) ** 2) for x_, y_ in zip(pa, pb)])
    feats["d|C(k)|^2 at key k"], feats["d|D(k)|^2 at key k"] = dC, dD
    # how the base run sees each pair early on
    for j, s in enumerate(snaps["step"]):
        Wi, Wo = snaps["W_in"][j, 0].double().numpy(), snaps["W_out"][j, 0].double().numpy()
        mg, loss, _, _ = margin_loss_and_grad(Wi, Wo, pa, pb)
        g = per_pair_grads(Wi, Wo, pa, pb)
        gf = full_grad(Wi, Wo, A, B)
        feats[f"loss@{s}"] = loss.detach().numpy()
        feats[f"margin@{s}"] = mg.detach().numpy()
        feats[f"|grad|@{s}"] = g.norm(dim=1).numpy()
        feats[f"cos(grad, full)@{s}"] = (g @ gf / (g.norm(dim=1) * gf.norm() + 1e-30)).numpy()
    return pa, pb, feats


# ---------- main ----------

def main(step4_dir, step3_dir):
    step4, step3 = pathlib.Path(step4_dir), pathlib.Path(step3_dir)
    var = grid_var(step3)
    kept = lambda d: 1 - np.mean(np.square(d)) / (2 * var)
    rms = lambda d: float(np.sqrt(np.mean(np.square(d))))
    cells, bad_forks, lines = [], 0, ["# Step 4 (b): which training pairs move grokking time?", ""]
    for js in sorted(step4.glob("pairs*.json")):
        if not js.with_suffix(".npz").exists():
            continue
        meta, L = json.load(open(js)), np.load(js.with_suffix(".npz"))
        reps = meta["replicas"]
        lt = np.array([log_t95(L["step"], L["test_acc"][:, r]) for r in range(len(reps))])
        bad_forks += sum(c["max_abs_diff_before"] != 0 for c in meta["fork_check"])
        d = lt - lt[0]
        kind = np.array([r["kind"] for r in reps])
        snaps = torch.load(js.with_name(js.stem + ".snaps.pt"))
        final = torch.load(js.with_name(js.stem + ".final.pt"))["W_in"][0].double().numpy()
        pa, pb, feats = pair_features(reps, snaps, final, meta["cfg"]["frac"])
        drop_idx = np.where(kind == "drop")[0]
        rep_pair = {reps[i]["pair"]: i for i in np.where(kind == "drop_ulp")[0]}
        cells.append(dict(name=js.stem, mask=reps[0]["mask_seed"], init=reps[0]["init_seed"], t95=float(np.exp(lt[0])),
                          ulp=d[kind == "ulp"], drop=d[drop_idx], pa=pa, pb=pb, feats=feats,
                          repeat=[(d[drop_idx[j]], d[i]) for j, i in rep_pair.items()],
                          double=[(d[i], d[drop_idx[reps[i]["pair"][0]]], d[drop_idx[reps[i]["pair"][1]]])
                                  for i in np.where(kind == "drop2")[0]],
                          last_step=int(L["step"][-1]), grokked=bool(np.isfinite(lt).all())))
    if not cells:
        raise SystemExit("no pairs*.json with logs found")

    lines += [f"{len(cells)} cells at fraction 0.30; between-run sd of ln t95 (step 3 grid) = {np.sqrt(var):.4f}. "
              f"Forks not identical to their base before the perturbation: {bad_forks}.", "",
              "| cell | mask | init | base t95 | all copies grokked | last step |", "|---|---|---|---|---|---|"]
    lines += [f"| {c['name']} | {c['mask']} | {c['init']} | {c['t95']:,.0f} | {c['grokked']} | {c['last_step']:,} |" for c in cells]

    ulp = np.concatenate([c["ulp"] for c in cells])
    drop = np.concatenate([c["drop"] for c in cells])
    dbl = np.array([x for c in cells for x in c["double"]])
    for c in cells:
        c["m"] = float(c["drop"].mean())
    sd_in = float(np.sqrt(np.mean(np.concatenate([(c["drop"] - c["m"]) ** 2 for c in cells]))))
    lines += ["", "## 1. Size of the effect", "",
              "| copies | n | rms d | mean d | keeps this much of a run's place |", "|---|---|---|---|---|",
              f"| one-float-step nudge | {len(ulp)} | {rms(ulp):.4f} | {ulp.mean():+.4f} | {kept(ulp):.2f} |",
              f"| one pair removed | {len(drop)} | {rms(drop):.4f} | {drop.mean():+.4f} | {kept(drop):.2f} |",
              f"| two pairs removed | {len(dbl)} | {rms(dbl[:, 0]):.4f} | {dbl[:, 0].mean():+.4f} | {kept(dbl[:, 0]):.2f} |",
              "", "Removing one pair shrinks the training set by 1/2,822; the delay law alone predicts mean d = +0.0017. "
              f"Share of single removals that move t95 by more than the largest nudge in their cell: "
              f"{np.mean(np.concatenate([np.abs(c['drop']) > np.abs(c['ulp']).max() for c in cells])):.2f}.", "",
              "Within cell:", "", "| cell | mean d, 1 pair removed | sd around it | mean d, 2 pairs removed | sd around it |", "|---|---|---|---|---|"]
    for c in cells:
        dd = np.array([x[0] for x in c["double"]])
        lines.append(f"| {c['name']} | {c['m']:+.4f} | {c['drop'].std():.4f} | {dd.mean():+.4f} | {dd.std():.4f} |")
    lines += ["", f"Pooled sd of single removals around their cell's mean: {sd_in:.4f}. As a share of the between-run "
              f"variance: {sd_in ** 2 / var:.2f}. That share of a run's grokking time changes whenever one training pair "
              f"changes; the other {1 - sd_in ** 2 / var:.2f} is shared by the run's one-pair neighbours.", ""]

    lines += ["## 2. Is a pair's effect a property of the pair?", ""]
    rep = np.concatenate([np.array(c["repeat"]) - c["m"] for c in cells if c["repeat"]])
    if len(rep):
        r = float(np.corrcoef(rep[:, 0], rep[:, 1])[0, 1])
        lines += [f"{len(rep)} removals repeated with an extra one-float-step nudge (within cell): correlation of d with d' = {r:.2f} "
                  f"(Spearman {spearman(rep[:, 0], rep[:, 1]):.2f}); rms of (d - d')/sqrt 2 = {rms((rep[:, 0] - rep[:, 1]) / np.sqrt(2)):.4f} "
                  f"against within-cell rms {rms(rep.ravel()):.4f}. So about {max(r, 0):.0%} of a removal's within-cell effect is fixed "
                  "by the training set it leaves, not by rounding noise.", ""]

    # cells that share a mask remove the same pairs (pair_choices depends only on the mask)
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            ci, cj = cells[i], cells[j]
            if ci["mask"] == cj["mask"] and np.array_equal(ci["pa"], cj["pa"]) and np.array_equal(ci["pb"], cj["pb"]):
                lines += [f"Cells {ci['name']} and {cj['name']} share mask {ci['mask']} (inits {ci['init']} and {cj['init']}), "
                          f"so the same {len(ci['drop'])} pairs were removed in both: correlation of d across the two inits = "
                          f"{np.corrcoef(ci['drop'], cj['drop'])[0, 1]:.2f} (Spearman {spearman(ci['drop'], cj['drop']):.2f}; "
                          f"chance level for {len(ci['drop'])} values: about ±{1.96 / np.sqrt(len(ci['drop']) - 1):.2f}). "
                          "Near 0 means a pair's effect depends on the init as much as on the pair.", ""]

    lines += ["## 3. Do two removals add up?", ""]
    if len(dbl):
        both = np.concatenate([np.array([x[0] for x in c["double"]]) - c["m"] for c in cells])
        summ = np.concatenate([np.array([x[1] + x[2] for x in c["double"]]) - 2 * c["m"] for c in cells])
        slope = float(np.polyfit(summ, both, 1)[0])
        lines += [f"{len(both)} double removals, within cell (each d measured from the cell's mean single-removal shift): "
                  f"correlation of d(both) with d(first) + d(second) = {np.corrcoef(summ, both)[0, 1]:.2f}, slope {slope:.2f} "
                  f"(1 = additive, 0 = unrelated); rms of d(both) = {rms(both):.4f} vs rms of the sum = {rms(summ):.4f} "
                  "(additive effects would make these equal).", ""]

    # features, pooled over cells, d centered within each cell
    names = list(cells[0]["feats"])
    dc = np.concatenate([c["drop"] - c["drop"].mean() for c in cells])
    X = {n: np.concatenate([c["feats"][n] for c in cells]) for n in names}
    lines += ["## 4. What predicts a pair's effect?", "",
              f"Spearman over {len(dc)} single removals (d centered within each cell). For {len(dc)} unrelated values, "
              f"|Spearman| > {1.96 / np.sqrt(len(dc) - 1):.2f} happens by chance about 5% of the time.", "",
              "| feature | with d | with abs(d) |", "|---|---|---|"]
    lines += [f"| {n} | {spearman(X[n], dc):+.2f} | {spearman(X[n], np.abs(dc)):+.2f} |" for n in names]
    mt = X["mirror_trained"] == 1
    lines += ["", f"Mirror (b, a) also trained on: rms d = {rms(dc[mt]):.4f} (n={mt.sum()}); mirror held out: "
              f"rms d = {rms(dc[~mt]):.4f} (n={(~mt).sum()}); mean d {dc[mt].mean():+.4f} vs {dc[~mt].mean():+.4f}.", ""]

    lines += ["## Largest single-removal effects", "", "| cell | pair (a, b) | answer | d | mirror trained |", "|---|---|---|---|---|"]
    for c in cells:
        for j in np.argsort(-np.abs(c["drop"]))[:3]:
            lines.append(f"| {c['name']} | ({c['pa'][j]}, {c['pb'][j]}) | {(c['pa'][j] + c['pb'][j]) % P} | {c['drop'][j]:+.4f} | "
                         f"{bool(c['feats']['mirror_trained'][j])} |")
    (step4 / "SUMMARY_pairs.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:3])
