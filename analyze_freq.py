"""Step 6: how many frequencies does a trained network use, and does weight decay thin them out?

    python analyze_freq.py            -> runs/step6/SUMMARY_freq.md  (uses final weights already on disk)

Background. The addition table is diagonal in the Fourier basis: the ideal logits are
    z(a, b, c) = sum over frequencies k of  alpha_k * cos(2 pi k (a + b - c) / p).
With alpha_k equal for every k this sum is a spike at c = a + b (exact completion of the table). But
classifying every pair correctly with a margin of order 1 only needs about log p frequencies. The
literature review's corrected weight-decay cost says plain L2 weight decay should prefer few, large
frequency components, K = Theta(log p), while the max-margin result for this architecture (Morwani et
al.) spreads evenly over all (p - 1) / 2. Step 4 saw every frequency in use at p = 97. This script
measures it properly, on weights the earlier steps saved, and asks whether more training or more
weight decay moves the count.

Measured per run (W_in [2p, H]: rows 0..p-1 read a, rows p..2p-1 read b; W_out [H, p]):

  the function   The logits for all p^3 (a, b, c), minus their mean over c (softmax ignores it), are
                 Fourier-transformed in all three indices. The coefficient at (k, k, -k) is the amplitude
                 of cos(2 pi k (a + b - c) / p).
                   diag share   share of the logits' variance carried by those diagonal terms
                                (1 = the network computes a pure function of a + b - c)
                   alpha_k      the amplitude at each k = 1..(p-1)/2
                   K_eff        (sum alpha)^2 / sum alpha^2: the number of frequencies if all were
                                equally strong ((p-1)/2 = 48 at p = 97 if flat, 1 if a single frequency)
                   K_10         how many alpha_k exceed 10% of the largest

  the neurons    Each neuron's a-weights, b-weights and output weights are Fourier-transformed over the
                 token index (the constant term is left out).
                   clean        the neuron's top frequency is the same in all three and holds at least
                                half of the power in each
                   K_clean      number of frequencies with at least one clean neuron
                   per freq     clean neurons per frequency (min / median / max over frequencies)
                   dead         neurons whose weights have shrunk to < 1% of the largest neuron's
                   phase        for clean neurons, how well the phases satisfy phi_a + phi_b = phi_c
                                (1 = exactly, 0 = unrelated): the relation a neuron needs so that its
                                cos(k(a + b)) term lines up with its output pattern
                   balance      median over live neurons of |input weights|^2 / |output weights|^2.
                                At a stationary point of loss + L2 penalty this is exactly 1 for a ReLU
                                neuron and exactly 2 for a quadratic one (rescaling the two sides must
                                not lower the penalty), so another value means the endpoint is not an
                                L2 stationary point.
                   |u| / |v|    median ratio of a neuron's a-weight norm to its b-weight norm
"""
import json
import pathlib
import sys

import numpy as np
import torch

from analyze_boundary import crossing

CLEAN_SHARE = 0.5


def logit_spectrum(W_in, W_out, activation="relu"):
    """alpha_k for k = 1..(p-1)/2, and the share of logit variance on the diagonal (k, k, -k)."""
    p = W_out.shape[1]
    a, b = np.divmod(np.arange(p * p), p)
    pre = W_in[a] + W_in[p + b]                                     # [p^2, H]
    hidden = np.maximum(pre, 0.0) if activation == "relu" else pre * pre
    z = (hidden @ W_out).reshape(p, p, p)
    z = z - z.mean(-1, keepdims=True)
    F = np.fft.fftn(z)                                              # F[k1, k2, k3]
    k = np.arange(1, p)
    diag = F[k, k, (-k) % p]                                        # coefficient of exp(2 pi i k (a + b - c) / p)
    share = float((np.abs(diag) ** 2).sum() / (np.abs(F) ** 2).sum())
    alpha = 2 * diag.real[: (p - 1) // 2] / p ** 3                  # k and p - k are the same cosine
    return alpha, share


def neuron_table(W_in, W_out):
    """Per-neuron top frequency, its share of the power, its phase, and the weight norms."""
    p = W_out.shape[1]
    out = {}
    for name, M in (("a", W_in[:p]), ("b", W_in[p:]), ("c", W_out.T)):   # each [p, H]: column n is neuron n
        F = np.fft.rfft(M, axis=0)[1:]                               # [(p-1)/2, H], constant term dropped
        power = np.abs(F) ** 2
        top = power.argmax(0)
        out[f"k_{name}"] = top + 1
        out[f"share_{name}"] = power.max(0) / np.maximum(power.sum(0), 1e-300)
        out[f"phase_{name}"] = np.angle(F[top, np.arange(F.shape[1])])
        out[f"norm_{name}"] = np.linalg.norm(M, axis=0)
    return out


def run_metrics(W_in, W_out, activation="relu"):
    """All step-6 numbers for one network. W_in [2p, H], W_out [H, p] (numpy, float64)."""
    p = W_out.shape[1]
    n_freq = (p - 1) // 2
    alpha, diag_share = logit_spectrum(W_in, W_out, activation)
    pos = np.clip(alpha, 0, None)
    t = neuron_table(W_in, W_out)
    size = np.sqrt(t["norm_a"] ** 2 + t["norm_b"] ** 2) * t["norm_c"]       # a neuron's contribution scale
    live = size > 0.01 * size.max()
    clean = live & (t["k_a"] == t["k_b"]) & (t["k_a"] == t["k_c"]) & \
        (np.minimum(np.minimum(t["share_a"], t["share_b"]), t["share_c"]) >= CLEAN_SHARE)
    per_freq = np.bincount(t["k_a"][clean], minlength=n_freq + 1)[1:]
    mismatch = t["phase_a"] + t["phase_b"] - t["phase_c"]
    return dict(
        p=p, width=W_in.shape[1], n_freq=n_freq, diag_share=diag_share,
        k_eff=float(pos.sum() ** 2 / max((pos ** 2).sum(), 1e-300)),
        k_10=int((alpha > 0.1 * alpha.max()).sum()), alpha_min_over_max=float(alpha.min() / alpha.max()),
        k_clean=int((per_freq > 0).sum()), n_clean=int(clean.sum()), n_dead=int((~live).sum()),
        per_freq_min=int(per_freq.min()), per_freq_med=float(np.median(per_freq)), per_freq_max=int(per_freq.max()),
        phase=float(np.abs(np.exp(1j * mismatch[clean]).mean())) if clean.any() else float("nan"),
        phase_mean=float(np.angle(np.exp(1j * mismatch[clean]).mean())) if clean.any() else float("nan"),
        balance=float(np.median((t["norm_a"][live] ** 2 + t["norm_b"][live] ** 2) / t["norm_c"][live] ** 2)),
        u_over_v=float(np.median(t["norm_a"][live] / t["norm_b"][live])),
        top_share=float(np.median(t["share_a"][live])),
        l2=float(np.sqrt((W_in ** 2).sum() + (W_out ** 2).sum())),
        alpha=alpha)


def load_runs(stem):
    """Every replica of one saved batch: its settings, grokking time and step-6 metrics."""
    stem = pathlib.Path(stem)
    meta, L, W = json.load(open(f"{stem}.json")), np.load(f"{stem}.npz"), torch.load(f"{stem}.final.pt")
    rows = []
    for r, rep in enumerate(meta["replicas"]):
        m = run_metrics(W["W_in"][r].double().numpy(), W["W_out"][r].double().numpy())
        m.update(frac=meta["cfg"]["frac"], wd=rep["wd"], eps=rep["eps"], mask=rep["mask_seed"], init=rep["init_seed"],
                 last_step=int(L["step"][-1]), t95=crossing(L["step"], L["test_acc"][:, r]),
                 final_test=float(L["test_acc"][-1, r]), kind=rep.get("kind", "base"))
        rows.append(m)
    return rows


COLS = [("runs", None), ("trained to", None), ("grokked", None), ("diag share", "diag_share"), ("K_eff", "k_eff"),
        ("K_10", "k_10"), ("α min/max", "alpha_min_over_max"), ("K_clean", "k_clean"), ("clean neurons", "n_clean"),
        ("dead", "n_dead"), ("per freq min", "per_freq_min"), ("per freq med", "per_freq_med"), ("phase", "phase"),
        ("balance", "balance"), ("|u|/|v|", "u_over_v"), ("L2 norm", "l2")]


def table(groups):
    """One line per group of runs: medians over the group."""
    lines = ["| setting | " + " | ".join(c for c, _ in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for label, rows in groups:
        if not rows:
            continue
        cells = [str(len(rows)), f"{int(np.median([r['last_step'] for r in rows])):,}",
                 f"{sum(r['t95'] is not None for r in rows)}/{len(rows)}"]
        cells += [f"{np.median([r[key] for r in rows]):.3g}" for _, key in COLS[3:]]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def main(out_dir="runs/step6"):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit = pathlib.Path("runs/kaggle_v2/runs/audit")
    step2 = pathlib.Path("runs/kaggle_step2/runs/boundary")
    step3 = pathlib.Path("runs/kaggle_step3/runs/variance")
    md = ["# Step 6, part 1: frequency use in the networks steps 1-3 already trained", "",
          "p = 97 (48 frequencies), width 512, AdamW lr 1e-3. Medians over the runs of each row. "
          "Column definitions are at the top of analyze_freq.py.", ""]

    A = load_runs(audit / "margin32")
    md += ["## Weight decay and Adam eps, after 100,000 steps (train fraction 0.40, 4 seeds each)", ""]
    md += table([(f"wd {wd:g}, eps {eps:g}", [r for r in A if r["wd"] == wd and r["eps"] == eps])
                 for wd in (0.0, 0.1, 1.0) for eps in (1e-6, 1e-8, 1e-12)])

    B = load_runs(step2 / "f0.400")
    same = lambda rows, seeds: [r for r in rows if r["mask"] == r["init"] and r["mask"] in seeds]
    A1 = [r for r in A if r["wd"] == 1.0 and r["eps"] == 1e-8]
    md += ["", "## More training: the same four runs just after grokking and at 100,000 steps", "",
           "Step 2's runs at fraction 0.40 with mask seed = init seed (0-3) are the same trajectories as step 1's "
           "weight-decay-1, eps-1e-8 runs (their grokking steps matched exactly). Step 2 stopped 5,000 steps after "
           "the last run grokked; step 1 trained on to 100,000.", ""]
    md += table([("just after grokking (step 2)", same(B, range(4))), ("at 100,000 steps (step 1)", same(A1, range(4)))])
    md += ["", "Per seed, K_eff / K_clean / clean neurons / L2 norm:", ""]
    for s in range(4):
        b, a = same(B, [s])[0], same(A1, [s])[0]
        md.append(f"- seed {s}: at step {b['last_step']:,}: {b['k_eff']:.1f} / {b['k_clean']} / {b['n_clean']} / {b['l2']:.1f}; "
                  f"at step {a['last_step']:,}: {a['k_eff']:.1f} / {a['k_clean']} / {a['n_clean']} / {a['l2']:.1f}")

    md += ["", "## Train fraction (weight decay 1; grokked runs were stopped 5,000 steps after the last one grokked)", "",
           "For runs that did not grok, K_eff, K_10 and α min/max only describe the memorized training pairs "
           "(their logits are a spike at the right answer, which is flat in frequency by construction, with a tiny "
           "diag share). Read diag share and the clean-neuron counts there.", ""]
    md += table([(f"fraction {f:.3f}", load_runs(step2 / f"f{f:.3f}")) for f in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)])

    md += ["", "## Weight decay at fraction 0.30 (masks 0-7 x inits 0-7)", ""]
    G = [r for b in range(4) for r in load_runs(step3 / f"grid{b}") if r["mask"] < 8 and r["init"] < 8]
    md += table([("wd 0.5", load_runs(step3 / "hyper0")), ("wd 1", G), ("wd 2", load_runs(step3 / "hyper1"))])

    # does a run's frequency use go with its grokking time?
    Gall = [r for b in range(4) for r in load_runs(step3 / f"grid{b}")]
    lt = np.log([r["t95"] for r in Gall])
    rank = lambda v: np.argsort(np.argsort(v))
    sp = lambda key: float(np.corrcoef(rank(np.array([r[key] for r in Gall])), rank(lt))[0, 1])
    md += ["", "## Within the 256 runs at fraction 0.30: Spearman of end-state measures with ln t95", "",
           "(These are measured ~5,000 steps after the slowest run of a batch grokked, so they describe the "
           "state reached, not a prediction.)", "",
           ", ".join(f"{name}: {sp(key):+.2f}" for name, key in
                     [("K_eff", "k_eff"), ("K_clean", "k_clean"), ("clean neurons", "n_clean"), ("diag share", "diag_share"),
                      ("balance", "balance"), ("L2 norm", "l2")])]

    # the extremes, not just the medians: over every grokked run loaded above
    every = A + B + [r for f in (0.25, 0.3, 0.35) for r in load_runs(step2 / f"f{f:.3f}")] + Gall \
        + load_runs(step3 / "hyper0") + load_runs(step3 / "hyper1")
    grokked = [r for r in every if r["t95"] is not None]
    md += ["", "## Extremes over all grokked runs", "",
           f"{len(grokked)} grokked runs (of {len(every)} loaded for the tables above; some appear in two tables). "
           f"Smallest K_10: {min(r['k_10'] for r in grokked)} of 48; smallest K_eff: {min(r['k_eff'] for r in grokked):.1f}; "
           f"smallest K_clean: {min(r['k_clean'] for r in grokked)}; smallest α min/max: "
           f"{min(r['alpha_min_over_max'] for r in grokked):.3f}; smallest diag share: {min(r['diag_share'] for r in grokked):.3f}; "
           f"phase relation between {min(r['phase'] for r in grokked):.4f} and {max(r['phase'] for r in grokked):.4f}."]

    (out / "SUMMARY_freq.md").write_text("\n".join(md) + "\n")
    np.savez_compressed(out / "alpha_audit.npz", alpha=np.stack([r["alpha"] for r in A]),
                        wd=[r["wd"] for r in A], eps=[r["eps"] for r in A], seed=[r["mask"] for r in A])
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
