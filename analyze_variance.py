"""Summarize step 3: what sets a run's grokking time at a fixed fraction: its mask, its init, or noise?

  python analyze_variance.py runs/variance [runs/boundary]   -> SUMMARY.md, replicas.json, variance.png

The optional second folder is step 2's output; its runs at the same fraction (masks 0-7 x inits 0-7)
are the same cells as step 3's, trained in another batch, and should match exactly.

Outcome per run: t95 = interpolated step of first test accuracy >= 0.95 (see analyze_boundary.py),
analysed as ln t95. "Grokked by T_half" (T_half = median t95 of the grid) is the matching 0/1 outcome
with P = 1/2, i.e. the boundary question asked at this fraction.

1. Grid: ln t95 split two-way into mask, init and mask-x-init (random-effects variance components).
2. Forks: for each perturbation, d = ln t95(fork) - ln t95(base) over the 32 cells. With var_between
   the variance of ln t95 across grid cells, "rank kept" = 1 - mean(d^2) / (2 var_between): 1 when the
   perturbation leaves t95 unchanged, 0 when the fork is as different from its base as two unrelated
   runs. Also the Spearman correlation of base and fork t95 across cells, and how often the 0/1 outcome
   at T_half flips.
3. Ceiling: rounding-sized noise at step 0 (ulp, k=0) is noise no predictor of (mask, init) can see.
   Its variance, mean(d^2)/2, as a share of var_between bounds what such a predictor can explain.
4. Hyper: the 8 x 8 cells at weight decay 0.5 and 2 against the same cells at weight decay 1.
"""
import json
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_boundary import crossing, permutation_p, two_way


def load(run_dir):
    rows, metas = [], []
    for js in sorted(pathlib.Path(run_dir).glob("*.json")):
        if not js.with_suffix(".npz").exists():       # replicas.json, schedule.json, source_sha256.json, ...
            continue
        meta = json.load(open(js))
        L = np.load(js.with_suffix(".npz"))
        step, budget = L["step"], meta["cfg"]["steps"]
        metas.append(dict(name=js.stem, budget=budget, complete=meta.get("complete"), seconds=meta["seconds"],
                          frac=meta["cfg"]["frac"], device=f"{meta['device']} {meta['device_name']}",
                          fork_check=meta.get("fork_check", []), n=len(meta["replicas"]),
                          stopped=meta.get("stopped_early_at"), last_step=int(step[-1])))
        part = meta["cfg"].get("part", "grid")
        for r, rep in enumerate(meta["replicas"]):
            t = crossing(step, L["test_acc"][:, r])
            rows.append(dict(job=js.stem, part=part, kind=rep.get("kind", part), dose=rep.get("dose"),
                             cell=rep.get("cell"), mask=rep["mask_seed"], init=rep["init_seed"], wd=rep["wd"],
                             frac=meta["cfg"]["frac"], t95=t, budget=budget, last_step=int(step[-1]),
                             final_test=float(L["test_acc"][-1, r])))
    return rows, metas


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def grid_matrix(rows):
    g = [r for r in rows if r["part"] == "grid"]
    masks, inits = sorted({r["mask"] for r in g}), sorted({r["init"] for r in g})
    Y = np.full((len(masks), len(inits)), np.nan)
    for r in g:
        if r["t95"] is not None:
            Y[masks.index(r["mask"]), inits.index(r["init"])] = np.log(r["t95"])
    return Y, masks, inits


def fork_stats(rows, var_between, T_half):
    forks = [r for r in rows if r["part"] == "forks"]
    base = {(r["job"], r["cell"]): r for r in forks if r["kind"] == "base"}
    out = []
    for kind in ("ulp", "noise", "swap"):
        for dose in sorted({r["dose"] for r in forks if r["kind"] == kind}):
            # a ulp fork whose job ended before step `dose` was never perturbed
            sel = [r for r in forks if r["kind"] == kind and r["dose"] == dose
                   and not (kind == "ulp" and dose >= r["last_step"])]
            pairs = [(base[(r["job"], r["cell"])]["t95"], r["t95"]) for r in sel]
            both = [(b, f) for b, f in pairs if b is not None and f is not None]
            if not both:
                continue
            d = np.array([np.log(f) - np.log(b) for b, f in both])
            flips = sum((b <= T_half) != (f <= T_half) for b, f in both)
            out.append(dict(kind=kind, dose=dose, n=len(sel), n_both=len(both), d=d,
                            kept=1 - np.mean(d ** 2) / (2 * var_between),
                            rho=spearman([b for b, _ in both], [f for _, f in both]), flips=flips))
    return out


def dose_label(kind, dose):
    return {"ulp": f"one weight +1 float step, after {dose:,} steps",
            "noise": f"all weights + noise, relative size {dose:g}",
            "swap": f"{dose} train pair{'s' if dose > 1 else ''} swapped with test pairs"}[kind]


def main(run_dir, step2_dir=None):
    out = pathlib.Path(run_dir)
    rows, metas = load(out)
    frac = metas[0]["frac"]
    md = [f"# Step 3: what sets the grokking time at train fraction {frac:g}", ""]
    md += [f"- {m['name']}: {m['n']} runs, {m['device']}, {m['seconds']} s, last step {m['last_step']}"
           + (" (stopped early: all grokked)" if m["stopped"] else "") + ("" if m["complete"] else ", INCOMPLETE")
           for m in metas]
    n_not = sum(r["t95"] is None for r in rows)
    md.append(f"- Runs that did not reach test accuracy 0.95: {n_not} of {len(rows)}")

    # 1. grid
    Y, masks, inits = grid_matrix(rows)
    var_between = float(np.nanvar(Y))
    T_half = float(np.exp(np.nanmedian(Y)))
    md += ["", f"## Grid: {len(masks)} masks x {len(inits)} inits, weight decay 1", "",
           f"- median t95 {T_half:,.0f} steps; sd of ln t95 across runs {np.sqrt(var_between):.3f} "
           f"(so a typical run is ~{100 * np.sqrt(var_between):.0f}% faster or slower than the median)"]
    if not np.isnan(Y).any():
        ss, var, F, row, col = two_way(Y)
        tot = sum(var.values())
        p_m = permutation_p(Y, lambda y: two_way(y)[2]["mask"])
        p_i = permutation_p(Y, lambda y: two_way(y)[2]["init"])
        md += [f"- Variance of ln t95: mask {var['mask'] / tot:.0%} (p={p_m:.3f}), init {var['init'] / tot:.0%} "
               f"(p={p_i:.3f}), mask x init + noise {var['rest'] / tot:.0%}"]

    # same cells in another batch
    md += ["", "## Same cell, different batch", ""]
    fc = [c for m in metas for c in m["fork_check"]]
    md.append(f"- Forks identical to their base just before the perturbation: "
              f"{sum(c['max_abs_diff_before'] == 0 for c in fc)}/{len(fc)}")
    grid_t = {(r["mask"], r["init"]): r["t95"] for r in rows if r["part"] == "grid"}
    bases = [r for r in rows if r["kind"] == "base"]
    same = [(grid_t[(r["mask"], r["init"])], r["t95"]) for r in bases if (r["mask"], r["init"]) in grid_t]
    if same:
        md.append(f"- Grid run vs fork base (same cell): identical t95 in {sum(a == b for a, b in same)}/{len(same)}")
    if step2_dir:
        from analyze_boundary import load as load_step2
        s2 = {(r["mask"], r["init"]): r["t95"] for r in load_step2(step2_dir)[0] if abs(r["frac"] - frac) < 1e-9}
        both = [(grid_t[k], s2[k]) for k in s2 if k in grid_t]
        if both:
            d = np.abs(np.log([a for a, _ in both]) - np.log([b for _, b in both]))
            md.append(f"- Step 3 grid vs step 2 (same cell; step 2 ran on {load_step2(step2_dir)[1][0]['device']}): identical t95 in "
                      f"{sum(a == b for a, b in both)}/{len(both)}; |Δ ln t95| median {np.median(d):.4f}, max {d.max():.4f}; "
                      f"Spearman {spearman([a for a, _ in both], [b for _, b in both]):.2f}")

    # 2. forks
    fs = fork_stats(rows, var_between, T_half)
    if fs:
        md += ["", "## Forks: how far must the init or the mask move before t95 forgets where it was?", "",
               f"rank kept = 1 - mean(d²) / (2 · {var_between:.5f}), d = ln t95(fork) − ln t95(base): 1 = unchanged, "
               f"0 = as different as two unrelated runs. Flips: outcome 'grokked by T_half = {T_half:,.0f}' differs from the base.", "",
               "| perturbation | cells | median abs(d) | rank kept | Spearman(base, fork) | flips at T_half |",
               "|---|---|---|---|---|---|"]
        for f in fs:
            md.append(f"| {dose_label(f['kind'], f['dose'])} | {f['n_both']} | {np.median(np.abs(f['d'])):.4f} | "
                      f"{f['kept']:.2f} | {f['rho']:.2f} | {f['flips']}/{f['n_both']} |")
        u0 = next((f for f in fs if f["kind"] == "ulp" and f["dose"] == 0), None)
        if u0:
            noise_var = float(np.mean(u0["d"] ** 2) / 2)
            md += ["", "## Ceiling for predictors that see only the mask and init", "",
                   f"- Rounding-sized noise at step 0 has variance {noise_var:.2e} in ln t95, "
                   f"{noise_var / var_between:.1%} of the variance between runs.",
                   f"- So up to ~{1 - noise_var / var_between:.0%} of the variance of ln t95 is a deterministic "
                   f"function of (mask, init) at this fraction. Flips of the 0/1 outcome at T_half from that "
                   f"noise: {u0['flips']}/{u0['n_both']}."]

    # 4. hyper
    hyp = [r for r in rows if r["part"] == "hyper"]
    if hyp:
        md += ["", "## Does a pair keep its rank at another weight decay?", "",
               "| weight decay | runs grokked | median t95 | Spearman with weight decay 1 (same 64 cells) |",
               "|---|---|---|---|"]
        for wd in sorted({r["wd"] for r in hyp}):
            sub = [r for r in hyp if r["wd"] == wd]
            ok = [r for r in sub if r["t95"] is not None and grid_t.get((r["mask"], r["init"])) is not None]
            rho = spearman([grid_t[(r["mask"], r["init"])] for r in ok], [r["t95"] for r in ok]) if len(ok) > 3 else float("nan")
            med = np.median([r["t95"] for r in sub if r["t95"] is not None]) if any(r["t95"] for r in sub) else float("nan")
            md.append(f"| {wd:g} | {sum(r['t95'] is not None for r in sub)}/{len(sub)} | {med:,.0f} | {rho:.2f} ({len(ok)} cells) |")
        md.append("\nFor 64 unrelated pairs, |Spearman| > 0.25 happens by chance about 5% of the time.")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if np.isfinite(Y).any():
        im = axes[0].imshow(Y / np.log(10), cmap="viridis")
        axes[0].set_xticks(range(len(inits)), inits, fontsize=6); axes[0].set_yticks(range(len(masks)), masks, fontsize=6)
        axes[0].set_xlabel("init"); axes[0].set_ylabel("mask"); axes[0].set_title("log10 t95, weight decay 1", fontsize=9)
        fig.colorbar(im, ax=axes[0], shrink=0.8)
    for kind, color in (("noise", "#1f77b4"), ("swap", "#d62728")):
        sel = [f for f in fs if f["kind"] == kind]
        if sel:
            axes[1].plot(range(len(sel)), [f["kept"] for f in sel], marker="o", color=color, label=kind)
            for j, f in enumerate(sel):
                axes[1].annotate(f"{f['dose']:g}", (j, f["kept"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    u = [f for f in fs if f["kind"] == "ulp"]
    if u:
        axes[1].axhline(u[0]["kept"], color="k", ls=":", lw=0.8, label="one-float-step nudge at step 0")
    noise_d = [f["dose"] for f in fs if f["kind"] == "noise"]; swap_d = [f["dose"] for f in fs if f["kind"] == "swap"]
    if noise_d and len(noise_d) == len(swap_d):
        axes[1].set_xticks(range(len(noise_d)), [f"noise {a:g}\nswap {b} pair{'s' if b > 1 else ''}" for a, b in zip(noise_d, swap_d)], fontsize=7)
    axes[1].set_ylim(-0.2, 1.05); axes[1].set_xlabel("perturbation size (init noise, relative / training pairs swapped)")
    axes[1].set_ylabel("rank kept"); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "variance.png", dpi=130); plt.close(fig)

    md += ["", "Figure: variance.png (left: grid of log10 t95; right: rank kept against perturbation size).", ""]
    (out / "SUMMARY.md").write_text("\n".join(md))
    json.dump(rows, open(out / "replicas.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
