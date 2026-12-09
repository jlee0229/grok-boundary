"""Step 5 follow-up 4: firming up the two boundaries at p = 401, and the keeping boundary against weight decay.

    python analyze_followup4.py runs/orcd_step5      -> runs/orcd_step5/followup4/SUMMARY_followup4.md,
                                                        followup4_runs.json, followup4.png

Reads the per-step logs when they are there (they are not kept in the repo) and otherwise followup4_runs.json,
which this script writes: one line per network with its test accuracy on a coarse grid of steps.

Three parts.

A. From scratch at p = 401 ("finding" boundary). Three train fractions:
     0.1009  the 4 networks of the long runs (1,000,000 steps), continued here from their saved weights
             (unstick.py --conditions control; Adam's moments start from zero, see that file);
     0.1060  2 new networks, trained from step 0 (scaling.py);
     0.1111  the 4 networks of the long runs, which grokked and were stopped.
   Table of test accuracy against steps, and the fraction at which the median crosses 0.95 and 0.5.

B. The cut experiment at p = 401 ("keeping" boundary), with shrink_fork.py: the 2 networks of the first
   run continued at the four fractions around the boundary, and 4 networks on new training sets.
   Table of test accuracy against steps after the cut, the boundary against time, and the boundary network
   by network. Then both boundaries against p with the new p = 401 values (the other p from
   shrink/shrink_by_p.json).

C. The cut experiment at p = 97 at weight decay 0.3, 2 and 3, beside the one at weight decay 1.
"""
import json
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_scaling import CANDIDATES, scaling_fit
from analyze_shrink import crossing_fraction

FRESH_T = [100_000, 250_000, 500_000, 750_000, 1_000_000, 1_250_000, 1_500_000, 1_750_000, 2_000_000, 2_250_000,
           2_500_000, 3_000_000]
AFTER_T = [1_000, 3_000, 10_000, 30_000, 50_000, 100_000, 150_000, 200_000, 250_000, 300_000, 400_000, 500_000,
           600_000, 700_000, 800_000, 1_000_000]
AFTER_10K = list(range(10_000, 1_000_001, 10_000))      # finer grid, to use the last step every cut network has
GRID = sorted(set(FRESH_T) | set(AFTER_T) | set(range(50_000, 3_000_001, 50_000)))


# ---------- loading ----------

def read(path):
    """(meta, steps, test accuracy [n_logs, R]) of one batch, or None if it is not there."""
    stem = str(path)[:-5] if str(path).endswith(".json") else str(path)     # (names contain dots: no with_suffix)
    if not pathlib.Path(stem + ".npz").exists():
        return None
    L = np.load(stem + ".npz")
    return json.load(open(stem + ".json")), L["step"], L["test_acc"]


def at_steps(steps, acc, grid, offset=0):
    """{step: accuracy} at the grid steps the log covers (the last log at or before each); offset is added to the log's steps."""
    out = {}
    for T in grid:
        if steps[0] + offset <= T <= steps[-1] + offset:
            out[T] = float(acc[int(np.searchsorted(steps + offset, T, side="right")) - 1])
    return out


def first_crossing(steps, acc, level=0.95):
    """First logged step from which test accuracy stays at or above `level` to the end of the log, or None."""
    below = np.nonzero(acc < level)[0]
    if len(below) == 0:
        return int(steps[0])
    return None if below[-1] == len(acc) - 1 else int(steps[below[-1] + 1])


def load_fresh(root, part="fresh", p=401, width=2117, fracs=(0.1009, 0.1060, 0.1111), cont_dir="long401c", cont_frac=0.1009):
    """One row per from-scratch network: fraction, mask, init, curve {step: test accuracy}, t95. The networks at
    cont_frac are joined with their continuation in cont_dir, if there is one."""
    rows = []
    long_dir = root / "long"
    for frac in fracs:
        got = read(long_dir / f"p{p}_w{width}_f{frac:.4f}")
        if got is None:
            continue
        meta, steps, acc = got
        for r, rep in enumerate(meta["replicas"]):
            rows.append(dict(part=part, frac=frac, mask=rep["mask_seed"], init=rep["init_seed"],
                             curve=at_steps(steps, acc[:, r], GRID), last_step=int(steps[-1]), last=float(acc[-1, r]),
                             t95=first_crossing(steps, acc[:, r]), stopped=meta.get("stopped_early_at"),
                             complete=bool(meta.get("complete")), tail=None, restart_jump=None))
    # The continuations of 0.1009: step 0 of each is the saved network, i.e. step `source_steps` of the long run.
    for js in sorted((root / cont_dir).glob(f"p{p}_w{width}_f{cont_frac:.4f}_unstick*.json")):
        meta, steps, acc = read(js)
        offset = meta["cfg"]["source_steps"]
        for r, rep in enumerate(meta["replicas"]):
            row = next(x for x in rows if x["frac"] == cont_frac and (x["mask"], x["init"]) == (rep["mask_seed"], rep["init_seed"]))
            row["restart_jump"] = float(acc[0, r]) - row["last"]            # must be 0: same weights, same test pairs
            # the largest move of test accuracy in the first 5,000 steps after the restart (Adam's moments restart from zero)
            early = acc[steps <= 5_000, r]
            row["restart_kick"] = float(np.abs(early - acc[0, r]).max())
            row["curve"].update(at_steps(steps, acc[:, r], GRID, offset))
            row["last_step"], row["last"] = int(steps[-1]) + offset, float(acc[-1, r])
            joined_t95 = first_crossing(steps, acc[:, r])
            row["t95"] = None if joined_t95 is None else joined_t95 + offset
            row["complete"] = bool(meta.get("complete"))
    return rows


def load_cut(batches, part):
    """One row per cut copy: target fraction, mask, init, curve {steps after the cut: test accuracy}."""
    rows = []
    for name, path in batches:
        got = read(path)
        if got is None:
            continue
        meta, steps, acc = got
        cfg = meta["cfg"]
        at = cfg["shrink_at"]
        i_cut = int(np.searchsorted(steps, at, side="right")) - 1
        for r, rep in enumerate(meta["replicas"]):
            if rep.get("shrink_to") is None:
                continue
            rows.append(dict(part=part, batch=name, p=cfg["p"], wd=rep["wd"], target=rep["shrink_to"], mask=rep["mask_seed"],
                             init=rep["init_seed"], before=float(acc[i_cut, r]), after=int(steps[-1]) - at,
                             last=float(acc[-1, r]), complete=bool(meta.get("complete")),
                             grok_step=first_crossing(steps[: i_cut + 1], acc[: i_cut + 1, r]),
                             curve=at_steps(steps - at, acc[:, r], sorted(set(AFTER_T + AFTER_10K + [int(steps[-1]) - at])))))
    return rows


# ---------- small helpers ----------

def fmt(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def median_at(rows, T):
    vals = [r["curve"].get(T) for r in rows]
    return None if not vals or any(v is None for v in vals) else float(np.median(vals))


def boundary(rows, T, level, key="target"):
    """Fraction at which the median test accuracy at time T crosses `level` (None if not bracketed)."""
    med = {}
    for f in sorted({r[key] for r in rows}):
        m = median_at([r for r in rows if r[key] == f], T)
        if m is not None:
            med[f] = m
    got = crossing_fraction(med, level) if len(med) >= 2 else None
    return None if got is None else got[0]


def common_T(rows, grid):
    """The grid times every row has a value at."""
    return [T for T in grid if all(T in r["curve"] for r in rows)]


def int_keys(rows):
    """After a round trip through JSON a curve's keys are strings; make them steps again."""
    for r in rows:
        r["curve"] = {int(k): v for k, v in r["curve"].items()}
    return rows


# ---------- the three parts ----------

def part_fresh(rows, md):
    md += ["## A. From scratch at p = 401 (width 2,117)", "",
           "Test accuracy per network (m = training set, i = init). The 0.1009 networks were trained to step 1,000,000 in "
           "the long runs and continued here from their saved weights; 0.1060 is new; 0.1111 grokked in the long runs "
           "and was stopped (its last value is carried forward below).", ""]
    Ts = [T for T in FRESH_T if any(T in r["curve"] for r in rows)]
    md += ["| fraction | network | " + " | ".join(f"{T / 1e6:g}M" for T in Ts) + " | last log | step of 0.95 |", "|---" * (len(Ts) + 4) + "|"]
    for r in sorted(rows, key=lambda r: (r["frac"], r["mask"], r["init"])):
        md.append(f"| {r['frac']:.4f} | m{r['mask']} i{r['init']} | " + " | ".join(fmt(r["curve"].get(T)) for T in Ts)
                  + f" | {r['last']:.3f} at {r['last_step']:,} | {'–' if r['t95'] is None else format(r['t95'], ',')} |")
    cont = [r for r in rows if r["restart_jump"] is not None]
    if cont:
        md += ["", f"Restart check on the continued networks: test accuracy at the restart minus the long run's last value is "
               f"{max(abs(r['restart_jump']) for r in cont):.5f} at most (same weights), and over the first 5,000 steps after the "
               f"restart it moves by at most {max(r['restart_kick'] for r in cont):.4f}."]
    # speed of the networks still below 0.95: gain over the last 200,000 steps
    md += ["", "Networks below 0.95 at their last log, and what they gained over the 200,000 steps before it:", "",
           "| fraction | network | last log | test accuracy | gain over the last 200,000 steps | the 200,000 before that |", "|---" * 6 + "|"]
    for r in sorted(rows, key=lambda r: (r["frac"], r["mask"], r["init"])):
        if r["last"] >= 0.95:
            continue
        T = max(t for t in r["curve"] if t % 50_000 == 0)
        g1 = r["curve"][T] - r["curve"][T - 200_000] if T - 200_000 in r["curve"] else None
        g2 = r["curve"][T - 200_000] - r["curve"][T - 400_000] if T - 400_000 in r["curve"] else None
        md.append(f"| {r['frac']:.4f} | m{r['mask']} i{r['init']} | {T:,} | {r['curve'][T]:.3f} | {fmt(g1)} | {fmt(g2)} |")
    # boundary against steps. A batch that stopped because every network grokked keeps its last value.
    filled = []
    for r in rows:
        c = dict(r["curve"])
        if r["stopped"]:
            c.update({T: r["last"] for T in GRID if T > r["last_step"]})
        filled.append(dict(r, curve=c))
    md += ["", "The fraction at which the median crosses the line, by linear interpolation between neighbouring fractions "
           "(medians over the networks each fraction has: 4, 2 and 4):", "",
           "| steps | median at 0.1009 | at 0.1060 | at 0.1111 | finding boundary, 0.95 | times sqrt(p) | finding boundary, 0.5 |", "|---" * 7 + "|"]
    out = {}
    for T in [t for t in FRESH_T if t >= 250_000]:
        meds = [median_at([r for r in filled if r["frac"] == f], T) for f in (0.1009, 0.1060, 0.1111)]
        if meds[0] is None:
            continue
        b95, b50 = boundary(filled, T, 0.95, "frac"), boundary(filled, T, 0.5, "frac")
        out[T] = dict(find95=b95, find50=b50, medians=meds)
        md.append(f"| {T:,} | {fmt(meds[0])} | {fmt(meds[1])} | {fmt(meds[2])} | {fmt(b95, 4)} | "
                  f"{'–' if b95 is None else format(b95 * 401 ** 0.5, '.2f')} | {fmt(b50, 4)} |")
    # Each network at its own last log: the three fractions were trained to different steps, so this row, not a
    # common step, uses everything that was run.
    last = [dict(r, curve={0: r["last"]}) for r in rows]
    meds = [median_at([r for r in last if r["frac"] == f], 0) for f in (0.1009, 0.1060, 0.1111)]
    b95, b50 = boundary(last, 0, 0.95, "frac"), boundary(last, 0, 0.5, "frac")
    steps = " / ".join(f"{max(r['last_step'] for r in rows if r['frac'] == f):,}" for f in (0.1009, 0.1060, 0.1111) if meds[(0.1009, 0.1060, 0.1111).index(f)] is not None)
    md.append(f"| each network's last log ({steps}) | {fmt(meds[0])} | {fmt(meds[1])} | {fmt(meds[2])} | {fmt(b95, 4)} | "
              f"{'–' if b95 is None else format(b95 * 401 ** 0.5, '.2f')} | {fmt(b50, 4)} |")
    out["last"] = dict(find95=b95, find50=b50, medians=meds)
    md.append("")
    return out


def part_p197(rows, top, md):
    """The 9 networks at p = 197, fraction 0.14, continued past step 1,500,000. top: test accuracy at the end of
    step 5 of the 9 runs at 0.155, the fraction above (they grokked; step 5 stopped at 150,000 steps)."""
    md += ["## A2. From scratch at p = 197 (width 1,040), fraction 0.14, continued", "",
           "The long runs stopped at step 1,500,000 with five of the nine networks still gaining. Continued here from "
           "their saved weights.", ""]
    Ts = [T for T in (500_000, 1_000_000, 1_500_000, 1_750_000, 2_000_000) if all(T in r["curve"] for r in rows)]
    md += ["| network | " + " | ".join(f"{T / 1e6:g}M" for T in Ts) + " | last log | gain over the last 200,000 steps |", "|---" * (len(Ts) + 3) + "|"]
    for r in sorted(rows, key=lambda r: (r["mask"], r["init"])):
        T = max(t for t in r["curve"] if t % 50_000 == 0)
        md.append(f"| m{r['mask']} i{r['init']} | " + " | ".join(fmt(r["curve"][T_]) for T_ in Ts)
                  + f" | {r['last']:.3f} at {r['last_step']:,} | {r['curve'][T] - r['curve'][T - 200_000]:+.3f} |")
    out, m155 = {}, float(np.median(top))
    md += ["", f"Median at 0.14 and the finding boundary it gives with the fraction above (0.155, median {m155:.3f} when step 5 stopped it):", "",
           "| steps | median at 0.14 | lowest–highest | finding boundary, 0.95 | times sqrt(p) |", "|---" * 5 + "|"]
    for T in Ts + ["last"]:
        vals = [r["last"] if T == "last" else r["curve"][T] for r in rows]
        m = float(np.median(vals))
        b = 0.14 + (0.95 - m) / (m155 - m) * 0.015
        out[T] = dict(median=m, find95=b)
        label = f"each network's last log ({max(r['last_step'] for r in rows):,})" if T == "last" else f"{T:,}"
        md.append(f"| {label} | {m:.3f} | {min(vals):.3f}–{max(vals):.3f} | {b:.4f} | {b * 197 ** 0.5:.2f} |")
    md.append("")
    return out


def part_cut(rows, old_rows, md):
    """rows: the copies run with shrink_fork.py; old_rows: every copy of the first run (to 100,000 steps after the cut)."""
    md += ["## B. The cut experiment at p = 401 (\"keeping\" boundary)", "",
           "Networks trained on 0.1865 of the pairs, cut at step 50,000. \"first two\" = the networks of the first run "
           "(training sets 0 and 1), continued from its checkpoint 100,000 steps after the cut; \"new four\" = training "
           "sets 2 to 5, trained here from step 0. The fraction 0.058 was added on 2026-12-08: for the new four from "
           "their saved state at the cut, for the first two from base networks retrained to the cut with the same seeds "
           "(the first run kept no state from the cut step); it ran to 200,000 steps after the cut.", ""]
    groups = {"first two": [r for r in rows if r["mask"] in (0, 1)], "new four": [r for r in rows if r["mask"] not in (0, 1)]}
    for name, sub in groups.items():
        if not sub:
            continue
        nets = sorted({(r["mask"], r["init"]) for r in sub})
        # every grid time some fraction reached (a fraction run for a shorter time shows "–" after its end)
        Ts = [T for T in AFTER_T if any(T in r["curve"] for r in sub) and T not in (1_000, 150_000, 250_000)]
        Ts = sorted(set(Ts) | {max(T for T in AFTER_10K if any(T in r["curve"] for r in sub))})
        md += [f"**{name}** ({len(nets)} networks; test accuracy before the cut {min(r['before'] for r in sub):.3f} at the lowest; "
               f"{max(r['after'] for r in sub):,} steps after the cut so far). Median, with lowest–highest at the last column:", "",
               "| fraction after the cut | " + " | ".join(f"+{T:,}" for T in Ts) + " | lowest–highest at the end |", "|---" * (len(Ts) + 2) + "|"]
        for f in sorted({r["target"] for r in sub}, reverse=True):
            fr = [r for r in sub if r["target"] == f]
            T_end = max(T for T in Ts if all(T in r["curve"] for r in fr))
            md.append(f"| {f:.3f} | " + " | ".join(fmt(median_at(fr, T)) for T in Ts)
                      + f" | {min(r['curve'][T_end] for r in fr):.3f}–{max(r['curve'][T_end] for r in fr):.3f} |")
        md.append("")
    md += ["Keeping boundary against time after the cut (fraction at which the median crosses the line):", "",
           "| steps after the cut | first two: 0.95 | 0.5 | new four: 0.95 | 0.5 | all six: 0.95 | 0.5 |", "|---" * 7 + "|"]
    out = {}
    T_all = max(common_T(rows, AFTER_10K))                    # the last step every network has
    T_two = (max(T for T in AFTER_10K if any(T in r["curve"] for r in groups["first two"]))
             if groups["first two"] else T_all)
    partial = False
    for T in sorted(set(AFTER_T) | {T_all, T_two}):
        cells, any_value = [], False
        for sub in (groups["first two"], groups["new four"], rows):
            ok = bool(sub) and all(T in r["curve"] for r in sub)
            # the first two ran longer at some fractions than at others: past the end of the shorter ones, read the
            # boundary from the fractions that are still there, and mark it
            some = sub is groups["first two"] and bool(sub) and not ok and any(T in r["curve"] for r in sub)
            b95, b50 = (boundary(sub, T, 0.95), boundary(sub, T, 0.5)) if ok or some else (None, None)
            any_value |= b95 is not None or b50 is not None
            mark = "*" if some and (b95 is not None or b50 is not None) else ""
            partial |= bool(mark)
            cells += [fmt(b95, 4) + mark, fmt(b50, 4) + mark]
            if sub is rows and ok:
                out[T] = dict(keep95=b95, keep50=b50)
        if any_value and T >= 10_000:
            md.append(f"| +{T:,} | " + " | ".join(cells) + " |")
    if partial:
        short = [r for r in groups["first two"] if max(T for T in AFTER_10K if T in r["curve"]) < T_two]
        missing = sorted({r["target"] for r in short}, reverse=True)
        md += ["", "\\* without the fraction" + ("s " if len(missing) > 1 else " ") + ", ".join(f"{f:.3f}" for f in missing)
               + f", which ran to {max(max(T for T in AFTER_10K if T in r['curve']) for r in short):,} steps after the cut"
               " (so the crossing is read across a wider bracket)."]
    # network by network, at the last time every network has
    md += ["", f"Network by network, {T_all:,} steps after the cut (each network's own crossing between its fractions):", "",
           "| network | " + " | ".join(f"at {f:.3f}" for f in sorted({r['target'] for r in rows}, reverse=True)) + " | keeping, 0.95 | keeping, 0.5 |",
           "|---" * (len({r["target"] for r in rows}) + 3) + "|"]
    per_net = []
    for net in sorted({(r["mask"], r["init"]) for r in rows}):
        sub = sorted([r for r in rows if (r["mask"], r["init"]) == net], key=lambda r: -r["target"])
        b95, b50 = boundary(sub, T_all, 0.95), boundary(sub, T_all, 0.5)
        per_net.append(dict(mask=net[0], init=net[1], keep95=b95, keep50=b50))
        md.append(f"| m{net[0]} i{net[1]} | " + " | ".join(fmt(r["curve"][T_all]) for r in sub) + f" | {fmt(b95, 4)} | {fmt(b50, 4)} |")
    k95 = [n["keep95"] for n in per_net if n["keep95"] is not None]
    k50 = [n["keep50"] for n in per_net if n["keep50"] is not None]
    if k95 and k50:
        md += ["", f"Across the {len(per_net)} networks the 0.95 boundary runs from {min(k95):.4f} to {max(k95):.4f} "
               f"(mean {np.mean(k95):.4f}, standard deviation {np.std(k95, ddof=1) if len(k95) > 1 else 0:.4f}) and the 0.5 boundary from "
               f"{min(k50):.4f} to {max(k50):.4f} (mean {np.mean(k50):.4f})."]
    # drift: what the copies near the boundary lost over the last 50,000 steps each group has
    md += ["", "Drift at the end (change of the median over the last 50,000 steps of each group):", "",
           "| group | steps after the cut | " + " | ".join(f"at {f:.3f}" for f in sorted({r['target'] for r in rows}, reverse=True)) + " |",
           "|---" * (len({r["target"] for r in rows}) + 2) + "|"]
    for name, sub in groups.items():
        if not sub:
            continue
        cells, spans = [], set()
        for f in sorted({r["target"] for r in rows}, reverse=True):
            fr = [r for r in sub if r["target"] == f]
            Ts = [T for T in AFTER_10K if fr and all(T in r["curve"] for r in fr)]
            if not Ts or Ts[-1] - 50_000 not in Ts:
                cells.append("–")
                continue
            spans.add(Ts[-1])
            cells.append(f"{median_at(fr, Ts[-1]) - median_at(fr, Ts[-1] - 50_000):+.4f}"
                         + ("" if len({max(r['curve']) for r in sub}) == 1 else f" (to +{Ts[-1]:,})"))
        if spans:
            md.append(f"| {name} | last 50,000 steps | " + " | ".join(cells) + " |")
    md.append("")
    return out, per_net, T_all


def part_scaling(by_p, find401, keep401, md):
    """Both boundaries against p, with the p = 401 values replaced by this follow-up's. by_p: shrink_by_p.json."""
    table = [dict(t) for t in by_p]
    old = next(t for t in table if t["p"] == 401)
    new = dict(old, **{k: v for k, v in dict(find401, **keep401).items() if v is not None})
    md += ["## Both boundaries against p, with the new p = 401 values", "",
           "| p | finding, 0.95 | finding, 0.5 | keeping, 0.95 | keeping, 0.5 | keeping / finding, 0.95 |", "|---" * 6 + "|"]
    rows = [t for t in table if t["p"] != 401] + [dict(old, label="401, before this follow-up"), dict(new, label="401, now")]
    for t in rows:
        ratio = t["keep95"] / t["find95"] if t.get("keep95") and t.get("find95") else None
        md.append(f"| {t.get('label', t['p'])} | {fmt(t.get('find95'), 4)} | {fmt(t.get('find50'), 4)} | {fmt(t.get('keep95'), 4)} | "
                  f"{fmt(t.get('keep50'), 4)} | {fmt(ratio, 2)} |")
    md += ["", "Slope of ln fraction against ln p between neighbouring p and over all p, and each candidate scaling's rms miss "
           "in ln fraction at its best constant (0.03 is about 3%). \"before\" uses the old p = 401 value.", "",
           "| measure | p = 401 value | neighbour slopes | slope over all | " + " | ".join(f"{n}: rms" for n in CANDIDATES) + " | free power law: rms |",
           "|---" * (len(CANDIDATES) + 5) + "|"]
    fits = {}
    for key, name in (("find95", "finding, 0.95"), ("find50", "finding, 0.5"), ("keep95", "keeping, 0.95"), ("keep50", "keeping, 0.5")):
        for label, last in (("before", old), ("now", new)):
            pts = [(t["p"], t[key]) for t in [t for t in table if t["p"] != 401] + [last] if t.get(key)]
            if len(pts) < 3:
                continue
            ps, vs = np.array([a for a, _ in pts], float), np.array([b for _, b in pts], float)
            fit = scaling_fit(ps, vs)
            nb = np.diff(np.log(vs)) / np.diff(np.log(ps))
            resid = np.log(vs) - np.polyval(np.polyfit(np.log(ps), np.log(vs), 1), np.log(ps))
            fits[f"{key} {label}"] = dict(p=ps.tolist(), value=vs.tolist(), slope=fit["slope"], neighbours=nb.tolist(),
                                          cand={n: list(c) for n, c in fit["cand"].items()}, free_rms=float(np.sqrt(np.mean(resid ** 2))))
            md.append(f"| {name} | {label}: {last[key]:.4f} | " + ", ".join(f"{s:+.2f}" for s in nb) + f" | {fit['slope']:+.2f} | "
                      + " | ".join(f"{fit['cand'][n][1]:.3f}" for n in CANDIDATES) + f" | {np.sqrt(np.mean(resid ** 2)):.3f} |")
    md.append("")
    return new, fits


def part_wd(rows, md):
    md += ["## C. Does the keeping boundary depend on weight decay? (p = 97, width 512)", "",
           "8 networks (2 training sets x 4 inits) per weight decay, trained on 0.2955 of the pairs at that weight decay "
           "from step 0, cut, and trained on at the same weight decay. Weight decay 1 is the first cut experiment "
           "(shrink.py, cut at step 100,000).", ""]
    out = {}
    for wd in sorted({r["wd"] for r in rows}):
        sub = [r for r in rows if r["wd"] == wd]
        Ts = [T for T in common_T(sub, AFTER_T) if T in (10_000, 30_000, 100_000, 200_000, 300_000, 500_000, 700_000, 1_000_000)]
        if not Ts:
            continue
        groks = [r["grok_step"] for r in sub]
        grokked = "not every network had reached 0.95 before the cut" if any(g is None for g in groks) else \
            f"all at 0.95 from step {int(np.median(groks)):,} (median)"
        md += [f"**Weight decay {wd:g}**: test accuracy before the cut {min(r['before'] for r in sub):.3f} at the lowest, {grokked}; "
               f"{max(r['after'] for r in sub):,} steps after the cut{'' if all(r['complete'] for r in sub) else ' so far'}.", "",
               "| fraction after the cut | " + " | ".join(f"+{T:,}" for T in Ts) + " | lowest–highest at the end |", "|---" * (len(Ts) + 2) + "|"]
        for f in sorted({r["target"] for r in sub}, reverse=True):
            fr = [r for r in sub if r["target"] == f]
            md.append(f"| {f:.4f} | " + " | ".join(fmt(median_at(fr, T)) for T in Ts)
                      + f" | {min(r['curve'][Ts[-1]] for r in fr):.3f}–{max(r['curve'][Ts[-1]] for r in fr):.3f} |")
        out[wd] = {T: dict(keep95=boundary(sub, T, 0.95), keep50=boundary(sub, T, 0.5)) for T in common_T(sub, AFTER_T) if T >= 10_000}
        md.append("")
    md += ["Keeping boundary against time after the cut:", "",
           "| steps after the cut | " + " | ".join(f"wd {wd:g}: 0.95 | 0.5" for wd in sorted(out)) + " |", "|---" * (2 * len(out) + 1) + "|"]
    for T in [T for T in AFTER_T if T >= 10_000 and any(T in out[wd] for wd in out)]:
        md.append(f"| +{T:,} | " + " | ".join(f"{fmt(out[wd].get(T, {}).get('keep95'), 4)} | {fmt(out[wd].get(T, {}).get('keep50'), 4)}"
                                               for wd in sorted(out)) + " |")
    md.append("")
    return out


def figure(fresh, cut, wd_rows, table, path):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    colors = {0.1009: "tab:red", 0.1060: "tab:orange", 0.1111: "tab:green"}
    for r in fresh:
        T = sorted(r["curve"])
        ax[0].plot(T, [r["curve"][t] for t in T], color=colors[r["frac"]], lw=1.2,
                   label=f"fraction {r['frac']:.4f}" if (r["mask"], r["init"]) == (0, 0) else None)
    ax[0].axhline(0.95, color="gray", ls=":", lw=1)
    ax[0].axvline(1_000_000, color="gray", ls="--", lw=0.8)
    ax[0].set(xlabel="training steps", ylabel="test accuracy", title="A. From scratch, p = 401 (dashed: where the long runs ended)")
    ax[0].legend(fontsize=8)
    targets = sorted({r["target"] for r in cut}, reverse=True)
    cmap = plt.get_cmap("viridis")
    for r in cut:
        T = sorted(t for t in r["curve"] if t >= 1_000)
        ax[1].plot(T, [r["curve"][t] for t in T], color=cmap(targets.index(r["target"]) / max(1, len(targets) - 1)), lw=1.1,
                   ls="-" if r["mask"] in (0, 1) else "--", label=f"cut to {r['target']:.3f}" if (r["mask"], r["init"]) == (0, 0) else None)
    ax[1].axhline(0.95, color="gray", ls=":", lw=1)
    ax[1].set(xscale="log", xlabel="steps after the cut", ylabel="test accuracy",
              title="B. After the cut, p = 401 (solid: first two networks, dashed: new four)")
    ax[1].legend(fontsize=8)
    ps = np.array([t["p"] for t in table], float)
    for key, name, c in (("find95", "finding (from scratch)", "tab:red"), ("keep95", "keeping (after a cut)", "tab:blue")):
        v = np.array([t[key] for t in table], float)
        ax[2].loglog(ps, v, "o-", color=c, label=name)
    grid = np.geomspace(28, 450, 50)
    f97 = next(t for t in table if t["p"] == 97)
    ax[2].loglog(grid, f97["find95"] * (grid / 97) ** -0.5, ":", color="tab:red", lw=1, label="p^-1/2 through p = 97")
    ax[2].loglog(grid, f97["keep95"] * (np.log(grid) / grid) / (np.log(97) / 97), ":", color="tab:blue", lw=1, label="ln p / p through p = 97")
    ax[2].set(xlabel="p", ylabel="train fraction at the 0.95 line", title="Both boundaries against p")
    ax[2].set_xticks([31, 97, 197, 401], labels=["31", "97", "197", "401"])
    ax[2].set_xticks([], minor=True)
    ax[2].set_yticks([0.05, 0.1, 0.2, 0.4], labels=["0.05", "0.1", "0.2", "0.4"])
    ax[2].set_yticks([], minor=True)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "runs/orcd_step5")
    out_dir = root / "followup4"
    out_dir.mkdir(exist_ok=True)
    saved = out_dir / "followup4_runs.json"
    have_logs = (root / "shrink401").exists() and list((root / "shrink401").glob("*.npz"))
    if have_logs:
        fresh = load_fresh(root)
        cut = load_cut([(p.stem, p) for p in sorted((root / "shrink401").glob("p401_w2117_from0.1865_m*.json")) if "_base" not in p.stem], "cut401")
        old = load_cut([("first run", root / "shrink" / "p401_w2117_from0.1865")], "cut401_first")
        wd_rows = load_cut([("wd 1", root / "shrink" / "p97_w512_from0.2955")]
                           + [(p.stem, p) for p in sorted((root / "shrink_wd").glob("p97_w512_from0.2955_wd*.json")) if "_base" not in p.stem], "cut97_wd")
        f197 = load_fresh(root, "fresh197", 197, 1040, (0.14,), "long197c", 0.14) if (root / "long197c").exists() else []
        json.dump(fresh + cut + old + wd_rows + f197, open(saved, "w"), indent=0)
    rows = int_keys(json.load(open(saved)))
    fresh, cut = [r for r in rows if r["part"] == "fresh"], [r for r in rows if r["part"] == "cut401"]
    old, wd_rows = [r for r in rows if r["part"] == "cut401_first"], [r for r in rows if r["part"] == "cut97_wd"]

    md = ["# Step 5 follow-up 4: the two boundaries at p = 401, firmed up", "",
          "Written by `analyze_followup4.py`. Cross-entropy, full-batch AdamW, lr 1e-3, weight decay 1 unless said otherwise.", ""]
    find = part_fresh(fresh, md)
    f197 = [r for r in rows if r["part"] == "fresh197"]
    find197 = None
    if f197 and any(r["restart_jump"] is not None for r in f197):
        top = [r["final_test"] for r in json.load(open(root / "scaling" / "runs.json"))
               if (r["p"], r["width"]) == (197, 1040) and abs(r["frac"] - 0.155) < 1e-9]
        find197 = part_p197(f197, top, md)
    keep, per_net, T_all = part_cut(cut, old, md)
    by_p = json.load(open(root / "shrink" / "shrink_by_p.json"))
    find401 = dict(find95=find["last"]["find95"], find50=find["last"]["find50"], budget=max(r["last_step"] for r in fresh))
    keep401 = dict(keep[T_all], after=T_all)
    md += [f"Values used for p = 401 below: the finding boundary from each network's last log, the keeping boundary {T_all:,} "
           f"steps after the cut (median of all six networks)."
           + (f" For p = 197 the finding boundary from the continued runs ({find197['last']['find95']:.4f}) replaces the earlier one."
              if find197 else ""), ""]
    if find197:
        by_p = [dict(t, find95=find197["last"]["find95"]) if t["p"] == 197 else t for t in by_p]
    new, fits = part_scaling(by_p, find401, keep401, md)
    wd = part_wd(wd_rows, md) if wd_rows else {}
    table = [t for t in by_p if t["p"] != 401] + [new]
    figure(fresh, cut, wd_rows, table, out_dir / "followup4.png")
    json.dump(dict(find401={str(k): v for k, v in find.items()}, find197=None if find197 is None else {str(k): v for k, v in find197.items()}, keep401={str(k): v for k, v in keep.items()}, per_network=per_net, p401=new, fits=fits,
                   wd={str(k): {str(T): v for T, v in d.items()} for k, d in wd.items()}),
              open(out_dir / "followup4_fits.json", "w"), indent=1)
    (out_dir / "SUMMARY_followup4.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
