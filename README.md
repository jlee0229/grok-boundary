# Predicting grokking at the boundary (modular addition)

Can we predict whether a given run of a network trained on (a + b) mod p will grok, from its
initialization and its train/test split? This project follows a literature review (kept separately, not in
this repo). In short: per-hyperparameter delay laws exist (~20% error), nobody predicts single runs, and several
practical settings (float32, Adam eps, step budget) can move the boundary you measure.

## Plan (from the report, in order; each step decides whether the next is worth running)

| step | question | status |
|---|---|---|
| 1. Numerics audit | Does float32 softmax collapse change whether/when the p=97 MLP groks, depending on weight decay and Adam eps? Which loss/dtype should later steps use? | done: use `margin32`, eps 1e-8 (see "Step 1 results") |
| 2. Locate the boundary | Where is P(grok) ≈ 0.5 as a function of train fraction, and does it move with the step budget? | done: sharp boundary following a delay law, f_c ≈ 0.19 (see "Step 2 results") |
| 3. Crossed variance decomposition | How much outcome variance comes from the split, the init, their interaction, and numerics (thread count, device, one-bit flips)? | done: spread is 95% deterministic, mostly mask-x-init, and very sensitive to single training pairs (see "Step 3 results") |
| 4. Predicting single runs | Do statistics of the init and the split predict the outcome on held-out splits/inits? | changed after step 3 (see "What this means for step 4"): done: per-neuron periodicity at step 500 already predicts t95 (R² 0.33), 0.59 by step 3,000; about 35% of the spread is a deterministic deviation that changes with any single training pair (see "Step 4 results"); follow-up: that deviation is set in the first few hundred steps, and early weights recover up to 29% of it (see "Step 4 follow-up") |
| 5. f_c(p) scaling | Which of the competing critical-fraction scalings does each measurement track? | p = 31–127 done, p = 61, 197, 401 running: the boundary falls like p^-0.37 at a 10k-step budget and p^-0.60 at 300k; the fitted critical fraction like p^-0.70, closest to p^-2/3 (see "Step 5 results so far") |
| 6. Frequency-count invariants | Does weight decay pick Θ(log p) frequencies as the corrected tensor math predicts? | done: not in this network. ReLU networks keep every frequency under AdamW and under SGD with L2, given about 4 neurons per frequency; a quadratic network under SGD with L2 keeps a minority (8–30 for p = 31–401) (see "Step 6") |

## Code

- `grokpred/data.py`: train/test splits ("masks"), same convention as `grok.py`, the single-model script this project started from (not in this repo).
- `grokpred/model.py`: `BatchedMLP`, R independent copies of grok.py's MLP (one hidden ReLU layer, no biases)
  stored as stacked tensors and trained in one pass. An optional quadratic activation (h = pre²) is used in step 6 only.
- `grokpred/optim.py`: `BatchedAdamW`, AdamW with a separate lr / weight decay / eps per replica; `BatchedSGD`,
  momentum SGD with an L2 penalty (step 6 only).
- `grokpred/losses.py`: cross-entropy three ways (`ce32`, `ce64`, `margin32`) and the softmax-collapse diagnostics.
- `grokpred/train.py`: full-batch training loop with logging (accuracy, loss, margins, collapse share, L2 and L∞ norms),
  an optional early stop once every replica has grokked and held it, optional mid-run perturbations for fork
  experiments (one weight moved by one float step, noise on every weight, training pairs swapped with test
  pairs, or training pairs left out of the loss), and optional weight snapshots at chosen steps.
- `audit.py`: step 1 grid. `analyze_audit.py`: step 1 tables and figures.
- `boundary.py`: step 2 sweep (one train fraction per launch). `analyze_boundary.py`: step 2 tables and figures.
- `variance.py`: step 3 (crossed 16 x 16 grid, fork runs, and two other weight decays at one fraction). `analyze_variance.py`: step 3 summary.
  `analyze_drift.py`: follow-up on step 3's forks (does early drift explain how far t95 moves?).
- `step4.py`: step 4 (early-training replays with weight snapshots; single- and double-pair removals).
  `analyze_early.py` and `analyze_pairs.py`: step 4 summaries.
- `step4b.py`: step 4 follow-up (replays of the pair-removal batches with every copy's early weights; pairs
  removed at later steps). `analyze_step4b.py`: its summary.
- `scaling.py`: step 5, the step-2 sweep at any p and width. `scaling_pilot.py` walks down a ladder of
  fractions with 2 x 2 runs to find where grokking takes 1,000-20,000 steps; `plan_scaling.py` turns that
  into the fractions of the full sweep; `scaling_sweep.py` runs several fractions inside one GPU job;
  `analyze_scaling.py`: step 5 summary. `bench.py` times a training step for a list of sizes.
- `analyze_freq.py`: step 6, how many frequencies a trained network uses (from saved final weights).
  `freq.py`: ReLU against quadratic activation, AdamW against SGD with an L2 penalty; `analyze_freq2.py`:
  its summary. `analyze_freq_p.py`: the same measures on step 5's networks, against p and width.
- `kaggle_launch.py`: packs one experiment's code into a private Kaggle notebook (T4 x2, internet off) with a
  small job scheduler, and pushes it (`KAGGLE_USERNAME=<you> python kaggle_launch.py --experiment boundary --push`).
- `slurm/job.sh`: one GPU job on a Slurm cluster (`sbatch ... slurm/job.sh scaling.py --p 197 --frac 0.15`);
  `slurm/submit_scaling.py` prints the sbatch commands for step 5's sweep from the pilot results. Steps 5 and 6
  ran this way (L40S GPUs), because p = 401 costs about 60 times p = 97 per step.
- `tests/test_train.py`: the early stop and the fork perturbations (forks stay bit-identical to their twin until perturbed).
- `tests/test_equivalence.py`: the batched code against grok.py. `python -m pytest -q tests`; the three
  comparisons with grok.py run only when `$GROK_PY` points to that script, and are skipped otherwise.

Checks done (2026-11-21):
- Same splits and same initial weights as grok.py for a given seed.
- Trained side by side in float64, batched replicas match grok.py + `torch.optim.AdamW` to ~1e-14 after
  200 steps, so the update rule is identical.
- In float32 the two differ by one rounding unit (~1e-8) after step 1, because the gradient is summed in a
  different order, and that difference grows to ~1e-3 by step 200 (lr 1e-2, p=11). Training this model is
  chaotic at the level of rounding errors. That matters for step 3: two runs that should be "identical"
  are not, unless device, thread count and kernel order are fixed.
- 4-replica validation on CPU, p=97, 8000 steps (`runs/validate/`): wd=1, eps=1e-8 groks at step 4,400
  (grok.py's runs of the same setting: ~5,000).

Checks added 2026-11-23:
- GPU type: an L40S with PyTorch 2.15 gave the same logs, to the last bit, as a T4 with PyTorch 2.11 for all 101
  runs of a step-4 batch over 21,200 steps. So the reproducibility of steps 2–4 is not tied to the T4.
- CPU: there a run's trajectory can depend on its position in the batch. Of 7 identical copies trained
  together on this Mac the last one drifts from the others within 40 steps, while 8 copies stay identical
  (most likely the tail of a vectorized loop taking a different code path). On the GPUs every fork check and
  the end-of-batch twin of the step-4 follow-up found no such effect.

## Step 1: numerics audit

Baseline: p=97, width 512, 40% train, full batch, AdamW lr 1e-3, betas (0.9, 0.98), PyTorch default init.
Replicas: weight decay {0, 0.1, 1} × eps {1e-6, 1e-8, 1e-12} × seeds {0, 1, 2, 3}; the seed sets both
init and split. 100k steps. Variants (see `audit.py`):

| variant | loss | params | role |
|---|---|---|---|
| ce32 | standard cross-entropy | float32 | what grok.py does |
| ce32_ulp | same | float32 | chaos control: one weight moved by one float step |
| margin32 | softplus(−margin) | float32 | same loss, no float32 cliff |
| ce64 | cross-entropy on float64 logits | float32 | cliff moved to margin ~33–37 |
| ref64 | softplus(−margin) | float64 | reference with no cliff below margin ~700 (eps 1e-8 only, 12 replicas) |

Ran as a private Kaggle notebook, `grok-boundary-audit-v2` (T4 ×2). Results download to
`runs/kaggle_v2/`; then `python analyze_audit.py runs/kaggle_v2/runs/audit`. The final weights
(`*.final.pt`, ~95 MB) are not in the repo; the per-step logs (`*.npz`) are.

An independent review of the code (2026-11-21) found the core correct and changed the audit design:
- float64 cross-entropy also collapses (margin ~33–37), so the clean reference is float64 + margin loss (`ref64`);
- float32 collapse starts at margin ~15.4–15.8 on CPU/MPS, below the 16.64 bound, and depends on the
  device's summation order, so all variants of one comparison must run on the same device;
- rounding noise alone moves trajectories, so `ce32_ulp` measures that floor and variants are compared
  as distributions, not replica by replica;
- medians count runs that never grokked as +∞ instead of dropping them.

### Step 1 results (2026-11-21)

Kaggle T4, torch 2.11, 100k steps, all five variants completed with no non-finite losses. Full table:
`runs/kaggle_v2/runs/audit/SUMMARY.md`; figures `curves.png`, `collapse.png`, `margin.png` in the same folder.

Grokked runs out of 4, and median step of first test accuracy ≥ 0.95:

| wd | eps | ce32 | margin32 | ce64 | ref64 (float64) |
|---|---|---|---|---|---|
| 0 | all three | 0/4 | 0/4 | 0/4 | 0/4 |
| 0.1 | 1e-12 | **0/4** (test 0.27–0.41 at 100k, still rising) | 4/4, 29,250 | 4/4, 29,400 | not run |
| 0.1 | 1e-8 | 4/4, 33,950 | 4/4, 34,250 | 4/4, 34,250 | 4/4, 34,150 |
| 0.1 | 1e-6 | 4/4, 39,150 | 4/4, 38,950 | 4/4, 38,950 | not run |
| 1 | 1e-12 | 4/4, 3,550 (final test 0.991) | 4/4, 4,100 | 4/4, 4,050 | not run |
| 1 | 1e-8 | 4/4, 4,450 | 4/4, 4,450 | 4/4, 4,450 | 4/4, 4,450 |
| 1 | 1e-6 | 4/4, 5,150 | 4/4, 5,150 | 4/4, 5,200 | not run |

The chaos control `ce32_ulp` matches `ce32` in every cell (grokking steps within 0–300).

1. **Float32 collapse matters only when eps is small.** At wd 0.1, eps 1e-12, standard float32 cross-entropy did
   not grok in 100k steps (4 seeds, and all 4 one-ulp copies), while the same loss without the cliff grokked at
   ~29k on every seed. The ce32 runs' median train margin sat at the cliff (15.2–15.6) the whole time, with 1–18%
   of train examples collapsed at any logged step, and test accuracy crept upward. At wd 1, eps 1e-12, ce32
   grokked ~13% earlier but plateaued at 0.991. At eps ≥ 1e-8 with wd > 0, all variants agree to within the
   chaos-control spread.
2. **Adam's eps sets the training margin.** Under the margin loss the median train margin settles at
   m* ≈ ln(1/eps) + c(wd), with c(0.1) = −3.9 at all three eps (within 0.03) and c(1) between −6.5 and −6.8.
   At wd 0 it never settles: at 100k it is still rising, at ln(1/eps) + 1.2 to 1.9. Sketch of why: once a
   coordinate's gradient is below eps, AdamW's step is about −lr(g/eps + wd·θ). That stops moving when
   |g| ≈ eps·wd·|θ|, and |g| shrinks like e^(−m), so m* ≈ ln(1/eps) − ln(wd) + const. The sketch predicts slope 1 in
   ln(1/eps) (observed: 1.00 at wd 0.1) and −2.3 per decade of wd (observed: −2.7, from two wd values). Float32
   cross-entropy breaks exactly when m* passes the cliff at ~15.4: at wd 0.1 that means eps below ~4e-9. The
   default eps 1e-8 at wd 0.1 gives m* = 14.5, with the largest margins at 16.1–16.7, just at the edge.
3. **wd 0 does not grok under any variant**, float64 included. In this setup the wd-0 failure is not a float32
   artifact. Prieto et al.'s StableMax rescue changes the loss itself, which this audit does not test.
4. **Numerics noise is small next to the seed effect, and the seed effect repeats.** At wd 1, eps 1e-8, all five
   variants give the same grokking step for each seed: 4400, 4700, 4400, 4500. At wd 0.1, the one-ulp control
   moves the step by 0–300 against a between-seed sd of ~550. Under margin32, seed 1 is the slowest of the
   four seeds in all six conditions where runs grokked. If each condition ordered the seeds at random, that
   would happen with probability 4·(1/4)^6 ≈ 0.001. Here the seed sets both init and split, so step 3 has to separate the two.
   (Step 2 qualifies this: with masks and inits crossed, run-to-run differences are mostly specific to the
   (mask, init) pair, and a pair's rank does not carry over when 5% more training data is added.)
5. **Cost on a T4:** margin32 is 7% slower than ce32; float64 (ref64) is ~6.8× slower per replica.

Decisions for later steps:
- Use `margin32` (float32 weights, margin loss). It matched the float64 reference everywhere it was run, and it
  has no cliff at any eps.
- Fix eps at 1e-8 (grok.py's value) and treat it as a real hyperparameter, not a numerics detail. At wd 0.1 it
  moves grokking from 29k (1e-12) to 34k (1e-8) to 39k (1e-6) steps.
- Find the 0.95 crossing more precisely than every 100 steps, by logging more often near the transition or by
  interpolating. At wd 1, seed differences are only 1–3 log intervals.

## Step 2: locating the boundary

Same model and training as the step-1 baseline, with step 1's choices: float32 weights, margin loss,
eps 1e-8, weight decay 1 (`boundary.py`).

- Train fractions 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35, 0.40 (one Kaggle job each).
- At each fraction, 8 masks x 8 inits, crossed (64 runs). Step 1 tied the init seed to the split seed,
  so it could not say which one made seed 1 slow; crossing them separates the two.
- Masks are nested across fractions (mask m at 0.2 is a subset of mask m at 0.3), so each (mask, init)
  pair can be followed as data is added.
- Budget 100k steps (~20x the grokking time at 0.4). The analysis reports the share grokked by
  10k, 25k, 50k and 100k steps, and the fraction where it crosses 1/2 at each budget, with a bootstrap
  over masks and inits.
- A job stops early once all 64 runs have kept test accuracy ≥ 0.95 for 5,000 steps.

Kaggle notebook `grok-boundary-step2` (private). Results download to `runs/kaggle_step2/`; then
`python analyze_boundary.py runs/kaggle_step2/runs/boundary`.

### Step 2 results (2026-11-22)

Kaggle T4 ×2, 576 runs, 3.65 h. Full output: `runs/kaggle_step2/runs/boundary/SUMMARY.md` and figures there.

| train fraction | 0.10–0.175 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 |
|---|---|---|---|---|---|---|
| grokked by 100k steps | 0/64 each | 0/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| median t95 (steps) | – | – | 42,023 | 14,329 | 7,397 | 4,491 |
| t95 quartiles | – | – | 40,300–43,882 | 13,740–14,817 | 7,189–7,603 | 4,354–4,620 |
| median test accuracy at the end | 0.000 | 0.084 | 0.986 | 0.999 | 1.000 | 1.000 |

1. **Every fraction is all-or-none.** At every budget T (10k, 25k, 50k, 100k) and every fraction, either
   all 64 runs had grokked or none had. The boundary at 100k steps lies between 0.20 and 0.25; at 25k,
   between 0.25 and 0.30.
2. **A delay law fits the grokking time to within the run-to-run scatter**:
   t95 = A (f − f_c)^(−γ) with f_c = 0.188 (95% interval 0.181–0.194) and γ = 1.83 (1.72–1.94); rms
   residual 0.055 in ln t95, about the spread between runs at one fraction. Its predicted boundaries,
   f_50(T) = f_c + (A/T)^(1/γ), fall inside every observed bracket: 0.325 at 10k, 0.270 at 25k, 0.244 at
   50k, 0.226 at 100k. At 1M steps it predicts 0.198. So "does the boundary move with the budget?" Yes,
   as f_50 − f_c ∝ T^(−0.55), toward f_c ≈ 0.19. The 0.20 runs are budget-censored, not stuck: their test
   accuracy is rising (median 0.084 at 100k, max 0.21), and the fit puts their t95 near 800k steps.
   Below 0.20 test accuracy stays at 0.000, under the 1/97 of chance: these networks only memorize.
3. **At a fixed fraction, runs differ by ~4–7% in t95** (sd of ln t95: 0.070, 0.054, 0.048, 0.043 at
   0.25, 0.30, 0.35, 0.40). That spread is not rounding noise: in step 1 a one-float-step nudge moved
   t95 by 0.1–0.4%, and the same cell trained in step 1 and step 2 (different batches) gave identical
   t95 to the step.
4. **The spread is mostly specific to the (mask, init) pair.** The mask and init main effects explain
   1–17% each; the rest (74–94%) is mask-x-init interaction, since noise is <1%.
5. **A pair's speed does not carry over to the next fraction.** Masks are nested, so mask m at 0.35 is
   mask m at 0.30 plus ~470 pairs. Still, the Spearman correlation of pair t95 between fractions averages
   −0.00. Init averages carry over weakly (0.29; init 7 is the slowest init at 0.30, 0.35 and 0.40),
   mask averages not at all (−0.09).
6. **More data never hurt**: no pair grokked at one fraction and not at a larger one, and none grokked
   more than 200 steps later at the larger fraction (192 comparisons).

What this changes. "Will this run grok by T?" is decided almost entirely by the fraction. Only within
about ±0.002 of f_50(T) (≈ ±20 training pairs) does it depend on the run, and there it depends on where
the run falls in a ~5% spread of t95. That spread is deterministic, but it belongs to the exact
(mask, init) combination and reshuffles when the mask grows. So step 3 studies t95 itself, at
fraction 0.30, where every run groks within ~15k steps. It measures how far the init or the mask must
move before t95 forgets its place in the spread.

## Step 3: what sets the grokking time at a fixed fraction

At fraction 0.30, weight decay 1 (`variance.py`, `analyze_variance.py`):
- **grid**: 16 masks x 16 inits crossed (256 runs). Splits the spread of ln t95 into mask, init and
  mask-x-init parts. Masks 0–7 x inits 0–7 repeat step 2 and should match it exactly.
- **forks**: 32 cells of the grid, each trained 11 times in one batch. One copy is unperturbed. The others get:
  one weight moved by one float step after 0, 100, 1,000 or 10,000 steps; Gaussian noise of relative size
  1e-6, 1e-4 or 1e-2 on every weight at step 0; or 1, 16 or 256 training pairs swapped with test pairs at
  step 0. The analysis reports how much of each run's place in the spread survives each perturbation.
- **hyper**: masks 0–7 x inits 0–7 at weight decay 0.5 and 2. Does a pair keep its rank? (In step 1,
  the same seed was the slowest of four at every weight decay and eps.)

Kaggle notebooks `grok-boundary-step3` and `grok-boundary-step3-forks` (private; the fork jobs failed
on GPU in the first notebook because of a device bug in the init-noise code, since fixed, and were rerun). Results download to `runs/kaggle_step3/`; then
`python analyze_variance.py runs/kaggle_step3/runs/variance runs/kaggle_step2/runs/boundary`.

### Step 3 results (2026-11-22)

All 704 runs grokked (fraction 0.30). Full output: `runs/kaggle_step3/runs/variance/SUMMARY.md`, `variance.png`.

1. **Reproducible to the bit.** The 64 cells shared with step 2 gave identical t95 in a different kernel and
   batch, and all 320 forks were identical to their base up to the perturbation (T4, deterministic kernels).
2. **The spread is mostly mask-x-init.** Over the 16 x 16 grid, median t95 is 14,263 steps and the sd of
   ln t95 is 0.051. Mask main effect: 8% of the variance (p < 0.001); init main effect: 3% (p = 0.13);
   interaction plus noise: 89%.
3. **Rounding noise is 5.5% of that variance, and it matters early.** A one-float-step nudge to one weight
   at step 0 moves t95 by a median 1.2% and keeps 95% of a run's place in the spread. The same nudge after
   100, 1,000 and 10,000 steps keeps 96%, 99% and 100% (median shift 0.06% at step 10,000). Near the
   median the 0/1 outcome is fragile even so: the step-0 nudge flips "grokked by 14,263 steps" for 6 of 32 cells.
4. **The dependence on the init is smooth down to about 1e-4.** Gaussian noise on every weight, relative
   size 1e-6 / 1e-4 / 1e-2, keeps 90% / 87% / 48% of a run's place. So 1e-6 does about what one nudge does, 1e-4 adds
   little, and a 1% change to the init erases half.
5. **The dependence on the training set is extremely sensitive.** Swapping 1 / 16 / 256 of the 2,822
   training pairs with test pairs keeps 71% / 54% / 9% of a run's place. One pair out of 2,822 costs as much
   as a 1% change to every weight. This fits step 2, where adding ~470 pairs left no trace of a pair's rank.
6. **A pair keeps its rank across weight decay.** The same 64 cells at weight decay 0.5 and 2 correlate
   with weight decay 1 at Spearman 0.78 and 0.59. Median t95: 22,245 (0.5), 14,329 (1), 15,815 (2).
   So whatever makes a (mask, init) pair fast survives changes to the optimizer, but not changes to the
   data. That fits step 1, where the same seed was slowest at every weight decay and eps.

("Keeps x% of a run's place" is 1 − mean(d²)/(2 var), with d the change in ln t95 and var its variance
across the grid: 1 = no change, 0 = the fork is as different from its base as two unrelated runs.)

### Early-training baseline (from step 2's logs)

How well do quantities logged during training predict a run's t95 within a fraction (Spearman, 64 runs)?
Nothing logged at step 0 does (|ρ| ≤ 0.34). By about 20% of the way to t95, test loss, median train margin
and weight norms each reach |ρ| ≈ 0.45–0.65 (e.g. test loss: 0.47 at fraction 0.30, step 3,000; 0.63 at 0.35, step 1,000). By two-thirds of
the way they reach ≈ 0.9 (fraction 0.4 at step 3,000: 0.91). These are the "loss features early in
training" baseline a step-0 predictor has to beat.

### Follow-up: is a swapped pair just a large perturbation? (`analyze_drift.py`)

If the fork kinds only differed in size, how far a fork's test loss has drifted from its base's by step
1,000 should explain how much its t95 moves, whatever the kind. Over the 256 forks perturbed at step 0 or 100:
- Drift explains it only loosely: Spearman of drift with |d ln t95| is 0.36.
- At equal drift the kind still matters (permutation p = 0.001): a pair swap moves t95 about 1.3x as much
  as weight noise, a one-weight nudge about 0.6x as much.
A likely reason: a swapped pair keeps acting at every step (the training set stays different), while a
weight perturbation acts once and can partly wash out. Test-loss drift is a crude distance, so this is a
first pass.

## What this means for step 4

- At weight decay 1, "will this run grok by T?" is answered by the fraction alone, through the delay law,
  except in a band of about ±0.002 around f_50(T) (≈ ±20 training pairs). Inside the band the answer
  depends on where the run falls in a ~5% spread of t95.
- About 95% of that spread is a deterministic function of the (mask, init) pair, so step-0 prediction is
  not ruled out by chaos. It is ruled out for anything that summarizes the mask smoothly. Class counts,
  row counts and the mask's Fourier spectrum barely change when one pair is swapped, yet one swap costs
  ~30% of the signal. A step-0 predictor would have to resolve individual training pairs and the init to
  better than 1%, close to simulating training.
- Two directions look more promising than generic step-0 statistics:
  (a) **predict from early training**: rounding noise injected after 1,000 steps barely moves t95, and
  crude logged metrics already carry signal by ~10–20% of t95;
  (b) **explain the single-pair sensitivity**: which swaps move t95 most (the pair's class, its row, its
  effect on the Fourier content of the training set)? That is a question the H1/H2 math can address.


## Step 4: predicting single runs

At fraction 0.30, weight decay 1 (`step4.py`), in one Kaggle notebook (`grok-boundary-step4`, T4 x2):
- **early** ((a), 4 blocks): replays the 256 step-3 grid runs for their first 3,000 steps (~20% of the
  way to t95), saving every run's weights at steps 0, 500, 1,000, 2,000 and 3,000. Runs on the same GPU type
  are bit-reproducible, so these are the trajectories whose t95 step 3 measured; `analyze_early.py` first
  checks the replayed logs against step 3's. It then predicts ln t95 from the logged metrics and from
  permutation-free summaries of the weights' Fourier spectra (for the weights and for their learned part,
  W_s − (1 − lr·wd)^s W_0), for runs whose mask and init were both held out of the fit (4 x 4 crossed folds,
  ridge regression). The ceiling is set by rounding noise: a nudge at step 0 keeps 95% of a run's place,
  at step 1,000 99%.
- **pairs** ((b), 4 blocks): one (mask, init) cell per block (masks 5, 5, 15, 3 with inits 9, 11, 5, 6), each
  trained 101 times in one batch: the base run, 4 one-float-step nudges (the rounding-noise floor), 64 single
  removals (32 pairs whose mirror (b, a) is also a training pair, 32 whose mirror is not), 16 of those
  removals repeated with an extra nudge (is a pair's effect a property of the pair?), and 16 double removals
  (do effects add?). A removed pair gets weight 0 in the training loss and stays out of the test set. The two
  mask-5 cells remove the same pairs, so a pair's effect can be compared across inits. `analyze_pairs.py`
  relates each pair's effect to its mirror, its answer class, how hard the base run finds it early (loss,
  margin, gradient size and alignment, from the base run's weights at steps 0–8,000), and how its removal
  changes the training set's Fourier content at the frequencies the base run ends up using.

### Step 4 results (2026-11-22)

Kaggle T4 ×2, 76 min, no queue wait. Full output: `runs/kaggle_step4/runs/step4/SUMMARY_early.md`,
`SUMMARY_pairs.md`, `early.png`. The weight snapshots (`*.snaps.pt`, ~390 MB) are not in the repo.

**(a) Early training.**
1. **The replays are exact.** All 31 logged steps of all 15 logged quantities equal step 3's, so the
   snapshots are the trajectories whose t95 step 3 measured.
2. **Each neuron becomes periodic, but the network as a whole uses every frequency.** At the end, a
   neuron's a-embedding has a median 80% of its power at one frequency, and across neurons all 48
   frequencies appear; the spectrum summed over neurons stays nearly flat (the top 6 frequencies hold 16%).
   So summed spectra carry no signal (R² ≈ 0 at every step) and per-neuron measures do. This also bears on
   step 6: this MLP does not pick a small set of key frequencies.
3. **How periodic the neurons have become predicts t95 early.** Ridge regression on per-neuron Fourier
   concentration (quantiles over neurons of the top-frequency share, for the a-, b- and output embeddings,
   and how often a neuron's top frequency agrees across them), for runs whose mask and init were both held
   out of the fit:

   | snapshot step (median t95 = 14,263) | 0 | 500 | 1,000 | 2,000 | 3,000 |
   |---|---|---|---|---|---|
   | logged metrics (loss, accuracy, margin, norms) | −0.02 | 0.05 | 0.13 | 0.25 | 0.33 |
   | per-neuron Fourier concentration | −0.02 | **0.33** | 0.37 | 0.51 | **0.59** |

   (out-of-fold R² of ln t95; Spearman reaches 0.56 at step 500 and 0.76 at step 3,000). Runs whose neurons
   sharpen faster grok sooner: the 75th percentile of a neuron's top-frequency share has Spearman −0.42 with
   ln t95 at step 500 and −0.64 at step 3,000. Nothing at step 0 predicts (R² ≤ 0).

**(b) Single-pair removals.**
4. **One removal moves t95 by ~3% around a cell-specific shift.** Within each cell, single removals
   scatter with sd 0.030 around a common shift of +5.9%, −4.1%, +0.4% and −1.8% from the base run
   (the base run is itself one draw from that scatter). Two removals give the same shift and the same
   scatter (sd 0.028–0.035), not twice the shift and √2 times the scatter.
5. **So about 35% of the between-run variance changes whenever one training pair changes, and 65% is
   shared by a run's one-pair neighbours.** This matches step 3, where one swap kept 71% of a run's place.
6. **That 35% is deterministic but unstructured.** Repeating 64 removals with an extra one-float-step
   nudge gives correlation 0.85 within cell (rounding noise is 0.012 of the 0.031), so the outcome is fixed
   by the training set left behind. But the same 64 pairs removed under another init (mask 5, inits 9 and 11)
   correlate at only 0.16, two removals barely add (within-cell slope 0.27), and none of the pair properties
   tested predicts the effect (|Spearman| ≤ 0.13 over 256 removals, for: mirror (b, a) trained or not, class
   size, row and column counts, the base run's loss, margin, gradient size and gradient alignment for the
   pair at steps 0–8,000, and the change in the class-count spectrum).

What this means. A predictor that is smooth in the training set can explain at most ~65% of the spread at
a fixed fraction; the rest behaves like a deterministic hash of (training set, init). Per-neuron
periodicity at step 3,000 already reaches R² 0.59. Open questions: can early training also see the
"hash" part (snapshots of every removal copy would tell), and how late does removing a pair still change
t95?

### Step 4 follow-up: the two open questions (2026-11-23)

`step4b.py`, `analyze_step4b.py`; full output `runs/orcd_step4b/SUMMARY.md`. Same four (mask, init) cells as
step 4 (b), on an L40S (about an hour). The L40S reproduced step 4's T4 runs exactly (see the check below), so
these are step 4's runs continued, not new draws.

**How late does removing a pair still change t95?** In each cell, 16 of step 4's pairs were left out of the loss
from step k onward (until then the copy is the base run, bit for bit), next to 3 copies that got a
one-float-step nudge at step k. d = ln t95(copy) − ln t95(base):

| change made at step k | 0 | 100 | 300 | 1,000 | 3,000 | 10,000 |
|---|---|---|---|---|---|---|
| pair removed: sd of d within cell (64 removals) | 0.032 | 0.016 | 0.011 | 0.008 | 0.004 | 0.0015 |
| as a share of the between-run variance | 39% | 10% | 5% | 2% | 1% | 0% |
| one-float-step nudge: rms d (12 nudges) | 0.020 | 0.012 | 0.009 | 0.008 | 0.003 | 0.0016 |
| removal sd / nudge rms | 1.6 | 1.3 | 1.3 | 1.0 | 1.3 | 0.9 |

1. **The training set's grip on the "scrambled" part is over within a few hundred steps.** Removing a pair at
   step 100 (0.7% of the way to grokking) moves t95 half as far as removing it at step 0; at step 1,000, a
   quarter as far; at step 10,000, a twentieth.
2. **After the first steps a removed pair is just one more rounding-sized disturbance.** From step 100 on, a
   removal moves t95 about as far as moving one weight by one float step at that moment (ratio 0.9–1.3; with
   12 nudges per step the nudge size is known to about ±20%). Only at step 0 is a removal clearly larger (1.6
   here, 2.0 in step 4 with more copies), and step 4 showed that this extra part repeats when the removal is
   repeated. So what the run responds to later is not which pair is missing, but that something changed, and
   that response fades as training proceeds (step 3 saw the same fade for nudges alone).
3. **A pair's effect at one time says nothing about its effect at another**: over the 64 (cell, pair)
   combinations, the correlation between d at step k and at step k' is within chance for 14 of the 15 pairs of
   times (largest +0.31, where ±0.25 is the 5% level). Together with step 4 (unrelated across inits,
   non-additive), a pair has no effect of its own.

**Can early training see the scrambled part?** Every copy's weights at steps 500–3,000 (404 copies: the base
run plus one- and two-pair removals and nudges, per cell). The step-4 predictor (ridge regression on
per-neuron Fourier concentration, fit on the 256 grid runs) was applied to the copies; R² of ln t95, with both
sides centered within each cell so that only differences between one-pair neighbours count:

| snapshot step | 500 | 1,000 | 2,000 | 3,000 |
|---|---|---|---|---|
| across unrelated runs (step 4, out of fold) | 0.33 | 0.37 | 0.51 | 0.59 |
| between one-pair neighbours, same model | 0.08 | 0.18 | 0.22 | 0.29 |
| between one-pair neighbours, model refit on such differences (one cell held out) | 0.05 | 0.15 | 0.20 | 0.26 |

4. **Yes, but about half as well.** By step 3,000 neuron periodicity explains 29% of the differences between
   one-pair neighbours (Spearman 0.53), against 59% of the differences between unrelated runs (0.76). If the
   between-run variance is split as in step 4 (64% shared by neighbours, 36% scrambled), that is about three
   quarters of the shared part and under a third of the scrambled part. Refitting the model on
   neighbour differences does no better, so this is not a matter of using the wrong combination of features.
5. **Logged metrics see none of it** (test loss, test accuracy, median margin, weight norms: R² between −0.01
   and 0.02 between neighbours, against 0.06–0.31 across runs).
6. **Checks.** All 456 forks were identical to their base run until their step k. An unperturbed twin placed
   last in each batch followed the base exactly (every logged quantity that depends only on the weights is
   identical at every step). The base runs and all 64 removals at step 0 gave the same t95 as step 4 did on a
   T4 with an older PyTorch (2.11 against 2.15): with deterministic kernels, these runs are reproducible
   across the two GPU types, not only within one.

What this adds. The scrambled third of the spread is decided almost at once: a change to the training set
after the first few hundred steps no longer reshuffles the run, and by step 3,000 early weights already carry
about 30% of it. Neither the pair, nor the time, nor the init alone determines the effect; the prediction
problem for that part is to read it off the early trajectory, which periodicity does only partly.

## Step 5: how the boundary moves with p

Step 2 measured the boundary at p = 97. The review found six proposed scalings of the critical fraction with
p, from a constant to 1/p, and argued that they describe different thresholds: one for generalizing without
delay (expected to fall like p^-1/3 to p^-1/2), one for generalizing eventually (p^-2/3 if the network needs
every frequency, about 1/p if log p of them are enough), and budget-limited boundaries that drift from the
first toward the second as the step budget grows. Step 5 repeats step 2's measurement at
p = 31, 43, 61, 97, 127, 197 and 401 and reads the boundary off at several budgets (`scaling.py`; same model
and training as step 2).

- **Two width rules.** 512 hidden units at every p, and a width proportional to p (round(512·p/97): 164, 227,
  322, 512, 670, 1040, 2117), which keeps about 10.7 neurons per frequency. At p = 97, a separate width sweep
  (128, 256, 512, 1024, 2048).
- **Pilots place the fractions** (`scaling_pilot.py`, `plan_scaling.py`). The candidate scalings put the
  boundary at p = 401 anywhere between 0.05 and 0.19, and a fraction below it costs a full budget. So each
  (p, width) first gets a ladder of fractions from 0.85 downward in steps of 12%, with 2 masks x 2 inits and
  20,000 steps, stopping at the first fraction where fewer than half the runs grok. A delay law fitted to the
  ladder then places 9–18 fractions for the sweep: five where grokking should take 2,500–16,000 steps, seven
  at 0.88–1.23 times the pilot's critical fraction, and extra ones wherever neighbours are more than 12% apart.
- **Runs per fraction**: masks crossed with inits as in step 2. 8 x 8 at p = 31–61, 4 x 4 at p = 97–197 (3 x 3
  for width 2048 at p = 97 and for the wide p = 197 network), 2 x 2 at p = 401. Budget 300,000 steps up to
  p = 127 and 150,000 above. A batch stops 2,000 steps after its last run has grokked.
- **Three measures** (`analyze_scaling.py`).
  The *boundary at budget T* is the fraction at which the median test accuracy at step T reaches 0.95,
  interpolated between the two neighbouring fractions (4–12% apart). It needs no model and uses every run.
  The *fitted critical fraction f_c* is where step 2's delay law, t95 = A (f − f_c)^(−γ), fitted to the fractions
  where every run grokked, says grokking time diverges.
  The *no-delay threshold f_imm(r)* is the fraction above which generalizing takes less than r times as long as
  fitting (median t95 / median step at which training accuracy reached 0.99), read off the pilot ladders.

These ran as Slurm jobs on L40S GPUs (`slurm/submit_scaling.py` prints the job commands; one L40S runs these
batches about 6 times as fast as a Kaggle T4). Output: `runs/orcd_step5/`. The per-step logs (0.5 GB) are not in
the repo; `runs/orcd_step5/scaling/runs.json` has one line per run and is what `analyze_scaling.py` reads here.

### Step 5 results so far (2026-11-23)

**What is in.** p = 31, 43, 97 and 127 at both widths and the width sweep at p = 97: 4,222 runs in 135 batches,
32.7 GPU-hours. The p = 61, 197 and 401 sweeps were still running on the cluster when this was written. What
had been downloaded of them is listed in `runs/orcd_step5/scaling/SUMMARY.md` marked "partial" and is not
used in the fits below (a sweep's slowest fractions finish last, and without them f_c comes out too low).
The pilots are complete for every size, so finding 2 covers p up to 401.

Boundary at each step budget, and the fitted f_c (95% interval from a bootstrap over masks and inits):

| p | width | 10k steps | 25k | 100k | 150k | 300k | fitted f_c | γ |
|---|---|---|---|---|---|---|---|---|
| 31 | 512 | 0.518 | 0.476 | 0.454 | 0.453 | 0.453 | 0.433 (0.424–0.442) | 1.35 |
| 43 | 512 | 0.441 | 0.392 | 0.366 | 0.365 | 0.363 | 0.350 (0.340–0.356) | 1.29 |
| 97 | 512 | 0.331 | 0.274 | 0.231 | 0.227 | 0.220 | 0.196 (0.192–0.202) | 1.73 |
| 127 | 512 | 0.305 | 0.256 | 0.216 | 0.213 | 0.196 | 0.162 (0.153–0.169) | 1.94 |
| 31 | 164 | 0.599 | 0.541 | 0.510 | 0.506 | 0.504 | 0.477 (0.460–0.488) | 1.40 |
| 43 | 227 | 0.494 | 0.435 | 0.396 | 0.390 | 0.387 | 0.356 (0.349–0.363) | 1.60 |
| 127 | 670 | 0.287 | 0.238 | 0.206 | 0.195 | 0.194 | 0.168 (0.164–0.172) | 1.70 |

Slope of ln(boundary) against ln p over p = 31, 43, 97, 127, and the candidate scaling that fits best (each
candidate gets its best constant; "rms" is its root-mean-square miss in ln f, so 0.03 is about 3%):

| | 10k steps | 25k | 100k | 150k | 300k | fitted f_c |
|---|---|---|---|---|---|---|
| width 512: slope | −0.37 | −0.44 | −0.54 | −0.55 | −0.60 | −0.70 (−0.73 to −0.67) |
| width 512: best candidate (rms) | p^-1/3 (0.03) | p^-1/2 (0.04) | p^-1/2 (0.04) | p^-1/2 (0.04) | p^-2/3 (0.04) | p^-2/3 (0.02), ln p / p (0.03) |
| width ∝ p: slope | −0.51 | −0.58 | −0.65 | −0.67 | −0.68 | −0.74 (−0.77 to −0.71) |
| width ∝ p: best candidate (rms) | p^-1/2 (0.01) | p^-1/2 (0.05) | p^-2/3 (0.03) | p^-2/3 (0.02) | p^-2/3 (0.03) | ln p / p (0.03), p^-2/3 (0.05) |

1. **The boundary falls with p at every budget, and faster at longer budgets.** For the 512-unit network the
   exponent goes from −0.37 at 10,000 steps to −0.60 at 300,000, and the fitted f_c falls faster again (−0.70).
   This is the drift the review predicted for a budget-limited boundary. No single candidate fits every budget:
   p^-1/3 fits the 10,000-step boundary, p^-1/2 the 25,000–150,000-step ones, p^-2/3 the 300,000-step one
   and f_c. A constant (rms 0.21–0.43) and 1/p (0.15–0.36) fit none of them. Over p = 31–127, ln p / p and
   p^-2/3 cannot be told apart; p = 197 and 401 are there to widen that range.
2. **The no-delay threshold falls with p too, about like p^-1/2 for the 512-unit network.** With 85% of the
   pairs, generalizing takes 6.6 times as long as fitting at p = 31, 4.8 at p = 43, 2.0 at p = 97, 1.3 at
   p = 197 and 1.01 at p = 401: at large p most of the fraction range has no grokking delay at all. f_imm(3)
   is 0.717, 0.619, 0.503, 0.466 and 0.363 at p = 97, 127, 197, 251 and 401 (slope −0.47; p^-1/2 fits with
   rms 0.02). Below p = 97 even 85% of the pairs leaves a delay of more than 3. For the width ∝ p network
   f_imm(3) falls more slowly (slope −0.26 over p = 61–401). Part of that is the measure: a wider network fits
   sooner (at p = 97, training accuracy reaches 0.99 at step ~100 with 2,048 units, ~200–290 with 512), which
   raises the ratio.
3. **The fitted f_c is a rough lower end, not a measurement.** Just above the boundary test accuracy creeps
   for hundreds of thousands of steps, and t95 grows faster than the law fitted to quicker fractions. At p = 97
   (512 units) the law puts f_c at 0.196, yet at 300,000 steps the boundary was still at 0.220; runs at 0.210
   stood at 0.69, 0.75 and 0.79 test accuracy after 200k, 250k and 300k steps, and runs at 0.187, below the
   fitted f_c, at 0.020, 0.028 and 0.036. Refitting on the slower half of the fractions raises f_c at all four
   p (by 2–8%, width 512). With 2,048 units the law predicted grokking at 108,000 steps for fraction 0.196; at 300,000
   steps the median test accuracy there was 0.934 and flattening. No hard threshold showed up within these
   budgets, so "f_c" below means "where a power law through the faster runs diverges".
4. **Width: a wider network groks sooner, and on somewhat less data.** At p = 97:

   | width | boundary at 10k | 25k | 100k | 300k | fitted f_c |
   |---|---|---|---|---|---|
   | 128 | 0.456 | 0.397 | below 0.350 | below 0.350 | not determined |
   | 256 | 0.385 | 0.327 | 0.266 | 0.245 | 0.208 |
   | 512 | 0.331 | 0.274 | 0.231 | 0.220 | 0.196 |
   | 1024 | 0.295 | 0.245 | 0.221 | 0.207 | 0.188 |
   | 2048 | 0.271 | 0.239 | 0.214 | 0.205 | 0.175 |

   The gap between 128 and 2,048 units is 0.19 at 10,000 steps; between 256 and 2,048 it is 0.11 at 10,000
   steps and 0.04 at 300,000, and beyond 1,024 units the 300,000-step boundary hardly moves (0.207, 0.205).
   (The 128-unit sweep did not go low enough: all 16 runs grokked at its lowest fraction, 0.350.) The same holds
   at other p: the narrower of the two networks needs more data at p = 31 (164 units: 0.504 against 0.453 at
   300k) and p = 43 (227 units: 0.387 against 0.363), and at p = 127 the wider one needs about the same
   (670 units: 0.194 against 0.196). So the steeper slopes of the width ∝ p rule in the table above come from
   its small-p networks being narrow, not from anything at large p.
5. **Small p blurs the boundary.** At p = 97 and 127 every fraction is all-or-none except, in some sweeps, the
   one nearest the 300,000-step boundary. At p = 31 runs below the boundary level off at a test accuracy set by the fraction
   (164 units: 0.63, 0.84 and 0.93 at fractions 0.437, 0.467 and 0.492, the last unchanged from 200k to 300k
   steps), and at 0.492 15 of 64 runs crossed 0.95 while the rest stayed just under it. Run-to-run spread in
   t95 is also larger at small p: where grokking takes about 14,000 steps, the sd of ln t95 is 0.086 at p = 31
   against 0.038 at p = 97 (512 units).
6. **How much depends on the 0.95 threshold.** Repeating everything with t50 (test accuracy 0.5) in place of
   t95 leaves the short-budget slopes where they were (width 512: −0.36 and −0.44 at 10k and 25k) but changes
   the slope of the fitted f_c from −0.70 to −0.58 (width 512) and from −0.74 to −0.67 (width ∝ p). That is a
   consequence of finding 5: at small p partial generalization is common, so the two thresholds are further apart.
   The exponent of f_c is therefore uncertain by about 0.1 from this choice alone, more than its bootstrap interval.
7. **p = 97 agrees with step 2**, which used other fractions and a T4: the boundaries at 10k, 25k and 100k steps
   (0.331, 0.274, 0.231) fall inside step 2's brackets (0.30–0.35, 0.25–0.30, 0.20–0.25) and near its law's
   values (0.325, 0.270, 0.226). The fitted f_c is 0.196 (0.192–0.202) here against 0.188 (0.181–0.194) there;
   this sweep includes slower fractions (t95 up to 93,000 against 42,000), which raises f_c as in finding 3.

What this says so far about the plan's question, "which scaling does each measurement track?". A short-budget
experiment sees an exponent between −1/3 and −1/2, like the no-delay threshold. A long-budget one sees −0.6
to −0.7, which is consistent with p^-2/3, the review's eventual threshold for a network that needs every
frequency; step 6 found that this ReLU network does use every frequency. A critical fraction that is constant
in p, or one that falls like 1/p (the review's eventual threshold if log p frequencies were enough), fits none
of the measurements. These statements rest on four values of p within a factor of 4, and the exponent of f_c
moves by about 0.1 with the accuracy threshold. The p = 61, 197 and 401 sweeps extend the range to a factor
of 13. At p = 401 the 512-unit network has 2.6 neurons per frequency and its logits use about half the
frequencies (K_eff 87–109 of 200; step 6, part 3), so its boundary may separate from the wide network's there.

## Step 6: how many frequencies does the network use?

The ideal logits are a sum over frequencies, z(a, b, c) = Σ_k α_k cos(2πk(a + b − c)/p). With all α_k equal
this is a spike at c = a + b; a correct classifier with margin of order 1 needs only about log p of them.
The review's corrected weight-decay cost predicted that plain L2 weight decay keeps few frequencies,
K = Θ(log p); the max-margin result for this architecture (Morwani et al.) spreads evenly over all
(p − 1)/2. `analyze_freq.py` measures, for a trained network: the share of logit variance carried by
those diagonal terms ("diag share"), K_eff = (Σα)²/Σα² (48 at p = 97 if all frequencies are equally
strong, 1 if a single one), how many neurons are "clean" (the same top frequency, holding at least half the
power, in their a-, b- and output weights), and each neuron's balance |input weights|²/|output weights|²
(exactly 1 at a stationary point of loss + L2 penalty for a ReLU neuron). Hand-built Fourier networks give
the expected values (K_eff = the number of frequencies built in, phase relation exact).

### Step 6 results, part 1: the networks steps 1–3 already trained (2026-11-23)

No new training: final weights of 868 runs at p = 97, width 512, AdamW. Full tables:
`runs/step6/SUMMARY_freq.md`.

| setting (train fraction 0.40, 4 seeds) | trained to | K_eff of 48 | weakest / strongest α | clean neurons of 512 | balance |
|---|---|---|---|---|---|
| wd 1, just after grokking | 9,900 | 45.7 | 0.34 | 368 | 1.21 |
| wd 1, the same four runs later | 100,000 | 47.4 | 0.56 | 510 | 1.19 |
| wd 0.1 | 100,000 | 44.4 | 0.29 | 354 (12 dead) | 1.02 |
| wd 0 (not grokked) | 100,000 | – | – | 22 | 1.56 |

1. **Every grokked network uses all 48 frequencies, or all but one**, nearly evenly: in each of the 664 grokked
   runs at least 47 of the 48 amplitudes are above 10% of the largest and at least 47 frequencies have a clean
   neuron; K_eff is 44–47 in the median run of every setting (smallest single run: 41.6).
2. **More training makes the use more even, not sparser.** The same four runs measured at step 9,900 and at
   step 100,000: K_eff 45.7 → 47.4, the weakest frequency rises from 34% to 56% of the strongest, clean neurons
   go from 368 to 510 of 512, and each frequency ends with 7–11 neurons. The weight norm falls only 3% meanwhile.
   So these networks are not on their way to a few-frequency endpoint that the runs were too short to reach.
3. **More weight decay also makes it more even**: weakest/strongest α is 0.29 at wd 0.1 and 0.56 at wd 1
   (fraction 0.40, 100k steps); 0.22, 0.32, 0.38 at wd 0.5, 1, 2 (fraction 0.30, just after grokking).
4. **With AdamW the endpoint is not an L2 stationary point at large weight decay.** Balance is 1.02 at wd 0.1 but
   1.2 at wd 1 and 1.44 at wd 2: input weights stay heavier than output weights, and that ratio is stable from
   step 9,900 to 100,000.
5. **Fourier neurons appear below the boundary too.** Runs that never grokked have none at fraction 0.10
   (pure memorization), a median of 15 at 0.15 and 146 at 0.20 (test accuracy 0.08 and rising), against 289+
   in grokked runs. The count of clean neurons tracks progress toward grokking.

So for this ReLU network under AdamW, the Θ(log p) prediction fails and the all-frequencies picture holds.
One reason the prediction may not apply: it was derived for a quadratic activation, where a neuron's output
grows like the cube of its weight scale and the L2 penalty like the square, so one large neuron is cheaper
than several small ones. For a ReLU neuron both grow like the square, and that argument gives no
preference. Part 2 separates activation from optimizer.

### Step 6 results, part 2: activation and optimizer (2026-11-23)

`freq.py`, `analyze_freq2.py`; full tables `runs/orcd_step6/freq/SUMMARY_freq2.md`. Width 512, train fraction
0.5, 100,000 steps unless noted, weights also saved at 1k, 3k, 10k and 30k steps. Four arms: ReLU or quadratic
activation (h = pre²), each trained with AdamW (lr 1e-3, weight decay 0.1–3, 4 seeds) and with momentum SGD
plus an L2 penalty in the loss (a grid of learning rates 1–30 and weight decays 3e-6–3e-3). L40S GPUs.

Effective number of frequencies K_eff at the end of training (range over the settings that trained):

| p (frequencies) | ReLU, AdamW | ReLU, SGD + L2 | quadratic, AdamW wd 1–3 | quadratic, AdamW wd 0.1–0.3 | quadratic, SGD + L2 |
|---|---|---|---|---|---|
| 31 (15) | 14.9–15.0 | 14.9–15.0 | 14.9–15.0 | 14.3–14.9 | 8.8–13.2 |
| 61 (30) | 29.3–29.9 | 28.3–30.0 | 29.4–29.9 | 14.9–15.8, still falling | 8.1–11.7 |
| 97 (48) | 45.0–47.5 | 44.7–47.5 | 44.9–47.5 | 20.3–23.2, still falling | 18.5–19.3 |
| 127 (63) | | | | | 17.9–20.9 (10.4–10.5 at the largest weight decay tested) |
| 197 (98) | | | | | 15.8–18.8 |
| 251 (125), 50k steps | | | | | 26.1–27.3 (8.8–9.5 at the largest surviving weight decay) |
| 401 (200), 30k steps | | | | | 25.3–30.0 at weight decay 3e-6, 14.7–20.7 at 1e-5 |

1. **The activation decides it, not the optimizer.** The ReLU network uses every frequency under plain L2 just as
   under AdamW (K_eff within 4 of the maximum at every p, rising during training). The quadratic network under
   plain L2 keeps a minority: 18–19 of 48 at p = 97, 16–19 of 98 at p = 197, 26–27 of 125 at p = 251, 15–30 of
   200 at p = 401.
2. **Under plain L2 the quadratic network also sheds neurons**: 20–56 of 512 stay alive (the rest have decayed to
   zero), 1.3–1.8 for each frequency that has one. The ReLU network under the same optimizer loses 25–270 neurons
   but no frequencies. In both, every surviving neuron sits at the L2 balance point (|input|²/|output|² = 1.00 for
   ReLU, 2.00 for quadratic); the ReLU network under AdamW at weight decay 1 sits at 1.2.
3. **So the review's argument holds where it was derived, and "about log p" is not contradicted**: for the
   quadratic network K_eff is between 8 and 21 from p = 31 to 197, 26–27 at p = 251 and 15–30 at p = 401, while
   the number available grows from 15 to 200. This does not pin the growth law: there is one seed per setting at p ≥ 127,
   K_eff is not monotone in p (about 10 at p = 61, 19 at p = 97), and it depends on the weight decay (at p = 127
   and 251 the largest surviving weight decay left about half as many frequencies). At p = 31 no SGD run of
   either activation reached 0.95 test accuracy at this train fraction (0.31–0.87).
4. **With AdamW the quadratic network can go either way.** At weight decay 1–3 it keeps all frequencies; at
   0.1–0.3 it thins them out slowly (p = 97: 44 → 40 → 23 between 10k, 30k and 100k steps, with 418–446 dead
   neurons) and had not settled by 100k steps.
5. **Too much L2 kills a quadratic network outright**: above a threshold every weight decays to zero before
   learning starts, because its gradient shrinks faster than the decay as the weights shrink. The largest
   weight decay it survived fell with p: 1e-3 at p = 31, 3e-4 at p = 61, 1e-4 at p = 97 and 127, 3e-5 at
   p = 197 and 251, 1e-5 at p = 401.

### Step 6 results, part 3: step 5's networks, against p and width (2026-11-23)

`analyze_freq_p.py` on the final weights of step 5's sweeps (ReLU, AdamW, weight decay 1; first 4 runs of each
batch; `runs/orcd_step5/scaling/SUMMARY_freq_p.md`). For grokked batches:

| p (frequencies) | width | neurons per frequency | K_eff | frequencies with a clean neuron | clean neurons per frequency (median) |
|---|---|---|---|---|---|
| 31 (15) | 512 | 34 | 15.0 | 15 | 27.5–29 |
| 97 (48) | 2048 | 43 | 46.7–47.3 | 48 | 14–19 |
| 97 (48) | 512 | 10.7 | 43.6–46.8 | 48 | 6–7 |
| 127 (63) | 512 | 8.1 | 55.2–56.7 | 63 | 4–5 |
| 97 (48) | 256 | 5.3 | 40.3–44.1 | 48 | 4 |
| 97 (48) | 128 | 2.7 | 33.6–35.0 | 44 | 2–2.5 |
| 401 (200) | 512 | 2.6 | 87–109 | 111–152 | 1 |

6. **A ReLU network uses every frequency as long as it has about 4 or more neurons for each.** With 2.6–2.7
   neurons per frequency (p = 401 at width 512, p = 97 at width 128) it covers only 55–92% of them, with one or
   two neurons each. This is where step 5's fixed-width network departs from the wide one.

## Conventions

- "Grokked" = test accuracy ≥ 0.95 at some logged step. A run that has not grokked by the step budget is
  right-censored, not "never groks".
- Time is in optimizer steps (full batch, so steps = epochs).
- Every run records device, torch version, thread count, TF32 setting and the sha256 of the source files.
