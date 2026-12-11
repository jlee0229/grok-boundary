# Predicting grokking at the boundary (modular addition)

Can we predict whether a given run of a network trained on (a + b) mod p will grok, from its
initialization and its train/test split? This project follows a literature review (kept separately, not in
this repo). In short: per-hyperparameter delay laws exist (~20% error), nobody predicts single runs, and several
practical settings (float32, Adam eps, step budget) can move the boundary you measure.

## Plan (from the report, in order; each step decides whether the next is worth running)

| step | question | status |
|---|---|---|
| 1. Numerics audit | Does float32 softmax collapse change whether/when the p=97 MLP groks, depending on weight decay and Adam eps? Which loss/dtype should later steps use? | done: use `margin32`, eps 1e-8 (see "Step 1 results") |
| 2. Locate the boundary | Where is P(grok) ≈ 0.5 as a function of train fraction, and does it move with the step budget? | done: sharp boundary following a delay law, f_c ≈ 0.19 (see "Step 2 results"); the law holds up to about 100,000 steps, and after millions of steps the boundary is at 0.219, not at f_c (see "Step 5 follow-up results") |
| 3. Crossed variance decomposition | How much outcome variance comes from the split, the init, their interaction, and numerics (thread count, device, one-bit flips)? | done: spread is 95% deterministic, mostly mask-x-init, and very sensitive to single training pairs (see "Step 3 results") |
| 4. Predicting single runs | Do statistics of the init and the split predict the outcome on held-out splits/inits? | changed after step 3 (see "What this means for step 4"): done: per-neuron periodicity at step 500 already predicts t95 (R² 0.33), 0.59 by step 3,000; about 35% of the spread is a deterministic deviation that changes with any single training pair (see "Step 4 results"); follow-up: that deviation is set in the first few hundred steps, and early weights recover up to 29% of it (see "Step 4 follow-up"); 12 richer sets of early features recover no more (see "Step 4 follow-up, part C") |
| 5. f_c(p) scaling | Which of the competing critical-fraction scalings does each measurement track? | done: no single power law. The fitted critical fraction falls like p^-0.7 to p^-0.8 below p = 97 and like p^-1/2 (about 1.9/√p) from p = 97 to 401; a boundary at a fixed step budget is that plus a budget-dependent offset, so its exponent ranges from −0.15 to −0.8 with budget, p and width (see "Step 5 results"); follow-up: trained for millions of steps, runs below the boundary stop at a partial test accuracy and the boundary stops moving, above the fitted critical fraction, while a network that has already grokked keeps generalizing on much less data. The two boundaries scale differently: what a fresh network needs falls like p^-1/2 (about 2.2/√p), what a grokked network can keep falls about like ln p / p (3.5·ln p / p over p = 31–197; at p = 401 it is 0.057, 8% above that line, and a plain power law near p^-0.76 fits the four p better), so the gap between them widens with p (see "Step 5 follow-up results"); follow-up 2: a stuck network sits at a fixed point of AdamW, a poor one of an objective that has better ones on the same training pairs, and the fresh-network boundary depends on weight decay: 0.219 of the pairs at weight decay 1, about 0.198 at 0.3 for p = 97 (see "Step 5 follow-up 2"); follow-up 3: squared error instead of cross-entropy moves the fresh-network boundary down at p = 31 (0.36 of the pairs against 0.45) and up at p = 97 (about 0.29 against 0.22), where a network either groks completely or stays near chance; a 16-fold range of starting scale moves the long-run boundary by about 1% (see "Step 5 follow-up 3") |
| 6. Frequency-count invariants | Does weight decay pick Θ(log p) frequencies as the corrected tensor math predicts? | done: not in this network. ReLU networks end up using every frequency they have neurons for, under AdamW (p = 31–401; at large p the last ones take 50,000–100,000 steps after grokking) and under SGD with L2 (p ≤ 97); with 2.6 neurons per frequency they stop at about four fifths; a quadratic network under SGD with L2 keeps a minority (8–30 for p = 31–401) (see "Step 6") |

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
  pairs, training pairs left out of the loss, or the training set cut to its first part), optional weight
  snapshots at chosen steps, an optional checkpoint so that a run can continue in a later job, an optional
  start from saved weights, and optional minibatches (a fresh random subset of the training pairs per step).
- `audit.py`: step 1 grid. `analyze_audit.py`: step 1 tables and figures.
- `boundary.py`: step 2 sweep (one train fraction per launch). `analyze_boundary.py`: step 2 tables and figures.
- `variance.py`: step 3 (crossed 16 x 16 grid, fork runs, and two other weight decays at one fraction). `analyze_variance.py`: step 3 summary.
  `analyze_drift.py`: follow-up on step 3's forks (does early drift explain how far t95 moves?).
- `step4.py`: step 4 (early-training replays with weight snapshots; single- and double-pair removals).
  `analyze_early.py` and `analyze_pairs.py`: step 4 summaries.
- `step4b.py`: step 4 follow-up (replays of the pair-removal batches with every copy's early weights; pairs
  removed at later steps). `analyze_step4b.py`: its summary.
  `analyze_step4c.py`: richer early features tried on those copies (no new training).
- `scaling.py`: step 5, the step-2 sweep at any p and width. `scaling_pilot.py` walks down a ladder of
  fractions with 2 x 2 runs to find where grokking takes 1,000-20,000 steps; `plan_scaling.py` turns that
  into the fractions of the full sweep; `scaling_sweep.py` runs several fractions inside one GPU job;
  `analyze_scaling.py`: step 5 summary. `bench.py` times a training step for a list of sizes.
  `analyze_long.py`: step 5 follow-up, the same fractions trained to millions of steps (`scaling.py --resume`).
  `analyze_long_weights.py`: how early those runs' final test accuracy can be read off their saved weights.
- `shrink.py`: step 5 follow-up, "ungrokking": let networks grok on plenty of data, then cut the training set and
  keep training. `analyze_shrink.py`: its summary, beside the from-scratch runs at the same fractions, and both
  boundaries against p.
  `analyze_shrink_weights.py`: the weights of cut and from-scratch networks at the same fraction, compared.
- `unstick.py`: step 5 follow-up 2: train the stuck networks of the long runs further with one optimizer
  setting changed (learning rate, weight decay, Adam eps, minibatches, a random kick), or continue a batch of
  that kind under the original settings. `analyze_unstick.py`: its summary.
  `analyze_stationary.py`: checks that a stuck network sits at a fixed point of full-batch AdamW, and compares
  the objective those fixed points belong to between stuck and cut networks.
  `analyze_wd.py`: networks trained from scratch at another weight decay (`scaling_sweep.py ... -- --wd 0.3`),
  beside the long runs at weight decay 1.
  `scaling.py` also takes `--loss mse` (squared error against the one-hot target instead of cross-entropy) and
  `--init_scale` (every starting weight multiplied by a number); `analyze_knobs.py` compares such runs with
  step 5's, or with the long runs, at the same fractions and step budget (step 5 follow-up 3).
  `analyze_knobs_weights.py`: the squared-error networks at the end, from their final weights: the training
  loss itself, the weight size, and whether a network continued for 3,000 steps stands still or hovers.
  `shrink_fork.py`: the cut experiment with less computing (step 5 follow-up 4): only the base networks are
  trained before the cut, and after it the batch holds only the pairs some copy still uses; it can also continue
  chosen copies of an unfinished `shrink.py` batch from its checkpoint, and run at another weight decay.
  `analyze_followup4.py`: its summary, with the continued from-scratch runs at p = 401 and 197.
- `analyze_freq.py`: step 6, how many frequencies a trained network uses (from saved final weights).
  `freq.py`: ReLU against quadratic activation, AdamW against SGD with an L2 penalty; `analyze_freq2.py`:
  its summary. `analyze_freq_p.py`: the same measures on step 5's networks, against p and width.
  `analyze_freq_time.py`: the same measures at saved steps of one run, to follow them over training time.
- `kaggle_launch.py`: packs one experiment's code into a private Kaggle notebook (T4 x2, internet off) with a
  small job scheduler, and pushes it (`KAGGLE_USERNAME=<you> python kaggle_launch.py --experiment boundary --push`).
- `slurm/job.sh`: one GPU job on a Slurm cluster (`sbatch ... slurm/job.sh scaling.py --p 197 --frac 0.15`);
  `slurm/submit_scaling.py` prints the sbatch commands for step 5's sweep from the pilot results. Steps 5 and 6
  ran this way (L40S GPUs), because p = 401 costs about 60 times p = 97 per step.
- `tests/test_train.py`: the early stop, the fork perturbations (forks stay bit-identical to their twin until
  perturbed), resuming from a checkpoint (the continued run matches an uninterrupted one), starting from saved
  weights, minibatches, and the test-set evaluation in slices that large p needs.
  `tests/test_stationary.py`: the fixed-point condition on a tiny network trained until it stops.
  `tests/test_knobs.py`: the squared-error loss by hand, the initialization scale, and their file names.
  `tests/test_shrink_fork.py`: `shrink_fork.py` against cut copies trained side by side from step 0.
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
   *Corrected 2026-11-24:* the law holds for budgets up to about 100,000 steps and not beyond. Trained to 3 million
   steps, runs at 0.1993 are stuck, not budget-censored: they level off at a test accuracy of 0.49, and the
   boundary stops at 0.219, above every fitted f_c (see "Step 5 follow-up results").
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

### Step 4 follow-up, part C: richer early features (2026-11-24)

`analyze_step4c.py`; full tables `runs/orcd_step4b/SUMMARY_features.md`. No new training: the weights of the 404
copies and of the 256 grid runs at steps 500–3,000.

Per-neuron periodicity reads under a third of the scrambled part. Is that the limit of what early weights hold,
or only of that set of features? Four more families were tried, each unchanged when neurons are reordered and
none naming particular frequencies: (A) per-frequency progress: for each of the 48 frequencies, how many neurons
have committed to it and how strongly, summarized by quantiles over frequencies (the idea: grokking waits for the
slowest frequency); (B) the function's spectrum: the share of logit variance on the ideal terms and how even the
amplitudes α_k are; (C) growth: the change of the features between snapshots, and all snapshots used jointly;
(D) how well each neuron's phases line up. The rule for "better" was fixed first: a higher R² than the baseline in
each of the four cells, with a paired-bootstrap interval above zero.

R² of ln t95 at snapshot step 3,000 (model fit on the 256 grid runs):

| features | across unrelated runs | between one-pair neighbours |
|---|---|---|
| baseline: per-neuron periodicity (34 features) | 0.59 | 0.29 |
| A alone / with baseline | 0.43 / 0.58 | 0.07 / 0.29 |
| B alone / with baseline | 0.28 / 0.58 | 0.00 / 0.29 |
| D alone / with baseline | 0.49 / 0.60 | 0.07 / 0.29 |
| baseline with its growth since step 2,000 | 0.61 | 0.24 |
| baseline at all four snapshots | 0.55 | 0.24 |
| everything at step 3,000 | 0.58 | 0.29 |

7. **Nothing beats per-neuron periodicity for the scrambled part**: 0 of 96 comparisons (12 feature sets, 4
   snapshot steps, 2 ways of fitting) pass the rule. The largest gains are +0.007 and +0.009, well inside the
   scatter between cells (the baseline itself is 0.20, 0.36, 0.35 and 0.26 in the four cells at step 3,000).
8. **The new features see the shared part, not the scrambled part.** Alone they reach 0.28–0.49 across
   unrelated runs but at most 0.11 between neighbours, and they add nothing to the baseline in either.
9. **More features make it worse**: adding growth, or all snapshots jointly, lowers the neighbour R² at step
   3,000 by 0.03–0.08.
10. **The gap to what is knowable is large.** A one-float-step nudge at step 300–3,000 changes later grokking
    time so little that 96–99% of the differences between neighbours are in principle readable from the weights
    at that step; these features read 29%. The information is in the weights (training is deterministic), but
    not in any summary over neurons and frequencies tried here. The single most informative feature stays the
    median neuron's top-frequency share (Spearman −0.38 between neighbours at step 3,000).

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

### Step 5 results (2026-11-23)

6,331 runs in 221 batches, all seven p at both widths plus the width sweep at p = 97; 39 GPU-hours on L40S
GPUs including the pilots. Full tables and every run count: `runs/orcd_step5/scaling/SUMMARY.md`.

Boundary at each step budget, and the fitted f_c (95% interval from a bootstrap over masks and inits). The
budget ended at 150,000 steps for p = 197 and 401.

| p | width | 10k steps | 25k | 100k | 150k | 300k | fitted f_c | γ |
|---|---|---|---|---|---|---|---|---|
| 31 | 512 | 0.518 | 0.476 | 0.454 | 0.453 | 0.453 | 0.433 (0.424–0.442) | 1.35 |
| 43 | 512 | 0.441 | 0.392 | 0.366 | 0.365 | 0.363 | 0.350 (0.340–0.355) | 1.29 |
| 61 | 512 | 0.384 | 0.332 | 0.296 | 0.293 | 0.291 | 0.266 (0.261–0.269) | 1.52 |
| 97 | 512 | 0.331 | 0.274 | 0.231 | 0.227 | 0.220 | 0.196 (0.190–0.200) | 1.73 |
| 127 | 512 | 0.305 | 0.256 | 0.216 | 0.213 | 0.196 | 0.162 (0.152–0.168) | 1.94 |
| 197 | 512 | 0.273 | 0.222 | 0.181 | 0.180 | – | 0.136 (0.129–0.140) | 2.04 |
| 401 | 512 | 0.248 | 0.197 | 0.158 | 0.150 | – | 0.096 (0.080–0.106) | 2.62 |
| 31 | 164 | 0.599 | 0.541 | 0.510 | 0.506 | 0.504 | 0.477 (0.460–0.488) | 1.40 |
| 43 | 227 | 0.494 | 0.435 | 0.396 | 0.390 | 0.387 | 0.356 (0.349–0.363) | 1.60 |
| 61 | 322 | 0.413 | 0.365 | 0.311 | 0.307 | 0.298 | 0.272 (0.267–0.276) | 1.69 |
| 127 | 670 | 0.287 | 0.238 | 0.206 | 0.195 | 0.194 | 0.168 (0.164–0.172) | 1.70 |
| 197 | 1,040 | 0.245 | 0.200 | 0.168 | 0.155 | – | 0.133 (0.130–0.135) | 1.67 |
| 401 | 2,117 | 0.189 | 0.148 | 0.122 | 0.121 | – | 0.093 (0.086–0.098) | 1.73 |

Slope of ln(boundary) against ln p: over all seven p, and separately over p ≤ 97 and p ≥ 97 (four p each).
In brackets, the candidate scaling that fits that range best and its rms miss in ln f (0.03 is about 3%).

| | 10k steps | 25k | 100k | 150k | fitted f_c |
|---|---|---|---|---|---|
| width 512, all p | −0.29 | −0.34 | −0.42 | −0.43 | −0.59 (−0.65 to −0.56) |
| width 512, p ≤ 97 | −0.39 (p^-1/3, 0.03) | −0.48 (p^-1/2, 0.02) | −0.59 (p^-2/3, 0.03) | −0.60 (p^-2/3, 0.03) | −0.71 (p^-2/3, 0.02) |
| width 512, p ≥ 97 | −0.20 (p^-1/3, 0.08) | −0.23 (p^-1/3, 0.06) | −0.27 (p^-1/3, 0.04) | −0.30 (p^-1/3, 0.02) | −0.48 (p^-1/2, 0.02) |
| width ∝ p, all p | −0.45 | −0.51 | −0.55 | −0.57 | −0.63 (−0.66 to −0.62) |
| width ∝ p, p ≤ 97 | −0.52 (p^-1/2, 0.01) | −0.59 (p^-2/3, 0.04) | −0.69 (p^-2/3, 0.02) | −0.70 (p^-2/3, 0.02) | −0.78 (ln p / p, 0.03) |
| width ∝ p, p ≥ 97 | −0.39 (p^-1/3, 0.03) | −0.43 (p^-1/2, 0.04) | −0.45 (p^-1/2, 0.03) | −0.44 (p^-1/2, 0.04) | −0.52 (p^-1/2, 0.01) |

1. **No single power law describes the boundary: it falls with p at every budget, but more and more slowly.**
   Between neighbouring p the slope of the fitted f_c goes −0.89, −0.77, −0.71, −0.56, −0.54, −0.50 from
   p = 31 → 43 to p = 197 → 401 (width ∝ p), and the fixed-budget boundaries flatten the same way (150,000 steps:
   −0.80 down to −0.35). So the exponent an experiment reports depends on its range of p as much as on
   anything else: −0.7 to −0.8 over p = 31–97, −0.5 over p = 97–401. Fitted over all seven p, p^-2/3 comes out
   "best" for f_c (rms 0.07–0.08) only by averaging the two ends.
2. **From p = 97 up, the fitted critical fraction follows p^-1/2**: f_c·√p is 1.93, 1.90, 1.87, 1.87 at
   p = 97, 127, 197, 401 for width ∝ p (slope −0.52, 95% interval −0.58 to −0.48; rms 0.012), and
   1.93, 1.82, 1.91, 1.93 for 512 units. In training pairs that is about 1.9·p^1.5. Scalings that fall faster
   do not fit there: 1/p misses by 26–28% and ln p / p by 16–18%, and f_c·p / ln p climbs from 4.1 to 6.3.
   A constant misses by 26–28% too.
3. **A longer budget gives a steeper slope, in every range of p.** For width ∝ p the boundary at budget T
   sits a nearly p-independent amount above f_c: 0.09–0.14 of all pairs at 10,000 steps, 0.03–0.04 at
   100,000 and 0.02–0.04 at 150,000, at every p from 31 to 401. Since f_c itself falls from 0.48 to 0.09,
   that fixed offset is a growing share of the boundary, which is why short-budget boundaries fall more
   slowly than f_c and flatten sooner. Put differently, grokking time depends on the distance f − f_c in
   units of the whole table, with nearly the same law at every p (γ = 1.6–1.7 from p = 43 to 401).
4. **A network that is too narrow for its p needs more data, and its boundary flattens toward a constant.**
   With 512 units the offset above f_c grows with p (0.08 → 0.15 at 10,000 steps, 0.02 → 0.06 at 100,000)
   and γ rises from 1.3 to 2.6. At p = 401 the 512-unit network needs 31% more data than the 2,117-unit
   one to grok in 10,000 steps (0.248 against 0.189) and 24% more for 150,000 (0.150 against 0.121); at
   p = 197 the gaps are 11% and 16%, at p = 127 6% and 9%. Its 10,000-step boundary falls only like p^-0.14
   between p = 197 and 401. The two networks' fitted f_c still agree (0.096 and 0.093 at p = 401), but for
   the 512-unit one it is poorly pinned down there (interval 0.080–0.106). At p = 401 this network has 2.6
   neurons per frequency, takes two to three times as long to fit the training set at the same fraction (step 380–680 against
   100–200), and just after grokking has 54–71% of its 200 frequencies above a tenth of the strongest, against
   73–88% for the 2,117-unit network (step 6, part 3).
5. **The no-delay threshold also follows about p^-1/2 for the 512-unit network.** With 85% of the pairs,
   generalizing takes 6.6 times as long as fitting at p = 31, 4.8 at p = 43, 2.0 at p = 97, 1.3 at p = 197
   and 1.01 at p = 401: at large p most of the fraction range has no grokking delay at all. f_imm(3) is
   0.717, 0.619, 0.503, 0.466 and 0.363 at p = 97, 127, 197, 251 and 401 (slope −0.47; p^-1/2 fits with rms
   0.02; from the pilots, which include p = 251). Below p = 97 even 85% of the pairs leaves a delay above 3.
   For width ∝ p, f_imm(3) falls more slowly (slope −0.26 over p = 61–401). Part of that is the measure:
   a wider network fits sooner, which raises the ratio.
6. **The fitted f_c is a rough lower end, not a measurement.** Just above the boundary test accuracy creeps
   for hundreds of thousands of steps, and t95 grows faster than the law fitted to quicker fractions. At p = 97
   (512 units) the law puts f_c at 0.196, yet at 300,000 steps the boundary was still at 0.220; runs at 0.210
   stood at 0.69, 0.75 and 0.79 test accuracy after 200k, 250k and 300k steps, and runs at 0.187, below the
   fitted f_c, at 0.020, 0.028 and 0.036. Refitting on the slower half of the fractions raises f_c in 11 of the
   13 sweeps in the table above (by 2–12%). With 2,048 units at p = 97 the law predicted grokking at 108,000 steps for fraction
   0.196; at 300,000 steps the median test accuracy there was 0.934 and flattening. No hard threshold showed
   up within these budgets, so "f_c" here means "where a power law through the faster runs diverges". What
   happens at budgets of millions of steps is not measured. *Update 2026-11-24:* the follow-up below measured
   it. At p = 97 the runs at 0.210 stop at a test accuracy of 0.84 and those at 0.187 at 0.06, and the boundary
   stays at 0.219: the fitted f_c is below where the boundary ends up, not a lower end it creeps toward.
7. **Width at p = 97: a wider network groks sooner, and on somewhat less data.**

   | width | boundary at 10k | 25k | 100k | 300k | fitted f_c |
   |---|---|---|---|---|---|
   | 128 | 0.456 | 0.397 | below 0.350 | below 0.350 | not determined |
   | 256 | 0.385 | 0.327 | 0.266 | 0.244 | 0.208 |
   | 512 | 0.331 | 0.274 | 0.231 | 0.220 | 0.196 |
   | 1024 | 0.295 | 0.245 | 0.221 | 0.207 | 0.188 |
   | 2048 | 0.271 | 0.239 | 0.214 | 0.205 | 0.175 |

   Between 256 and 2,048 units the gap is 0.11 at 10,000 steps and 0.04 at 300,000, and beyond 1,024 units
   the 300,000-step boundary hardly moves (0.207, 0.205). (The 128-unit sweep did not go low enough: all 16
   runs grokked at its lowest fraction, 0.350.) Width also explains why the two rules differ at small p:
   there the width ∝ p network is the narrow one (164 units at p = 31: 0.504 against 0.453 at 300k).
8. **Small p blurs the boundary.** At p ≥ 97 every fraction is all-or-none except, in some sweeps, the one
   nearest the boundary at the end of the budget. At p = 31 runs below the boundary level off at a test accuracy set by
   the fraction (164 units: 0.63, 0.84 and 0.93 at fractions 0.437, 0.467 and 0.492, the last unchanged from
   200k to 300k steps), and at 0.492 15 of 64 runs crossed 0.95 while the rest stayed just under it. p = 61
   is in between (6 of 64 and 25 of 64 at the fraction nearest the boundary). Run-to-run spread in t95 is
   also larger at small p: where grokking takes about 14,000 steps, the sd of ln t95 is 0.086 at p = 31
   against 0.038 at p = 97 (512 units).
9. **The 0.95 threshold matters little for these conclusions.** With t50 (test accuracy 0.5) in place of
   t95, the slopes over all seven p are −0.29 and −0.43 at 10,000 steps (512 units, width ∝ p; −0.29 and
   −0.45 with t95) and −0.62 and −0.58 for f_c (−0.59 and −0.63). For width ∝ p the two halves again differ:
   −0.68 for p ≤ 97, −0.47 (−0.50 to −0.45) for p ≥ 97. For 512 units the t50 fit at p = 401 is not usable
   (f_c 0.075, interval 0.051–0.085, γ = 3.2).
10. **p = 97 agrees with step 2**, which used other fractions and a T4: the boundaries at 10k, 25k and 100k
    steps (0.331, 0.274, 0.231) fall inside step 2's brackets (0.30–0.35, 0.25–0.30, 0.20–0.25) and near its
    law's values (0.325, 0.270, 0.226). The fitted f_c is 0.196 (0.190–0.200) here against 0.188 (0.181–0.194)
    there; this sweep includes slower fractions (t95 up to 93,000 against 42,000), which raises f_c as in finding 6.

What this says about the plan's question, "which scaling does each measurement track?".

- *The fitted critical fraction* tracks p^-1/2 once p is about 100 or more, at about 1.9/√p. That is inside
  the range (1.5–2.3)/√p the review's detectability heuristic gives, though the review derived it for the
  no-delay threshold and expected the eventual threshold to fall faster: like p^-2/3 if the network needs
  every frequency, or about 1/p if log p of them were enough. Neither shows up at p = 97–401. (Step 6: given enough
  neurons these networks end up using every frequency at every p; at p = 401 they already generalize with
  73–88% of them above a tenth of the strongest, still far more than log p.) The −0.7 to −0.8 measured below p = 97 matches the exponent the review read off
  published curves for p = 11–127; here it does not continue.
- *A boundary at a fixed step budget* is that critical fraction plus an offset set by the budget, so its
  apparent exponent can be anything from about −0.15 to −0.8 depending on the budget, the range of p and
  whether width keeps up with p. A short budget, a fixed narrow network and large p together give a boundary
  that barely moves with p (512 units, 10,000 steps, p = 197 → 401: −0.14), which is how a "constant critical
  fraction" can be measured.
- *The no-delay threshold* tracks about p^-1/2 for the 512-unit network.

Limits. The largest p has 2 x 2 runs per fraction and a 150,000-step budget, so nothing in this section says
where the boundary is after millions of steps (the follow-up below does). The split at p = 97 is a choice;
the neighbour-to-neighbour slopes show a gradual change, not a break at one p. One architecture, one optimizer
setting and cross-entropy only: of the review's other tests, squared error and initialization scale were not
run; shrinking the data under a grokked network is in the follow-up below.

### Step 5 follow-up: the boundary after millions of steps (started 2026-11-24)

Finding 6 left open where the boundary ends up: at step 5's budgets, runs just below it were still gaining test
accuracy. This follow-up continues the fractions nearest the boundary 7–20 times longer, with step 5's masks and
inits (so each run is a step-5 run continued), stopping a batch 20,000 steps after its last run has grokked.
`scaling.py --steps ... --patience 20000 --log_every 500 --resume`; `analyze_long.py`; output `runs/orcd_step5/long`.
The jobs checkpoint every 10,000 steps (`--resume`), because the longest need more than one 6-hour cluster job and
some run on a partition that preempts.

What the delay law fitted in step 5 says about each of them, written down before the runs (t95 = A (f − f_c)^(−γ)
with step 5's f_c, γ and A; "never" = the fraction is below the fitted f_c):

| p | width | budget here | train fraction | at the end of step 5 (median test accuracy) | step-5 law's median t95 |
|---|---|---|---|---|---|
| 31 | 512 | 3,000,000 | 0.4039 | 0.56 at 300k | never |
| | | | 0.4315 | 0.86 | never |
| | | | 0.4544 | 0.96, 49 of 64 runs grokked | 65,000 (measured median 86,000) |
| 97 | 512 | 3,000,000 | 0.1600 | not run | never |
| | | | 0.1740 | not run | never |
| | | | 0.1866 | 0.04 at 300k | never |
| | | | 0.1993 | 0.34 | 4,600,000 |
| | | | 0.2046 | not run | 990,000 |
| | | | 0.2099 | 0.79 | 443,000 |
| | | | 0.2205 | 0.96, 12 of 16 runs grokked | 170,000 (measured median 252,000) |
| 197 | 1,040 | 1,500,000 | 0.1265 | 0.00 at 150k | never |
| | | | 0.1400 | 0.08 | 926,000 |
| 401 | 2,117 | 1,000,000 | 0.1009 | 0.00 at 150k | 783,000 |
| | | | 0.1111 | 0.73 | 176,000 |

If the law and its f_c are right, the fractions marked "never" stay below 0.95 and the others grok near the listed
times. If the boundary keeps creeping (finding 6), fractions below the fitted f_c grok too, and the ones above it
later than listed.

A second experiment was added once the first results were in (`shrink.py`, `analyze_shrink.py`; output
`runs/orcd_step5/shrink`). The long runs level off below the boundary, which leaves two readings of "the boundary":
below it the data do not support the generalizing solution, or they do and training from scratch does not find it.
The review proposed the test, after Varma et al., who call it ungrokking: let a network grok on plenty of data,
then take training pairs away and keep training. Here 8 networks at p = 97 (2 masks x 4 inits) train at fraction
0.2955 for 100,000 steps (they grok near step 14,000), and are then cut to each of nine smaller fractions and
trained for another 1,000,000 steps. Masks are nested, so the pairs left
after a cut to fraction f are exactly the training set the same mask has at f in the from-scratch runs. Test
accuracy is always on pairs the network never trained on. The same was then run at two other p, to see how the
result moves with p:

| p | width | networks (masks x inits) | grokked at fraction | cut at step | fractions after the cut | steps after the cut |
|---|---|---|---|---|---|---|
| 31 | 512 | 16 (4 x 4) | 0.5956 | 30,000 | 11, from 0.4544 down to 0.16 | 500,000 |
| 97 | 512 | 8 (2 x 4) | 0.2955 | 100,000 | 9, from 0.2099 down to 0.08 | 1,000,000 |
| 197 | 1,040 | 4 (2 x 2) | 0.2389 | 50,000 | 7, from 0.14 down to 0.056 | 200,000 |
| 401 (added 2026-11-27) | 2,117 | 2 (2 x 1) | 0.1865 | 50,000 | 7, from 0.085 down to 0.033 | 100,000 |

Each network and its cut copies train side by side in one batch from the same seeds. At p = 31 and 97 every copy
is bit-identical to its uncut twin until the cut (largest weight difference 0). At p = 197 it is not: only copies
whose positions in the batch are a multiple of 4 apart match exactly, and the others differ from their twin by up
to 0.98 in a single weight by step 50,000. The cause was not tracked down (presumably rounding that depends on
the position in the batch, grown over 50,000 steps the way step 3's one-bit changes grow). So at p = 197 each
(mask, init) gives four slightly different grokked networks, all at test accuracy 1.000 before the cut, and not
one network cut seven ways. The same holds at p = 401 (largest difference 0.88).

### Step 5 follow-up results (2026-11-24)

All of it ran on 24 Nov as Slurm jobs on L40S GPUs. From scratch: 330 runs in 14 batches (p = 31: 3 fractions
x 64 runs, to 3,000,000 steps; p = 97: 7 x 16, to 3,000,000; p = 197: 2 x 9, to 1,500,000; p = 401: 2 x 4, to
1,000,000). Ungrokking: 28 networks and their 276 cut copies. 38 GPU-hours by the scheduler's records (29 for the
long runs, 9 for ungrokking), and under an hour of CPU jobs for the weight analyses. Summaries:
`runs/orcd_step5/long/SUMMARY_long.md` and `SUMMARY_long_weights.md`, `runs/orcd_step5/shrink/SUMMARY_shrink.md`
and `SUMMARY_shrink_weights.md`; one line per run in `long_runs.json` and `shrink_runs.json`. The per-step logs
and the weights are not in the repo.

**From scratch, to millions of steps.** p = 97, 512 units, 16 runs (4 masks x 4 inits) per fraction, medians:

| train fraction | step-5 law's t95 | test acc at 300k | at 1M | at 3M | lowest–highest run at 3M | runs grokked | clean neurons at the end (of 512) |
|---|---|---|---|---|---|---|---|
| 0.1600 | never | 0.000 | 0.000 | 0.000 | 0.000–0.000 | 0/16 | 40 |
| 0.1740 | never | 0.001 | 0.001 | 0.001 | 0.000–0.008 | 0/16 | 90 |
| 0.1866 | never | 0.036 | 0.065 | 0.064 | 0.015–0.162 | 0/16 | 153 |
| 0.1993 | 4,600,000 | 0.343 | 0.482 | 0.490 | 0.319–0.641 | 0/16 | 220 |
| 0.2046 | 990,000 | 0.533 | 0.644 | 0.644 | 0.554–0.770 | 0/16 | 236 |
| 0.2099 | 443,000 | 0.793 | 0.843 | 0.843 | 0.755–0.897 | 0/16 | 270 |
| 0.2205 | 170,000 | 0.958 | 0.972 | (stopped at 465,500) | 0.952–0.986 | 16/16, median t95 252,700 | 312 |

1. **Below the boundary, training stops.** Each fraction settles at its own test accuracy and stays there. From
   about step 1,500,000 on, every one of the 96 runs below the boundary is within 0.002 of its final test accuracy.
   Between 2 and 3 million steps no run's test accuracy ends more than 0.0004 from where it was, the L2 norm of
   the weights changes by less than 0.001% in 95 runs (0.02% in the other) and the training loss by less than
   0.01% (0.06%). These are end states of this training setup, not slow progress. The 300,000-step values equal
   step 5's exactly (the runs are step 5's runs, continued).
2. **The delay law fails near the boundary.** It put grokking at 443,000 steps for fraction 0.2099 and 990,000
   for 0.2046; both medians were at their final values, below 0.95, by step 1,000,000. At 0.2205 all 16 runs grokked, at a median of
   252,700 steps against the law's 170,000. A law t95 = A (f − f_c)^(−γ) assumes every fraction above f_c groks in
   the end. What happens instead: the test accuracy a run settles at rises smoothly with the fraction, and t95 goes
   to infinity where that level meets 0.95.
3. **So the boundary stops moving, above every fitted f_c.** The fraction at which the median reaches 0.95 is
   0.2200 at 300,000 steps, 0.2189 at 500,000 and 0.2187 at 1, 2 and 3 million. Step 5's fitted f_c was 0.196
   (0.205 from the slow half of the fractions; 0.206 when the new 0.2205 runs are added to the fit). Fractions
   between those values and 0.219 do not grok (0.1993, 0.2046 and 0.2099 are three of them). Step 5's finding 6 called the fitted f_c "a rough lower end"; it is a
   number about the fast runs, about 10% below where the boundary actually ends up.
4. **Where the boundary is depends on the accuracy line.** The level a run settles at goes from 0.00 at fraction
   0.174 to 0.97 at 0.2205. It crosses 0.5 at 0.1996 and 0.95 at 0.2187, so the two lines put the long-run
   boundary about 10% apart. (Step 5's finding 9, that the line matters little, was about slopes against p at budgets up
   to 300,000 steps.)
5. **The level a run settles at differs from run to run, and that difference is permanent.** At 0.1993 the 16
   runs end between 0.32 and 0.64. At p = 31 (64 runs per fraction, 3 million steps) the mask accounts for 42–69%
   of that spread, the init for 4–12%, the rest belongs to the combination. At p = 31 and fraction 0.4544, 50 of
   64 runs end at or above 0.95 and 14 just below it (lowest 0.916), and no run changes sides after step 467,000.
   Counted by mask, 8, 7, 6, 8, 2, 3, 8 and 8 of the 8 inits end above. So next to the boundary "does this run
   grok?" has a fixed yes-or-no answer per run that more steps do not change, and at small p most of it is a
   property of the mask. (Frozen is not absolute: one of the 192 runs at p = 31 moved by 0.010 after step
   2,000,000; no other moved by more than 0.002.)
6. **A stuck network is partly converted.** In a grokked network almost every neuron is tuned to one frequency
   (a "clean" neuron, step 6): 479 of 512 at fraction 0.2955. In the stuck networks only some are: 40, 90, 153,
   220, 236 and 270 at fractions 0.16 to 0.2099, and 312 in the runs at 0.2205 that just grok. The count rises
   over the first several hundred thousand steps and then stops (0.1993: 13, 58, 144, 198, 217 and 220 at steps
   10k, 30k, 100k, 300k, 1M and 3M), together with the test accuracy. Run by run, the number of clean neurons at
   the end tracks the test accuracy at the end: rank correlation +0.90 to +1.00 across the 16 runs of each
   fraction from 0.174 to 0.2099 (`analyze_long_weights.py`).
7. **How early is a run's end state readable?** Not at step 10,000, partly at 30,000, mostly by 100,000–300,000
   (`runs/orcd_step5/long/SUMMARY_long_weights.md`). At p = 97 the clean-neuron count at step 30,000, when the
   median test accuracy is still 0.000, already correlates with the final test accuracy at the four lowest
   fractions (+0.48, +0.58, +0.72, +0.42 at 0.16–0.1993; 16 runs each, so each of these is uncertain by about
   ±0.2) and not at 0.2046 and 0.2099 (−0.08, +0.01). From step 100,000 on, the test accuracy at that step
   predicts the final one about as well as either weight measure (p = 31, 64 runs per fraction: +0.88 to +0.91
   at step 100,000). So the weights add something only while test accuracy is still at zero.

**Ungrokking: grok first, then cut the training set.** p = 97, 512 units, 8 copies per fraction, medians;
"from scratch" is the 8 long runs with the same masks and inits at 3 million steps:

| train fraction after the cut | test acc 1,000 steps after the cut | +10,000 | +100,000 | +1,000,000 | lowest–highest copy | copies ≥ 0.95 | from scratch at 3M steps (lowest–highest) |
|---|---|---|---|---|---|---|---|
| 0.2099 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999–1.000 | 8/8 | 0.841 (0.755–0.896) |
| 0.1993 | 1.000 | 1.000 | 0.999 | 0.999 | 0.999–1.000 | 8/8 | 0.480 (0.319–0.532) |
| 0.1866 | 1.000 | 0.998 | 0.997 | 0.997 | 0.994–0.999 | 8/8 | 0.062 (0.015–0.086) |
| 0.1740 | 1.000 | 0.992 | 0.987 | 0.987 | 0.982–0.991 | 8/8 | 0.001 (0.000–0.004) |
| 0.1600 | 1.000 | 0.968 | 0.953 | 0.952 | 0.944–0.959 | 5/8 | 0.000 (0.000–0.000) |
| 0.1400 | 0.997 | 0.866 | 0.809 | 0.805 | 0.794–0.813 | 0/8 | not run |
| 0.1200 | 0.985 | 0.616 | 0.496 | 0.486 | 0.450–0.494 | 0/8 | not run |
| 0.1000 | 0.927 | 0.269 | 0.139 | 0.130 | 0.111–0.146 | 0/8 | not run |
| 0.0800 | 0.766 | 0.054 | 0.008 | 0.006 | 0.004–0.009 | 0/8 | not run |

8. **A grokked network keeps generalizing on much less data than a fresh one needs.** All 8 networks cut to 0.1993 still get 99.9% of
   the pairs they never trained on right 1,000,000 steps later; trained from scratch on the same training sets,
   the same 8 masks and inits end between 0.32 and 0.53. At 0.174, where no from-scratch run gets above 0.008,
   the cut networks hold 0.987. Their median crosses 0.95 at fraction 0.160 and 0.5 at 0.121 (interpolated
   between neighbouring fractions), against 0.219 and 0.200 from scratch. A cut network settles within about
   100,000 steps and then barely moves: from 100,000 steps after the cut to the end no copy's test accuracy
   changes by more than 0.015, and over the last 438,000 steps by no more than 0.0035. The 8 copies of a fraction agree
   closely (0.944–0.959 at 0.16), so after a cut the mask and the init matter little. For one training set there
   are then two stable end states with very different test accuracy, and which one a network is in depends on
   how it got there.
9. **The from-scratch end states are not what the training objective prefers.** At the same fraction, the cut
   network fits the same training pairs with a lower training loss, a larger smallest margin and a smaller weight
   norm than the from-scratch one (0.1993: loss 6.5e-6 against 7.7e-6, margin 12.85 against 12.61, L2 norm 113.2
   against 117.6; the same order at all five fractions, `runs/orcd_step5/shrink/SUMMARY_shrink_weights.md`).
   Lower loss and less weight to decay: the cut network's state is the better one on both things training pushes
   on. Training from scratch stops in a worse one and stays (finding 1). So between about 0.16 and 0.22 the
   generalizing solution exists, is stable, and is cheaper; what a fresh network lacks is a way to reach it.
10. **When a cut network does lose accuracy, it loses it differently.** Its neurons stay clean (455 of 512 at
    0.14, 451 at 0.12) and all 48 frequencies stay in even use, while test accuracy falls to 0.81 and 0.49. What
    changes is the share of the logit variance on the terms that compute a + b ("diagonal share", step 6): 0.52
    uncut, 0.37 at 0.1993, 0.20 at 0.14, 0.14 at 0.12, 0.02 at 0.08. The network sheds weight norm (117.2 uncut,
    113.2 at 0.1993, 95.6 at 0.08) by fitting its remaining pairs more specifically. In both kinds of network
    held-out accuracy follows the diagonal share (from scratch: 0.19 → 0.84, 0.13 → 0.48, 0.07 → 0.06; cut:
    0.20 → 0.81, 0.14 → 0.49, 0.07 → 0.13); the from-scratch network at a given fraction just has much less of it.
    After a cut, accuracy on the removed pairs falls to nearly the level of pairs never seen (0.86 against 0.81 at
    0.14), so what the network keeps is the general solution, not a memory of the pairs it lost.
11. **The collapse range matches the published one.** Cut networks go from 0.95 at fraction 0.160 to 0.5 at 0.121
    and 0.01 at 0.08. The review read Varma et al.'s critical dataset size as about 0.08–0.16 at p = 113.

**The same at other p.** Long runs at p = 31, 197 and 401, ungrokking at p = 31 and 197 (designs above).
Ungrokking at p = 401 was added on 2026-11-27 and stopped 100,000 steps after the cut; it is described after
finding 15.
"Finding" is the fraction at which from-scratch runs end at the line, "keeping" the fraction down to which
networks that grokked on more data stay at it; both are interpolated between the two fractions in brackets.

| p | width | from scratch: trained to | finding, 0.95 | finding, 0.5 | steps after the cut | keeping, 0.95 | keeping, 0.5 | keeping / finding, 0.95 |
|---|---|---|---|---|---|---|---|---|
| 31 | 512 | 3,000,000 | 0.452 (0.4315–0.4544) | below 0.404 | 500,000 | 0.399 (0.37–0.4039) | 0.311 | 0.88 |
| 97 | 512 | 3,000,000 | 0.219 (0.2099–0.2205) | 0.200 | 1,000,000 | 0.160 (0.14–0.16) | 0.121 | 0.73 |
| 197 | 1,040 | 1,500,000 | 0.154 (0.14–0.155) | 0.136 | 200,000 | 0.094 (0.084–0.098) | 0.071 | 0.61 |
| 401 | 2,117 | 1,000,000 | 0.111 or lower (0.1009–0.1111) | 0.103 or lower | 100,000 | 0.057 (0.054–0.062) | 0.044 | about 0.51 |

12. **Partial end states appear at every p, and large p takes longer to reach them.** p = 31: the three
    fractions end at 0.567, 0.863 and 0.959, and no median moves by more than 0.001 after step 1,000,000.
    p = 197: at 0.1265 (law: never) the 9 runs end between 0.001 and 0.019. At 0.14 (law: 926,000 steps) they end
    between 0.48 and 0.86, median 0.727; over the last 300,000 steps four of the nine moved by less than 0.001
    and five still gained 0.005 to 0.031. p = 401: at 0.1111 all 4 runs grokked (median t95 222,655; law:
    176,000). At 0.1009 (law: 783,000) the 4 runs were at 0.22–0.39 at step 1,000,000 and still gaining (median
    0.336 at 800,000, 0.380 at 1,000,000). So one million steps is not the end state at p = 401: its boundary
    is 0.111 or lower, and these runs do not say whether 0.1009 ends short of 0.95. (It does: follow-up 4,
    finding 38.)
13. **A fresh network's boundary falls like p^-1/2; a grokked network's falls faster, about like ln p / p.**
    Finding (0.95): slopes of ln fraction against ln p between neighbouring p are −0.64, −0.50 and −0.47, and
    fraction·√p is 2.52, 2.15, 2.16 and 2.21 at p = 31, 97, 197 and 401. That is the scaling of step 5's
    fitted f_c (1.9/√p from p = 97 up), 12–18% higher there. Keeping (0.95): slopes −0.80 and −0.74, and
    fraction·p / ln p is 3.60, 3.39 and 3.52 at p = 31, 97 and 197 (0.5 line: 2.80, 2.56, 2.65). Of step 5's
    candidate scalings, ln p / p misses the keeping boundary by 2.5% rms (3.7% for the 0.5 line), p^-2/3 by 9%,
    1/p by 17% and p^-1/2 by 22%; the review's own estimate for cross-entropy, (ln p)^(1/3) / p, by 11%. In
    pairs: a grokked network stays at 0.95 on about 3.5·p·ln p training pairs (383 of 961, 1,503 of 9,409 and
    3,663 of 38,809). Each of these fractions is uncertain by about 3% from the interpolation alone, and there
    are three values of p: enough to separate ln p / p from p^-2/3 and from 1/p, not enough to tell it from a
    plain power law p^-0.78 (`runs/orcd_step5/shrink/SUMMARY_shrink.md`, last section). A fourth value,
    p = 401, was added later and leans toward the power law (see "Ungrokking at p = 401" after finding 15).
14. **So the range where the solution can be kept but is not found widens with p.** The keeping boundary is
    0.88, 0.73 and 0.61 of the finding boundary at p = 31, 97 and 197.
15. **The weights say the same at p = 31 and 197.** At the same fraction the cut network has the lower training
    loss, the smaller norm, more clean neurons and a larger diagonal share (medians; cut / from scratch):

    | p | fraction | held-out accuracy | training loss on the kept pairs | L2 norm | clean neurons | diagonal share |
    |---|---|---|---|---|---|---|
    | 31 | 0.4039 | 0.965 / 0.567 | 1.94e-6 / 2.05e-6 | 62.8 / 63.5 | 505 / 369 of 512 | 0.53 / 0.36 |
    | 97 | 0.1993 | 0.999 / 0.478 | 6.5e-6 / 7.7e-6 | 113.2 / 117.6 | 468 / 220 of 512 | 0.37 / 0.13 |
    | 197 | 0.1400 | 1.000 / 0.758 | 11.9e-6 / 15.0e-6 | 164.4 / 173.1 | 820 / 288 of 1,040 | 0.34 / 0.11 |

    One difference at small p: at p = 31 the number of clean neurons says less about where a from-scratch run
    ends (rank correlation with final test accuracy +0.32 to +0.64 across the 64 runs of a fraction, against
    +0.90 to +1.00 at p = 97 and +0.98 to +1.00 at p = 197), while the diagonal share still does (+0.73 to +0.93).
    So finding 6's run-by-run link to the neuron count holds at p = 97 and 197, not at p = 31.

**Ungrokking at p = 401 (added 2026-11-27, stopped 2026-11-28).** Two networks (2 training sets x 1 init, width
2,117) were trained on 0.1865 of the pairs, where both are at test accuracy 1.000 by step 25,000, and cut at
step 50,000 to seven fractions (`shrink.py --p 401 --width 0 --from_frac 0.1865 --to 0.085 0.072 0.062 0.054
0.047 0.040 0.033 --at 50000`). The run was stopped 100,000 steps after the cut. That stopping point was fixed
while the run stood at 30,000 steps after the cut (it was paused there to give way to other jobs on the same
cluster account), together with a second rule, to stop earlier if no copy moved by 0.01 over 50,000 steps;
that one was not met. Median test accuracy of the two copies per fraction:

| fraction after the cut | +3,000 steps | +10,000 | +30,000 | +100,000 |
|---|---|---|---|---|
| 0.085 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.072 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.062 | 1.000 | 0.999 | 0.997 | 0.995 |
| 0.054 | 1.000 | 0.987 | 0.950 | 0.927 |
| 0.047 | 0.994 | 0.905 | 0.751 | 0.678 |
| 0.040 | 0.953 | 0.662 | 0.406 | 0.318 |
| 0.033 | 0.798 | 0.306 | 0.068 | 0.031 |

The keeping boundary 100,000 steps after the cut is at 0.057 for the 0.95 line (about 9,120 of 160,801 pairs)
and 0.044 for the 0.5 line. It was at 0.0540 after 30,000 steps, 0.0557 after 50,000 and 0.0565, 0.0566 and
0.0567 after 80,000, 90,000 and 100,000, so it had nearly stopped moving: over the last 10,000 steps the copies
at 0.054 to 0.040 lost 0.001 to 0.004 of test accuracy. The guess written here while the run was paused,
"ends near 0.055", was a little low.

Against finding 13, which rested on p = 31–197: the line through those three, 3.5·ln p / p, gives 0.052 at
p = 401, and the power law through them, p^-0.78, gives 0.054. The measured 0.057 is 8% above the first and 6%
above the second; the interpolation between fractions leaves about 3% open. fraction·p / ln p is 3.80 (3.60,
3.39 and 3.52 at the smaller p). The slopes between neighbouring p are −0.80, −0.74 and −0.72: they get
shallower as p grows, where ln p / p would get steeper (−0.75, −0.80, −0.82). Fitted over all four p, a power
law with a free exponent comes out at p^-0.76 and misses by 2.0% rms; ln p / p misses by 4.1% (constant 3.57),
p^-2/3 by 9%, p^-1/2 by 25%. So the fourth p confirms that the keeping boundary falls much faster than the
finding boundary, and it leans toward a plain power law near p^-3/4 over ln p / p. It does not settle that:
the p = 401 value rests on 2 networks and 100,000 steps, against 4 to 16 networks and 200,000 to 1,000,000
steps at the smaller p, and a boundary that kept creeping up would move it further from ln p / p, not closer.
(Follow-up 4, 2026-11-30: with six networks and up to 570,000 steps the value is 0.0573, and the from-scratch
boundary at p = 401 is about 0.106; findings 38–44. With a cut fraction at 0.058 added on 2026-12-08 the keeping
value is 0.0562, and a finer bracket puts p = 197 at 0.0912; findings 47 and 48.)
Against finding 14: the keeping boundary is 0.51 of the finding boundary at p = 401 (0.88, 0.73 and 0.61 at
p = 31, 97 and 197), so the range between the two keeps widening. The finding boundary in that ratio is still
"0.111 or lower" (finding 12). Two networks, one starting fraction, one cut time.

What this changes.

- *Step 2's and step 5's f_c is not a threshold of the training process.* It is where a power law through the
  runs that grok within about 100,000 steps diverges. The boundary a fresh network actually ends up with is the
  fraction at which its end-state accuracy crosses the chosen line, about 12% higher at p = 97.
- *There are two boundaries, and the review's plan assumed one.* It expected the boundary at budget T to drift, as
  T grows, toward the threshold that ungrokking measures. It does not: from scratch the boundary stops at 0.219
  (p = 97), and a grokked network holds 0.95 down to 0.160. The first is about finding the generalizing solution,
  the second about keeping it.
- *Which scaling each measurement tracks* (step 5's question). The review predicted an eventual threshold that
  ungrokking would measure, falling about like 1/p under cross-entropy, and budget-limited boundaries drifting
  toward it. The threshold is there and falls nearly that fast: like ln p / p, or p^-0.78, over p = 31–197 (p^-0.76
  with p = 401 added, which ln p / p then fits less well). The
  from-scratch boundary does not drift toward it. It stops, and where it stops falls like p^-1/2, the scaling
  the review derived for the no-delay threshold. So both families of scaling the review separated show up, on
  different questions: the steeper one on what a grokked network can keep, the shallower one on what training
  from scratch reaches.
- *For predicting single runs*, the question next to the boundary becomes "at what test accuracy will this run
  stop?", which has a permanent answer per run (finding 5), is tied to how many neurons convert (finding 6), and
  is not readable from the weights in the first 10,000 steps (finding 7).

Limits. Three million steps is not forever. At p = 31 and 97 the runs have stopped (with the one exception in
finding 5); at p = 197 and 401 some are still moving (finding 12). One optimizer setting (AdamW, lr 1e-3, weight
decay 1, full batch): whether a larger learning rate, minibatch noise or another weight decay lets a stuck
network continue was not tried here (it is the subject of follow-up 2 below). The ungrokking runs start from one fraction and one cut time per p. At p = 197
they ran 200,000 steps after the cut, with 4 networks whose copies were not bit-identical before the cut (design
note above), and the lowest fractions were still drifting by about 0.01 per 100,000 steps at the end. At p = 401
ungrokking has 2 networks and 100,000 steps after the cut, when the copies near the boundary were still losing
0.001 to 0.004 of test accuracy per 10,000 steps, and the long runs just below the boundary had not settled. The statements about scaling
rest on three or four values of p under two width rules (512 units at p = 31 and 97, width proportional to p
above), and every boundary is a linear interpolation between two fractions 5–17% apart. Squared-error loss and
the initialization scale, the review's other two knobs, were not run here (they are the subject of follow-up 3
below).

### Step 5 follow-up 2: why a fresh network gets stuck, and what moves it (started 2026-11-26)

Findings 8 and 9 left a network trained from scratch below the boundary sitting at a partial test accuracy
while a better state exists on the same training pairs. Two questions: what holds it there, and does any change
to the optimizer let it leave?

**Design.** `unstick.py` takes stuck networks saved at the end of the 3,000,000-step runs at p = 97 (8 of the
16 per fraction: 4 masks x 2 inits) and trains each one further on its own training pairs, once per condition.
A condition changes one optimizer setting; "control" changes nothing.

| condition | what differs from the long run (lr 1e-3, weight decay 1, eps 1e-8, full batch) |
|---|---|
| control | nothing |
| lr x3, lr x10 | learning rate 3e-3, 1e-2 |
| wd 0.3, wd 3 | weight decay |
| eps 1e-10, eps 1e-6 | Adam's eps |
| batch 1/4, batch 1/16 | each step uses a fresh random quarter (sixteenth) of the training pairs |
| noise 3%, 10%, 30% | one Gaussian kick to every weight at the start, that fraction of the weight matrix's standard deviation |

Only the weights of the stuck networks had been saved, so Adam's two running averages start from zero in every
condition. They average over about the last 10 and 50 steps, so this is a small disturbance, and the control
measures it. Step 0 of each log is the saved network itself: its test accuracy matches the last log of the long
run exactly (difference 0). `analyze_unstick.py` writes `runs/orcd_step5/unstick/SUMMARY_unstick.md`.

**Why they stop: a fixed point of AdamW.** One AdamW step on a weight w with gradient g is

    w <- w (1 - lr wd) - lr m / (sqrt(v) + eps)

with m and v running averages of g and g². Full batch, the gradient has no noise, so if the weights stop moving,
m = g and sqrt(v) = |g|, and "nothing moves" reads, for every weight,

    g / (|g| + eps) = -wd w,     which is the same as     -g = eps wd w / (1 - wd |w|).

Three things follow (`analyze_stationary.py` has the derivation and the checks; `tests/test_stationary.py` trains a
tiny network until it stops and tests each):

- The learning rate is not in the condition. A network that has stopped has stopped for every learning rate.
- The right-hand side is the slope of a per-weight penalty R(w) = (eps / wd) (-wd |w| - ln(1 - wd |w|)), so a
  fixed point of full-batch AdamW is a stationary point of **J = training loss + the sum of R over all weights**.
  For small weights R is an L2 penalty with the tiny coefficient eps x wd (R ≈ eps wd w² / 2). It becomes infinite
  as |w| reaches 1 / wd, so no weight can exceed 1 / wd. That bound is the known result that AdamW keeps the
  largest weight below 1 / wd ([Xie & Li 2024](https://arxiv.org/abs/2404.04454)); keeping eps gives the penalty
  inside the bound.
- Each step moves each weight in the direction that lowers J (the step has the sign of -(g + R'(w)), because
  x / (|x| + eps) increases with x). So for small steps J is what full-batch AdamW runs downhill on, and two
  fixed points on the same training pairs can be compared by their J.

*Added 2026-11-30 (novelty check, step 5 follow-up 4):* this derivation is not new. The fixed-point condition
with eps kept, the penalty R and the objective J are Theorem 3.1 of
[Su, Chen & Liu 2026](https://arxiv.org/abs/2611.11526) (8 Nov 2026), the condition alone is Eq. 10 of
[Barron et al. 2026](https://arxiv.org/abs/2610.31642), and the penalty's form is in the appendix of
[Chen et al. 2023](https://arxiv.org/abs/2310.05898). Su et al. also show that AdamW does not simply run
downhill on J: its stable resting points are among the local minima of J, but a local minimum of J can be
unstable under AdamW, and in discrete time whether one is stable can depend on the learning rate. So J
describes where the resting points are, the third bullet holds weight by weight for the sign of a step and
not as a statement that J falls along the path, and finding 19 (the learning rate does not move a stuck
network) is a measurement at 3 and 10 times the learning rate. What is new here is the application: the
checks on stuck and cut networks below.

**The check, on the saved networks** (`analyze_stationary.py`, float64, each network on its own training pairs;
`runs/orcd_step5/unstick/SUMMARY_stationary.md`). "From scratch" are the long runs' end states, "cut" the
networks that grokked at fraction 0.2955 and were cut to the same pairs (same mask and init), 8 pairs of networks
per fraction, medians; loss, penalty and J in units of 1e-6; fixed-point error = |(-g) - R'(w)| / |R'(w)| over the
output weights:

| train fraction | from scratch: loss | penalty | J | fixed-point error | cut: loss | penalty | J | fixed-point error | J, cut minus from scratch | cut lower in |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2099 | 7.50 | 92.8 | 100.3 | 0.0002 | 6.55 | 85.7 | 92.2 | 0.0001 | -8.3 (-8%) | 8 of 8 |
| 0.1993 | 7.67 | 93.9 | 101.6 | 0.0002 | 6.48 | 84.7 | 91.1 | 0.0001 | -10.5 (-10%) | 8 of 8 |
| 0.1866 | 7.84 | 95.0 | 102.8 | 0.0002 | 6.37 | 83.2 | 89.6 | 0.0001 | -13.4 (-13%) | 8 of 8 |
| 0.1740 | 7.92 | 95.4 | 103.4 | 0.0003 | 6.25 | 81.7 | 87.9 | 0.0001 | -15.6 (-15%) | 8 of 8 |
| 0.1600 | 7.75 | 93.4 | 101.1 | 0.0003 | 6.09 | 79.6 | 85.7 | 0.0002 | -15.4 (-15%) | 8 of 8 |

16. **A stuck network is at a fixed point of AdamW.** On the output weights the gradient equals the penalty slope
    to within 0.03% in every one of the 80 networks measured (largest error 0.00034). So the long runs did not
    stall for a numerical reason and are not creeping: they have arrived at a stationary point of J. On the
    input weights the two agree in the median (ratio 1.000) but not weight by weight (error about 0.4). The
    reason is the ReLU: 12–20% of all (training pair, neuron) pre-activations in these networks are within
    1e-4 of zero, where the loss has a kink and the gradient jumps, and a weight can rest at such a point with
    any gradient between the two one-sided values. A neuron's error goes with its share of pre-activations at the
    kink (correlation +0.87 in the one network looked at). This is not special to stuck networks: the cut ones
    have more pre-activations at the kink (17–20%) than the from-scratch ones (12–16%).
17. **The grokked-then-cut network is at another fixed point, with J 8–15% lower.** It is lower in 8 of 8
    networks at every fraction, by more at smaller fractions: 15% at 0.16 and 0.174, where from-scratch networks
    get no unseen pair right. This sharpens finding 9: loss and weight norm were two separate comparisons, J is
    the one number AdamW descends, and by it the generalizing state is the better one throughout the range
    between the two boundaries. Nearly all of J is the penalty (93 of 101 units at 0.1993), so the difference is
    mostly that the cut network's weights are cheaper: its largest weight is 0.62 against 0.67–0.70 (the bound
    is 1).
    What makes them cheaper shows per neuron. A from-scratch network has few single-frequency neurons and each
    is heavy: 220 of 512 at 0.1993, with a squared weight norm of 37.8 per neuron (median), against 468 neurons
    at 26.3 in the cut network; at 0.16, 40 neurons at 41.2 against 458 at 24.8. The other neurons are heavier
    in the from-scratch network too (18.9 against 12.2 at 0.1993). And R charges large weights more than in
    proportion: a single-frequency neuron pays 1.41 times what a plain L2 penalty would in the from-scratch
    network and 1.32 times in the cut one. The cut network spreads the same computation over twice as many
    neurons with smaller weights.
18. **Between the two fixed points the ground rises steeply.** Along the straight line in weight space from a
    stuck network to its cut twin, the training loss peaks half-way at 0.15–0.19, about 20,000 times its value
    at either end, at every fraction. Every training pair stays correctly classified the whole way (training
    accuracy 1.000), and accuracy on unseen pairs dips before it rises (0.1993: 0.48, 0.21, 0.20, 0.82, 1.00,
    1.00 at 0, 0.3, 0.5, 0.7, 0.9 and 1 of the way). A straight line is the crudest path between two networks
    (it does not line up their neurons), so this is an upper limit on the barrier, not its height.

**What moved them** (500,000 more steps per condition; test accuracy, median of the 8 networks, lowest to highest
in brackets; "J" is J at the start and at the end of the continued run, scored with that condition's own weight
decay and eps, median, units of 1e-6):

| condition | fraction 0.1993: before → after | at or above 0.95 | J | fraction 0.1866: before → after | at or above 0.95 | J |
|---|---|---|---|---|---|---|
| control | 0.466 → 0.466 (0.32–0.64) | 0 of 8 | 101.9 → 101.9 | 0.066 → 0.066 (0.02–0.16) | 0 of 8 | 103.1 → 103.1 |
| lr x3 | → 0.472 (0.32–0.64) | 0 of 8 | → 101.9 | → 0.066 (0.02–0.16) | 0 of 8 | → 103.1 |
| lr x10 | → 0.473 (0.32–0.64) | 0 of 8 | → 101.8 | → 0.065 (0.02–0.16) | 0 of 8 | → 103.1 |
| wd 0.3 | → **0.943** (0.94–0.97) | 3 of 8 | 30.2 → 25.2 | → **0.654** (0.52–0.76) | 0 of 8 | 30.6 → 25.5 |
| wd 3 | → 0.083 (0.04–0.16) | 0 of 8 | (beyond the bound) → 977.9 | → 0.007 (0.00–0.02) | 0 of 8 | (beyond the bound) → 989.7 |
| eps 1e-10 | → 0.557 (0.40–0.71) | 0 of 8 | 8.6 → 1.4 | → 0.080 (0.04–0.20) | 0 of 8 | 8.8 → 1.4 |
| eps 1e-6 | → 0.414 (0.29–0.56) | 0 of 8 | 9,425 → 6,867 | → 0.053 (0.02–0.12) | 0 of 8 | 9,530 → 6,909 |
| batch 1/4 | → 0.668 (0.60–0.79) | 0 of 8 | 101.9 → 104.4 | → 0.155 (0.11–0.26) | 0 of 8 | 103.1 → 106.6 |
| batch 1/16 | → 0.442 (0.33–0.63) | 0 of 8 | 101.9 → 373.5 | → 0.047 (0.02–0.12) | 0 of 8 | 103.1 → 761.3 |
| noise 3% | → 0.488 (0.36–0.66) | 0 of 8 | 101.9 → 101.6 | → 0.066 (0.02–0.18) | 0 of 8 | 103.1 → 103.0 |
| noise 10% | → 0.522 (0.42–0.66) | 0 of 8 | 101.9 → 101.3 | → 0.091 (0.03–0.19) | 0 of 8 | 103.1 → 102.3 |
| noise 30% | → 0.617 (0.54–0.76) | 0 of 8 | 101.9 → 100.3 | → 0.127 (0.05–0.29) | 0 of 8 | 103.1 → 101.4 |

Training accuracy stayed at 1.000 in every condition at every logged step. "Beyond the bound": the stuck network
has weights up to 0.68, larger than the bound 1/3 that weight decay 3 allows, so its J under that setting is
infinite.

19. **The learning rate does nothing, as the fixed-point condition says.** The control ends where it started
    (test accuracy and J unchanged in all 16 networks), which also shows that restarting Adam's running averages
    did not disturb them. Three and ten times the learning rate leave test accuracy, J and the count of
    single-frequency neurons where they were (one network of the 16 gained 0.06, at lr x10).
20. **Weight decay is the setting that moves a stuck network, in both directions.** At weight decay 0.3 every
    network climbs: from 0.466 to 0.943 at fraction 0.1993 (three of eight past 0.95) and from 0.066 to 0.654 at
    0.1866, both still rising at 500,000 steps (by 0.008 and 0.024 per 100,000 steps). At weight decay 3 every
    network falls within the first 1,000 steps, to 0.083 and 0.007.
21. **eps changes the size of the penalty a hundredfold and moves test accuracy little.** eps 1e-10 (a penalty
    100 times weaker) ends at 0.557 and 0.080, eps 1e-6 (100 times stronger) at 0.414 and 0.053, all settled.
    Weight decay 0.3 weakens the penalty only 3.3 times and ends at 0.943 and 0.654. So the strength of the
    penalty is not what matters most (finding 24 separates the two things weight decay changes).
22. **A kick or minibatch noise moves a stuck network to a better place, part of the way.** After one random
    kick the network settles at a different fixed point of the same J: lower J in 8 of 8 networks at each of
    the three kick sizes and both fractions, by more for a larger kick (at 0.1993: 0.3%, 0.6% and 1.6% of J,
    with test accuracy up to 0.488, 0.522 and 0.617). So the stuck state does not pull nearby networks back,
    and it is not the lowest fixed point in its neighbourhood. Within one kick size, the networks whose J fell
    more gained more test accuracy (rank correlation -0.93 to -0.98 over the 8 networks at 0.1993; -0.45 to
    -0.83 at 0.1866, where the gains are a few percent). The gain is small against the gap to the cut network
    (J 10% lower, test accuracy 1.00). Minibatches of a quarter of the pairs raise test accuracy to 0.668 and
    0.155, still rising slowly; their full-batch J ends higher than at the start, as expected when the gradient
    is noisy. Minibatches of a sixteenth first lose accuracy (0.238 after 10,000 steps at 0.1993), then
    recover to 0.442.
23. **Lower weight decay moves weight from the other neurons into the single-frequency ones.** Under weight
    decay 0.3 the single-frequency neurons get heavier (median squared norm per neuron 38.2 → 48.5 at fraction
    0.1993, 40.4 → 54.6 at 0.1866) and the other neurons shrink to about half (19.0 → 8.2, 21.9 → 12.7). The
    share of all squared weight that sits in single-frequency neurons goes from 0.59 to 0.85 (0.44 to 0.72).
    Their number rises only from 214 to 256 (152 to 192), so most of the gain comes from neurons that were
    already there getting heavier, not from new ones. Weight decay 3 does the opposite (share 0.59 → 0.44, test
    accuracy 0.083). A penalty 100 times weaker but of the same shape (eps 1e-10) scales both kinds of neuron up
    together (to 47.8 and 25.8) and leaves the share where it was (0.58). The cut network gets to a share of
    0.96 another way, with twice as many, lighter neurons (finding 17). Over all 96 end states of a fraction,
    the share has a rank correlation of +0.78 (0.1993) and +0.88 (0.1866) with test accuracy.
24. **What matters about weight decay is the cap it puts on single weights, not the strength of the penalty.**
    Lower weight decay does two things to R: it weakens it for all weights (for small weights its size is
    eps x wd), and it moves the bound 1 / wd outward, which removes the extra charge on large weights. Two
    conditions change one at a time, for 300,000 steps. "Bound only" is weight decay 0.3 with eps raised to
    3.3e-8, so eps x wd stays at the long runs' 1e-8. "Strength only" is weight decay 1 with eps 3e-9, so
    eps x wd is what weight decay 0.3 gives and the bound stays at 1.

    | condition | fraction 0.1993: before → after (lowest–highest) | fraction 0.1866: before → after (lowest–highest) |
    |---|---|---|
    | bound only | 0.466 → **0.908** (0.88–0.94) | 0.066 → **0.572** (0.39–0.70) |
    | strength only | 0.466 → 0.492 (0.37–0.66) | 0.066 → 0.071 (0.03–0.17) |

    Bound only moves the stuck networks as weight decay 0.3 does, step for step: at 0.1993, 0.854 against
    0.869 after 100,000 steps and 0.903 against 0.915 after 261,000; at 0.1866, 0.403 against 0.425 and 0.550
    against 0.564. It shifts weight the same way (numbers for 0.1993): single-frequency
    neurons 38.2 → 46.3 in squared norm, the others 19.0 → 8.2, share 0.59 → 0.83. Strength only does nothing:
    test accuracy flat, both kinds of neuron a little heavier, share unchanged at 0.59. Together with finding 21
    (a hundred times weaker penalty, same bound: little change) this says the stuck state is held by the
    extra price AdamW puts on weights near 1 / wd, which at weight decay 1 falls on the heavy single-frequency
    neurons (1.42 times an L2 penalty; 1.11 times under bound only).
25. **The effect of weight decay is graded, and it fades out below the fresh-network boundary.** Median test
    accuracy of the 8 stuck networks 500,000 steps after the change ("–" = not run):

    | train fraction | wd 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 1 (unchanged) | 2 | 3 |
    |---|---|---|---|---|---|---|---|---|
    | 0.1993 | 0.954 | 0.957 | 0.943 | 0.875 | 0.737 | 0.466 | 0.174 | 0.083 |
    | 0.1866 | 0.707 | 0.725 | 0.654 | 0.446 | 0.214 | 0.066 | 0.015 | 0.007 |
    | 0.174 | 0.157 | 0.152 | 0.102 | 0.038 | 0.012 | 0.002 | – | – |
    | 0.16 | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | – | – |

    Every step down in weight decay helps until 0.2; 0.1 is no better than 0.2. At 0.1993, 7 of 8 networks are
    at or above 0.95 under 0.1 and under 0.2 (3 of 8 under 0.3 at this step count, 8 of 8 after 1,500,000:
    finding 26). These are not resting levels: at the two higher fractions every value below 1 was still
    rising at the end (by 0.008 to 0.012 over the last 100,000 steps at 0.1993, by 0.012 to 0.036 at 0.1866),
    and so were the low values at 0.174 (by up to 0.024). The further below the boundary, the less moves. At 0.16, the lowest fraction at which a cut network still
    generalizes, no weight decay lifts test accuracy off 0.000 in 500,000 steps, although the weights do
    shift the same way there (share of squared weight in single-frequency neurons 0.11 → 0.24).

    Across the whole table, test accuracy follows that share (finding 23). Over the 224 end states (four
    fractions, every weight decay value, 8 networks each) the rank correlation between the share of squared
    weight in single-frequency neurons and test accuracy is 0.99 (0.99, 0.99, 1.00 and 0.89 inside the four
    fractions, top row to bottom), and cells with the same share have similar test accuracy whichever
    fraction and weight decay produced them: share 0.44 goes with 0.066 (fraction 0.1866, weight decay 1) and
    0.083 (0.1993, weight decay 3), 0.36 with 0.015 and 0.012, 0.53 and 0.54 with 0.214 and 0.157, 0.76 and
    0.77 with 0.71 to 0.73 and 0.875, 0.85 and above with 0.94 and above (the table of both is in
    `runs/orcd_step5/unstick/SUMMARY_stationary.md`). This is a description, not a cause: both numbers measure
    how much of the network is the single-frequency solution.
26. **Given longer, weight decay 0.3 takes every network at 0.1993 past 0.95, and none at 0.1866.** The networks
    were continued under weight decay 0.3 for another 1,000,000 steps (1,500,000 in all). At 0.1993: median
    0.971, lowest 0.959, highest 0.980, levelling off below 1 (0.001 over the last 200,000 steps). At 0.1866:
    median 0.783, lowest 0.716, highest 0.820, still rising by 0.013 per 200,000 steps. So 0.1866 is either
    below what weight decay 0.3 can reach from a stuck network or needs several million more steps; these runs
    do not tell which.

**Does the gain last when the setting goes back?** A second stage took the networks as seven of the conditions
had left them and continued each for 300,000 steps under the long runs' own settings (weight decay 1, eps 1e-8,
full batch). Fraction 0.1993, medians of 8 networks; "J" is J at the end relative to the stuck network the
chain started from, both scored at the long runs' settings:

| first changed to | stuck | after the change | back at the original settings (lowest–highest) | J against the stuck network | lower in | single-frequency neurons (stuck: 214) |
|---|---|---|---|---|---|---|
| wd 0.3 | 0.466 | 0.943 | **0.800** (0.78–0.89) | -4.0% | 8 of 8 | 274 |
| wd 3 | 0.466 | 0.083 | **0.613** (0.54–0.74) | -1.9% | 8 of 8 | 240 |
| eps 1e-10 | 0.466 | 0.557 | **0.537** (0.37–0.71) | -0.8% | 8 of 8 | 222 |
| eps 1e-6 | 0.466 | 0.414 | **0.555** (0.42–0.70) | -1.0% | 8 of 8 | 228 |
| batch 1/4 | 0.466 | 0.668 | **0.740** (0.66–0.83) | -2.9% | 8 of 8 | 258 |
| batch 1/16 | 0.466 | 0.442 | **0.881** (0.81–0.93) | -5.3% | 8 of 8 | 310 |
| noise 30% | 0.466 | 0.617 | **0.617** (0.54–0.76) | -1.6% | 8 of 8 | 236 |

Fraction 0.1866, the same:

| first changed to | stuck | after the change | back at the original settings (lowest–highest) | J against the stuck network | lower in | single-frequency neurons (stuck: 152) |
|---|---|---|---|---|---|---|
| wd 0.3 | 0.066 | 0.654 | **0.288** (0.19–0.43) | -4.1% | 8 of 8 | 204 |
| wd 3 | 0.066 | 0.007 | **0.127** (0.07–0.28) | -2.0% | 8 of 8 | 174 |
| eps 1e-10 | 0.066 | 0.080 | **0.080** (0.04–0.19) | -0.6% | 8 of 8 | 158 |
| eps 1e-6 | 0.066 | 0.053 | **0.092** (0.04–0.18) | -0.9% | 8 of 8 | 162 |
| batch 1/4 | 0.066 | 0.155 | **0.191** (0.14–0.30) | -3.0% | 8 of 8 | 186 |
| batch 1/16 | 0.066 | 0.047 | **0.452** (0.36–0.57) | -5.9% | 8 of 8 | 238 |
| noise 30% | 0.066 | 0.127 | **0.127** (0.05–0.29) | -1.9% | 8 of 8 | 170 |

27. **Part of the gain from weight decay 0.3 is lost on the way back, and every detour ends above the stuck
    state.** Back at weight decay 1 the weight-decay-0.3 networks at 0.1993 fall from 0.943 to 0.755 within
    10,000 steps and settle at 0.800: the extra charge on large weights returns (1.11 → 1.39 times an L2
    penalty), the single-frequency neurons lose weight again (squared norm 48.5 → 34.7) and the others regain it
    (8.2 → 16.3). They still end 0.33 above where they were stuck. At 0.1866 more is lost (0.654 → 0.288,
    against 0.066 stuck). Every other detour also ends above the stuck state, in both fractions, including
    the ones that had made things worse: weight decay 3 and back ends at 0.613 and 0.127, a hundred times
    stronger penalty and back at 0.555 and 0.092. The best is the noisiest: minibatches of a sixteenth, which
    had left test accuracy at 0.442 and 0.047, end at 0.881 and 0.452 once the full batch returns, with 310 and
    238 single-frequency neurons. A network that only got a kick stays exactly where the kick left it (0.617,
    0.127), which shows these end states are resting points, not slow drifts. All rows are settled
    (fixed-point error at most 0.002; at 0.1993, weight decay 3 and back was still rising by 0.007 per 60,000
    steps).
28. **Among the resting points of one training setup, lower J means higher test accuracy.** Take every end state
    reached under the long runs' own settings from the eight stuck networks at 0.1993: 96 of them (kicks of
    three sizes, two larger learning rates, seven detours and back). The amount by which J ends below the stuck
    network and the test accuracy gained over it have a rank correlation of -0.99. Inside a single condition,
    across its eight networks, it is -0.74 to -0.98. The medians fall in one order: J lower by 0.3%, 0.6%,
    0.8%, 1.0%, 1.6%, 1.9%, 2.9%, 4.0% and 5.3% goes with test accuracy 0.488, 0.522, 0.537, 0.555, 0.617,
    0.613, 0.740, 0.800 and 0.881, about 0.08 of test accuracy per percent of J. The cut networks continue the
    line: J 10% lower, test accuracy 1.00 (`runs/orcd_step5/unstick/fixed_points_p97_f0.1993.png`). At 0.1866
    the medians are in the same order (J lower by 0.0% to 5.9% goes with 0.066 to 0.452; cut network 13% lower
    at 1.00) and the rank correlation over the 96 end states is -0.96, but inside a single condition it is weak
    (+0.29 to -0.83): there the eight networks differ more by their training pairs than by how far they moved.
    How a network got to its resting point does not seem to matter for this, only how low the point is. So the
    quantity AdamW descends ranks the solutions on a training set by how well they generalize, and the stuck
    network is at a poor resting point of it, the highest of all those found here. Training accuracy is 1.000
    at every one of these points and the loss is about 8% of J, so nearly all of the difference is the price
    of the weights.

**Does the boundary itself move? Networks trained from scratch at weight decay 0.3.** Everything above starts
from a network that was already stuck. Here the long runs' networks are trained from scratch with weight decay
0.3 instead of 1 (`scaling_sweep.py ... -- --wd 0.3`): the same 4 training sets x 4 inits at seven fractions,
up to 2,000,000 steps, stopping once all 16 networks of a fraction had held 0.95 for 20,000 steps. "End" is the
median test accuracy at the last step run (`analyze_wd.py` writes `runs/orcd_step5/wd/SUMMARY_wd.md`):

| train fraction | weight decay 0.3: reached 0.95 | end (lowest–highest) | median step to 0.95 | steps run | weight decay 1: reached 0.95 | end |
|---|---|---|---|---|---|---|
| 0.2205 | 16 of 16 | 0.980 (0.962–0.989) | 181,500 | 220,500 | 16 of 16 | 0.972 |
| 0.2099 | 16 of 16 | 0.970 (0.957–0.976) | 306,000 | 365,500 | 0 of 16 | 0.843 |
| 0.1993 | 16 of 16 | 0.965 (0.951–0.981) | 701,500 | 952,000 | 0 of 16 | 0.490 |
| 0.1866 | 0 of 16 | 0.800 (0.716–0.850) | – | 2,000,000 | 0 of 16 | 0.064 |
| 0.174 | 0 of 16 | 0.214 (0.139–0.400) | – | 2,000,000 | 0 of 16 | 0.001 |
| 0.16 | 0 of 16 | 0.003 (0.001–0.011) | – | 2,000,000 | 0 of 16 | 0.000 |
| 0.14 | 0 of 16 | 0.000 (0.000–0.000) | – | 2,000,000 | not run | – |

The weight decay 1 columns are the long runs: 3,000,000 steps, except 0.2205, which stopped at 465,500 once all
16 had grokked.

29. **The fresh-network boundary moves with weight decay: 0.2187 of the pairs at weight decay 1, between 0.1866
    and 0.1993 at 0.3.** At 0.2099 and 0.1993, where no network reached 0.95 in 3,000,000 steps at weight decay
    1, all 16 do at weight decay 0.3, after a median of 306,000 and 701,500 steps. The usual interpolation of
    the median end accuracy puts the crossing of 0.95 at 0.198. That is 0.02 of the pairs lower (about 195 of
    9,409), a third of the way from 0.2187 to the 0.16 that a network which has already grokked can keep at
    weight decay 1. At 0.1866 no network reaches 0.95 in 2,000,000 steps. The median there is 0.504 after
    500,000 steps, 0.728 after 1,000,000, 0.780 after 1,500,000 and 0.800 at the end: each further 500,000
    steps adds less than half of what the one before did (0.224, 0.052, 0.020). The runs were stopped before
    the curve was flat, so 0.198 is an upper limit for the boundary at unlimited steps, and at this rate of
    slowing 0.1866 would level off well short of 0.95. 0.174 does the same lower down (0.049, 0.156, 0.194,
    0.214). At 0.16 and 0.14 nothing happens (0.003 and 0.000): weight decay 0.3 does not bring a fresh network
    down to the fractions that a grokked network keeps.

    Starting fresh and starting stuck lead to about the same place. Eight of these networks at 0.1866 were
    first trained to a standstill at weight decay 1 and then continued at 0.3 (findings 20 and 26). After
    500,000 steps at weight decay 0.3 they were ahead of the same eight trained at 0.3 from the start (0.654
    against 0.507); after 1,500,000 the two are level (0.783, lowest 0.716, highest 0.820, against 0.782,
    0.714–0.838). The fresh ones end at 0.807 after 2,000,000. At 0.1993 both routes take every network past
    0.95. So the 3,000,000 steps spent at the poor fixed point leave no lasting mark here, neither a handicap
    nor a lasting head start: how far weight decay 0.3 takes a network depends on the train fraction and little
    on whether the network was stuck first.

    Just above the old boundary the lower weight decay is also faster: at 0.2205 the median step to 0.95 is
    181,500 against 252,708 at weight decay 1, earlier in 15 of the 16 networks. A likely reason is that 0.2205
    is next to the boundary at weight decay 1, where grokking takes longest, and well above it at 0.3; these
    runs do not test that.

**What this changes.**

- Below the fresh-network boundary, training does not stall for lack of time. It ends at a stationary point of
  the objective AdamW descends (finding 16), which is why the long runs of the first follow-up stopped moving
  and why no learning rate helps (finding 19).
- The same objective has better stationary points on the same training pairs, and it ranks them correctly: the
  lower J, the higher the test accuracy, up to the cut network that generalizes fully (findings 17 and 28). So
  between the two boundaries the failure is one of search, not of what the objective prefers.
- Where the search ends up depends on the shape of AdamW's built-in penalty: the cap 1 / wd on single weights
  (findings 20, 21, 24). That makes the fresh-network boundary a property of the optimizer settings and not
  only of p and the train fraction, and it does move: 0.2187 of the pairs at weight decay 1, about 0.198 at
  0.3 (finding 29). Step 5's boundaries were all measured at weight decay 1.
- A detour through noise or another setting, then back, leaves a network at a lower stationary point than the
  one it started from in every case tried (finding 27). The stuck state is not a deep trap, but none of the
  detours reached 0.95 under the original settings.

**Limits.** One p (97), one width (512), 8 networks per fraction and condition (4 training sets x 2 inits;
16 for the fresh networks of finding 29), and only two fractions for the full set of conditions. Adam's running averages were restarted from zero at
every stage (the controls show no effect of that). 500,000 steps were not enough for the conditions that
moved: weight decay 0.3 and the minibatch conditions were still rising, and the 0.1866 networks still are
after 1,500,000 steps. The fixed-point condition is exact only for full-batch training; it was checked on the
output weights, and on the input weights only in the median because of the ReLU kinks (finding 16). "J is what
AdamW descends" is shown for a settled step (tests/test_stationary.py), not proved for a whole trajectory. J
compares stationary points only under one setting of weight decay and eps; it says nothing across settings.
Findings 23 and 24 say what changes when a network leaves the stuck state, not why a fresh network arrives
there. Finding 25 compares weight decay values at a fixed step count, and lower weight decay also slows
every weight's decay, so its levels are lower limits for the low values. Finding 29 is one other weight decay
value at one p, and the two fractions just below its boundary were still rising when the 2,000,000 steps ran
out: it shows that the boundary moves, not where it ends up at unlimited steps, nor how it depends on weight
decay in general. Not run: fresh networks at weight decay below 0.3, other p, and whether the cut boundary
depends on weight decay.

**Runs.** 528 continued networks, all finished, all on the cluster's L40S GPUs: the 12 conditions at two
fractions (192, 500,000 steps), the second stage back to the original settings (112, 300,000 steps), weight
decay 0.3 continued for 1,000,000 steps (16), bound only / strength only (32, 300,000 steps), and more weight
decay values at four fractions (176, 500,000 steps). 8.7 GPU-hours by the scheduler's records, counting
attempts that were requeued; the first estimate was 5 for the 12 conditions alone. Fresh networks at weight
decay 0.3: 112 (16 at each of seven fractions, up to 2,000,000 steps), about 4.5 GPU-hours of computing (7.1
in the scheduler's records: it was unreachable when the last job finished and closed it two and a half hours
later). Ungrokking at p = 401 (16 networks: 2 never cut and 14 cut copies): 9.1 GPU-hours by the scheduler's
records for 150,000 steps in three attempts (8.7 hours of training, about 4.8 steps per second), against 8
estimated; stopped at step 150,000. One job was
cancelled after three minutes because CUDA did not start on its node and training had fallen back to the CPU;
`pick_device` in `grokpred/train.py` now raises in that case instead of falling back.

### Step 5 follow-up 3: squared-error loss and initialization scale (started 2026-11-27)

Every run so far used cross-entropy and PyTorch's default initialization. The review named both as knobs that
could move the boundary. This follow-up changes one of them at a time and leaves everything else as in step 5
(`scaling.py --loss mse`, `scaling.py --init_scale x`; `analyze_knobs.py`):

- *Squared error*: the loss is the squared distance between the p outputs and the one-hot target, summed over
  the outputs and averaged over the training pairs. Cross-entropy can always be lowered by making the correct
  output larger; squared error is smallest when the correct output is exactly 1 and the others exactly 0.
- *Initialization scale*: every starting weight is multiplied by 0.25 or by 4 (both layers, so the starting
  outputs are scaled by 1/16 or by 16).

**Predictions, written down before the runs.**

- Initialization scale: no fraction changes between grokking and not, and the time to 0.95 shifts by less
  than 2,500 steps. Reason given: AdamW's decay shrinks every weight by 0.1% per step, so the starting scale
  should be forgotten within a few thousand steps (ln 4 / 0.001 = 1,400).
- Squared error: the boundary moves up, by more than one step of the fraction grid (low confidence). A
  4-network check at p = 31 with 70% of the pairs, made to see that squared error trains at all at weight decay
  1, then showed it generalizing sooner there (test accuracy 0.80 at step 1,000, against 0.05 with
  cross-entropy), so by the time the pilot started this was no longer a blind guess.

**Pilot at p = 31 (2026-11-27).** 512 units, weight decay 1, 4 masks x 4 inits = 16 networks per fraction (the
same training pairs and starting weights as 16 of step 5's 64), 50,000 steps with step 5's early stop, on a
laptop CPU. The baseline is step 5's runs at the same fractions, read at step 50,000. As a control, one
fraction (0.4774) was run again with nothing changed: 16 of 16 reach 0.95, median step 21,985, against 21,885
for the same 16 seeds on the cluster's GPU (network by network the ratio has median 1.02, and 6 of 16 are
sooner), so the machine makes no difference at this level. Full table: `runs/local_knobs_p31/SUMMARY_knobs.md`.

Squared error against cross-entropy (median test accuracy and median first step at 0.95; the last two columns
are the long runs of follow-up 1, 64 networks trained for 3,000,000 steps):

| train fraction | squared error: reached 0.95 by 50,000 | test accuracy at 50,000 | median step to 0.95 | cross-entropy: reached 0.95 by 50,000 | test accuracy at 50,000 | median step to 0.95 | cross-entropy after 3,000,000 steps: reached 0.95 | end |
|---|---|---|---|---|---|---|---|---|
| 0.5324 | 16 of 16 | 1.000 | 4,912 | 64 of 64 | 0.992 | 8,087 | – | – |
| 0.4994 | 16 of 16 | 1.000 | 6,445 | 64 of 64 | 0.977 | 13,767 | – | – |
| 0.4774 | 16 of 16 | 1.000 | 8,502 | 64 of 64 | 0.980 | 23,485 | – | – |
| 0.4544 | 16 of 16 | 1.000 | 11,273 | 5 of 64 | 0.931 | – | 51 of 64 | 0.959 |
| 0.4315 | 16 of 16 | 0.998 | 14,606 | 0 of 64 | 0.764 | – | 0 of 64 | 0.863 |
| 0.4039 | 16 of 16 | 0.991 (0.963–0.998) | 26,801 | 0 of 64 | 0.414 | – | 0 of 64 | 0.567 |
| 0.35 | 0 of 16 | 0.547 (0.368–0.670) | – | not run | | | not run | |

30. **With squared error a fresh network groks on less data, and sooner.** At 0.4315 and 0.4039 all 16
    squared-error networks reach 0.95 within 50,000 steps; with cross-entropy none of 64 did in 3,000,000. The
    boundary at 50,000 steps is at fraction 0.399 with squared error (an interpolation between 0.35 and
    0.4039) against 0.463 with cross-entropy, and cross-entropy's boundary after 3,000,000 steps is 0.452. At
    the fractions where both grok, squared error takes 0.62, 0.49 and 0.38 of the cross-entropy time (0.5324,
    0.4994, 0.4774; sooner in 16 of 16 same-seed pairs at each), so the gain grows toward the boundary. At
    0.35 the squared-error networks were still climbing when the run ended (median 0.335, 0.453, 0.547 at
    30,000, 40,000 and 50,000 steps), so 0.399 is an upper limit for where their boundary ends up. That limit
    equals the fraction down to which a grokked cross-entropy network keeps 0.95 at this p (0.399, finding
    13); both numbers are interpolations inside brackets several percent wide, so the match is not more than
    "about the same place". The prediction (up) was wrong. This fits follow-up 2's reading of the
    cross-entropy boundary (findings 16–18, at p = 97): below it a good solution exists on the same training
    pairs and the optimizer does not reach it. With another loss it does.
    (Added 2026-11-28: with 500,000 steps the squared-error boundary at p = 31 is at 0.362, below the
    keeping boundary, so the match was the 50,000-step budget (finding 35). And "with another loss it does"
    holds at p = 31 only: at p = 97 it is squared error that fails where cross-entropy groks (findings 32
    and 36).)

Initialization scale (16 networks per fraction; "ratio" is the median over same-seed pairs of the time to 0.95
divided by the baseline network's, "sooner" the number of pairs in which the changed network was first):

| train fraction | scale 0.25: reached 0.95 by 50,000 | test accuracy at 50,000 | ratio (sooner) | scale 1, same seeds: reached | test accuracy at 50,000 | scale 4: reached | test accuracy at 50,000 | ratio (sooner) |
|---|---|---|---|---|---|---|---|---|
| 0.5324 | 16 of 16 | 0.998 | 1.01 (8 of 16) | 16 of 16 | 0.993 | 16 of 16 | 0.998 | 1.00 (9 of 16) |
| 0.4994 | 16 of 16 | 0.984 | 1.05 (4 of 16) | 16 of 16 | 0.977 | 16 of 16 | 0.989 | 0.93 (11 of 16) |
| 0.4774 | 16 of 16 | 0.970 | 1.25 (3 of 16) | 16 of 16 | 0.980 | 16 of 16 | 0.984 | 0.86 (13 of 16) |
| 0.4544 | 0 of 16 | 0.920 | – | 3 of 16 (5 of all 64) | 0.939 | 11 of 16 | 0.951 | – |

31. **A larger starting scale helps a little, and the help lasts.** Well above the boundary nothing changes.
    Toward it the networks started at 4 times the scale get there sooner and those started at a quarter later
    (at 0.4774: median step 19,435, 21,885 and 26,735 for scales 4, 1 and 0.25), and at 0.4544, 11 of 16
    reach 0.95 within 50,000 steps at scale 4, 3 of 16 at scale 1 and none at scale 0.25. The boundary at
    50,000 steps is at 0.468, 0.461 and 0.454 or lower (scale 4 has its median at 0.951 at the lowest fraction
    run). That is a shift of 1–2% of the fraction for a factor of 4 in scale, against 14% or more for squared
    error.
    The prediction was right about fractions well above the boundary and wrong about the rest: a fraction
    did change sides, the largest time shift is 4,850 steps, and the direction is the opposite of a delay from
    waiting for large weights to decay. The shift grows with the grokking time instead of staying a fixed
    number of steps, so the starting scale is not simply forgotten. The larger scale also fits the training
    pairs sooner (median step about 100, against about 165 at scale 1 and 191 at scale 0.25). Why it helps
    later is not known.

**Limits.** One p (31), one width, one weight decay, 16 networks per fraction and 50,000 steps: these are
boundaries at a fixed step budget, where a change in grokking time alone moves the boundary, not the
boundaries after millions of steps that follow-ups 1 and 2 are about. For squared error the difference is
large enough to say more (none of 64 cross-entropy networks reached 0.95 at 0.4039 and 0.4315 in 3,000,000
steps); for the initialization scale it is not, and whether the long-run boundary moves at all is open.
Squared error has one fraction below its boundary, not settled. The same runs at p = 97, to 2,000,000 steps,
and longer squared-error runs at p = 31 follow below the pilot's run list.

**Runs.** 256 networks at p = 31 on a laptop CPU (16 batches of 16: seven fractions with squared error, the
control, and four fractions at each of the two scales), no GPU time. The 4-network check is not kept.

**At p = 97, and ten times longer at p = 31 (2026-11-28).** On the cluster, everything else as in step 5: 512
units, weight decay 1, learning rate 0.001, 4 masks x 4 inits = 16 networks per fraction (the training pairs and
starting weights of 16 of step 5's networks), and a batch stops early once all its networks have held 0.95 for
20,000 steps.

- p = 97, squared error: 19 fractions from 0.14 to 0.50, up to 2,000,000 steps. Twelve of them are fractions
  at which the same 16 seeds were trained with cross-entropy: 0.16 to 0.2205 in the long runs of follow-up 1
  (2,000,000 steps), 0.2776 and above in step 5 (up to 300,000 steps, by which all had grokked).
- p = 97, starting scale 0.25 and 4: the three fractions around the cross-entropy boundary, 2,000,000 steps,
  against the long runs for the same seeds.
- p = 31, squared error: six fractions from 0.25 to 0.37, 500,000 steps.

Tables: `runs/orcd_step5/knobs/SUMMARY_knobs.md` (p = 97) and `runs/orcd_step5/knobs31/SUMMARY_knobs.md`
(p = 31), both from `analyze_knobs.py`; the end states read from the final weights:
`runs/orcd_step5/knobs/SUMMARY_knobs_weights.md` (`analyze_knobs_weights.py`).

Squared error at p = 97 against cross-entropy with the same seeds ("at the end": step 2,000,000, or the last
value of a batch that stopped early; for cross-entropy at 0.2776 and above, step 5's last value):

| train fraction | squared error: reached 0.95 | test accuracy at the end (lowest–highest) | median step to 0.95 | cross-entropy, same seeds: reached 0.95 | test accuracy at the end | median step to 0.95 | squared error / cross-entropy time (sooner) |
|---|---|---|---|---|---|---|---|
| 0.5 | 16 of 16 | 1.000 (1.000–1.000) | under 500 | not run | | | – |
| 0.4785 | 16 of 16 | 1.000 (1.000–1.000) | under 500 | 16 of 16 | 1.000 | 2,459 | 0.19 (16 of 16) |
| 0.4107 | 16 of 16 | 1.000 (1.000–1.000) | under 500 | 16 of 16 | 1.000 | 4,054 | 0.12 (16 of 16) |
| 0.4 | 16 of 16 | 1.000 (1.000–1.000) | under 500 | not run | | | – |
| 0.3586 | 16 of 16 | 1.000 (1.000–1.000) | 993 | 16 of 16 | 0.999 | 6,772 | 0.15 (16 of 16) |
| 0.35 | 16 of 16 | 1.000 (1.000–1.000) | 1,411 | not run | | | – |
| 0.324 | 16 of 16 | 1.000 (1.000–1.000) | 3,608 | 16 of 16 | 0.998 | 10,285 | 0.35 (16 of 16) |
| 0.3 | 16 of 16 | 1.000 (1.000–1.000) | 26,739 | not run | | | – |
| 0.2955 | 16 of 16 | 1.000 (1.000–1.000) | 54,971 | 16 of 16 | 0.991 | 15,466 | 3.53 (0 of 16) |
| 0.29 | 9 of 16 | 1.000 (0.030–1.000) | 166,438 | not run | | | – |
| 0.2776 | 0 of 16 | 0.022 (0.013–0.060) | – | 16 of 16 | 0.991 | 21,410 | – |
| 0.25 | 0 of 16 | 0.009 (0.007–0.011) | – | not run | | | – |
| 0.2205 | 0 of 16 | 0.006 (0.005–0.008) | – | 16 of 16 | 0.972 | 252,708 | – |
| 0.2099 | 0 of 16 | 0.006 (0.005–0.007) | – | 0 of 16 | 0.843 | – | – |
| 0.1993 | 0 of 16 | 0.006 (0.004–0.007) | – | 0 of 16 | 0.490 | – | – |
| 0.1866 | 0 of 16 | 0.005 (0.004–0.006) | – | 0 of 16 | 0.064 | – | – |
| 0.174 | 0 of 16 | 0.004 (0.003–0.006) | – | 0 of 16 | 0.001 | – | – |
| 0.16 | 0 of 16 | 0.004 (0.002–0.005) | – | 0 of 16 | 0.000 | – | – |
| 0.14 | 0 of 16 | 0.003 (0.002–0.005) | – | not run | | | – |

32. **At p = 97 squared error needs more data than cross-entropy, and the outcome is all or nothing.** None
    of the 144 networks at the nine fractions from 0.14 to 0.2776 reaches 0.95 in 2,000,000 steps: test
    accuracy ends at 0.002–0.011 up to fraction 0.25 (chance is 0.010) and at 0.013–0.060 at 0.2776. All 16
    reach it at 0.2955 and at every fraction above. At 0.29, 9 of 16 end at 1.000 and 7 between 0.030 and
    0.312, with nothing in between. The boundary is at about 0.29 of the pairs, a third above the 0.219 a
    fresh cross-entropy network needs at this p. At 0.2205 and 0.2776, where all 16 cross-entropy networks
    with the same seeds grok, the squared-error networks stay near chance. A cross-entropy network below its
    boundary stops at a partial accuracy (0.49 and 0.84 at 0.1993 and 0.2099); a squared-error network at
    this p either gets everything or almost nothing. Which of the two happens at 0.29 is decided neither by
    the training pairs alone nor by the starting weights alone: each of the four masks and each of the four
    inits has networks on both sides.
    How settled this is: up to 0.25 no network's test accuracy changed by more than 0.0012 over the last
    500,000 steps. At 0.2776 one network rose from 0.041 to 0.058 over the last 1,000,000 steps and the other
    15 moved by less than 0.003. At 0.29 the seven stuck networks moved by 0.004 or less over the last 1,000,000
    steps, but the last of the nine to grok did so at step 699,542, after climbing slowly from 0.10 at step
    50,000 to 0.43 at step 650,000. So a few more networks at 0.2776–0.29 could still grok with more steps, and "about
    0.29" is an upper limit that is unlikely to be far off.

33. **Away from its boundary squared error is far faster, with no delay at all from 0.41 up; just above the
    boundary it is slower.** At 0.4107, 0.4785 and 0.50 every network has test accuracy 0.985 or more at step
    500, the first step logged, where it has also just fitted the training pairs: there is no grokking delay
    (cross-entropy: median 4,054 and 2,459 steps at 0.4107 and 0.4785). At 0.3586 and 0.3240 squared error
    takes 0.15 and 0.35 of the cross-entropy time, sooner in 16 of 16 same-seed pairs at each. At 0.2955 it
    takes 3.5 times as long (median 54,971 steps against 15,466; later in 16 of 16 pairs). Its time rises
    much more steeply toward its boundary: 55-fold from 0.3586 to 0.2955, against 2.3-fold for cross-entropy
    over the same fractions.

34. **A stuck squared-error network is in a worse state than a grokked one on the training pairs too, and
    neither is at rest.** Every network classifies all its training pairs correctly within 500 steps, but
    squared error asks for more than the right answer: the outputs should be 1 for the sum and 0 elsewhere.
    Computed from the final weights of six batches (squared distance to that target per training pair, and
    the sum of all squared weights; medians):

    | train fraction | state at the end | networks | training squared error | test squared error | sum of squared weights |
    |---|---|---|---|---|---|
    | 0.4785 | grokked | 16 | 0.0013 | 0.003 | 4,111 |
    | 0.2955 | grokked | 16 | 0.0011 | 0.005 | 4,102 |
    | 0.29 | grokked | 9 | 0.0011 | 0.005 | 4,104 |
    | 0.29 | stuck | 7 | 0.142 | 1.90 | 5,860 |
    | 0.2776 | stuck | 16 | 0.143 | 2.09 | 5,904 |
    | 0.2205 | stuck | 16 | 0.070 | 2.40 | 6,357 |
    | 0.14 | stuck | 16 | 0.0031 | 2.07 | 5,782 |

    The grokked networks end at the same training error and the same weight size at every fraction. The
    stuck ones fit worse the more pairs they have: 0.003 at 0.14, 0.070 at 0.2205, 0.14 just below the
    boundary, 130 times the grokked networks' error, and with 43% more squared weight. At 0.29 every mask has
    networks of both kinds, so on identical training pairs a solution with less than a hundredth of the
    training error and smaller weights exists, was found from another starting point, and seven networks did
    not reach it in 2,000,000 steps. As for cross-entropy (findings 16–18), being stuck is the optimizer not
    getting from a poor state to a better one that is there, and here "better" needs no special objective to
    see. On the test pairs the stuck networks' squared error is about 2, twice what a network that outputs
    all zeros would get.
    Unlike the stuck cross-entropy networks of follow-up 2, these are not at a fixed point of AdamW. Seven
    networks (four stuck, three grokked) were trained on for 3,000 steps from their final weights. In all
    seven, 72–80% of the weights have a gradient whose sign flips from one step to the next, the gradients
    are 600 to 1,700 times eps instead of about eps, and the loss holds its level (its lowest and highest
    value within 0.4% of the mean for the three stuck networks at 0.2205–0.29, within 15% for the others).
    The weights jitter around a valley floor by about one learning rate per step, and their size is held
    where the part of the gradient that does not average out balances the decay: over the weights, AdamW's
    normalized running gradient m/√v and −wd·w correlate at 0.94–0.96. Follow-up 2's fixed-point condition
    and its penalty R assume a steady gradient about as small as eps and do not describe this state. One
    consequence is not tested here: the level at which such a network hovers should depend on the learning
    rate, which for cross-entropy fixed points it does not.

Squared error at p = 31 after 500,000 steps. The last column is cross-entropy's other boundary: networks that
grokked on more data and were then cut to this fraction (follow-up 1), 500,000 steps after the cut:

| train fraction | squared error: reached 0.95 by 500,000 | test accuracy at 500,000 (lowest–highest) | median step to 0.95 | cross-entropy, grokked first then cut: test accuracy 500,000 steps after the cut |
|---|---|---|---|---|
| 0.37 | 16 of 16 | 0.977 (0.954–0.993) | 99,570 | 0.865 |
| 0.35 | 1 of 16 | 0.909 (0.837–0.949) | – | – |
| 0.34 | 0 of 16 | 0.780 (0.735–0.831) | – | 0.710 |
| 0.31 | 0 of 16 | 0.317 (0.212–0.377) | – | 0.496 |
| 0.28 | 0 of 16 | 0.059 (0.027–0.077) | – | 0.258 |
| 0.25 | 0 of 16 | 0.008 (0.001–0.014) | – | 0.085 |

35. **At p = 31, with ten times the steps, the squared-error boundary is at 0.362, below the fraction down to
    which a grokked cross-entropy network keeps generalizing (0.399).** All 16 networks reach 0.95 at 0.37
    (median step 99,570, twice the pilot's whole budget); at 0.35 one of 16 has, and the median is 0.909. The
    boundary is 0.3656, 0.3643, 0.3625 and 0.3621 at 200,000, 300,000, 400,000 and 500,000 steps. It is still
    creeping down, since the networks at 0.31–0.35 gained 0.010–0.013 of test accuracy over the last 100,000
    steps, so 0.362 is an upper limit. That settles the question finding 30 left: its limit of 0.399, the
    same as the keeping boundary, was the 50,000-step budget, and the squared-error boundary is not the
    keeping boundary. Against the cut cross-entropy networks, fresh squared-error networks are higher at 0.37
    and 0.34 and lower from 0.31 down: their fall is steeper (the fraction at which the median crosses 0.5 is
    0.322, against 0.311 for the cut networks). Unlike at p = 97, a squared-error network below the boundary
    here ends at a partial accuracy, and the 16 networks of a batch end close together (0.837–0.949 at 0.35),
    as cross-entropy networks do.

36. **The squared-error boundary moves far less with p than either cross-entropy boundary, so which loss
    needs less data depends on p.** From p = 31 to p = 97:

    | boundary (fraction of the pairs) | p = 31 | p = 97 | p = 97 / p = 31 |
    |---|---|---|---|
    | squared error, fresh network | 0.362 (500,000 steps) | about 0.29 (2,000,000 steps) | 0.80 |
    | cross-entropy, fresh network (finding) | 0.452 | 0.219 | 0.48 |
    | cross-entropy, grokked then cut (keeping) | 0.399 | 0.160 | 0.40 |

    At p = 31 squared error groks on 20% less data than cross-entropy and on less than a grokked
    cross-entropy network can keep; at p = 97 it needs 32% more than a fresh cross-entropy network and 81%
    more than the keeping boundary. Its boundary fell by a fifth while the table of pairs grew tenfold, so it
    is closer to a fixed share of the table than to anything like p^-1/2 or ln p / p. Two values of p do
    not give a scaling law (the slope between them is −0.20, against −0.64 and −0.80), the two were read at
    different budgets, and the width stayed at 512, which is 16.5 units per residue at p = 31 and 5.3 at
    p = 97; finding 34's rising training error of the stuck networks suggests the width may matter here.

Starting scale at p = 97 after 2,000,000 steps ("against its twin": median over the 16 networks of the test
accuracy minus that of the scale-1 network with the same seeds, and in how many pairs it is higher):

| train fraction | scale 0.25: reached 0.95 | test accuracy at 2,000,000 | against its scale-1 twin | scale 1, same seeds: reached | test accuracy at 2,000,000 | scale 4: reached | test accuracy at 2,000,000 | against its scale-1 twin |
|---|---|---|---|---|---|---|---|---|
| 0.2205 | 13 of 16 | 0.962 | -0.007 (6 of 16 higher) | 16 of 16 | 0.972 | 15 of 16 | 0.981 | +0.009 (12 of 16 higher) |
| 0.2099 | 0 of 16 | 0.805 | -0.049 (2 of 16 higher) | 0 of 16 | 0.843 | 0 of 16 | 0.880 | +0.016 (9 of 16 higher) |
| 0.1993 | 0 of 16 | 0.409 | -0.062 (4 of 16 higher) | 0 of 16 | 0.490 | 0 of 16 | 0.526 | +0.015 (10 of 16 higher) |

37. **After 2,000,000 steps the starting scale has moved the boundary by less than 1%, and a small
    difference in the end state remains.** The boundary is at 0.2197, 0.2187 and 0.2172 for scales 0.25, 1
    and 4: 0.5% up and 0.7% down for a 16-fold range of scale. The pilot's order of the times holds at
    0.2205: median 280,708, 252,708 and 186,375 steps to 0.95 (network by network, the quarter-scale start
    takes 1.21 times as long as its twin and is sooner in 4 of 13 pairs; the 4-times start takes 0.79 and is
    sooner in 11 of 15). Below the boundary every network has stopped (none changed by more than 0.008 over
    the last 500,000 steps), and where it stopped depends a little on where it started: the quarter-scale
    networks end below their twins in 36 of 48 pairs, by 0.05–0.06 at the two lower fractions; the 4-times
    networks end above theirs in 31 of 48, by 0.01–0.02, which is not clearly more than chance (the 48 pairs
    reuse 16 seeds). The pilot's shift of 1–2% was a boundary at 50,000 steps at p = 31; the long-run shift
    measured here, at p = 97 only, is under 1%.

**What the two predictions got right.** Starting scale: "no fraction changes between grokking and not" holds
at p = 97 after 2,000,000 steps for the median at the three fractions run (at p = 31 it failed at 50,000
steps), and "less than 2,500 steps" is wrong by a factor of ten or more (28,000 and 66,000 steps at 0.2205);
the scale is not forgotten. Squared error: "the boundary moves up, by more than one step of the grid" is wrong at p = 31,
where it moves down by 20%, and right at p = 97, where it moves up by 32%. Neither the prediction nor the
pilot's reading of it allowed for an answer that changes sign with p.

**Limits of the p = 97 and longer p = 31 runs.** Two values of p, one width, one weight decay, one learning
rate, 16 networks per fraction. p and the number of units per residue change together, so the difference
between p = 31 and p = 97 may be partly a difference in width. Follow-up 2 found that the cross-entropy
boundary depends on weight decay; squared error was run at weight decay 1 only, where its training loss is
on another scale against the decay than cross-entropy's, so "squared error against cross-entropy" is a
comparison at one setting, not of the two losses as such. The budgets differ (500,000 steps at p = 31,
2,000,000 at p = 97), the p = 31 boundary is still creeping down, and at p = 97 the fractions 0.2776 and
0.29 have a few networks that may yet grok. Between 0.25 and 0.2776 nothing was run to the end at p = 97.
The cross-entropy times at 0.2776 and above come from step 5's runs of up to 300,000 steps. The hover check
is seven networks, and it restarts the optimizer's running averages, which is why only its last 1,000 steps
are read. The training squared error was computed for six of the 19 batches (the ones whose final weights
were fetched).

**Runs (2026-11-28).** 496 networks on the cluster's L40S GPUs: squared error at p = 97, 304 (19 fractions);
starting scale at p = 97, 96 (two scales at three fractions); squared error at p = 31, 96 (six fractions).
19.0 GPU-hours by the scheduler's records, against 20 estimated. That includes 0.6 for a job that was
cancelled after 35 minutes: it ran five slow fractions at once and would not have finished within its time
limit. It was resubmitted with three of them, continuing from their checkpoints. The other two, 0.2608 and
0.27, were dropped at about 160,000 and 150,000 steps, with median test accuracy 0.010 and 0.014, and are
not in the tables.

### Step 5 follow-up 4: the two boundaries at p = 401, weight decay after a cut, and a novelty check (2026-11-30)

The two-boundary result rested on four values of p, and the fourth was the weakest. At p = 401 the from-scratch
boundary was "0.111 or lower", because the networks at 0.1009 were still gaining when the long runs ended
(finding 12), and the cut experiment had 2 networks and 100,000 steps after the cut. This follow-up firms up
that point, adds one experiment on weight decay, and checks which of the findings are already in the
literature. No new axis.

**Design.** `analyze_followup4.py`; output `runs/orcd_step5/followup4`.

- *From scratch at p = 401.* The 4 networks at fraction 0.1009 are continued from their saved weights at step
  1,000,000 for another 1,320,000 steps (`unstick.py --conditions control`). Only the weights were saved, so
  Adam's two moment estimates restart from zero; over the first 5,000 steps after the restart no network's test
  accuracy moves by more than 0.0002. A new fraction between the two that existed, 0.106, is trained from step 0
  with 2 networks (training sets 0 and 1, init 0), stopping 20,000 steps after both have grokked.
- *From scratch at p = 197.* The 9 networks at 0.14, of which five were still gaining at step 1,500,000, are
  continued the same way for 460,000 steps.
- *The cut experiment at p = 401, more networks and longer.* `shrink_fork.py` (below). The 2 networks of the
  first run are continued from its checkpoint (weights and Adam's moments, so this is the same run going on) at
  the four fractions around the boundary, 0.062, 0.054, 0.047 and 0.040, to 570,000 steps after the cut. Four
  more networks, on training sets 2 to 5, are trained on 0.1865 of the pairs to step 50,000 (all at test
  accuracy 1.000 from step 30,000), cut to the same four fractions and trained for 200,000 more steps.
- *Does the keeping boundary depend on weight decay?* Every cut experiment so far used weight decay 1, and
  finding 29 showed the from-scratch boundary moving with weight decay. At p = 97, 8 networks (2 training sets x
  4 inits, as in the first cut experiment) are trained on 0.2955 of the pairs at weight decay 0.3, 2 or 3 from
  step 0, cut to six fractions from 0.1866 to 0.10, and trained on at the same weight decay (cut at step
  200,000, 100,000 and 50,000; 700,000, 400,000 and 250,000 steps after it).
- *Novelty check.* Three literature searches on 2026-11-30: the two boundaries, the fixed points of AdamW, and
  the scaling with p. The citations that matter most were fetched a second time.

`shrink_fork.py` runs the cut experiment with less computing. `shrink.py` trains a base network and all its cut
copies side by side from step 0, and after the cut still passes every pair of the large training set through
every copy, with weight 0 on the pairs taken away. Here only the base networks are trained before the cut, their
full state is copied once per target fraction at the cut step, and after the cut the batch holds only the pairs
some copy still uses. What a copy is trained on is unchanged. `tests/test_shrink_fork.py` checks both commands
against the side-by-side method in float64 (weights equal to 1e-9 after 200 steps past the cut). At p = 401 the
first run spent 9.1 GPU-hours on 2 networks x 7 fractions x 150,000 steps; here 8.7 GPU-hours bought 2 networks
x 4 fractions x 470,000 steps and 4 networks x 4 fractions x 250,000 steps. Counted in network-steps, base networks
included, that is about 7.2 million against 2.4 million: about three times as many per GPU-hour.

**From scratch at p = 401** (width 2,117; test accuracy per network; m = training set, i = init):

| fraction | network | 0.25M steps | 0.5M | 1M | 1.5M | 2M | last log | step of 0.95 |
|---|---|---|---|---|---|---|---|---|
| 0.1009 | m0 i0 | 0.030 | 0.211 | 0.379 | 0.379 | 0.379 | 0.379 at 2,320,000 | – |
| 0.1009 | m0 i1 | 0.032 | 0.250 | 0.394 | 0.428 | 0.428 | 0.428 at 2,320,000 | – |
| 0.1009 | m1 i0 | 0.005 | 0.062 | 0.222 | 0.315 | 0.315 | 0.315 at 2,320,000 | – |
| 0.1009 | m1 i1 | 0.013 | 0.202 | 0.380 | 0.408 | 0.408 | 0.408 at 2,320,000 | – |
| 0.1060 | m0 i0 | 0.551 | 0.869 | 0.974 | | | 0.976 at 1,122,000 (stopped) | 746,000 |
| 0.1060 | m1 i0 | 0.395 | 0.856 | 0.946 | | | 0.953 at 1,122,000 (stopped) | 1,102,000 |
| 0.1111 | 4 networks (long runs) | 0.923–0.981 | | | | | 0.964–0.991 at 289,500 (stopped) | 210,500–269,500 |

38. **At p = 401 a network below the boundary stops at a partial accuracy too.** The four networks at 0.1009
    were at 0.22–0.39 and rising when the long runs ended. They end at 0.315, 0.379, 0.408 and 0.428. The last
    change of more than 0.001 in any of them is at step 1,490,500, and over the 830,000 steps after it the
    training loss agrees to four digits and the weight norm to 2 parts in a million. They got there in jumps:
    since step 600,000 each network spent 68–90% of the time not moving and the rest in short climbs, so "still
    rising" at one moment said little about how far it had to go. This answers what finding 12 left open as far
    as these runs can: one million steps was not the end state at p = 401, and at 2.3 million, after 830,000
    steps without a change, 0.1009 is short of 0.95. Networks that look settled can still jump (Varma et al.
    describe one that did after 10^7 epochs; see the novelty check below), so "ends short" means within 2.3
    million steps.
39. **The from-scratch boundary at p = 401 is between 0.1009 and 0.1060, near the top: about 0.106.** Both
    networks at 0.1060 pass 0.95, at steps 746,000 and 1,102,000 (0.1111 took 210,500–269,500), and the second
    ends at 0.953, just over the line. Interpolating the medians (0.394 at 0.1009, 0.965 at 0.1060) puts the 0.95
    boundary at 0.1059 and the 0.5 boundary at 0.1018. The 0.95 crossing sits almost on the tested fraction 0.1060
    itself, whose median is that of 2 networks, one ending at 0.953; so read 0.1059 as the top of the bracket
    rather than a measured point. It was "0.111 or lower" (finding 12; 0.1105 by the same interpolation) from the
    bracket 0.1009–0.1111; the bracket is now 0.1009–0.1060, 5% wide.
40. **At p = 197 the networks at 0.14 have stopped as well.** Continued from step 1,500,000 to 1,960,000, eight
    of the nine move by less than 0.005 and one is still climbing (0.739 to 0.782). The median stays at 0.727,
    so the boundary stays at 0.154.
41. **A fresh network's boundary is 2.1–2.2 / √p from p = 97 to 401.** fraction·√p is 2.52, 2.15, 2.16 and 2.12
    at p = 31, 97, 197 and 401 (the last was 2.21 "or lower"). The slope of ln fraction against ln p between
    neighbours is −0.64, −0.50 and −0.53, and −0.51 from p = 97 to 401. In pairs: about 2.1·p^1.5 (2,057 of
    9,409, 5,972 of 38,809 and 17,028 of 160,801).

**The cut experiment at p = 401.** Median test accuracy; "first two" are the networks of the first run, "new
four" the ones on training sets 2 to 5:

| fraction after the cut | first two: +100,000 | +200,000 | +570,000 | lowest–highest | new four: +100,000 | +200,000 | lowest–highest |
|---|---|---|---|---|---|---|---|
| 0.062 | 0.995 | 0.994 | 0.994 | 0.994–0.995 | 0.995 | 0.995 | 0.993–0.995 |
| 0.058 (added 2026-12-08) | 0.976 | 0.974 | – | 0.972–0.975 | 0.979 | 0.976 | 0.972–0.980 |
| 0.054 | 0.927 | 0.921 | 0.918 | 0.912–0.924 | 0.925 | 0.919 | 0.914–0.930 |
| 0.047 | 0.678 | 0.663 | 0.657 | 0.639–0.674 | 0.671 | 0.655 | 0.639–0.673 |
| 0.040 | 0.318 | 0.301 | 0.293 | 0.291–0.295 | 0.307 | 0.290 | 0.276–0.308 |

| steps after the cut | keeping boundary, first two: 0.95 | 0.5 | new four: 0.95 | 0.5 | all six: 0.95 | 0.5 |
|---|---|---|---|---|---|---|
| +30,000 | 0.0540 | 0.0419 | 0.0540 | 0.0421 | 0.0540 | 0.0420 |
| +100,000 | 0.0567 | 0.0435 | 0.0569 | 0.0437 | 0.0569 | 0.0436 |
| +200,000 | 0.0572 | 0.0439 | 0.0573 | 0.0440 | 0.0573 | 0.0440 |
| +400,000 | 0.0573 | 0.0440 | | | | |
| +570,000 | 0.0574 | 0.0440 | | | | |

42. **Six networks agree on the keeping boundary, and it has stopped moving: 0.057.** At 200,000 steps after the
    cut the six networks' own boundaries run from 0.0564 to 0.0577 (standard deviation 0.0005, 1%), and the
    four new ones give 0.0573 against 0.0572 for the first two. From there to 570,000 steps the first two move
    to 0.0574; over their last 50,000 steps the copies at 0.054 to 0.040 lose 0.0001 to 0.0002 of test accuracy.
    The first run's value 100,000 steps after the cut, 0.0567, was 1% short of where it ends. About 9,200 of
    160,801 pairs. (The table above and this finding read the boundary between 0.054 and 0.062. With the fraction
    0.058 added, the same six networks give 0.0562 at 200,000 steps after the cut: finding 47.)
43. **With the p = 401 point firm, a power law near p^-0.76 fits the keeping boundary better than ln p / p, not
    yet decisively.** The slopes between neighbouring p are −0.80, −0.74 and −0.70, shallower each time, where ln
    p / p would get steeper. fraction·p / ln p is 3.60, 3.39, 3.52 and 3.83. A free power law, p^-0.76, misses the
    four values by 2.3% rms and ln p / p by 4.5%; p^-2/3 by 9%, p^-1/2 by 25%. The free power law has two fitted
    parameters (constant and exponent) and the others one (the constant), so on four points it has two degrees of
    freedom left against three, and a lower rms is expected of it; 2.3% against 4.5% is weak evidence by itself.
    The pattern of the slopes, shallower each time, is the stronger argument. The line through the first three p,
    3.5·ln p / p, gives 0.0523 at p = 401, and the measured value is 10% above it. The number of networks and the
    time after the cut no longer limit this (1% and under 0.2%). The interpolation does: the boundary is read
    between 0.054 (0.918) and 0.062 (0.994), 15% apart, and test accuracy bends over as it nears 1, so a straight
    line between the two can only put the crossing too high. Reading the nearer point (0.054) with the shape the
    curve has at p = 97, in place of a straight line, gives 0.0555. So the true value is probably between 0.0555
    and 0.0574, 6–10% above ln p / p: the power law is favoured and not yet settled, and one more fraction near
    0.058 would settle it. (Run on 2026-12-08: 0.0562, inside that range; finding 47.)
44. **The gap between the boundaries keeps widening, a little less than it seemed.** Keeping over finding at
    the 0.95 line is 0.88, 0.73, 0.61 and 0.54 at p = 31, 97, 197 and 401. The 0.51 reported before used a
    finding boundary that was 4% too high. (0.53 with the keeping value of finding 47.)

**Weight decay after a cut** (p = 97, width 512, 8 networks per weight decay; median test accuracy at the end;
weight decay 1 is the first cut experiment):

| fraction after the cut | weight decay 0.3 (+700,000 steps) | 1 (+1,000,000) | 2 (+400,000) | 3 (+250,000) |
|---|---|---|---|---|
| test accuracy before the cut | 1.000 | 1.000 | 1.000 | 0.84–0.91 |
| 0.1866 | 0.998 | 0.997 | 0.985 | 0.657 |
| 0.1740 | 0.991 | 0.987 | 0.962 | 0.571 |
| 0.1600 | 0.960 | 0.952 | 0.899 | 0.443 |
| 0.1400 | 0.805 | 0.805 | 0.725 | 0.277 |
| 0.1200 | 0.441 | 0.486 | 0.421 | 0.132 |
| 0.1000 | 0.087 | 0.130 | 0.133 | 0.039 |
| keeping boundary, 0.95 | 0.1587 | 0.1597 | 0.1713 | – |
| keeping boundary, 0.5 | 0.1232 | 0.1209 | 0.1252 | 0.166 |

45. **Lower weight decay does not change how little data a grokked network can be kept on.** At weight decay
    0.3 the keeping boundary is 0.1587 against 0.1597 at weight decay 1 (0.6% apart; the 0.5 line 2% apart, the
    other way), with the copies of each fraction as close together as before (0.952–0.964 at 0.16). From
    scratch, the same change of weight decay moved the boundary by about 10%, from 0.2187 to 0.198 (finding
    29). So weight decay 0.3 helps a fresh network reach the general solution on less data and leaves the amount
    of data the solution survives on where it was. That agrees with Varma et al., who predicted and measured,
    through ungrokking only, a threshold that does not depend on weight decay. At weight decay 0.3 the copies
    take about three times as long to settle (300,000 steps against 100,000).
46. **Above weight decay 1 both boundaries rise.** At weight decay 2 every network groks before the cut (1.000
    from step 50,000) and the keeping boundary is 0.1713, 7% higher (the 0.5 line 4% higher). At weight decay 3
    the networks do not all grok on 0.2955 of the pairs to begin with: trained from scratch for 600,000 steps
    they stop between 0.892 and 0.976 (median 0.953, no change after step 400,000), so the from-scratch boundary
    at weight decay 3 is near 0.2955, against 0.219 at weight decay 1. Their copies were cut at step 50,000,
    while at 0.84–0.91, and end far lower (0.66 at 0.1866, where weight decay 1 holds 0.997). That arm is
    therefore not a test of keeping a grokked network. An interpretation, not tested here: AdamW caps every
    weight at 1 / weight decay (follow-up 2, finding 24), and at 2 and 3 the cap is tight enough to cost the
    general solution itself some accuracy.

**Novelty check** (2026-11-30; three searches that read the sources, with the main citations fetched twice;
figures were not read, only text and captions).

| finding | already published? | cite |
|---|---|---|
| The fixed-point condition of AdamW with eps kept, the penalty R and the objective J (follow-up 2) | Yes, 18 days before it was written down here | [Su, Chen & Liu 2026](https://arxiv.org/abs/2611.11526), Theorem 3.1; [Barron et al. 2026](https://arxiv.org/abs/2610.31642), Eq. 10; [Chen et al. 2023](https://arxiv.org/abs/2310.05898), appendix |
| Stuck networks meet the condition to 0.03%; the cut network is a second fixed point with lower J; J ranks end states (16, 17, 28) | Not found | – |
| The learning rate does not move a stuck network (19) | The theory is; the test on a stuck network was not found | Su et al.; Barron et al. |
| Lower weight decay unsticks, the cap matters and not the strength, the fresh boundary is lower at 0.3 (20, 24, 29) | Not found; published statements say more weight decay helps or does not matter | [Varma et al. 2023](https://arxiv.org/abs/2309.02390); [Doshi et al. 2023](https://arxiv.org/abs/2310.13061) |
| Below the boundary a fresh network stops at a partial accuracy for good (1, 38) | Partly: "semi-grokking" is in Varma et al., as rare and probably transient | Varma et al., Sec. 5.3 and App. A.1 |
| A grokked network keeps generalizing on less data than a fresh one needs, with a lower training loss (8, 9) | Partly: Varma et al.'s appendix has both, at p = 113, not as two boundaries | Varma et al., App. A.2 and A.4 |
| The fresh boundary falls like p^-1/2 (13, 41) | Partly: a blog post says the data needed "grows like p^3/2" (transformer, 40,000 epochs, p ≤ 113) | [Steinberg 2026](https://jasteinberg.github.io/blog/2026/grokking-phase-diagram/) |
| The keeping boundary's scaling, and the gap widening with p (13, 14, 43, 44) | Not found: no ungrokking threshold measured at more than one p | [Tian 2025](https://arxiv.org/abs/2509.21519), Theorem 4, has n ≳ M log M "to maintain local optima" as theory |
| The delay law's f_c is about 12% below the long-run boundary (3) | Not found | – |
| Near the boundary a run's outcome is frozen and mostly set by the training set (5) | Not found | – |

- *Credit.* The derivation in follow-up 2 is Su et al.'s theorem (a note is added there, with their caveat that
  AdamW does not simply run downhill on J). Findings 8 and 9 repeat, at four p and with both end states shown
  stable, what Varma et al. report in an appendix: ungrokking reaches test accuracy 0.7 at "less than half" the
  data a semi-grokking run needed, and the network started from the general solution ends with a lower training
  loss. They read it as a sign that their single threshold is "an oversimplified concept" and guess that longer
  training would turn many partial runs into full grokking.
- *"Never" means within 1–3 million steps.* Varma et al. describe a run that sat at 0.55 for 10^7 epochs and
  then grokked (a transformer at p = 113). Finding 38 shows why caution is due here as well: networks that
  look settled can still jump.
- *p^-1/2 is not a general law.* Mohamadi et al.'s Fig. 1 (normalized gradient descent, quadratic activation,
  100,000 steps) shows accuracy at 2·p^1.5 pairs falling to zero by p = 433, and Tian's from-scratch figure
  (Adam, weight decay 2e-4, quadratic activation) follows 2.75·ln p / p, which is below both boundaries here at
  p = 97. So the scaling of the from-scratch boundary belongs to this setup (ReLU, cross-entropy, AdamW with
  weight decay 1). The two boundaries may be why Tian's ln p / p and Steinberg's p^-0.58 disagree.
- *A possible home for p^1.5.* Completing an order-3 tensor of side n takes about n^1.5 entries for known
  efficient algorithms and about n in principle (Barak & Moitra). No paper found draws that link to modular
  addition.

What this changes.

- *The fourth p now carries the same weight as the others.* Both boundaries at p = 401 rest on end states: from
  scratch, a fraction that stops short and one that groks, 5% apart; after a cut, six networks, no drift left.
- *The two scalings stand.* From scratch 2.1–2.2 / √p from p = 97 up. After a cut a steeper power law near
  p^-0.76, with ln p / p now less likely.
- *The two boundaries respond differently to weight decay.* Between 0.3 and 1 the from-scratch boundary moves
  by 10% and the keeping boundary by under 1%. That fits the reading in follow-up 2: the keeping boundary is
  about the solution and the data, the from-scratch boundary about where this optimizer comes to rest.
- *What is new and what is not* is in the table above. The clearly new parts are the keeping boundary's scaling
  and the widening gap, the measurements on stuck networks, and the weight-decay dependence of the from-scratch
  boundary.

Limits. The fraction 0.1060 has 2 networks, and one of them ended at 0.953, so the from-scratch boundary at
p = 401 is close to 0.106 and could be slightly above it for other training sets. The continued networks
restarted Adam's moments. At p = 401 the keeping boundary is interpolated between fractions 15% apart (finding
43). The four new cut networks ran 200,000 steps after the cut and were still losing about 0.002 per 50,000
steps at 0.054; the first two say that moves the boundary by 0.0002. The weight-decay experiment is one p and
one width, the cut times differ between weight decays, and the weight decay 3 arm cut networks that had not
grokked. The scaling statements still rest on four p under two width rules. The novelty check read text and
captions, not figures, and did not search citation lists; a paper that reports the same effect under other
words could have been missed.

Runs. 30 Nov, MIT cluster, L40S GPUs, 24.8 GPU-hours by the scheduler's records: 12.6 for the from-scratch runs
at p = 401, 8.7 for the cut experiment at p = 401, 2.6 for the weight-decay experiment and 0.9 for p = 197.
Four jobs were preempted once and continued from their checkpoints. The continued batches ended at their jobs'
time limits, so they have checkpoints on the cluster (`~/grok/runs/long401c`, `shrink401`, `long197c`) and no
final-weight files. Summary: `runs/orcd_step5/followup4/SUMMARY_followup4.md`, one line per network in
`followup4_runs.json`, figure `followup4.png`.

**Addendum (2026-12-08): the cut fraction 0.058 at p = 401.** Finding 43 left the keeping boundary at p = 401
read across 0.054–0.062, the widest gap in the experiment. The six networks were cut to 0.058 as well, with
`shrink_fork.py` and the same settings, and trained 200,000 steps after the cut. The four on training sets 2 to 5
started from their saved state at the cut. The first run had kept no state from the cut step, so the base networks
on training sets 0 and 1 were trained again from step 0 to the cut with the same seeds; before the cut their test
loss matches the first run's networks to float32 rounding (the first run's own copies of one network differ from
each other by as much). Test accuracy 200,000 steps after the cut:

| network | at 0.062 | at 0.058 | at 0.054 | keeping boundary, 0.95 |
|---|---|---|---|---|
| m0 i0 | 0.994 | 0.975 | 0.926 | 0.0559 |
| m1 i0 | 0.995 | 0.972 | 0.915 | 0.0565 |
| m2 i0 | 0.995 | 0.980 | 0.930 | 0.0556 |
| m3 i0 | 0.995 | 0.977 | 0.922 | 0.0560 |
| m4 i0 | 0.993 | 0.972 | 0.914 | 0.0565 |
| m5 i0 | 0.995 | 0.976 | 0.915 | 0.0563 |
| median | 0.995 | 0.975 | 0.919 | **0.0562** (all six; 0.5 line 0.0440) |

47. **The keeping boundary at p = 401 is 0.056; its slope against p holds near −0.74 where ln p / p would
    steepen.** Read between
    0.054 and 0.058 (7% apart), the median crosses 0.95 at 0.0562 (each network 0.0556–0.0565, standard deviation
    0.0003), about 9,040 of 160,801 pairs. That is inside the range 0.0555–0.0574 finding 43 gave, near its low
    end, as its argument about the curve bending over predicted. The copies at 0.058 still lose 0.0008 of test
    accuracy per 50,000 steps at the end; the first two networks, run longer at the other fractions, moved their
    boundary by 0.0002 from 200,000 to 570,000 steps, so the end value is probably 0.0562–0.0565. Against p:
    the slopes between neighbouring p are −0.80, −0.74 and −0.73, where ln p / p has −0.75, −0.80 and −0.82, and
    p^-0.77 misses the four values by 1.8% rms against 3.8% for ln p / p (two fitted parameters against one, as in
    finding 43). The line 3.5·ln p / p through the first three p gives 0.0523 at p = 401; all six networks are
    below 0.95 at 0.054, so the boundary is above 0.054, at least 3% above that line however the curve is
    interpolated, and 7% at the measured value. ln p / p would now need the p = 197 value (0.0944, read across
    0.084–0.098 from 4 networks at 200,000 steps) to be several percent too high; a finer bracket there is the
    remaining check (done: finding 48). Keeping over finding at p = 401 is 0.53. Runs: 8 Dec, MIT cluster, 2 L40S jobs, 1.5
    GPU-hours.

**The finer bracket at p = 197** (2026-12-09). The keeping boundary at p = 197, 0.0944, had been read across
0.084–0.098 from 4 networks. The same 4 networks were cut to 0.094, 0.091 and 0.088 (base networks retrained to
the cut with the same seeds), and 4 new ones, on training sets 2 to 5, were cut to all five fractions from 0.098 to
0.084; all trained 200,000 steps after the cut, as before. Test accuracy 200,000 steps after the cut, 8 networks:

| fraction after the cut | 0.098 | 0.094 | 0.091 | 0.088 | 0.084 |
|---|---|---|---|---|---|
| median | 0.983 | 0.969 | 0.949 | 0.917 | 0.853 |
| lowest–highest | 0.979–0.989 | 0.962–0.977 | 0.939–0.955 | 0.911–0.923 | 0.844–0.868 |
| change over the last 50,000 steps | −0.0003 | −0.0003 | −0.0006 | −0.0011 | −0.0018 |

48. **The keeping boundary at p = 197 is 0.0912, 3.4% below the old reading, and ln p / p still misses p = 401.**
    The median crosses 0.95 at 0.0912 (between 0.091 and 0.094); the 4 original networks and the 4 new ones give
    the same value (0.0912 and 0.0912), and each network's own crossing lies between 0.0905 and 0.0925 (standard
    deviation 0.0006). The 0.5 line stays at 0.0712. About 3,540 of 38,809 pairs. The old 0.0944 was too high for
    the reason finding 43 gave: a straight line across a wide bracket where accuracy bends over. With this value
    the slopes between neighbouring p are −0.80, −0.79 and −0.68, where ln p / p has −0.75, −0.80 and −0.82. The
    lower p = 197 value moves the ln p / p line through the first three p down too (3.46·ln p / p, 0.0517 at
    p = 401), so p = 401 is now 9% above it, not closer. From p = 197 to 401 the boundary falls by a factor 0.62
    where ln p / p falls by 0.56; a 10% gap that interpolation errors of 1–2% at either end do not close. A free
    power law (p^-0.77) misses the four values by 2.6% rms and ln p / p by 4.3%. So ln p / p is ruled out at the
    two largest p, but the slope is not constant either: it flattens from −0.80 to −0.68 between p = 197 and 401.
    Whether it keeps flattening needs a larger p. Keeping over finding at p = 197 is 0.59 (was 0.61), so the gap
    still widens with p: 0.88, 0.73, 0.59, 0.53. Runs: 9 Dec, MIT cluster, 2 L40S jobs, 1.2 GPU-hours.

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

### Step 6 results, part 3: step 5's networks, against p and width (2026-11-24)

`analyze_freq_p.py` on the final weights of all 221 step-5 batches (ReLU, AdamW, weight decay 1; first 4 runs
of each batch; `runs/orcd_step5/scaling/SUMMARY_freq_p.md`). A batch stopped 2,000 steps after its last run
grokked, so these are networks *just after grokking*; part 1 found that at p = 97 the use of frequencies keeps
evening out for the next 90,000 steps. The table covers the batches in which all four measured runs grokked,
as ranges over the train fractions of a sweep. "Above 10%" is the share of the (p − 1)/2 frequencies whose
amplitude α is more than a tenth of the strongest one's.

| p (frequencies) | width | neurons per frequency | K_eff, share of all | above 10% | weakest / strongest α | clean neurons, share of width |
|---|---|---|---|---|---|---|
| *width ∝ p* | | | | | | |
| 31 (15) | 164 | 10.9 | 0.95–0.99 | 1.00 | 0.40–0.71 | 0.93–0.98 |
| 43 (21) | 227 | 10.8 | 0.96–0.99 | 1.00 | 0.43–0.62 | 0.83–0.93 |
| 61 (30) | 322 | 10.7 | 0.95–0.99 | 1.00 | 0.35–0.58 | 0.69–0.85 |
| 97 (48) | 512 | 10.7 | 0.91–0.97 | 1.00 | 0.15–0.46 | 0.51–0.68 |
| 127 (63) | 670 | 10.6 | 0.88–0.95 | 0.99–1.00 | 0.10–0.26 | 0.42–0.60 |
| 197 (98) | 1,040 | 10.6 | 0.82–0.88 | 0.96–0.99 | 0.03–0.07 | 0.30–0.49 |
| 401 (200) | 2,117 | 10.6 | 0.61–0.72 | 0.73–0.88 | 0.01 | 0.14–0.31 |
| *fewer neurons per frequency* | | | | | | |
| 127 (63) | 512 | 8.1 | 0.87–0.92 | 0.98–1.00 | 0.03–0.18 | 0.48–0.68 |
| 97 (48) | 256 | 5.3 | 0.84–0.92 | 0.98–1.00 | 0.04–0.20 | 0.71–0.86 |
| 197 (98) | 512 | 5.2 | 0.74–0.81 | 0.88–0.97 | 0.01–0.02 | 0.45–0.64 |
| 97 (48) | 128 | 2.7 | 0.66–0.73 | 0.83–0.91 | 0.00 | 0.91–0.98 |
| 401 (200) | 512 | 2.6 | 0.43–0.55 | 0.54–0.71 | 0.00 | 0.38–0.60 |
| *more* | | | | | | |
| 97 (48) | 1,024 | 21.3 | 0.95–0.98 | 1.00 | 0.31–0.49 | 0.38–0.56 |
| 97 (48) | 2,048 | 42.7 | 0.97–0.98 | 1.00 | 0.44–0.57 | 0.31–0.46 |
| 31 (15) | 512 | 34.1 | 1.00 | 1.00 | 0.82–0.87 | 0.76–0.86 |

6. **Just after grokking, the larger p is, the less evenly the network uses its frequencies, even when its
   width grows with p.** With 10.6–10.9 neurons per frequency at every p, the weakest frequency has 40–71% of
   the strongest one's amplitude at p = 31, 15–46% at p = 97, 3–7% at p = 197 and 1% at p = 401. Up to
   p = 127 every frequency is still above a tenth of the strongest; at p = 197, 96–99% are; at p = 401,
   73–88% (146–175 of 200).
7. **Fewer neurons per frequency lowers it further, but neurons per frequency is not the whole story.** At
   p = 401, 512 units leave 54–71% of the frequencies above a tenth of the strongest, against 73–88% for 2,117
   units; at p = 97, 128 units leave 83–91% and 256 units 98–100%. Yet p = 401 with 10.6 neurons per frequency
   uses a smaller share than p = 97 with 5.3. (An earlier version of this section, written from 4 of the 13
   fractions at p = 401, said a ReLU network uses every frequency given about 4 neurons for each. The
   complete data do not support that rule.)
8. **These networks generalize without all of their frequencies, and still use far more than log p.** Every
   batch in the table has median test accuracy 0.96–1.00. At p = 401 with 512 units and 34% of the pairs, test
   accuracy is 1.000 with 142 of 200 frequencies above a tenth of the strongest. The smallest count in any
   grokked p = 401 batch is 108 of 200; ln 401 is 6.
9. **In wide or large-p networks most neurons are not single-frequency neurons.** Clean neurons are 93–98%
   of the 164 units at p = 31, but 31–46% of 2,048 units at p = 97 and 14–31% of 2,117 units at p = 401, with
   no dead neurons in any of them; the median neuron at p = 401 (2,117 units) has 4–12% of its input-weight power on
   its top frequency. The share of logit variance on the ideal diagonal terms is also low just after grokking
   (0.11–0.25 at p = 401, 0.55–0.80 at p = 31 for width ∝ p).

Findings 6–8 describe networks 2,000 steps after grokking. Whether the large-p networks even out with more
training, as p = 97 did in part 1, is what part 4 tests.

### Step 6 results, part 4: frequency use over time at large p (2026-11-24)

`scaling.py --patience 0 --snaps ...`, `analyze_freq_time.py`; `runs/orcd_step6/freqtime/SUMMARY_freq_time.md`.
Three of part 3's networks, trained on to step 150,000 instead of stopping 2,000 steps after grokking (2 masks
x 2 inits each, with step 5's seeds, so the first saved step repeats part 3's measurement: it does). Medians
over the four runs; all four have test accuracy 1.000 from the second saved step on.

| network | step | K_eff, share of all | above 10% | weakest / strongest α | frequencies with a clean neuron | clean neurons, share of width |
|---|---|---|---|---|---|---|
| p = 197, 1,040 units, fraction 0.239 (grokked at 10,300) | 12,500 | 0.82 | 0.97 | 0.04 | 0.98 | 0.31 |
| | 25,000 | 0.92 | 1.00 | 0.16 | 1.00 | 0.55 |
| | 50,000 | 0.97 | 1.00 | 0.35 | 1.00 | 0.72 |
| | 150,000 | 0.98 | 1.00 | 0.50 | 1.00 | 0.84 |
| p = 401, 2,117 units, fraction 0.163 (grokked at 16,000) | 18,000 | 0.62 | 0.74 | 0.01 | 0.80 | 0.15 |
| | 36,000 | 0.78 | 0.95 | 0.00 | 0.97 | 0.31 |
| | 75,000 | 0.88 | 0.98 | 0.00 | 0.99 | 0.42 |
| | 150,000 | 0.91 | 0.99 | 0.09 | 1.00 | 0.46 |
| p = 401, 512 units, fraction 0.214 (grokked at 16,800) | 19,000 | 0.43 | 0.56 | 0.00 | 0.58 | 0.39 |
| | 38,000 | 0.53 | 0.69 | 0.00 | 0.71 | 0.69 |
| | 75,000 | 0.59 | 0.75 | 0.00 | 0.76 | 0.80 |
| | 150,000 | 0.63 | 0.79 | 0.00 | 0.79 | 0.86 |

10. **With width ∝ p, the unevenness of part 3 is a matter of time.** At p = 197 the weakest frequency rises
    from 4% to 50% of the strongest between step 12,500 and 150,000, the same evening-out part 1 saw at p = 97.
    At p = 401 the share of frequencies above a tenth of the strongest goes from 74% to 95% within 18,000
    steps and to 99% by step 150,000, when every one of the 200 has a clean neuron. It takes roughly 50,000 to
    100,000 steps after grokking, and at p = 401 it is still going at 150,000 (K_eff at 91% of its maximum).
11. **The 512-unit network at p = 401 stops short for lack of neurons.** It goes from 56% to 79% of the
    frequencies and is levelling off (+13, +6, +4 points per doubling of the step count), while its clean
    neurons reach 86% of the width: about 440 clean neurons on 158 frequencies, 2.8 each. It still classifies
    every unseen pair correctly with four fifths of the frequencies.
12. **A wide network leaves most of its neurons mixed.** At step 150,000 the median neuron of the 2,117-unit
    network has 7% of its input-weight power on its top frequency and 46% of the neurons are clean; in the
    512-unit network the median neuron has 91% and nearly every neuron is clean.

So the answer to step 6 for this architecture: under weight decay a ReLU network ends up using every
frequency it has neurons for, at every p from 31 to 401. Just after grokking it uses fewer, and the larger p
is, the longer the rest take.

## Conventions

- "Grokked" = test accuracy ≥ 0.95 at some logged step. A run that has not grokked by the step budget is
  right-censored, not "never groks".
- Time is in optimizer steps (full batch, so steps = epochs).
- Every run records device, torch version, thread count, TF32 setting and the sha256 of the source files.
