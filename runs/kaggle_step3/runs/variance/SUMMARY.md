# Step 3: what sets the grokking time at train fraction 0.3

- forks0: 88 runs, cuda Tesla T4, 3556.3 s, last step 20800 (stopped early: all grokked)
- forks1: 88 runs, cuda Tesla T4, 3603.2 s, last step 21400 (stopped early: all grokked)
- forks2: 88 runs, cuda Tesla T4, 3765.3 s, last step 21600 (stopped early: all grokked)
- forks3: 88 runs, cuda Tesla T4, 3716.6 s, last step 21000 (stopped early: all grokked)
- grid0: 64 runs, cuda Tesla T4, 2882.1 s, last step 21000 (stopped early: all grokked)
- grid1: 64 runs, cuda Tesla T4, 2894.4 s, last step 21200 (stopped early: all grokked)
- grid2: 64 runs, cuda Tesla T4, 2583.4 s, last step 20700 (stopped early: all grokked)
- grid3: 64 runs, cuda Tesla T4, 1734.0 s, last step 21400 (stopped early: all grokked)
- hyper0: 64 runs, cuda Tesla T4, 3622.8 s, last step 29600 (stopped early: all grokked)
- hyper1: 64 runs, cuda Tesla T4, 1512.1 s, last step 24300 (stopped early: all grokked)
- Runs that did not reach test accuracy 0.95: 0 of 736

## Grid: 16 masks x 16 inits, weight decay 1

- median t95 14,263 steps; sd of ln t95 across runs 0.051 (so a typical run is ~5% faster or slower than the median)
- Variance of ln t95: mask 8% (p=0.000), init 3% (p=0.130), mask x init + noise 89%

## Same cell, different batch

- Forks identical to their base just before the perturbation: 320/320
- Grid run vs fork base (same cell): identical t95 in 32/32
- Step 3 grid vs step 2 (same cell; step 2 ran on cuda Tesla T4): identical t95 in 64/64; |Δ ln t95| median 0.0000, max 0.0000; Spearman 1.00

## Forks: how far must the init or the mask move before t95 forgets where it was?

rank kept = 1 - mean(d²) / (2 · 0.00260), d = ln t95(fork) − ln t95(base): 1 = unchanged, 0 = as different as two unrelated runs. Flips: outcome 'grokked by T_half = 14,263' differs from the base.

| perturbation | cells | median abs(d) | rank kept | Spearman(base, fork) | flips at T_half |
|---|---|---|---|---|---|
| one weight +1 float step, after 0 steps | 32 | 0.0123 | 0.95 | 0.93 | 6/32 |
| one weight +1 float step, after 100 steps | 32 | 0.0123 | 0.96 | 0.96 | 3/32 |
| one weight +1 float step, after 1,000 steps | 32 | 0.0054 | 0.99 | 0.99 | 1/32 |
| one weight +1 float step, after 10,000 steps | 32 | 0.0006 | 1.00 | 1.00 | 0/32 |
| all weights + noise, relative size 1e-06 | 32 | 0.0176 | 0.90 | 0.88 | 7/32 |
| all weights + noise, relative size 0.0001 | 32 | 0.0161 | 0.87 | 0.82 | 7/32 |
| all weights + noise, relative size 0.01 | 32 | 0.0268 | 0.48 | 0.45 | 13/32 |
| 1 train pair swapped with test pairs | 32 | 0.0266 | 0.71 | 0.67 | 9/32 |
| 16 train pairs swapped with test pairs | 32 | 0.0350 | 0.54 | 0.44 | 9/32 |
| 256 train pairs swapped with test pairs | 32 | 0.0432 | 0.09 | -0.10 | 16/32 |

## Ceiling for predictors that see only the mask and init

- Rounding-sized noise at step 0 has variance 1.42e-04 in ln t95, 5.5% of the variance between runs.
- So up to ~95% of the variance of ln t95 is a deterministic function of (mask, init) at this fraction. Flips of the 0/1 outcome at T_half from that noise: 6/32.

## Does a pair keep its rank at another weight decay?

| weight decay | runs grokked | median t95 | Spearman with weight decay 1 (same 64 cells) |
|---|---|---|---|
| 0.5 | 64/64 | 22,245 | 0.78 (64 cells) |
| 2 | 64/64 | 15,815 | 0.59 (64 cells) |

For 64 unrelated pairs, |Spearman| > 0.25 happens by chance about 5% of the time.

Figure: variance.png (left: grid of log10 t95; right: rank kept against perturbation size).
