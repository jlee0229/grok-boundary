# Step 4 follow-up

## Part B: how late does a removed pair still matter?

| cell | base run against step 4's base (largest difference in any logged quantity) | twin against base: accuracies, margins, weight norms | twin against base: logged losses | forks identical to base until their step | copies grokked | last step |
|---|---|---|---|---|---|---|
| late0 | 0 | 0 | 5.33e-15 | 114/114 | 116/116 | 20,700 |
| late1 | 0 | 0 | 3.55e-15 | 114/114 | 116/116 | 20,500 |
| late2 | 0 | 0 | 3.55e-15 | 114/114 | 116/116 | 21,500 |
| late3 | 0 | 0 | 3.55e-15 | 114/114 | 116/116 | 20,300 |

The twin is an unperturbed copy placed last in the batch. Its weights follow the base run's exactly (every logged quantity that depends only on the weights is identical at every step); the logged losses are float64 means over examples and can differ in their last bits between positions in the batch.

d = ln t95(copy) − ln t95(base). Between-run sd of ln t95 at this fraction: 0.0510. Median base t95 ≈ 14,263 steps.

| change made at step k | pair removed: n | mean d | sd of d within cell | as share of between-run variance | one-step nudge: n | rms d | removal sd / nudge rms |
|---|---|---|---|---|---|---|---|
| 0 | 64 | +0.0056 | 0.0317 | 0.39 | 12 | 0.0204 | 1.6 |
| 100 | 64 | +0.0008 | 0.0159 | 0.10 | 12 | 0.0118 | 1.3 |
| 300 | 64 | -0.0056 | 0.0112 | 0.05 | 12 | 0.0088 | 1.3 |
| 1,000 | 64 | -0.0021 | 0.0079 | 0.02 | 12 | 0.0079 | 1.0 |
| 3,000 | 64 | -0.0010 | 0.0041 | 0.01 | 12 | 0.0031 | 1.3 |
| 10,000 | 64 | -0.0006 | 0.0015 | 0.00 | 12 | 0.0016 | 0.9 |

Correlation, over the 64 (cell, pair) combinations, of a pair's effect when removed at step k (rows) and at step k' (columns), d centered within cell. For 64 unrelated values, |r| > 0.25 happens by chance about 5% of the time.

| k | 0 | 100 | 300 | 1,000 | 3,000 | 10,000 |
|---|---|---|---|---|---|---|
| 0 | +1.00 | +0.11 | +0.02 | +0.07 | -0.14 | +0.04 |
| 100 | +0.11 | +1.00 | +0.05 | +0.05 | +0.21 | -0.14 |
| 300 | +0.02 | +0.05 | +1.00 | +0.21 | -0.08 | +0.31 |
| 1,000 | +0.07 | +0.05 | +0.21 | +1.00 | +0.19 | +0.04 |
| 3,000 | -0.14 | +0.21 | -0.08 | +0.19 | +1.00 | -0.01 |
| 10,000 | +0.04 | -0.14 | +0.31 | +0.04 | -0.01 | +1.00 |

## Part A: does early training see the scrambled part?

Fresh runs of step 4's pair-removal batches (blocks [0, 1, 2, 3]): each copy's early weights and its t95 come from the same run.

404 copies in 4 cells; sd of ln t95 within cell 0.0308, across the 256 grid runs 0.0510.

R² (Spearman in brackets). "Across runs" repeats step 4 (out-of-fold over the grid). "Within cell" applies the model fit on the whole grid to the copies. "Refit" fits on the within-cell differences of all cells but one and tests on that one.

| snapshot step | features | across runs | within cell, grid model | within cell, refit |
|---|---|---|---|---|
| 500 | per-neuron Fourier | 0.33 (+0.56) | 0.08 (+0.28) | 0.05 (+0.24) |
| 500 | logged metrics (test loss, test accuracy, median margin, weight norms) | 0.06 (+0.24) | 0.01 (+0.09) | -0.00 (+0.02) |
| 1,000 | per-neuron Fourier | 0.37 (+0.60) | 0.18 (+0.43) | 0.15 (+0.41) |
| 1,000 | logged metrics (test loss, test accuracy, median margin, weight norms) | 0.15 (+0.36) | -0.01 (+0.13) | 0.01 (+0.11) |
| 2,000 | per-neuron Fourier | 0.51 (+0.70) | 0.22 (+0.46) | 0.20 (+0.45) |
| 2,000 | logged metrics (test loss, test accuracy, median margin, weight norms) | 0.25 (+0.47) | -0.01 (+0.15) | 0.00 (+0.08) |
| 3,000 | per-neuron Fourier | 0.59 (+0.76) | 0.29 (+0.53) | 0.26 (+0.51) |
| 3,000 | logged metrics (test loss, test accuracy, median margin, weight norms) | 0.31 (+0.54) | -0.00 (+0.16) | 0.02 (+0.14) |

How different are one-pair neighbours early on? Spread (sd) of two early quantities within a cell, as a share of their spread across the grid runs:

| snapshot step | ln test loss | 75th-percentile neuron periodicity (a) |
|---|---|---|
| 500 | 0.21 | 0.46 |
| 1,000 | 0.26 | 0.48 |
| 2,000 | 0.28 | 0.55 |
| 3,000 | 0.31 | 0.51 |

