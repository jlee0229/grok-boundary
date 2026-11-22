# Step 4 (a): predicting grokking time from early training

## Replay check

Blocks [0, 1, 2, 3]: largest difference between the replay and step 3 over 31 logged steps and 15 logged quantities: 0 (identical: the snapshots are step 3's trajectories).

256 runs, fraction 0.30. sd of ln t95 = 0.0510; median t95 = 14,263 steps.

## Single logged quantities (Spearman with ln t95, all runs)

| step | test_loss | train_loss | test_acc | train_acc | margin_med | l2_in | l2_out |
|---|---|---|---|---|---|---|---|
| 0 | +0.10 | -0.05 | -0.09 | +0.03 | -0.00 | -0.05 | -0.15 |
| 500 | +0.30 | +0.04 | -0.07 | -0.07 | -0.03 | +0.06 | +0.09 |
| 1000 | +0.43 | +0.22 | -0.11 | -0.07 | -0.22 | +0.29 | +0.25 |
| 2000 | +0.46 | +0.39 | -0.17 | -0.07 | -0.38 | +0.38 | +0.37 |
| 3000 | +0.50 | +0.49 | -0.20 | -0.07 | -0.49 | +0.43 | +0.43 |

## Per-neuron Fourier concentration of the weights (Spearman with ln t95, all runs)

| step | median top-1 share (a) | a top1 q25 | a top1 q50 | a top1 q75 | a top1 q90 | a IPR | b top1 q25 | b top1 q50 | b top1 q75 | b top1 q90 | b IPR | out top1 q25 | out top1 q50 | out top1 q75 | out top1 q90 | out IPR | top freq a = b | top freq a = out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.089 | -0.14 | -0.11 | -0.09 | -0.06 | -0.05 | +0.03 | -0.01 | -0.01 | -0.00 | -0.07 | -0.14 | -0.12 | -0.09 | +0.04 | -0.03 | -0.06 | +0.05 |
| 500 | 0.102 | -0.25 | -0.41 | -0.42 | -0.37 | -0.39 | -0.24 | -0.26 | -0.30 | -0.30 | -0.33 | -0.22 | -0.40 | -0.40 | -0.36 | -0.39 | -0.40 | -0.33 |
| 1000 | 0.110 | -0.33 | -0.45 | -0.52 | -0.39 | -0.39 | -0.24 | -0.41 | -0.43 | -0.41 | -0.37 | -0.30 | -0.42 | -0.57 | -0.45 | -0.40 | -0.47 | -0.45 |
| 2000 | 0.122 | -0.38 | -0.54 | -0.63 | -0.43 | -0.43 | -0.35 | -0.50 | -0.56 | -0.49 | -0.41 | -0.37 | -0.54 | -0.61 | -0.50 | -0.43 | -0.50 | -0.51 |
| 3000 | 0.131 | -0.38 | -0.58 | -0.64 | -0.45 | -0.50 | -0.36 | -0.62 | -0.63 | -0.49 | -0.50 | -0.42 | -0.62 | -0.65 | -0.51 | -0.51 | -0.49 | -0.55 |

## Predicting ln t95 for held-out masks and inits (ridge, 4 x 4 crossed folds)

R² of the out-of-fold predictions (Spearman in brackets). 0 = no better than the mean.

| step | logged | fourier (summed) | fourier (per neuron) | logged + per neuron | ceiling (step 3) |
|---|---|---|---|---|---|
| 0 | -0.02 (-0.01) | -0.03 (-0.14) | -0.02 (-0.09) | -0.01 (-0.02) | ≈0.95 |
| 500 | 0.05 (+0.22) | -0.01 (-0.00) | 0.33 (+0.56) | 0.34 (+0.56) | ≈0.96 |
| 1000 | 0.13 (+0.35) | -0.01 (-0.02) | 0.37 (+0.60) | 0.38 (+0.60) | ≈0.99 |
| 2000 | 0.25 (+0.47) | -0.01 (+0.04) | 0.51 (+0.70) | 0.52 (+0.70) | ≈0.99 |
| 3000 | 0.33 (+0.55) | -0.00 (+0.06) | 0.59 (+0.76) | 0.60 (+0.76) | ≈0.99 |

## Diagnostic: is the final circuit already visible? (uses the end state)

Share of the learned part's power at step s that sits in the 6 frequencies carrying most of the run's final a-embedding power (6 of 48 frequencies = 0.125 if spread evenly), and its Spearman with ln t95.

| step | median share | Spearman with ln t95 |
|---|---|---|
| 500 | 0.129 | -0.04 |
| 1000 | 0.130 | -0.05 |
| 2000 | 0.131 | -0.05 |
| 3000 | 0.133 | -0.05 |

At the end, those 6 frequencies hold a median 0.16 of the a-embedding's power.
