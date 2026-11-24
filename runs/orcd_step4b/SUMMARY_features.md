# Step 4 follow-up, part C: richer early features for the scrambled part

404 copies in 4 cells (sd of ln t95 within cell 0.0308); 256 grid runs (sd 0.0510). Snapshot steps 500, 1,000, 2,000, 3,000. Definitions and the rule for "beats the baseline" are at the top of analyze_step4c.py.

## Check: the published baseline rows

| protocol | step 500 | step 1,000 | step 2,000 | step 3,000 | published (README, step 4 follow-up) |
|---|---|---|---|---|---|
| across runs | 0.334 | 0.371 | 0.511 | 0.592 | 0.33 / 0.37 / 0.51 / 0.59 |
| grid model | 0.076 | 0.175 | 0.220 | 0.290 | 0.08 / 0.18 / 0.22 / 0.29 |
| refit | 0.050 | 0.147 | 0.197 | 0.264 | 0.05 / 0.15 / 0.20 / 0.26 |

Reproduced to the two published decimals.

## Ceiling from rounding noise

Within-cell sd of ln t95 over the 404 copies: 0.0308. A one-float-step nudge moves ln t95 by rms n; the share of the within-cell variance left explainable is 1 − n² / (2 × within-cell variance).

| nudge at step | nudged copies | rms n | explainable share |
|---|---|---|---|
| 0 (same batches as the copies) | 80 | 0.0171 | 0.85 |
| 0 (late batches) | 12 | 0.0204 | 0.78 |
| 100 (late batches) | 12 | 0.0118 | 0.93 |
| 300 (late batches) | 12 | 0.0088 | 0.96 |
| 1,000 (late batches) | 12 | 0.0079 | 0.97 |
| 3,000 (late batches) | 12 | 0.0031 | 0.99 |
| 10,000 (late batches) | 12 | 0.0016 | 1.00 |

A predictor reading the weights at step s is limited by nudges made at step s, not at step 0: by then the weights already show most of what an earlier nudge did. With 12 nudges per step, n is known to about ±20%.

## Between one-pair neighbours, model fit on the grid runs

R² of the copies' ln t95, centered within cell. In brackets: the difference from the baseline with its 95% interval (paired bootstrap over copies). ✓ marks a set that beats the baseline by the rule (higher in all four cells and interval above zero).

| feature set | features | step 500 | step 1,000 | step 2,000 | step 3,000 |
|---|---|---|---|---|---|
| base (step 4's per-neuron features) | 34 | **0.076** | **0.175** | **0.220** | **0.290** |
| A  per-frequency progress | 29–32 | 0.003 (-0.074, -0.130 to -0.019) | 0.002 (-0.173, -0.248 to -0.102) | 0.016 (-0.204, -0.289 to -0.125) | 0.068 (-0.222, -0.317 to -0.135) |
| base + A | 63–66 | 0.074 (-0.002, -0.026 to +0.021) | 0.168 (-0.007, -0.028 to +0.014) | 0.198 (-0.022, -0.059 to +0.013) | 0.289 (-0.001, -0.031 to +0.029) |
| B  function spectrum | 10 | 0.029 (-0.047, -0.093 to +0.001) | 0.040 (-0.136, -0.190 to -0.075) | 0.046 (-0.173, -0.244 to -0.100) | 0.000 (-0.290, -0.365 to -0.214) |
| base + B | 44 | 0.078 (+0.001, -0.003 to +0.006) | 0.177 (+0.001, -0.003 to +0.006) | 0.227 (+0.007, -0.004 to +0.020) | 0.288 (-0.002, -0.007 to +0.003) |
| D  phase alignment | 10 | -0.034 (-0.110, -0.172 to -0.048) | 0.016 (-0.159, -0.234 to -0.085) | -0.006 (-0.225, -0.319 to -0.138) | 0.074 (-0.216, -0.317 to -0.121) |
| base + D | 44 | 0.074 (-0.002, -0.011 to +0.008) | 0.170 (-0.005, -0.016 to +0.006) | 0.220 (+0.001, -0.019 to +0.019) | 0.287 (-0.003, -0.024 to +0.017) |
| C1 base and its growth | 68 | 0.069 (-0.007, -0.015 to +0.001) | 0.166 (-0.010, -0.033 to +0.012) | 0.168 (-0.051, -0.081 to -0.020) | 0.242 (-0.048, -0.081 to -0.017) |
| C2 A and its growth | 58–64 | 0.015 (-0.062, -0.109 to -0.008) | -0.042 (-0.217, -0.298 to -0.136) | -0.170 (-0.389, -0.515 to -0.276) | 0.094 (-0.197, -0.283 to -0.108) |
| C3 base at every snapshot so far | 34–136 | 0.076 (+0.000, +0.000 to +0.000) | 0.170 (-0.005, -0.024 to +0.013) | 0.225 (+0.006, -0.012 to +0.025) | 0.241 (-0.049, -0.088 to -0.012) |
| C4 base + A at every snapshot so far | 63–258 | 0.074 (-0.002, -0.026 to +0.020) | 0.151 (-0.025, -0.051 to +0.002) | 0.192 (-0.027, -0.067 to +0.012) | 0.242 (-0.048, -0.092 to -0.004) |
| E  base + A + B + D | 83–86 | 0.071 (-0.005, -0.028 to +0.017) | 0.157 (-0.019, -0.040 to +0.004) | 0.221 (+0.002, -0.027 to +0.032) | 0.289 (-0.002, -0.034 to +0.031) |
| E+ E with the growth of base and A | 146–152 | 0.073 (-0.003, -0.024 to +0.020) | 0.151 (-0.024, -0.051 to -0.001) | 0.113 (-0.107, -0.161 to -0.060) | 0.240 (-0.051, -0.095 to -0.007) |

The same numbers cell by cell (cells 0 / 1 / 2 / 3), to show the scatter:

| feature set | step 500 | step 1,000 | step 2,000 | step 3,000 |
|---|---|---|---|---|
| base (step 4's per-neuron features) | 0.08 / 0.08 / 0.14 / 0.01 | 0.12 / 0.06 / 0.26 / 0.25 | 0.16 / 0.16 / 0.30 / 0.26 | 0.20 / 0.36 / 0.35 / 0.26 |
| A  per-frequency progress | -0.08 / 0.03 / 0.08 / -0.01 | 0.04 / -0.01 / 0.05 / -0.09 | 0.10 / -0.09 / 0.03 / 0.01 | 0.12 / -0.00 / 0.24 / -0.11 |
| base + A | 0.06 / 0.09 / 0.14 / 0.00 | 0.10 / 0.08 / 0.27 / 0.22 | 0.19 / 0.04 / 0.33 / 0.22 | 0.23 / 0.30 / 0.39 / 0.24 |
| B  function spectrum | 0.01 / 0.06 / 0.02 / 0.02 | 0.06 / 0.03 / 0.08 / -0.01 | 0.10 / 0.05 / 0.09 / -0.06 | 0.04 / -0.03 / 0.11 / -0.13 |
| base + B | 0.07 / 0.09 / 0.14 / 0.01 | 0.12 / 0.07 / 0.28 / 0.24 | 0.17 / 0.18 / 0.30 / 0.27 | 0.19 / 0.36 / 0.36 / 0.25 |
| D  phase alignment | -0.09 / 0.01 / 0.01 / -0.07 | 0.07 / 0.03 / -0.04 / -0.00 | 0.08 / 0.09 / -0.15 / -0.04 | 0.15 / 0.16 / 0.03 / -0.05 |
| base + D | 0.06 / 0.09 / 0.13 / 0.01 | 0.14 / 0.07 / 0.24 / 0.23 | 0.18 / 0.20 / 0.25 / 0.26 | 0.20 / 0.40 / 0.31 / 0.24 |
| C1 base and its growth | 0.07 / 0.08 / 0.14 / -0.02 | 0.10 / 0.02 / 0.28 / 0.25 | 0.13 / 0.13 / 0.25 / 0.15 | 0.15 / 0.40 / 0.22 / 0.21 |
| C2 A and its growth | -0.05 / 0.04 / 0.08 / -0.01 | 0.02 / -0.02 / -0.00 / -0.17 | -0.03 / -0.34 / -0.15 / -0.17 | 0.14 / 0.04 / 0.23 / -0.06 |
| C3 base at every snapshot so far | 0.08 / 0.08 / 0.14 / 0.01 | 0.13 / 0.06 / 0.27 / 0.21 | 0.18 / 0.15 / 0.32 / 0.25 | 0.18 / 0.31 / 0.32 / 0.15 |
| C4 base + A at every snapshot so far | 0.06 / 0.09 / 0.14 / 0.00 | 0.11 / 0.10 / 0.24 / 0.15 | 0.21 / 0.10 / 0.28 / 0.18 | 0.22 / 0.22 / 0.36 / 0.16 |
| E  base + A + B + D | 0.05 / 0.10 / 0.12 / 0.01 | 0.13 / 0.09 / 0.23 / 0.19 | 0.21 / 0.13 / 0.29 / 0.24 | 0.23 / 0.32 / 0.37 / 0.22 |
| E+ E with the growth of base and A | 0.05 / 0.10 / 0.13 / 0.01 | 0.10 / 0.08 / 0.24 / 0.18 | 0.14 / 0.01 / 0.21 / 0.08 | 0.12 / 0.37 / 0.28 / 0.19 |

## Between one-pair neighbours, model refit on neighbour differences (one cell held out)

R² over the four held-out cells together. In brackets: the difference from the baseline with its 95% interval (paired bootstrap over copies). ✓ marks a set that beats the baseline by the rule (higher in all four cells and interval above zero).

| feature set | features | step 500 | step 1,000 | step 2,000 | step 3,000 |
|---|---|---|---|---|---|
| base (step 4's per-neuron features) | 34 | **0.050** | **0.147** | **0.197** | **0.264** |
| A  per-frequency progress | 29–32 | 0.004 (-0.046, -0.074 to -0.018) | 0.032 (-0.116, -0.172 to -0.060) | 0.033 (-0.164, -0.229 to -0.098) | 0.033 (-0.232, -0.292 to -0.165) |
| base + A | 63–66 | 0.045 (-0.005, -0.023 to +0.013) | 0.133 (-0.015, -0.040 to +0.011) | 0.173 (-0.025, -0.051 to +0.001) | 0.220 (-0.044, -0.072 to -0.018) |
| B  function spectrum | 10 | 0.055 (+0.005, -0.039 to +0.047) | 0.011 (-0.137, -0.193 to -0.076) | 0.042 (-0.155, -0.215 to -0.090) | 0.005 (-0.260, -0.322 to -0.189) |
| base + B | 44 | 0.059 (+0.009, -0.009 to +0.026) | 0.144 (-0.003, -0.015 to +0.009) | 0.190 (-0.008, -0.016 to +0.000) | 0.256 (-0.008, -0.014 to -0.002) |
| D  phase alignment | 10 | 0.012 (-0.038, -0.082 to +0.005) | 0.064 (-0.083, -0.137 to -0.030) | 0.073 (-0.125, -0.188 to -0.062) | 0.112 (-0.152, -0.221 to -0.085) |
| base + D | 44 | 0.055 (+0.005, -0.006 to +0.015) | 0.135 (-0.013, -0.025 to +0.001) | 0.186 (-0.012, -0.023 to -0.001) | 0.257 (-0.008, -0.021 to +0.005) |
| C1 base and its growth | 68 | 0.051 (+0.001, -0.009 to +0.010) | 0.113 (-0.035, -0.050 to -0.019) | 0.168 (-0.029, -0.044 to -0.013) | 0.232 (-0.032, -0.051 to -0.013) |
| C2 A and its growth | 58–64 | -0.004 (-0.055, -0.083 to -0.024) | 0.026 (-0.122, -0.180 to -0.066) | 0.026 (-0.172, -0.232 to -0.109) | 0.025 (-0.240, -0.303 to -0.175) |
| C3 base at every snapshot so far | 34–136 | 0.050 (+0.000, +0.000 to +0.000) | 0.111 (-0.036, -0.058 to -0.015) | 0.178 (-0.019, -0.041 to +0.004) | 0.224 (-0.041, -0.064 to -0.017) |
| C4 base + A at every snapshot so far | 63–258 | 0.045 (-0.005, -0.023 to +0.012) | 0.124 (-0.023, -0.056 to +0.013) | 0.168 (-0.030, -0.064 to +0.002) | 0.188 (-0.077, -0.110 to -0.041) |
| E  base + A + B + D | 83–86 | 0.052 (+0.002, -0.020 to +0.023) | 0.124 (-0.023, -0.051 to +0.005) | 0.176 (-0.021, -0.046 to +0.003) | 0.225 (-0.039, -0.066 to -0.010) |
| E+ E with the growth of base and A | 146–152 | 0.049 (-0.001, -0.016 to +0.014) | 0.116 (-0.032, -0.058 to -0.006) | 0.160 (-0.037, -0.063 to -0.010) | 0.205 (-0.059, -0.087 to -0.031) |

The same numbers cell by cell (cells 0 / 1 / 2 / 3), to show the scatter:

| feature set | step 500 | step 1,000 | step 2,000 | step 3,000 |
|---|---|---|---|---|
| base (step 4's per-neuron features) | 0.06 / 0.05 / 0.06 / 0.03 | 0.09 / 0.05 / 0.21 / 0.24 | 0.14 / 0.15 / 0.25 / 0.25 | 0.22 / 0.30 / 0.25 / 0.29 |
| A  per-frequency progress | -0.01 / 0.02 / 0.02 / -0.02 | 0.04 / 0.06 / 0.03 / -0.01 | 0.07 / 0.07 / -0.03 / 0.03 | 0.06 / 0.04 / 0.01 / 0.03 |
| base + A | 0.04 / 0.06 / 0.07 / 0.00 | 0.06 / 0.09 / 0.20 / 0.18 | 0.15 / 0.14 / 0.20 / 0.22 | 0.23 / 0.26 / 0.15 / 0.25 |
| B  function spectrum | 0.07 / 0.08 / 0.04 / 0.03 | 0.00 / 0.01 / 0.05 / -0.03 | 0.12 / 0.06 / 0.04 / -0.06 | 0.02 / 0.01 / 0.01 / -0.02 |
| base + B | 0.07 / 0.06 / 0.06 / 0.04 | 0.10 / 0.06 / 0.19 / 0.22 | 0.14 / 0.15 / 0.23 / 0.23 | 0.22 / 0.29 / 0.24 / 0.28 |
| D  phase alignment | -0.05 / 0.05 / 0.04 / 0.01 | 0.08 / 0.08 / 0.04 / 0.07 | 0.10 / 0.13 / -0.05 / 0.12 | 0.17 / 0.17 / 0.02 / 0.09 |
| base + D | 0.06 / 0.06 / 0.07 / 0.03 | 0.08 / 0.06 / 0.20 / 0.19 | 0.14 / 0.15 / 0.21 / 0.24 | 0.23 / 0.30 / 0.22 / 0.28 |
| C1 base and its growth | 0.06 / 0.05 / 0.06 / 0.03 | 0.08 / -0.00 / 0.17 / 0.20 | 0.14 / 0.12 / 0.21 / 0.20 | 0.22 / 0.26 / 0.19 / 0.26 |
| C2 A and its growth | -0.00 / 0.02 / 0.01 / -0.05 | 0.02 / 0.05 / 0.03 / 0.01 | 0.03 / 0.06 / -0.01 / 0.03 | 0.06 / 0.02 / 0.01 / 0.00 |
| C3 base at every snapshot so far | 0.06 / 0.05 / 0.06 / 0.03 | 0.11 / -0.01 / 0.17 / 0.18 | 0.14 / 0.10 / 0.23 / 0.24 | 0.19 / 0.18 / 0.24 / 0.28 |
| C4 base + A at every snapshot so far | 0.04 / 0.06 / 0.07 / 0.00 | 0.09 / 0.09 / 0.18 / 0.14 | 0.13 / 0.12 / 0.21 / 0.22 | 0.17 / 0.17 / 0.19 / 0.24 |
| E  base + A + B + D | 0.06 / 0.08 / 0.06 / 0.00 | 0.06 / 0.10 / 0.16 / 0.18 | 0.16 / 0.17 / 0.16 / 0.21 | 0.24 / 0.26 / 0.16 / 0.24 |
| E+ E with the growth of base and A | 0.05 / 0.07 / 0.06 / 0.01 | 0.07 / 0.07 / 0.15 / 0.18 | 0.14 / 0.16 / 0.15 / 0.20 | 0.23 / 0.24 / 0.14 / 0.22 |

## Across unrelated runs (reference)

Out-of-fold R² over the 256 grid runs (Spearman in brackets).

| feature set | step 500 | step 1,000 | step 2,000 | step 3,000 |
|---|---|---|---|---|
| base (step 4's per-neuron features) | 0.33 (+0.56) | 0.37 (+0.60) | 0.51 (+0.70) | 0.59 (+0.76) |
| A  per-frequency progress | 0.13 (+0.38) | 0.20 (+0.44) | 0.42 (+0.62) | 0.43 (+0.63) |
| base + A | 0.31 (+0.55) | 0.35 (+0.58) | 0.53 (+0.73) | 0.58 (+0.75) |
| B  function spectrum | 0.18 (+0.38) | 0.20 (+0.44) | 0.21 (+0.44) | 0.28 (+0.51) |
| base + B | 0.33 (+0.56) | 0.37 (+0.60) | 0.50 (+0.69) | 0.58 (+0.75) |
| D  phase alignment | 0.21 (+0.41) | 0.28 (+0.51) | 0.40 (+0.59) | 0.49 (+0.68) |
| base + D | 0.34 (+0.56) | 0.37 (+0.60) | 0.51 (+0.70) | 0.60 (+0.76) |
| C1 base and its growth | 0.34 (+0.56) | 0.36 (+0.59) | 0.51 (+0.70) | 0.61 (+0.77) |
| C2 A and its growth | 0.14 (+0.38) | 0.20 (+0.43) | 0.39 (+0.60) | 0.45 (+0.65) |
| C3 base at every snapshot so far | 0.33 (+0.56) | 0.38 (+0.60) | 0.47 (+0.67) | 0.55 (+0.73) |
| C4 base + A at every snapshot so far | 0.31 (+0.55) | 0.35 (+0.58) | 0.47 (+0.69) | 0.54 (+0.73) |
| E  base + A + B + D | 0.32 (+0.55) | 0.34 (+0.57) | 0.52 (+0.71) | 0.58 (+0.75) |
| E+ E with the growth of base and A | 0.31 (+0.55) | 0.32 (+0.56) | 0.52 (+0.71) | 0.61 (+0.77) |

## Verdict by the rule

0 of 96 comparisons pass (higher than the baseline in all four cells, interval above zero).

No set passes under both protocols at three or more of the four steps, so none counts as beating the baseline.

## Single features

Spearman of each feature with ln t95, no fitting: between neighbours (feature and ln t95 centered within cell, 404 copies) and across the grid runs. The six features with the largest |Spearman| between neighbours at each step.

| step | feature | between neighbours | across runs |
|---|---|---|---|
| 500 | base: learned out top1 q50 | -0.20 | -0.39 |
| 500 | base: weights b IPR | -0.19 | -0.33 |
| 500 | D: share of neurons with a = b = out | -0.19 | -0.42 |
| 500 | base: weights out top1 q75 | -0.19 | -0.40 |
| 500 | D: share within 45° (of all neurons) | -0.19 | -0.42 |
| 500 | D: size share within 45° | -0.19 | -0.41 |
| 1,000 | D: share of neurons with a = b = out | -0.26 | -0.54 |
| 1,000 | D: share within 45° (of all neurons) | -0.26 | -0.54 |
| 1,000 | D: size share within 45° | -0.26 | -0.54 |
| 1,000 | base: learned b top1 q50 | -0.26 | -0.43 |
| 1,000 | base: learned out top1 q50 | -0.25 | -0.42 |
| 1,000 | base: weights out top1 q50 | -0.25 | -0.42 |
| 2,000 | base: learned b top1 q50 | -0.38 | -0.51 |
| 2,000 | base: weights b top1 q50 | -0.38 | -0.50 |
| 2,000 | base: weights out top1 q50 | -0.33 | -0.54 |
| 2,000 | base: learned out top1 q50 | -0.32 | -0.55 |
| 2,000 | D: size share within 45° | -0.32 | -0.58 |
| 2,000 | D: share within 45° (of all neurons) | -0.32 | -0.58 |
| 3,000 | base: learned a top1 q50 | -0.38 | -0.58 |
| 3,000 | base: weights a top1 q50 | -0.38 | -0.58 |
| 3,000 | base: learned out top1 q50 | -0.38 | -0.62 |
| 3,000 | base: weights out top1 q50 | -0.37 | -0.62 |
| 3,000 | base: learned out top1 q75 | -0.36 | -0.65 |
| 3,000 | base: weights out top1 q75 | -0.36 | -0.65 |

Largest |Spearman| between neighbours of any single feature in each family:

| family | step 500 | step 1,000 | step 2,000 | step 3,000 |
|---|---|---|---|---|
| base (34 features) | 0.20 | 0.26 | 0.38 | 0.38 |
| A (33 features) | 0.17 | 0.18 | 0.26 | 0.27 |
| B (12 features) | 0.17 | 0.16 | 0.14 | 0.13 |
| D (11 features) | 0.19 | 0.26 | 0.32 | 0.35 |

## Penalties

Of the 260 neighbour models (one grid model and four refits per set and step), 1 chose a penalty above the earlier grid's top (10^4) and 1 chose the top of the extended grid (10^6). The baseline with the extended grid: 0.076 / 0.050, 0.175 / 0.147, 0.220 / 0.197, 0.290 / 0.264 (grid model / refit at each step; compare the check above).

