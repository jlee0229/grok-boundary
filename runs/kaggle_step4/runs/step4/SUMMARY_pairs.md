# Step 4 (b): which training pairs move grokking time?

4 cells at fraction 0.30; between-run sd of ln t95 (step 3 grid) = 0.0510. Forks not identical to their base before the perturbation: 0.

| cell | mask | init | base t95 | all copies grokked | last step |
|---|---|---|---|---|---|
| pairs0 | 5 | 9 | 14,015 | True | 21,200 |
| pairs1 | 5 | 11 | 15,103 | True | 20,500 |
| pairs2 | 15 | 5 | 15,179 | True | 21,500 |
| pairs3 | 3 | 6 | 14,684 | True | 20,500 |

## 1. Size of the effect

| copies | n | rms d | mean d | keeps this much of a run's place |
|---|---|---|---|---|
| one-float-step nudge | 16 | 0.0150 | -0.0023 | 0.96 |
| one pair removed | 256 | 0.0479 | +0.0013 | 0.56 |
| two pairs removed | 64 | 0.0480 | -0.0054 | 0.56 |

Removing one pair shrinks the training set by 1/2,822; the delay law alone predicts mean d = +0.0017. Share of single removals that move t95 by more than the largest nudge in their cell: 0.69.

Within cell:

| cell | mean d, 1 pair removed | sd around it | mean d, 2 pairs removed | sd around it |
|---|---|---|---|---|
| pairs0 | +0.0594 | 0.0299 | +0.0556 | 0.0280 |
| pairs1 | -0.0407 | 0.0299 | -0.0392 | 0.0291 |
| pairs2 | +0.0039 | 0.0311 | -0.0153 | 0.0316 |
| pairs3 | -0.0175 | 0.0302 | -0.0228 | 0.0346 |

Pooled sd of single removals around their cell's mean: 0.0303. As a share of the between-run variance: 0.35. That share of a run's grokking time changes whenever one training pair changes; the other 0.65 is shared by the run's one-pair neighbours.

## 2. Is a pair's effect a property of the pair?

64 removals repeated with an extra one-float-step nudge (within cell): correlation of d with d' = 0.85 (Spearman 0.84); rms of (d - d')/sqrt 2 = 0.0124 against within-cell rms 0.0315. So about 85% of a removal's within-cell effect is fixed by the training set it leaves, not by rounding noise.

Cells pairs0 and pairs1 share mask 5 (inits 9 and 11), so the same 64 pairs were removed in both: correlation of d across the two inits = 0.16 (Spearman 0.10; chance level for 64 values: about ±0.25). Near 0 means a pair's effect depends on the init as much as on the pair.

## 3. Do two removals add up?

64 double removals, within cell (each d measured from the cell's mean single-removal shift): correlation of d(both) with d(first) + d(second) = 0.37, slope 0.27 (1 = additive, 0 = unrelated); rms of d(both) = 0.0326 vs rms of the sum = 0.0427 (additive effects would make these equal).

## 4. What predicts a pair's effect?

Spearman over 256 single removals (d centered within each cell). For 256 unrelated values, |Spearman| > 0.12 happens by chance about 5% of the time.

| feature | with d | with abs(d) |
|---|---|---|
| mirror_trained | +0.05 | +0.01 |
| n_same_answer | +0.06 | -0.01 |
| n_same_a | +0.06 | -0.03 |
| n_same_b | -0.00 | +0.01 |
| d|C(k)|^2 at key k | -0.13 | -0.05 |
| d|D(k)|^2 at key k | +0.01 | -0.02 |
| loss@0 | -0.06 | -0.10 |
| margin@0 | +0.06 | +0.10 |
| |grad|@0 | +0.04 | -0.04 |
| cos(grad, full)@0 | +0.05 | -0.02 |
| loss@250 | +0.06 | +0.00 |
| margin@250 | -0.06 | -0.00 |
| |grad|@250 | +0.09 | -0.01 |
| cos(grad, full)@250 | -0.04 | +0.06 |
| loss@500 | +0.07 | +0.03 |
| margin@500 | -0.07 | -0.03 |
| |grad|@500 | +0.08 | +0.01 |
| cos(grad, full)@500 | -0.02 | +0.10 |
| loss@1000 | +0.10 | +0.02 |
| margin@1000 | -0.10 | -0.02 |
| |grad|@1000 | +0.10 | +0.01 |
| cos(grad, full)@1000 | +0.03 | +0.08 |
| loss@2000 | +0.05 | +0.03 |
| margin@2000 | -0.05 | -0.03 |
| |grad|@2000 | +0.05 | +0.02 |
| cos(grad, full)@2000 | -0.04 | -0.01 |
| loss@4000 | +0.01 | +0.03 |
| margin@4000 | -0.01 | -0.03 |
| |grad|@4000 | +0.03 | +0.02 |
| cos(grad, full)@4000 | -0.05 | -0.02 |
| loss@8000 | -0.03 | +0.01 |
| margin@8000 | +0.03 | -0.01 |
| |grad|@8000 | -0.01 | +0.02 |
| cos(grad, full)@8000 | -0.08 | +0.03 |

Mirror (b, a) also trained on: rms d = 0.0299 (n=128); mirror held out: rms d = 0.0307 (n=128); mean d +0.0027 vs -0.0027.

## Largest single-removal effects

| cell | pair (a, b) | answer | d | mirror trained |
|---|---|---|---|---|
| pairs0 | (91, 78) | 72 | +0.1413 | False |
| pairs0 | (82, 79) | 64 | +0.1128 | False |
| pairs0 | (24, 1) | 25 | +0.1117 | True |
| pairs1 | (88, 60) | 51 | -0.1095 | False |
| pairs1 | (10, 7) | 17 | -0.1055 | True |
| pairs1 | (12, 66) | 78 | -0.1028 | False |
| pairs2 | (12, 21) | 33 | +0.0792 | True |
| pairs2 | (27, 88) | 18 | +0.0686 | False |
| pairs2 | (90, 6) | 96 | +0.0614 | False |
| pairs3 | (26, 6) | 32 | -0.0916 | True |
| pairs3 | (14, 16) | 30 | -0.0654 | False |
| pairs3 | (78, 59) | 40 | -0.0643 | False |
