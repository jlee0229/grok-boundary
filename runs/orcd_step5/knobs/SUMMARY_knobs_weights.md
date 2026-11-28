# Squared-error networks at the end of training

Squared error: |outputs - one-hot target|^2 summed over the outputs, averaged over the pairs (all-zero outputs score 1). Medians over the networks of a batch that ended grokked (test accuracy 0.95 or more) or stuck.

| p | train fraction | state | networks | training squared error | test squared error | test accuracy (lowest - highest) | sum of squared weights |
|---|---|---|---|---|---|---|---|
| 97 | 0.4785 | grokked | 16 | 0.0013 | 0.003 | 1.000 (1.000 - 1.000) | 4,111 |
| 97 | 0.2955 | grokked | 16 | 0.0011 | 0.005 | 1.000 (1.000 - 1.000) | 4,102 |
| 97 | 0.29 | grokked | 9 | 0.0011 | 0.005 | 1.000 (1.000 - 1.000) | 4,104 |
| 97 | 0.29 | stuck | 7 | 0.1421 | 1.899 | 0.086 (0.030 - 0.312) | 5,860 |
| 97 | 0.2776 | stuck | 16 | 0.1429 | 2.090 | 0.022 (0.013 - 0.060) | 5,904 |
| 97 | 0.2205 | stuck | 16 | 0.0695 | 2.396 | 0.006 (0.005 - 0.008) | 6,357 |
| 97 | 0.14 | stuck | 16 | 0.0031 | 2.074 | 0.003 (0.002 - 0.005) | 5,782 |

## Standing still or hovering? (3,000 more steps; read over steps 2,000-2,999)

One grokked and one stuck network per batch, where there is one. Sign changes: share of weights whose gradient has the opposite sign to the step before. Balance: correlation between m / sqrt(v) and -wd * w over the weights with |w| > 0.05.

| p | train fraction | mask | init | state | training loss: mean | lowest | highest | sign changes | median gradient size / eps | balance |
|---|---|---|---|---|---|---|---|---|---|---|
| 97 | 0.14 | 0 | 0 | stuck | 0.00316 | 0.00302 | 0.00336 | 0.78 | 948 | 0.96 |
| 97 | 0.2205 | 0 | 0 | stuck | 0.06980 | 0.06961 | 0.07005 | 0.73 | 1,728 | 0.96 |
| 97 | 0.2776 | 0 | 0 | stuck | 0.13814 | 0.13794 | 0.13836 | 0.72 | 1,582 | 0.96 |
| 97 | 0.29 | 0 | 0 | stuck | 0.12695 | 0.12677 | 0.12717 | 0.72 | 1,733 | 0.95 |
| 97 | 0.29 | 0 | 1 | grokked | 0.00108 | 0.00099 | 0.00124 | 0.80 | 647 | 0.94 |
| 97 | 0.2955 | 0 | 0 | grokked | 0.00116 | 0.00106 | 0.00129 | 0.80 | 622 | 0.95 |
| 97 | 0.4785 | 0 | 0 | grokked | 0.00126 | 0.00117 | 0.00141 | 0.79 | 608 | 0.95 |
