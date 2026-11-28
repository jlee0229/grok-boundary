# One setting changed: squared-error loss, initialization scale (p = 97, width 512)

Baseline: the runs in long/ and scaling/ (cross-entropy, default initialization) at the same fractions, read at the same step budget T. "Same seeds": the baseline networks with the same training pairs and starting weights.


## Init scale 0.25 (budget T = 2,000,000 steps)

| train fraction | runs | reached 0.95 by T | test accuracy at T (lowest – highest) | median t95 | baseline, same seeds: reached | test accuracy at T | median t95 | baseline, all runs: reached | paired: both reached | median t95 ratio | sooner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.2205 | 16 | 13 | 0.962 (0.914 – 0.986) | 280,708 | 16 of 16 | 0.972 | 252,708 | 16 of 16 | 13 | 1.21 | 4 |
| 0.2099 | 16 | 0 | 0.805 (0.674 – 0.911) | – | 0 of 16 | 0.843 | – | 0 of 16 | 0 | – | – |
| 0.1993 | 16 | 0 | 0.409 (0.261 – 0.587) | – | 0 of 16 | 0.490 | – | 0 of 16 | 0 | – | – |

Boundary at T (median test accuracy crosses 0.95): 0.2197 for this arm; baseline 0.2187 with the same seeds, 0.2187 with all runs.

## Init scale 4 (budget T = 2,000,000 steps)

| train fraction | runs | reached 0.95 by T | test accuracy at T (lowest – highest) | median t95 | baseline, same seeds: reached | test accuracy at T | median t95 | baseline, all runs: reached | paired: both reached | median t95 ratio | sooner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.2205 | 16 | 15 | 0.981 (0.945 – 0.988) | 186,375 | 16 of 16 | 0.972 | 252,708 | 16 of 16 | 15 | 0.79 | 11 |
| 0.2099 | 16 | 0 | 0.880 (0.702 – 0.933) | – | 0 of 16 | 0.843 | – | 0 of 16 | 0 | – | – |
| 0.1993 | 16 | 0 | 0.526 (0.392 – 0.643) | – | 0 of 16 | 0.490 | – | 0 of 16 | 0 | – | – |

Boundary at T (median test accuracy crosses 0.95): 0.2172 for this arm; baseline 0.2187 with the same seeds, 0.2187 with all runs.

## Squared error (budget T = 2,000,000 steps)

| train fraction | runs | reached 0.95 by T | test accuracy at T (lowest – highest) | median t95 | baseline, same seeds: reached | test accuracy at T | median t95 | baseline, all runs: reached | paired: both reached | median t95 ratio | sooner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 16 | 16 | 1.000 (1.000 – 1.000) | 475 | – | – | – | – | 0 | – | – |
| 0.4785 | 16 | 16 | 1.000 (1.000 – 1.000) | 475 | 16 of 16 | 1.000 | 2,459 | 16 of 16 | 16 | 0.19 | 16 |
| 0.4107 | 16 | 16 | 1.000 (1.000 – 1.000) | 475 | 16 of 16 | 1.000 | 4,054 | 16 of 16 | 16 | 0.12 | 16 |
| 0.4 | 16 | 16 | 1.000 (1.000 – 1.000) | 484 | – | – | – | – | 0 | – | – |
| 0.3586 | 16 | 16 | 1.000 (1.000 – 1.000) | 993 | 16 of 16 | 0.999 | 6,772 | 16 of 16 | 16 | 0.15 | 16 |
| 0.35 | 16 | 16 | 1.000 (1.000 – 1.000) | 1,411 | – | – | – | – | 0 | – | – |
| 0.324 | 16 | 16 | 1.000 (1.000 – 1.000) | 3,608 | 16 of 16 | 0.998 | 10,285 | 16 of 16 | 16 | 0.35 | 16 |
| 0.3 | 16 | 16 | 1.000 (1.000 – 1.000) | 26,739 | – | – | – | – | 0 | – | – |
| 0.2955 | 16 | 16 | 1.000 (1.000 – 1.000) | 54,971 | 16 of 16 | 0.991 | 15,466 | 16 of 16 | 16 | 3.53 | 0 |
| 0.29 | 16 | 9 | 1.000 (0.030 – 1.000) | 166,438 | – | – | – | – | 0 | – | – |
| 0.2776 | 16 | 0 | 0.022 (0.013 – 0.060) | – | 16 of 16 | 0.991 | 21,410 | 16 of 16 | 0 | – | – |
| 0.25 | 16 | 0 | 0.009 (0.007 – 0.011) | – | – | – | – | – | 0 | – | – |
| 0.2205 | 16 | 0 | 0.006 (0.005 – 0.008) | – | 16 of 16 | 0.972 | 252,708 | 16 of 16 | 0 | – | – |
| 0.2099 | 16 | 0 | 0.006 (0.005 – 0.007) | – | 0 of 16 | 0.843 | – | 0 of 16 | 0 | – | – |
| 0.1993 | 16 | 0 | 0.006 (0.004 – 0.007) | – | 0 of 16 | 0.490 | – | 0 of 16 | 0 | – | – |
| 0.1866 | 16 | 0 | 0.005 (0.004 – 0.006) | – | 0 of 16 | 0.064 | – | 0 of 16 | 0 | – | – |
| 0.174 | 16 | 0 | 0.004 (0.003 – 0.006) | – | 0 of 16 | 0.001 | – | 0 of 16 | 0 | – | – |
| 0.16 | 16 | 0 | 0.004 (0.002 – 0.005) | – | 0 of 16 | 0.000 | – | 0 of 16 | 0 | – | – |
| 0.14 | 16 | 0 | 0.003 (0.002 – 0.005) | – | – | – | – | – | 0 | – | – |

Boundary at T (median test accuracy crosses 0.95): 0.2894 for this arm; baseline 0.2187 with the same seeds, 0.2187 with all runs.
