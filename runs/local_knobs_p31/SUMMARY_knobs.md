# One setting changed: squared-error loss, initialization scale (p = 31, width 512)

Baseline: the runs in scaling/ (cross-entropy, default initialization) at the same fractions, read at the same step budget T. "Same seeds": the baseline networks with the same training pairs and starting weights.


## Control (nothing changed) (budget T = 50,000 steps)

| train fraction | runs | reached 0.95 by T | test accuracy at T (lowest – highest) | median t95 | baseline, same seeds: reached | test accuracy at T | median t95 | baseline, all runs: reached | paired: both reached | median t95 ratio | sooner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.4774 | 16 | 16 | 0.972 (0.958 – 0.986) | 21,985 | 16 of 16 | 0.980 | 21,885 | 64 of 64 | 16 | 1.02 | 6 |

Boundary at T (median test accuracy crosses 0.95): 0.4774 for this arm; baseline 0.4774 with the same seeds, 0.4774 with all runs.

## Init scale 0.25 (budget T = 50,000 steps)

| train fraction | runs | reached 0.95 by T | test accuracy at T (lowest – highest) | median t95 | baseline, same seeds: reached | test accuracy at T | median t95 | baseline, all runs: reached | paired: both reached | median t95 ratio | sooner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5324 | 16 | 16 | 0.998 (0.987 – 1.000) | 8,037 | 16 of 16 | 0.993 | 7,950 | 64 of 64 | 16 | 1.01 | 8 |
| 0.4994 | 16 | 16 | 0.984 (0.965 – 0.996) | 14,492 | 16 of 16 | 0.977 | 13,370 | 64 of 64 | 16 | 1.05 | 4 |
| 0.4774 | 16 | 16 | 0.970 (0.956 – 0.986) | 26,735 | 16 of 16 | 0.980 | 21,885 | 64 of 64 | 16 | 1.25 | 3 |
| 0.4544 | 16 | 0 | 0.920 (0.878 – 0.943) | – | 3 of 16 | 0.939 | – | 5 of 64 | 0 | – | – |

Boundary at T (median test accuracy crosses 0.95): 0.4682 for this arm; baseline 0.4605 with the same seeds, 0.4632 with all runs.

## Init scale 4 (budget T = 50,000 steps)

| train fraction | runs | reached 0.95 by T | test accuracy at T (lowest – highest) | median t95 | baseline, same seeds: reached | test accuracy at T | median t95 | baseline, all runs: reached | paired: both reached | median t95 ratio | sooner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5324 | 16 | 16 | 0.998 (0.991 – 1.000) | 7,898 | 16 of 16 | 0.993 | 7,950 | 64 of 64 | 16 | 1.00 | 9 |
| 0.4994 | 16 | 16 | 0.989 (0.973 – 0.996) | 13,077 | 16 of 16 | 0.977 | 13,370 | 64 of 64 | 16 | 0.93 | 11 |
| 0.4774 | 16 | 16 | 0.984 (0.960 – 0.992) | 19,435 | 16 of 16 | 0.980 | 21,885 | 64 of 64 | 16 | 0.86 | 13 |
| 0.4544 | 16 | 11 | 0.951 (0.916 – 0.977) | 43,337 | 3 of 16 | 0.939 | – | 5 of 64 | 3 | 0.84 | 3 |

Boundary at T (median test accuracy crosses 0.95): 0.4544 for this arm; baseline 0.4605 with the same seeds, 0.4632 with all runs.

## Squared error (budget T = 50,000 steps)

| train fraction | runs | reached 0.95 by T | test accuracy at T (lowest – highest) | median t95 | baseline, same seeds: reached | test accuracy at T | median t95 | baseline, all runs: reached | paired: both reached | median t95 ratio | sooner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5324 | 16 | 16 | 1.000 (1.000 – 1.000) | 4,912 | 16 of 16 | 0.993 | 7,950 | 64 of 64 | 16 | 0.62 | 16 |
| 0.4994 | 16 | 16 | 1.000 (1.000 – 1.000) | 6,445 | 16 of 16 | 0.977 | 13,370 | 64 of 64 | 16 | 0.49 | 16 |
| 0.4774 | 16 | 16 | 1.000 (0.998 – 1.000) | 8,502 | 16 of 16 | 0.980 | 21,885 | 64 of 64 | 16 | 0.38 | 16 |
| 0.4544 | 16 | 16 | 1.000 (0.996 – 1.000) | 11,273 | 3 of 16 | 0.939 | – | 5 of 64 | 3 | 0.23 | 3 |
| 0.4315 | 16 | 16 | 0.998 (0.991 – 1.000) | 14,606 | 0 of 16 | 0.761 | – | 0 of 64 | 0 | – | – |
| 0.4039 | 16 | 16 | 0.991 (0.963 – 0.998) | 26,801 | 0 of 16 | 0.422 | – | 0 of 64 | 0 | – | – |
| 0.35 | 16 | 0 | 0.547 (0.368 – 0.670) | – | – | – | – | – | 0 | – | – |

Boundary at T (median test accuracy crosses 0.95): 0.3989 for this arm; baseline 0.4605 with the same seeds, 0.4632 with all runs.
