# One setting changed: squared-error loss, initialization scale (p = 31, width 512)

Baseline: the runs in long/ and scaling/ (cross-entropy, default initialization) at the same fractions, read at the same step budget T. "Same seeds": the baseline networks with the same training pairs and starting weights.


## Squared error (budget T = 500,000 steps)

| train fraction | runs | reached 0.95 by T | test accuracy at T (lowest – highest) | median t95 | baseline, same seeds: reached | test accuracy at T | median t95 | baseline, all runs: reached | paired: both reached | median t95 ratio | sooner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.37 | 16 | 16 | 0.977 (0.954 – 0.993) | 99,570 | – | – | – | – | 0 | – | – |
| 0.35 | 16 | 1 | 0.909 (0.837 – 0.949) | – | – | – | – | – | 0 | – | – |
| 0.34 | 16 | 0 | 0.780 (0.735 – 0.831) | – | – | – | – | – | 0 | – | – |
| 0.31 | 16 | 0 | 0.317 (0.212 – 0.377) | – | – | – | – | – | 0 | – | – |
| 0.28 | 16 | 0 | 0.059 (0.027 – 0.077) | – | – | – | – | – | 0 | – | – |
| 0.25 | 16 | 0 | 0.008 (0.001 – 0.014) | – | – | – | – | – | 0 | – | – |

Boundary at T (median test accuracy crosses 0.95): 0.3621 for this arm; baseline not inside the fractions run with the same seeds, not inside the fractions run with all runs.
