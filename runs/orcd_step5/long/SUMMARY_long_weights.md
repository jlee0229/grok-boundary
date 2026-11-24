# Step 5 follow-up: how early can a run's final test accuracy be read off its weights?

Per fraction: rank correlation across runs between a measure at a saved step and the run's test accuracy at the end. "Clean neurons" = neurons with more than half of their weight power on one frequency; "diagonal share" = share of the logit variance on the a + b terms (analyze_freq.py). "–" = the measure or the final accuracy does not vary across these runs.

## p = 31, width 512

**fraction 0.4039**: 64 runs, trained to step 3,000,000; final test accuracy 0.473–0.646 (median 0.567).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.016 | 192 | +0.29 | +0.49 | +0.41 |
| 30,000 | 0.284 | 296 | +0.34 | +0.73 | +0.63 |
| 100,000 | 0.505 | 351 | +0.55 | +0.86 | +0.88 |
| 300,000 | 0.565 | 364 | +0.61 | +0.92 | +0.98 |
| 1,000,000 | 0.567 | 366 | +0.64 | +0.94 | +1.00 |
| 3,000,000 | 0.567 | 366 | +0.64 | +0.93 | +1.00 |

**fraction 0.4315**: 64 runs, trained to step 3,000,000; final test accuracy 0.779–0.907 (median 0.863).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.122 | 240 | +0.18 | +0.43 | +0.33 |
| 30,000 | 0.654 | 348 | +0.32 | +0.61 | +0.63 |
| 100,000 | 0.835 | 404 | +0.47 | +0.79 | +0.88 |
| 300,000 | 0.856 | 416 | +0.53 | +0.82 | +0.97 |
| 1,000,000 | 0.862 | 418 | +0.49 | +0.82 | +1.00 |
| 3,000,000 | 0.863 | 418 | +0.49 | +0.82 | +1.00 |

**fraction 0.4544**: 64 runs, trained to step 3,000,000; final test accuracy 0.916–0.977 (median 0.959).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.353 | 274 | -0.11 | +0.31 | +0.31 |
| 30,000 | 0.878 | 384 | +0.01 | +0.51 | +0.50 |
| 100,000 | 0.952 | 432 | +0.25 | +0.69 | +0.91 |
| 300,000 | 0.958 | 442 | +0.29 | +0.71 | +0.96 |
| 1,000,000 | 0.960 | 443 | +0.30 | +0.72 | +1.00 |
| 3,000,000 | 0.959 | 443 | +0.32 | +0.73 | +1.00 |

## p = 97, width 512

**fraction 0.1600**: 16 runs, trained to step 3,000,000; final test accuracy 0.000–0.000 (median 0.000).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.000 | 1 | +0.30 | +0.30 | – |
| 30,000 | 0.000 | 8 | +0.48 | +0.61 | – |
| 100,000 | 0.000 | 26 | +0.54 | +0.57 | +0.54 |
| 300,000 | 0.000 | 36 | +0.68 | +0.68 | +0.79 |
| 1,000,000 | 0.000 | 40 | +0.68 | +0.68 | +1.00 |
| 3,000,000 | 0.000 | 40 | +0.68 | +0.68 | +1.00 |

**fraction 0.1740**: 16 runs, trained to step 3,000,000; final test accuracy 0.000–0.008 (median 0.001).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.000 | 2 | +0.26 | +0.61 | – |
| 30,000 | 0.000 | 20 | +0.58 | +0.67 | – |
| 100,000 | 0.000 | 58 | +0.74 | +0.72 | +0.65 |
| 300,000 | 0.001 | 80 | +0.92 | +0.91 | +0.88 |
| 1,000,000 | 0.001 | 90 | +0.92 | +0.95 | +0.98 |
| 3,000,000 | 0.001 | 90 | +0.91 | +0.96 | +1.00 |

**fraction 0.1866**: 16 runs, trained to step 3,000,000; final test accuracy 0.015–0.162 (median 0.064).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.000 | 6 | -0.30 | -0.01 | – |
| 30,000 | 0.000 | 36 | +0.72 | +0.56 | +0.26 |
| 100,000 | 0.004 | 93 | +0.82 | +0.81 | +0.80 |
| 300,000 | 0.036 | 136 | +0.78 | +0.84 | +0.83 |
| 1,000,000 | 0.065 | 151 | +0.99 | +0.93 | +0.99 |
| 3,000,000 | 0.064 | 153 | +1.00 | +0.95 | +1.00 |

**fraction 0.1993**: 16 runs, trained to step 3,000,000; final test accuracy 0.319–0.641 (median 0.490).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.000 | 13 | -0.10 | +0.24 | – |
| 30,000 | 0.000 | 58 | +0.42 | +0.45 | +0.10 |
| 100,000 | 0.085 | 144 | +0.74 | +0.66 | +0.69 |
| 300,000 | 0.343 | 198 | +0.73 | +0.76 | +0.75 |
| 1,000,000 | 0.482 | 217 | +0.85 | +0.84 | +0.89 |
| 3,000,000 | 0.490 | 220 | +0.92 | +0.94 | +1.00 |

**fraction 0.2046**: 16 runs, trained to step 3,000,000; final test accuracy 0.554–0.770 (median 0.644).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.000 | 16 | -0.12 | -0.29 | – |
| 30,000 | 0.001 | 70 | -0.08 | +0.09 | +0.33 |
| 100,000 | 0.167 | 162 | +0.34 | +0.41 | +0.39 |
| 300,000 | 0.533 | 216 | +0.72 | +0.83 | +0.70 |
| 1,000,000 | 0.644 | 236 | +0.96 | +0.99 | +1.00 |
| 3,000,000 | 0.644 | 236 | +0.96 | +0.99 | +1.00 |

**fraction 0.2099**: 16 runs, trained to step 3,000,000; final test accuracy 0.755–0.897 (median 0.843).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.000 | 20 | +0.16 | +0.49 | – |
| 30,000 | 0.003 | 84 | +0.01 | +0.07 | -0.11 |
| 100,000 | 0.353 | 186 | +0.35 | +0.29 | +0.35 |
| 300,000 | 0.793 | 252 | +0.73 | +0.78 | +0.76 |
| 1,000,000 | 0.843 | 270 | +0.91 | +0.96 | +1.00 |
| 3,000,000 | 0.843 | 270 | +0.90 | +0.96 | +1.00 |

**fraction 0.2205**: 16 runs, trained to step 465,500; final test accuracy 0.952–0.986 (median 0.972).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.000 | 28 | +0.03 | +0.32 | +0.33 |
| 30,000 | 0.024 | 106 | +0.31 | +0.41 | +0.40 |
| 100,000 | 0.757 | 228 | +0.66 | +0.55 | +0.58 |
| 300,000 | 0.958 | 296 | +0.84 | +0.85 | +0.92 |
| 465,500 | 0.972 | 312 | +0.88 | +0.94 | +1.00 |

## p = 197, width 1,040

**fraction 0.1265**: 9 runs, trained to step 1,500,000; final test accuracy 0.001–0.019 (median 0.003).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.000 | 1 | -0.07 | -0.07 | – |
| 30,000 | 0.000 | 15 | +0.79 | +0.80 | – |
| 100,000 | 0.000 | 60 | +0.77 | +0.75 | +0.03 |
| 300,000 | 0.001 | 97 | +0.95 | +0.88 | +0.95 |
| 1,000,000 | 0.003 | 112 | +0.98 | +0.97 | +0.98 |
| 1,500,000 | 0.003 | 112 | +0.98 | +0.97 | +1.00 |

**fraction 0.1400**: 9 runs, trained to step 1,500,000; final test accuracy 0.481–0.855 (median 0.727).

| saved step | median test acc then | median clean neurons | corr. of final acc with clean neurons | corr. of final acc with diagonal share | corr. of final acc with test accuracy then |
|---|---|---|---|---|---|
| 10,000 | 0.000 | 3 | -0.78 | -0.58 | – |
| 30,000 | 0.000 | 37 | -0.17 | -0.12 | – |
| 100,000 | 0.014 | 128 | +0.58 | +0.68 | +0.58 |
| 300,000 | 0.373 | 220 | +0.96 | +0.95 | +0.90 |
| 1,000,000 | 0.718 | 278 | +1.00 | +0.98 | +1.00 |
| 1,500,000 | 0.727 | 279 | +1.00 | +0.98 | +1.00 |

