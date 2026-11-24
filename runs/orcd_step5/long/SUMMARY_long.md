# Step 5 follow-up: the boundary after millions of steps

330 runs in 14 batches, 62.6 hours of batch run time (several batches share one GPU, so fewer GPU-hours). Same masks and inits as step 5, trained 7–20 times longer. "Grokked" = test accuracy reached 0.95 at some logged step (logs every 500 steps). A batch stops 20,000 steps after its last run grokked. "Step-5 law's t95" is the grokking time predicted by the delay law fitted in step 5, before these runs.

## p = 31, width 512

Step 5: budget 300,000 steps, fitted f_c = 0.4334 (0.4240–0.4420), γ = 1.35; boundary at its budget 0.4526.

| fraction | runs | trained to | grokked by 300,000 | by 1M | by the end | median t95 (fastest–slowest) | step-5 law's t95 | median test acc at 300,000 | at 1M | at the end | runs ≥ 0.95 at the end | change over the last third |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.4039 | 64 | 3,000,000 | 0/64 | 0/64 | 0/64 | – | never | 0.565 | 0.567 | 0.567 | 0/64 | +0.000 since step 2,000,000 |
| 0.4315 | 64 | 3,000,000 | 0/64 | 0/64 | 0/64 | – | never | 0.856 | 0.862 | 0.863 | 0/64 | +0.000 since step 2,000,000 |
| 0.4544 | 64 | 3,000,000 | 49/64 | 51/64 | 51/64 | 85,875 (37,375–not yet) | 64,506 | 0.958 | 0.960 | 0.959 | 50/64 | -0.001 since step 2,000,000 |

Median test accuracy at each budget (– = not trained that far yet; a batch that stopped early keeps its last value):

| fraction | 150,000 | 300,000 | 500,000 | 1,000,000 | 1,500,000 | 2,000,000 | 3,000,000 |
|---|---|---|---|---|---|---|---|
| 0.4039 | 0.536 | 0.565 | 0.566 | 0.567 | 0.567 | 0.567 | 0.567 |
| 0.4315 | 0.846 | 0.856 | 0.861 | 0.862 | 0.863 | 0.863 | 0.863 |
| 0.4544 | 0.956 | 0.958 | 0.959 | 0.960 | 0.960 | 0.960 | 0.959 |

Spread between runs at the end, split into mask, init and the rest (two-way, over the masks x inits grid), and the largest change in any single run's test accuracy over the last third of training:

| fraction | lowest | median | highest | sd | from the mask | from the init | rest | largest single-run change over the last third |
|---|---|---|---|---|---|---|---|---|
| 0.4039 | 0.473 | 0.567 | 0.646 | 0.038 | 42% | 12% | 46% | 0.0105 |
| 0.4315 | 0.779 | 0.863 | 0.907 | 0.030 | 69% | 4% | 27% | 0.0000 |
| 0.4544 | 0.916 | 0.959 | 0.977 | 0.013 | 59% | 6% | 36% | 0.0019 |

Boundary: the fraction at which the median test accuracy reaches 0.95, interpolated between two neighbouring fractions; and the same for a line at 0.5:

| budget | boundary (0.95) | between | boundary (0.5) | between |
|---|---|---|---|---|
| 300,000 | 0.4526 | 0.4315 and 0.4544 | – | – |
| 500,000 | 0.4523 | 0.4315 and 0.4544 | – | – |
| 1,000,000 | 0.4521 | 0.4315 and 0.4544 | – | – |
| 1,500,000 | 0.4520 | 0.4315 and 0.4544 | – | – |
| 2,000,000 | 0.4520 | 0.4315 and 0.4544 | – | – |
| 3,000,000 | 0.4522 | 0.4315 and 0.4544 | – | – |

## p = 97, width 512

Step 5: budget 300,000 steps, fitted f_c = 0.1956 (0.1903–0.2004), γ = 1.73; boundary at its budget 0.2200.

| fraction | runs | trained to | grokked by 300,000 | by 1M | by the end | median t95 (fastest–slowest) | step-5 law's t95 | median test acc at 300,000 | at 1M | at the end | runs ≥ 0.95 at the end | change over the last third |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1600 | 16 | 3,000,000 | 0/16 | 0/16 | 0/16 | – | never | 0.000 | 0.000 | 0.000 | 0/16 | +0.000 since step 2,000,000 |
| 0.1740 | 16 | 3,000,000 | 0/16 | 0/16 | 0/16 | – | never | 0.001 | 0.001 | 0.001 | 0/16 | +0.000 since step 2,000,000 |
| 0.1866 | 16 | 3,000,000 | 0/16 | 0/16 | 0/16 | – | never | 0.036 | 0.065 | 0.064 | 0/16 | +0.000 since step 2,000,000 |
| 0.1993 | 16 | 3,000,000 | 0/16 | 0/16 | 0/16 | – | 4,600,859 | 0.343 | 0.482 | 0.490 | 0/16 | +0.000 since step 2,000,000 |
| 0.2046 | 16 | 3,000,000 | 0/16 | 0/16 | 0/16 | – | 988,065 | 0.533 | 0.644 | 0.644 | 0/16 | -0.000 since step 2,000,000 |
| 0.2099 | 16 | 3,000,000 | 0/16 | 0/16 | 0/16 | – | 443,392 | 0.793 | 0.843 | 0.843 | 0/16 | -0.000 since step 2,000,000 |
| 0.2205 | 16 | 465,500 (stopped: all grokked) | 12/16 | 16/16 | 16/16 | 252,708 (160,375–442,542) | 169,812 | 0.958 | 0.972 | 0.972 | 16/16 | +0.000 since step 2,000,000 |

Median test accuracy at each budget (– = not trained that far yet; a batch that stopped early keeps its last value):

| fraction | 150,000 | 300,000 | 500,000 | 1,000,000 | 1,500,000 | 2,000,000 | 3,000,000 |
|---|---|---|---|---|---|---|---|
| 0.1600 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1740 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| 0.1866 | 0.011 | 0.036 | 0.055 | 0.065 | 0.064 | 0.064 | 0.064 |
| 0.1993 | 0.172 | 0.343 | 0.420 | 0.482 | 0.490 | 0.490 | 0.490 |
| 0.2046 | 0.301 | 0.533 | 0.622 | 0.644 | 0.644 | 0.644 | 0.644 |
| 0.2099 | 0.576 | 0.793 | 0.829 | 0.843 | 0.843 | 0.843 | 0.843 |
| 0.2205 | 0.892 | 0.958 | 0.972 | 0.972 | 0.972 | 0.972 | 0.972 |

Spread between runs at the end, split into mask, init and the rest (two-way, over the masks x inits grid), and the largest change in any single run's test accuracy over the last third of training:

| fraction | lowest | median | highest | sd | from the mask | from the init | rest | largest single-run change over the last third |
|---|---|---|---|---|---|---|---|---|
| 0.1600 | 0.000 | 0.000 | 0.000 | 0.000 | 28% | 8% | 64% | 0.0000 |
| 0.1740 | 0.000 | 0.001 | 0.008 | 0.002 | 21% | 11% | 68% | 0.0001 |
| 0.1866 | 0.015 | 0.064 | 0.162 | 0.035 | 48% | 22% | 30% | 0.0003 |
| 0.1993 | 0.319 | 0.490 | 0.641 | 0.079 | 22% | 5% | 73% | 0.0003 |
| 0.2046 | 0.554 | 0.644 | 0.770 | 0.063 | 12% | 11% | 77% | 0.0001 |
| 0.2099 | 0.755 | 0.843 | 0.897 | 0.041 | 32% | 12% | 56% | 0.0004 |
| 0.2205 | 0.952 | 0.972 | 0.986 | 0.011 | 40% | 21% | 39% | 0.0000 |

Boundary: the fraction at which the median test accuracy reaches 0.95, interpolated between two neighbouring fractions; and the same for a line at 0.5:

| budget | boundary (0.95) | between | boundary (0.5) | between |
|---|---|---|---|---|
| 300,000 | 0.2200 | 0.2099 and 0.2205 | 0.2037 | 0.1993 and 0.2046 |
| 500,000 | 0.2189 | 0.2099 and 0.2205 | 0.2014 | 0.1993 and 0.2046 |
| 1,000,000 | 0.2187 | 0.2099 and 0.2205 | 0.1999 | 0.1993 and 0.2046 |
| 1,500,000 | 0.2187 | 0.2099 and 0.2205 | 0.1996 | 0.1993 and 0.2046 |
| 2,000,000 | 0.2187 | 0.2099 and 0.2205 | 0.1996 | 0.1993 and 0.2046 |
| 3,000,000 | 0.2187 | 0.2099 and 0.2205 | 0.1996 | 0.1993 and 0.2046 |

Delay law refitted with the long runs (fractions added to the fit: 0.2205): f_c = 0.2060, γ = 1.54 (rms 0.124 in ln t95). Step 5: f_c = 0.1956, γ = 1.73; slow half only: f_c = 0.2054.

## p = 197, width 1,040

Step 5: budget 150,000 steps, fitted f_c = 0.1330 (0.1303–0.1353), γ = 1.67; boundary at its budget 0.1547.

| fraction | runs | trained to | grokked by 150,000 | by 1M | by the end | median t95 (fastest–slowest) | step-5 law's t95 | median test acc at 150,000 | at 1M | at the end | runs ≥ 0.95 at the end | change over the last third |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1265 | 9 | 1,500,000 | 0/9 | 0/9 | 0/9 | – | never | 0.000 | 0.003 | 0.003 | 0/9 | +0.000 since step 1,000,000 |
| 0.1400 | 9 | 1,500,000 | 0/9 | 0/9 | 0/9 | – | 925,630 | 0.080 | 0.718 | 0.727 | 0/9 | +0.008 since step 1,000,000 |

Median test accuracy at each budget (– = not trained that far yet; a batch that stopped early keeps its last value):

| fraction | 150,000 | 300,000 | 500,000 | 1,000,000 | 1,500,000 | 2,000,000 | 3,000,000 |
|---|---|---|---|---|---|---|---|
| 0.1265 | 0.000 | 0.001 | 0.001 | 0.003 | 0.003 | – | – |
| 0.1400 | 0.080 | 0.373 | 0.541 | 0.718 | 0.727 | – | – |

Spread between runs at the end, split into mask, init and the rest (two-way, over the masks x inits grid), and the largest change in any single run's test accuracy over the last third of training:

| fraction | lowest | median | highest | sd | from the mask | from the init | rest | largest single-run change over the last third |
|---|---|---|---|---|---|---|---|---|
| 0.1265 | 0.001 | 0.003 | 0.019 | 0.006 | 16% | 16% | 68% | 0.0017 |
| 0.1400 | 0.481 | 0.727 | 0.855 | 0.114 | 37% | 4% | 59% | 0.0366 |

Boundary: the fraction at which the median test accuracy reaches 0.95, interpolated between two neighbouring fractions; and the same for a line at 0.5:

| budget | boundary (0.95) | between | boundary (0.5) | between |
|---|---|---|---|---|
| 150,000 | 0.1547 | 0.1400 and 0.1550 | 0.1471 | 0.1400 and 0.1550 |
| 300,000 | 0.1546 | 0.1400 and 0.1550 | 0.1432 | 0.1400 and 0.1550 |
| 500,000 | 0.1544 | 0.1400 and 0.1550 | 0.1390 | 0.1265 and 0.1400 |
| 1,000,000 | 0.1540 | 0.1400 and 0.1550 | 0.1359 | 0.1265 and 0.1400 |
| 1,500,000 | 0.1539 | 0.1400 and 0.1550 | 0.1358 | 0.1265 and 0.1400 |

## p = 401, width 2,117

Step 5: budget 150,000 steps, fitted f_c = 0.0934 (0.0856–0.0983), γ = 1.73; boundary at its budget 0.1209.

| fraction | runs | trained to | grokked by 150,000 | by 1M | by the end | median t95 (fastest–slowest) | step-5 law's t95 | median test acc at 150,000 | at 1M | at the end | runs ≥ 0.95 at the end | change over the last third |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1009 | 4 | 1,000,000 | 0/4 | 0/4 | 0/4 | – | 782,851 | 0.001 | 0.380 | 0.380 | 0/4 | +0.084 since step 653,000 |
| 0.1111 | 4 | 289,500 (stopped: all grokked) | 0/4 | 4/4 | 4/4 | 222,655 (210,133–269,145) | 175,762 | 0.729 | 0.984 | 0.984 | 4/4 | +0.000 since step 653,000 |

Median test accuracy at each budget (– = not trained that far yet; a batch that stopped early keeps its last value):

| fraction | 150,000 | 300,000 | 500,000 | 1,000,000 | 1,500,000 | 2,000,000 | 3,000,000 |
|---|---|---|---|---|---|---|---|
| 0.1009 | 0.001 | 0.049 | 0.206 | 0.380 | – | – | – |
| 0.1111 | 0.729 | 0.984 | 0.984 | 0.984 | – | – | – |

Spread between runs at the end, split into mask, init and the rest (two-way, over the masks x inits grid), and the largest change in any single run's test accuracy over the last third of training:

| fraction | lowest | median | highest | sd | from the mask | from the init | rest | largest single-run change over the last third |
|---|---|---|---|---|---|---|---|---|
| 0.1009 | 0.222 | 0.380 | 0.394 | 0.071 | 37% | 37% | 26% | 0.1114 |
| 0.1111 | 0.964 | 0.984 | 0.991 | 0.010 | 11% | 64% | 24% | 0.0000 |

Boundary: the fraction at which the median test accuracy reaches 0.95, interpolated between two neighbouring fractions; and the same for a line at 0.5:

| budget | boundary (0.95) | between | boundary (0.5) | between |
|---|---|---|---|---|
| 150,000 | 0.1209 | 0.1111 and 0.1224 | 0.1079 | 0.1009 and 0.1111 |
| 300,000 | 0.1107 | 0.1009 and 0.1111 | 0.1058 | 0.1009 and 0.1111 |
| 500,000 | 0.1107 | 0.1009 and 0.1111 | 0.1048 | 0.1009 and 0.1111 |
| 1,000,000 | 0.1105 | 0.1009 and 0.1111 | 0.1029 | 0.1009 and 0.1111 |

Delay law refitted with the long runs (fractions added to the fit: 0.1111): f_c = 0.0988, γ = 1.60 (rms 0.056 in ln t95). Step 5: f_c = 0.0934, γ = 1.73; slow half only: f_c = 0.0952.

