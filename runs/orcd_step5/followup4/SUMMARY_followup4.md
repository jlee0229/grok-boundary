# Step 5 follow-up 4: the two boundaries at p = 401, firmed up

Written by `analyze_followup4.py`. Cross-entropy, full-batch AdamW, lr 1e-3, weight decay 1 unless said otherwise.

## A. From scratch at p = 401 (width 2,117)

Test accuracy per network (m = training set, i = init). The 0.1009 networks were trained to step 1,000,000 in the long runs and continued here from their saved weights; 0.1060 is new; 0.1111 grokked in the long runs and was stopped (its last value is carried forward below).

| fraction | network | 0.1M | 0.25M | 0.5M | 0.75M | 1M | 1.25M | 1.5M | 1.75M | 2M | 2.25M | last log | step of 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1009 | m0 i0 | 0.000 | 0.030 | 0.211 | 0.365 | 0.379 | 0.379 | 0.379 | 0.379 | 0.379 | 0.379 | 0.379 at 2,320,000 | – |
| 0.1009 | m0 i1 | 0.000 | 0.032 | 0.250 | 0.355 | 0.394 | 0.422 | 0.428 | 0.428 | 0.428 | 0.428 | 0.428 at 2,320,000 | – |
| 0.1009 | m1 i0 | 0.000 | 0.005 | 0.062 | 0.145 | 0.222 | 0.267 | 0.315 | 0.315 | 0.315 | 0.315 | 0.315 at 2,320,000 | – |
| 0.1009 | m1 i1 | 0.000 | 0.013 | 0.202 | 0.282 | 0.380 | 0.400 | 0.408 | 0.408 | 0.408 | 0.408 | 0.408 at 2,320,000 | – |
| 0.1060 | m0 i0 | 0.022 | 0.551 | 0.869 | 0.950 | 0.974 | – | – | – | – | – | 0.976 at 1,122,000 | 746,000 |
| 0.1060 | m1 i0 | 0.003 | 0.395 | 0.856 | 0.925 | 0.946 | – | – | – | – | – | 0.953 at 1,122,000 | 1,102,000 |
| 0.1111 | m0 i0 | 0.290 | 0.967 | – | – | – | – | – | – | – | – | 0.981 at 289,500 | 231,500 |
| 0.1111 | m0 i1 | 0.366 | 0.976 | – | – | – | – | – | – | – | – | 0.987 at 289,500 | 214,500 |
| 0.1111 | m1 i0 | 0.088 | 0.923 | – | – | – | – | – | – | – | – | 0.964 at 289,500 | 269,500 |
| 0.1111 | m1 i1 | 0.171 | 0.981 | – | – | – | – | – | – | – | – | 0.991 at 289,500 | 210,500 |

Restart check on the continued networks: test accuracy at the restart minus the long run's last value is 0.00000 at most (same weights), and over the first 5,000 steps after the restart it moves by at most 0.0002.

Networks below 0.95 at their last log, and what they gained over the 200,000 steps before it:

| fraction | network | last log | test accuracy | gain over the last 200,000 steps | the 200,000 before that |
|---|---|---|---|---|---|
| 0.1009 | m0 i0 | 2,300,000 | 0.379 | -0.000 | 0.000 |
| 0.1009 | m0 i1 | 2,300,000 | 0.428 | 0.000 | 0.000 |
| 0.1009 | m1 i0 | 2,300,000 | 0.315 | 0.000 | -0.000 |
| 0.1009 | m1 i1 | 2,300,000 | 0.408 | 0.000 | -0.000 |

The fraction at which the median crosses the line, by linear interpolation between neighbouring fractions (medians over the networks each fraction has: 4, 2 and 4):

| steps | median at 0.1009 | at 0.1060 | at 0.1111 | finding boundary, 0.95 | times sqrt(p) | finding boundary, 0.5 |
|---|---|---|---|---|---|---|
| 250,000 | 0.022 | 0.473 | 0.971 | 0.1109 | 2.22 | 0.1063 |
| 500,000 | 0.206 | 0.863 | 0.984 | 0.1097 | 2.20 | 0.1032 |
| 750,000 | 0.319 | 0.938 | 0.984 | 0.1074 | 2.15 | 0.1024 |
| 1,000,000 | 0.380 | 0.960 | 0.984 | 0.1059 | 2.12 | 0.1020 |
| 1,250,000 | 0.390 | 0.965 | 0.984 | 0.1059 | 2.12 | 0.1019 |
| 1,500,000 | 0.394 | 0.965 | 0.984 | 0.1059 | 2.12 | 0.1018 |
| 1,750,000 | 0.394 | 0.965 | 0.984 | 0.1059 | 2.12 | 0.1018 |
| 2,000,000 | 0.394 | 0.965 | 0.984 | 0.1059 | 2.12 | 0.1018 |
| 2,250,000 | 0.394 | 0.965 | 0.984 | 0.1059 | 2.12 | 0.1018 |
| each network's last log (2,320,000 / 1,122,000 / 289,500) | 0.394 | 0.965 | 0.984 | 0.1059 | 2.12 | 0.1018 |

## A2. From scratch at p = 197 (width 1,040), fraction 0.14, continued

The long runs stopped at step 1,500,000 with five of the nine networks still gaining. Continued here from their saved weights.

| network | 0.5M | 1M | 1.5M | 1.75M | last log | gain over the last 200,000 steps |
|---|---|---|---|---|---|---|
| m0 i0 | 0.651 | 0.798 | 0.834 | 0.835 | 0.835 at 1,960,000 | -0.000 |
| m0 i1 | 0.533 | 0.598 | 0.616 | 0.617 | 0.617 at 1,960,000 | +0.000 |
| m0 i2 | 0.601 | 0.718 | 0.727 | 0.727 | 0.727 at 1,960,000 | +0.000 |
| m1 i0 | 0.673 | 0.830 | 0.855 | 0.860 | 0.859 at 1,960,000 | -0.000 |
| m1 i1 | 0.514 | 0.682 | 0.682 | 0.682 | 0.682 at 1,960,000 | -0.000 |
| m1 i2 | 0.541 | 0.724 | 0.729 | 0.729 | 0.729 at 1,960,000 | -0.000 |
| m2 i0 | 0.341 | 0.450 | 0.481 | 0.481 | 0.481 at 1,960,000 | -0.000 |
| m2 i1 | 0.623 | 0.728 | 0.739 | 0.767 | 0.782 at 1,960,000 | +0.015 |
| m2 i2 | 0.461 | 0.555 | 0.567 | 0.567 | 0.567 at 1,960,000 | +0.000 |

Median at 0.14 and the finding boundary it gives with the fraction above (0.155, median 0.967 when step 5 stopped it):

| steps | median at 0.14 | lowest–highest | finding boundary, 0.95 | times sqrt(p) |
|---|---|---|---|---|
| 500,000 | 0.541 | 0.341–0.673 | 0.1544 | 2.17 |
| 1,000,000 | 0.718 | 0.450–0.830 | 0.1540 | 2.16 |
| 1,500,000 | 0.727 | 0.481–0.855 | 0.1539 | 2.16 |
| 1,750,000 | 0.727 | 0.481–0.860 | 0.1539 | 2.16 |
| each network's last log (1,960,000) | 0.727 | 0.481–0.859 | 0.1539 | 2.16 |

## B. The cut experiment at p = 401 ("keeping" boundary)

Networks trained on 0.1865 of the pairs, cut at step 50,000. "first two" = the networks of the first run (training sets 0 and 1), continued from its checkpoint 100,000 steps after the cut; "new four" = training sets 2 to 5, trained here from step 0. The fraction 0.058 was added on 2026-12-08: for the new four from their saved state at the cut, for the first two from base networks retrained to the cut with the same seeds (the first run kept no state from the cut step); it ran to 200,000 steps after the cut.

**first two** (2 networks; test accuracy before the cut 1.000 at the lowest; 570,000 steps after the cut so far). Median, with lowest–highest at the last column:

| fraction after the cut | +3,000 | +10,000 | +30,000 | +50,000 | +100,000 | +200,000 | +300,000 | +400,000 | +500,000 | +570,000 | lowest–highest at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.062 | 1.000 | 0.999 | 0.997 | 0.996 | 0.995 | 0.994 | 0.994 | 0.994 | 0.994 | 0.994 | 0.994–0.995 |
| 0.058 | 1.000 | 0.996 | 0.984 | 0.980 | 0.976 | 0.974 | – | – | – | – | 0.972–0.975 |
| 0.054 | 1.000 | 0.987 | 0.950 | 0.938 | 0.927 | 0.921 | 0.919 | 0.918 | 0.918 | 0.918 | 0.912–0.924 |
| 0.047 | 0.994 | 0.905 | 0.751 | 0.710 | 0.678 | 0.663 | 0.659 | 0.657 | 0.657 | 0.657 | 0.639–0.674 |
| 0.040 | 0.953 | 0.662 | 0.406 | 0.356 | 0.318 | 0.301 | 0.296 | 0.294 | 0.294 | 0.293 | 0.291–0.295 |

**new four** (4 networks; test accuracy before the cut 1.000 at the lowest; 200,000 steps after the cut so far). Median, with lowest–highest at the last column:

| fraction after the cut | +3,000 | +10,000 | +30,000 | +50,000 | +100,000 | +200,000 | lowest–highest at the end |
|---|---|---|---|---|---|---|---|
| 0.062 | 1.000 | 0.999 | 0.997 | 0.996 | 0.995 | 0.995 | 0.993–0.995 |
| 0.058 | 1.000 | 0.997 | 0.986 | 0.983 | 0.979 | 0.976 | 0.972–0.980 |
| 0.054 | 0.999 | 0.986 | 0.950 | 0.937 | 0.925 | 0.919 | 0.914–0.930 |
| 0.047 | 0.995 | 0.903 | 0.745 | 0.704 | 0.671 | 0.655 | 0.639–0.673 |
| 0.040 | 0.955 | 0.655 | 0.395 | 0.345 | 0.307 | 0.290 | 0.276–0.308 |

Keeping boundary against time after the cut (fraction at which the median crosses the line):

| steps after the cut | first two: 0.95 | 0.5 | new four: 0.95 | 0.5 | all six: 0.95 | 0.5 |
|---|---|---|---|---|---|---|
| +10,000 | 0.0508 | – | 0.0510 | – | 0.0509 | – |
| +30,000 | 0.0540 | 0.0419 | 0.0540 | 0.0421 | 0.0540 | 0.0420 |
| +50,000 | 0.0552 | 0.0428 | 0.0551 | 0.0430 | 0.0552 | 0.0430 |
| +100,000 | 0.0559 | 0.0435 | 0.0559 | 0.0437 | 0.0559 | 0.0436 |
| +150,000 | 0.0561 | 0.0438 | 0.0561 | 0.0439 | 0.0561 | 0.0439 |
| +200,000 | 0.0562 | 0.0439 | 0.0562 | 0.0440 | 0.0562 | 0.0440 |
| +250,000 | 0.0572* | 0.0439* | – | – | – | – |
| +300,000 | 0.0573* | 0.0439* | – | – | – | – |
| +400,000 | 0.0573* | 0.0440* | – | – | – | – |
| +500,000 | 0.0574* | 0.0440* | – | – | – | – |
| +570,000 | 0.0574* | 0.0440* | – | – | – | – |

\* without the fraction 0.058, which ran to 200,000 steps after the cut (so the crossing is read across a wider bracket).

Network by network, 200,000 steps after the cut (each network's own crossing between its fractions):

| network | at 0.062 | at 0.058 | at 0.054 | at 0.047 | at 0.040 | keeping, 0.95 | keeping, 0.5 |
|---|---|---|---|---|---|---|---|
| m0 i0 | 0.994 | 0.975 | 0.926 | 0.680 | 0.303 | 0.0559 | 0.0437 |
| m1 i0 | 0.995 | 0.972 | 0.915 | 0.646 | 0.298 | 0.0565 | 0.0441 |
| m2 i0 | 0.995 | 0.980 | 0.930 | 0.673 | 0.308 | 0.0556 | 0.0437 |
| m3 i0 | 0.995 | 0.977 | 0.922 | 0.663 | 0.297 | 0.0560 | 0.0439 |
| m4 i0 | 0.993 | 0.972 | 0.914 | 0.639 | 0.276 | 0.0565 | 0.0443 |
| m5 i0 | 0.995 | 0.976 | 0.915 | 0.647 | 0.284 | 0.0563 | 0.0442 |

Across the 6 networks the 0.95 boundary runs from 0.0556 to 0.0565 (mean 0.0561, standard deviation 0.0003) and the 0.5 boundary from 0.0437 to 0.0443 (mean 0.0440).

Drift at the end (change of the median over the last 50,000 steps of each group):

| group | steps after the cut | at 0.062 | at 0.058 | at 0.054 | at 0.047 | at 0.040 |
|---|---|---|---|---|---|---|
| first two | last 50,000 steps | -0.0000 (to +570,000) | -0.0009 (to +200,000) | -0.0001 (to +570,000) | -0.0002 (to +570,000) | -0.0002 (to +570,000) |
| new four | last 50,000 steps | -0.0001 | -0.0007 | -0.0018 | -0.0050 | -0.0056 |

Values used for p = 401 below: the finding boundary from each network's last log, the keeping boundary 200,000 steps after the cut (median of all six networks). For p = 197 the finding boundary from the continued runs (0.1539) replaces the earlier one.

## Both boundaries against p, with the new p = 401 values

| p | finding, 0.95 | finding, 0.5 | keeping, 0.95 | keeping, 0.5 | keeping / finding, 0.95 |
|---|---|---|---|---|---|
| 31 | 0.4522 | – | 0.3987 | 0.3105 | 0.88 |
| 97 | 0.2187 | 0.1996 | 0.1597 | 0.1208 | 0.73 |
| 197 | 0.1539 | 0.1358 | 0.0944 | 0.0712 | 0.61 |
| 401, before this follow-up | 0.1105 | 0.1029 | 0.0567 | 0.0435 | 0.51 |
| 401, now | 0.1059 | 0.1018 | 0.0562 | 0.0440 | 0.53 |

Slope of ln fraction against ln p between neighbouring p and over all p, and each candidate scaling's rms miss in ln fraction at its best constant (0.03 is about 3%). "before" uses the old p = 401 value.

| measure | p = 401 value | neighbour slopes | slope over all | constant: rms | p^-1/3: rms | p^-1/2: rms | ln p / p: rms | p^-2/3: rms | 1/p: rms | free power law: rms |
|---|---|---|---|---|---|---|---|---|---|---|
| finding, 0.95 | before: 0.1105 | -0.64, -0.50, -0.47 | -0.55 | 0.523 | 0.210 | 0.064 | 0.225 | 0.117 | 0.426 | 0.042 |
| finding, 0.95 | now: 0.1059 | -0.64, -0.50, -0.53 | -0.57 | 0.535 | 0.222 | 0.070 | 0.210 | 0.101 | 0.412 | 0.032 |
| finding, 0.5 | before: 0.1029 | -0.54, -0.39 | -0.47 | 0.272 | 0.081 | 0.032 | 0.201 | 0.119 | 0.310 | 0.026 |
| finding, 0.5 | now: 0.1018 | -0.54, -0.40 | -0.47 | 0.276 | 0.085 | 0.028 | 0.196 | 0.114 | 0.306 | 0.023 |
| keeping, 0.95 | before: 0.0567 | -0.80, -0.74, -0.72 | -0.76 | 0.721 | 0.406 | 0.249 | 0.041 | 0.093 | 0.225 | 0.020 |
| keeping, 0.95 | now: 0.0562 | -0.80, -0.74, -0.73 | -0.77 | 0.724 | 0.409 | 0.252 | 0.038 | 0.095 | 0.222 | 0.018 |
| keeping, 0.5 | before: 0.0435 | -0.83, -0.75, -0.69 | -0.77 | 0.728 | 0.414 | 0.257 | 0.049 | 0.102 | 0.220 | 0.031 |
| keeping, 0.5 | now: 0.0440 | -0.83, -0.75, -0.68 | -0.77 | 0.725 | 0.411 | 0.254 | 0.053 | 0.100 | 0.223 | 0.034 |

## C. Does the keeping boundary depend on weight decay? (p = 97, width 512)

8 networks (2 training sets x 4 inits) per weight decay, trained on 0.2955 of the pairs at that weight decay from step 0, cut, and trained on at the same weight decay. Weight decay 1 is the first cut experiment (shrink.py, cut at step 100,000).

**Weight decay 0.3**: test accuracy before the cut 1.000 at the lowest, all at 0.95 from step 37,750 (median); 700,000 steps after the cut.

| fraction after the cut | +10,000 | +30,000 | +100,000 | +200,000 | +300,000 | +500,000 | +700,000 | lowest–highest at the end |
|---|---|---|---|---|---|---|---|---|
| 0.1866 | 0.999 | 0.999 | 0.999 | 0.999 | 0.998 | 0.998 | 0.998 | 0.997–0.999 |
| 0.1740 | 0.999 | 0.996 | 0.994 | 0.992 | 0.991 | 0.991 | 0.991 | 0.989–0.995 |
| 0.1600 | 0.992 | 0.979 | 0.969 | 0.963 | 0.961 | 0.960 | 0.960 | 0.952–0.964 |
| 0.1400 | 0.958 | 0.904 | 0.850 | 0.821 | 0.813 | 0.808 | 0.805 | 0.786–0.823 |
| 0.1200 | 0.842 | 0.681 | 0.530 | 0.467 | 0.451 | 0.444 | 0.441 | 0.424–0.473 |
| 0.1000 | 0.567 | 0.321 | 0.145 | 0.104 | 0.096 | 0.089 | 0.087 | 0.077–0.112 |

**Weight decay 1**: test accuracy before the cut 1.000 at the lowest, all at 0.95 from step 15,750 (median); 1,000,000 steps after the cut.

| fraction after the cut | +10,000 | +30,000 | +100,000 | +200,000 | +300,000 | +500,000 | +700,000 | +1,000,000 | lowest–highest at the end |
|---|---|---|---|---|---|---|---|---|---|
| 0.2099 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999–1.000 |
| 0.1993 | 1.000 | 0.999 | 0.999 | 1.000 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999–1.000 |
| 0.1866 | 0.998 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 0.994–0.999 |
| 0.1740 | 0.992 | 0.988 | 0.987 | 0.987 | 0.987 | 0.987 | 0.987 | 0.987 | 0.982–0.991 |
| 0.1600 | 0.968 | 0.957 | 0.953 | 0.952 | 0.952 | 0.952 | 0.952 | 0.952 | 0.944–0.959 |
| 0.1400 | 0.866 | 0.827 | 0.809 | 0.807 | 0.805 | 0.805 | 0.805 | 0.805 | 0.794–0.813 |
| 0.1200 | 0.616 | 0.530 | 0.496 | 0.488 | 0.486 | 0.486 | 0.486 | 0.486 | 0.450–0.494 |
| 0.1000 | 0.269 | 0.173 | 0.139 | 0.133 | 0.131 | 0.130 | 0.130 | 0.130 | 0.111–0.146 |
| 0.0800 | 0.054 | 0.018 | 0.008 | 0.007 | 0.007 | 0.006 | 0.006 | 0.006 | 0.004–0.009 |

**Weight decay 2**: test accuracy before the cut 1.000 at the lowest, all at 0.95 from step 18,000 (median); 400,000 steps after the cut.

| fraction after the cut | +10,000 | +30,000 | +100,000 | +200,000 | +300,000 | lowest–highest at the end |
|---|---|---|---|---|---|---|
| 0.1866 | 0.986 | 0.985 | 0.985 | 0.985 | 0.985 | 0.975–0.987 |
| 0.1740 | 0.967 | 0.962 | 0.960 | 0.962 | 0.962 | 0.945–0.967 |
| 0.1600 | 0.915 | 0.904 | 0.900 | 0.899 | 0.899 | 0.875–0.916 |
| 0.1400 | 0.760 | 0.738 | 0.727 | 0.724 | 0.725 | 0.673–0.760 |
| 0.1200 | 0.487 | 0.441 | 0.424 | 0.421 | 0.421 | 0.364–0.468 |
| 0.1000 | 0.189 | 0.148 | 0.133 | 0.133 | 0.133 | 0.113–0.153 |

**Weight decay 3**: test accuracy before the cut 0.841 at the lowest, not every network had reached 0.95 before the cut; 250,000 steps after the cut.

| fraction after the cut | +10,000 | +30,000 | +100,000 | +200,000 | lowest–highest at the end |
|---|---|---|---|---|---|
| 0.1866 | 0.637 | 0.641 | 0.659 | 0.657 | 0.609–0.730 |
| 0.1740 | 0.568 | 0.571 | 0.569 | 0.571 | 0.522–0.632 |
| 0.1600 | 0.454 | 0.445 | 0.444 | 0.443 | 0.399–0.494 |
| 0.1400 | 0.292 | 0.283 | 0.278 | 0.277 | 0.236–0.311 |
| 0.1200 | 0.146 | 0.134 | 0.132 | 0.132 | 0.108–0.148 |
| 0.1000 | 0.048 | 0.042 | 0.040 | 0.039 | 0.028–0.049 |

Keeping boundary against time after the cut:

| steps after the cut | wd 0.3: 0.95 | 0.5 | wd 1: 0.95 | 0.5 | wd 2: 0.95 | 0.5 | wd 3: 0.95 | 0.5 |
|---|---|---|---|---|---|---|---|---|
| +10,000 | 0.1387 | – | 0.1565 | 0.1133 | 0.1694 | 0.1210 | – | 0.1656 |
| +30,000 | 0.1523 | 0.1100 | 0.1589 | 0.1183 | 0.1710 | 0.1240 | – | 0.1661 |
| +50,000 | 0.1546 | 0.1136 | 0.1593 | 0.1195 | 0.1712 | 0.1245 | – | 0.1663 |
| +100,000 | 0.1567 | 0.1184 | 0.1595 | 0.1203 | 0.1716 | 0.1250 | – | 0.1663 |
| +150,000 | 0.1577 | 0.1210 | 0.1597 | 0.1206 | 0.1715 | 0.1251 | – | 0.1662 |
| +200,000 | 0.1581 | 0.1219 | 0.1598 | 0.1208 | 0.1714 | 0.1252 | – | 0.1662 |
| +250,000 | 0.1584 | 0.1224 | 0.1597 | 0.1208 | 0.1714 | 0.1252 | – | 0.1662 |
| +300,000 | 0.1585 | 0.1227 | 0.1597 | 0.1209 | 0.1714 | 0.1252 | – | – |
| +400,000 | 0.1586 | 0.1229 | 0.1597 | 0.1208 | 0.1713 | 0.1252 | – | – |
| +500,000 | 0.1587 | 0.1231 | 0.1597 | 0.1209 | – | – | – | – |
| +600,000 | 0.1587 | 0.1232 | 0.1597 | 0.1209 | – | – | – | – |
| +700,000 | 0.1587 | 0.1232 | 0.1597 | 0.1209 | – | – | – | – |
| +800,000 | – | – | 0.1597 | 0.1208 | – | – | – | – |
| +1,000,000 | – | – | 0.1597 | 0.1208 | – | – | – | – |

