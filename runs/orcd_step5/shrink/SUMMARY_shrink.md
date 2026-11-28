# Step 5 follow-up: shrinking the training set under a grokked network

Every run trains at the starting fraction until the cut, then on the first part of its training set only (the set its mask has at the target fraction). Test accuracy is on pairs never trained on. Medians over the copies of each target.

## p = 31, width 512: grokked at fraction 0.5956, cut at step 30,000

16 (mask, init) pairs; trained to step 530,000 (500,000 steps after the cut). Largest weight difference between a copy and its base run just before the cut: 0.0. Base runs (never cut): test accuracy 1.000 at the cut, 1.000 at the end.

| fraction after the cut | copies | test acc before the cut | +1,000 | +3,000 | +10,000 | +30,000 | +100,000 | +300,000 | +500,000 | copies ≥ 0.95 at +500,000 | from scratch at this fraction, same total steps | (step) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.4544 | 16 | 1.000 | 1.000 | 1.000 | 0.997 | 0.996 | 0.996 | 0.996 | 0.996 | 16/16 | 0.961 (16 runs) | 500,000 |
| 0.4315 | 16 | 1.000 | 1.000 | 0.997 | 0.995 | 0.992 | 0.992 | 0.991 | 0.991 | 16/16 | 0.863 (16 runs) | 500,000 |
| 0.4039 | 16 | 1.000 | 1.000 | 0.986 | 0.973 | 0.968 | 0.964 | 0.965 | 0.965 | 11/16 | 0.570 (16 runs) | 500,000 |
| 0.3700 | 16 | 1.000 | 0.997 | 0.951 | 0.905 | 0.877 | 0.870 | 0.866 | 0.865 | 0/16 | – | – |
| 0.3400 | 16 | 1.000 | 0.990 | 0.897 | 0.778 | 0.726 | 0.711 | 0.708 | 0.710 | 0/16 | – | – |
| 0.3100 | 16 | 1.000 | 0.967 | 0.775 | 0.587 | 0.521 | 0.497 | 0.495 | 0.496 | 0/16 | – | – |
| 0.2800 | 16 | 1.000 | 0.915 | 0.596 | 0.368 | 0.296 | 0.263 | 0.258 | 0.258 | 0/16 | – | – |
| 0.2500 | 16 | 1.000 | 0.807 | 0.374 | 0.171 | 0.113 | 0.091 | 0.085 | 0.085 | 0/16 | – | – |
| 0.2200 | 16 | 1.000 | 0.648 | 0.194 | 0.057 | 0.026 | 0.012 | 0.010 | 0.008 | 0/16 | – | – |
| 0.1900 | 16 | 1.000 | 0.458 | 0.081 | 0.014 | 0.005 | 0.000 | 0.000 | 0.000 | 0/16 | – | – |
| 0.1600 | 16 | 1.000 | 0.262 | 0.021 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0/16 | – | – |

At +500,000 steps the median of the cut copies crosses 0.95 at fraction 0.3987 (between 0.3700 and 0.4039) and 0.5 at fraction 0.3105 (between 0.3100 and 0.3400).

## p = 97, width 512: grokked at fraction 0.2955, cut at step 100,000

8 (mask, init) pairs; trained to step 1,100,000 (1,000,000 steps after the cut). Largest weight difference between a copy and its base run just before the cut: 0.0. Base runs (never cut): test accuracy 1.000 at the cut, 1.000 at the end.

| fraction after the cut | copies | test acc before the cut | +1,000 | +3,000 | +10,000 | +30,000 | +100,000 | +300,000 | +500,000 | +1,000,000 | copies ≥ 0.95 at +1,000,000 | from scratch at this fraction, same total steps | (step) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.2099 | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 8/8 | 0.841 (8 runs) | 1,000,000 |
| 0.1993 | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 8/8 | 0.445 (8 runs) | 1,000,000 |
| 0.1866 | 8 | 1.000 | 1.000 | 0.999 | 0.998 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 8/8 | 0.062 (8 runs) | 1,000,000 |
| 0.1740 | 8 | 1.000 | 1.000 | 0.998 | 0.992 | 0.988 | 0.987 | 0.987 | 0.987 | 0.987 | 8/8 | 0.001 (8 runs) | 1,000,000 |
| 0.1600 | 8 | 1.000 | 1.000 | 0.988 | 0.968 | 0.957 | 0.953 | 0.952 | 0.952 | 0.952 | 5/8 | 0.000 (8 runs) | 1,000,000 |
| 0.1400 | 8 | 1.000 | 0.997 | 0.948 | 0.866 | 0.827 | 0.809 | 0.805 | 0.805 | 0.805 | 0/8 | – | – |
| 0.1200 | 8 | 1.000 | 0.985 | 0.822 | 0.616 | 0.530 | 0.496 | 0.486 | 0.486 | 0.486 | 0/8 | – | – |
| 0.1000 | 8 | 1.000 | 0.927 | 0.550 | 0.269 | 0.173 | 0.139 | 0.131 | 0.130 | 0.130 | 0/8 | – | – |
| 0.0800 | 8 | 1.000 | 0.766 | 0.240 | 0.054 | 0.018 | 0.008 | 0.007 | 0.006 | 0.006 | 0/8 | – | – |

At +1,000,000 steps the median of the cut copies crosses 0.95 at fraction 0.1597 (between 0.1400 and 0.1600) and 0.5 at fraction 0.1208 (between 0.1200 and 0.1400).

## p = 197, width 1,040: grokked at fraction 0.2389, cut at step 50,000

4 (mask, init) pairs; trained to step 250,000 (200,000 steps after the cut). Largest weight difference between a copy and its base run just before the cut: 0.9801841974258423. Base runs (never cut): test accuracy 1.000 at the cut, 1.000 at the end.

| fraction after the cut | copies | test acc before the cut | +1,000 | +3,000 | +10,000 | +30,000 | +100,000 | copies ≥ 0.95 at +200,000 | from scratch at this fraction, same total steps | (step) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1400 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 4/4 | 0.258 (4 runs) | 208,000 |
| 0.1265 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 4/4 | 0.000 (4 runs) | 208,000 |
| 0.1120 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 4/4 | – | – |
| 0.0980 | 4 | 1.000 | 1.000 | 0.999 | 0.994 | 0.988 | 0.985 | 4/4 | – | – |
| 0.0840 | 4 | 1.000 | 1.000 | 0.991 | 0.940 | 0.883 | 0.857 | 0/4 | – | – |
| 0.0700 | 4 | 1.000 | 0.999 | 0.920 | 0.686 | 0.532 | 0.478 | 0/4 | – | – |
| 0.0560 | 4 | 1.000 | 0.981 | 0.664 | 0.264 | 0.122 | 0.087 | 0/4 | – | – |

At +200,000 steps the median of the cut copies crosses 0.95 at fraction 0.0944 (between 0.0840 and 0.0980) and 0.5 at fraction 0.0712 (between 0.0700 and 0.0840).

## p = 401, width 2,117: grokked at fraction 0.1865, cut at step 50,000

2 (mask, init) pairs; trained to step 150,000 so far (100,000 steps after the cut). Largest weight difference between a copy and its base run just before the cut: 0.8757116198539734. Base runs (never cut): test accuracy 1.000 at the cut, 1.000 at the end.

| fraction after the cut | copies | test acc before the cut | +1,000 | +3,000 | +10,000 | +30,000 | +100,000 | copies ≥ 0.95 at +100,000 | from scratch at this fraction, same total steps | (step) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0850 | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2/2 | – | – |
| 0.0720 | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2/2 | – | – |
| 0.0620 | 2 | 1.000 | 1.000 | 1.000 | 0.999 | 0.997 | 0.995 | 2/2 | – | – |
| 0.0540 | 2 | 1.000 | 1.000 | 1.000 | 0.987 | 0.950 | 0.927 | 0/2 | – | – |
| 0.0470 | 2 | 1.000 | 1.000 | 0.994 | 0.905 | 0.751 | 0.678 | 0/2 | – | – |
| 0.0400 | 2 | 1.000 | 1.000 | 0.953 | 0.662 | 0.406 | 0.318 | 0/2 | – | – |
| 0.0330 | 2 | 1.000 | 0.997 | 0.798 | 0.306 | 0.068 | 0.031 | 0/2 | – | – |

At +100,000 steps the median of the cut copies crosses 0.95 at fraction 0.0567 (between 0.0540 and 0.0620) and 0.5 at fraction 0.0435 (between 0.0400 and 0.0470).

## Both boundaries against p

"Finding" = the fraction at which from-scratch runs end at the level (analyze_long.py, at the longest budget run at that p). "Keeping" = the fraction down to which networks that grokked on more data stay at the level after a cut (above). – = not run, or the level is not bracketed by two fractions.

| p | width | from-scratch budget | finding, 0.95 | finding, 0.5 | steps after the cut | keeping, 0.95 | keeping, 0.5 | keeping / finding, 0.95 |
|---|---|---|---|---|---|---|---|---|
| 31 | 512 | 3,000,000 | 0.4522 | – | 500,000 | 0.3987 | 0.3105 | 0.88 |
| 97 | 512 | 3,000,000 | 0.2187 | 0.1996 | 1,000,000 | 0.1597 | 0.1208 | 0.73 |
| 197 | 1,040 | 1,500,000 | 0.1539 | 0.1358 | 200,000 | 0.0944 | 0.0712 | 0.61 |
| 401 | 2,117 | 1,000,000 | 0.1105 | 0.1029 | 100,000 so far | 0.0567 | 0.0435 | 0.51 |

Slope of ln fraction against ln p between neighbouring p, then over every p that has the measure, with each candidate scaling's rms miss in ln fraction at its best constant (0.03 is about 3%):

| measure | p used | neighbour slopes | slope over all | constant: rms | p^-1/3: rms | p^-1/2: rms | ln p / p: rms | p^-2/3: rms | 1/p: rms | best |
|---|---|---|---|---|---|---|---|---|---|---|
| finding, 0.95 | 31, 97, 197, 401 | -0.64, -0.50, -0.47 | -0.55 | 0.523 | 0.210 | 0.064 | 0.225 | 0.117 | 0.426 | p^-1/2 (c = 2.26) |
| finding, 0.5 | 97, 197, 401 | -0.54, -0.39 | -0.47 | 0.272 | 0.081 | 0.032 | 0.201 | 0.119 | 0.310 | p^-1/2 (c = 1.98) |
| keeping, 0.95 | 31, 97, 197, 401 | -0.80, -0.74, -0.72 | -0.76 | 0.721 | 0.406 | 0.249 | 0.041 | 0.093 | 0.225 | ln p / p (c = 3.57) |
| keeping, 0.5 | 31, 97, 197, 401 | -0.83, -0.75, -0.69 | -0.77 | 0.728 | 0.414 | 0.257 | 0.049 | 0.102 | 0.220 | ln p / p (c = 2.73) |

