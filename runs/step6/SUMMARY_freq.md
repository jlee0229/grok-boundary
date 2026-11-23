# Step 6, part 1: frequency use in the networks steps 1-3 already trained

p = 97 (48 frequencies), width 512, AdamW lr 1e-3. Medians over the runs of each row. Column definitions are at the top of analyze_freq.py.

## Weight decay and Adam eps, after 100,000 steps (train fraction 0.40, 4 seeds each)

| setting | runs | trained to | grokked | diag share | K_eff | K_10 | α min/max | K_clean | clean neurons | dead | per freq min | per freq med | phase | balance | |u|/|v| | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wd 0, eps 1e-06 | 4 | 100,000 | 0/4 | 0.0164 | 45.1 | 48 | 0.367 | 14.5 | 16 | 0 | 0 | 0 | 0.999 | 1.47 | 1 | 208 |
| wd 0, eps 1e-08 | 4 | 100,000 | 0/4 | 0.0204 | 44.7 | 48 | 0.327 | 19.5 | 22.5 | 0 | 0 | 0 | 0.999 | 1.56 | 1 | 233 |
| wd 0, eps 1e-12 | 4 | 100,000 | 0/4 | 0.0261 | 44.5 | 48 | 0.306 | 24 | 33 | 0 | 0 | 0.5 | 0.999 | 1.63 | 1 | 274 |
| wd 0.1, eps 1e-06 | 4 | 100,000 | 4/4 | 0.474 | 43.7 | 48 | 0.189 | 48 | 328 | 11.5 | 3 | 7 | 0.999 | 1.01 | 1 | 114 |
| wd 0.1, eps 1e-08 | 4 | 100,000 | 4/4 | 0.52 | 44.4 | 48 | 0.294 | 48 | 354 | 12 | 4 | 7 | 0.999 | 1.02 | 1 | 132 |
| wd 0.1, eps 1e-12 | 4 | 100,000 | 4/4 | 0.581 | 45.8 | 48 | 0.379 | 48 | 362 | 9 | 4.5 | 7.5 | 0.999 | 1.02 | 1 | 161 |
| wd 1, eps 1e-06 | 4 | 100,000 | 4/4 | 0.604 | 47.1 | 48 | 0.522 | 48 | 506 | 0 | 7 | 10.5 | 1 | 1.16 | 1 | 101 |
| wd 1, eps 1e-08 | 4 | 100,000 | 4/4 | 0.665 | 47.4 | 48 | 0.559 | 48 | 510 | 0 | 7 | 11 | 1 | 1.19 | 1 | 119 |
| wd 1, eps 1e-12 | 4 | 100,000 | 4/4 | 0.73 | 47.4 | 48 | 0.632 | 48 | 511 | 0 | 7.5 | 11 | 1 | 1.24 | 1 | 150 |

## More training: the same four runs just after grokking and at 100,000 steps

Step 2's runs at fraction 0.40 with mask seed = init seed (0-3) are the same trajectories as step 1's weight-decay-1, eps-1e-8 runs (their grokking steps matched exactly). Step 2 stopped 5,000 steps after the last run grokked; step 1 trained on to 100,000.

| setting | runs | trained to | grokked | diag share | K_eff | K_10 | α min/max | K_clean | clean neurons | dead | per freq min | per freq med | phase | balance | |u|/|v| | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| just after grokking (step 2) | 4 | 9,900 | 4/4 | 0.493 | 45.7 | 48 | 0.339 | 48 | 368 | 0 | 4 | 8 | 0.999 | 1.21 | 1 | 123 |
| at 100,000 steps (step 1) | 4 | 100,000 | 4/4 | 0.665 | 47.4 | 48 | 0.559 | 48 | 510 | 0 | 7 | 11 | 1 | 1.19 | 1 | 119 |

Per seed, K_eff / K_clean / clean neurons / L2 norm:

- seed 0: at step 9,900: 45.3 / 48 / 365 / 123.1; at step 100,000: 47.4 / 48 / 508 / 119.2
- seed 1: at step 9,900: 45.9 / 48 / 369 / 123.2; at step 100,000: 47.1 / 48 / 511 / 119.1
- seed 2: at step 9,900: 45.6 / 48 / 368 / 123.0; at step 100,000: 47.5 / 48 / 511 / 119.1
- seed 3: at step 9,900: 46.5 / 48 / 374 / 122.7; at step 100,000: 47.4 / 48 / 510 / 119.0

## Train fraction (weight decay 1; grokked runs were stopped 5,000 steps after the last one grokked)

For runs that did not grok, K_eff, K_10 and α min/max only describe the memorized training pairs (their logits are a spike at the right answer, which is flat in frequency by construction, with a tiny diag share). Read diag share and the clean-neuron counts there.

| setting | runs | trained to | grokked | diag share | K_eff | K_10 | α min/max | K_clean | clean neurons | dead | per freq min | per freq med | phase | balance | |u|/|v| | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fraction 0.100 | 64 | 100,000 | 0/64 | 0.00111 | 47.5 | 48 | 0.611 | 0 | 0 | 0 | 0 | 0 | nan | 1.14 | 0.999 | 103 |
| fraction 0.150 | 64 | 100,000 | 0/64 | 0.00549 | 42.2 | 48 | 0.283 | 13.5 | 15 | 0 | 0 | 0 | 0.999 | 1.17 | 1 | 117 |
| fraction 0.200 | 64 | 100,000 | 0/64 | 0.0797 | 43.4 | 48 | 0.179 | 47 | 146 | 0 | 0 | 3 | 0.999 | 1.18 | 1 | 121 |
| fraction 0.250 | 64 | 54,300 | 64/64 | 0.269 | 46.1 | 48 | 0.374 | 48 | 289 | 0 | 3 | 6 | 0.999 | 1.2 | 1 | 119 |
| fraction 0.300 | 64 | 21,200 | 64/64 | 0.334 | 45.7 | 48 | 0.322 | 48 | 302 | 0 | 3 | 6 | 0.999 | 1.21 | 1 | 122 |
| fraction 0.350 | 64 | 13,100 | 64/64 | 0.414 | 45.6 | 48 | 0.327 | 48 | 334 | 0 | 3 | 7 | 0.999 | 1.21 | 1 | 123 |
| fraction 0.400 | 64 | 9,900 | 64/64 | 0.495 | 45.5 | 48 | 0.303 | 48 | 372 | 0 | 3 | 8 | 0.999 | 1.21 | 1 | 123 |

## Weight decay at fraction 0.30 (masks 0-7 x inits 0-7)

| setting | runs | trained to | grokked | diag share | K_eff | K_10 | α min/max | K_clean | clean neurons | dead | per freq min | per freq med | phase | balance | |u|/|v| | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wd 0.5 | 64 | 29,600 | 64/64 | 0.317 | 44.1 | 48 | 0.216 | 48 | 250 | 0 | 2 | 5 | 0.999 | 1.08 | 1 | 126 |
| wd 1 | 64 | 21,100 | 64/64 | 0.332 | 45.7 | 48 | 0.319 | 48 | 302 | 0 | 3 | 6 | 0.999 | 1.21 | 1 | 122 |
| wd 2 | 64 | 24,300 | 64/64 | 0.295 | 46.2 | 48 | 0.381 | 48 | 355 | 0 | 4 | 7 | 0.999 | 1.44 | 1 | 119 |

## Within the 256 runs at fraction 0.30: Spearman of end-state measures with ln t95

(These are measured ~5,000 steps after the slowest run of a batch grokked, so they describe the state reached, not a prediction.)

K_eff: -0.24, K_clean: -0.06, clean neurons: -0.66, diag share: -0.77, balance: -0.53, L2 norm: +0.83

## Extremes over all grokked runs

664 grokked runs (of 676 loaded for the tables above; some appear in two tables). Smallest K_10: 47 of 48; smallest K_eff: 41.6; smallest K_clean: 47; smallest α min/max: 0.041; smallest diag share: 0.246; phase relation between 0.9986 and 0.9997.
