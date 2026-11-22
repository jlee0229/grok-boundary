# Step 2: grokking boundary in train fraction

- f=0.100: 64 runs, cuda Tesla T4, 5592.6 s, last step 100000
- f=0.125: 64 runs, cuda Tesla T4, 5844.8 s, last step 100000
- f=0.150: 64 runs, cuda Tesla T4, 7518.2 s, last step 100000
- f=0.175: 64 runs, cuda Tesla T4, 8435.6 s, last step 100000
- f=0.200: 64 runs, cuda Tesla T4, 9518.2 s, last step 100000
- f=0.250: 64 runs, cuda Tesla T4, 6269.5 s, last step 54300, stopped early (all grokked and held for the patience window)
- f=0.300: 64 runs, cuda Tesla T4, 2899.5 s, last step 21200, stopped early (all grokked and held for the patience window)
- f=0.350: 64 runs, cuda Tesla T4, 2024.9 s, last step 13100, stopped early (all grokked and held for the patience window)
- f=0.400: 64 runs, cuda Tesla T4, 1764.5 s, last step 9900, stopped early (all grokked and held for the patience window)

## Share of runs grokked (test accuracy ≥ 0.95) by step T

| fraction | by 10,000 | by 25,000 | by 50,000 | by 100,000 | median t95 | t95 quartiles | median t_fit | median final test acc |
|---|---|---|---|---|---|---|---|---|
| 0.100 | 0/64 | 0/64 | 0/64 | 0/64 | >budget | >budget–>budget | 184 | 0.000 |
| 0.125 | 0/64 | 0/64 | 0/64 | 0/64 | >budget | >budget–>budget | 189 | 0.000 |
| 0.150 | 0/64 | 0/64 | 0/64 | 0/64 | >budget | >budget–>budget | 192 | 0.000 |
| 0.175 | 0/64 | 0/64 | 0/64 | 0/64 | >budget | >budget–>budget | 194 | 0.000 |
| 0.200 | 0/64 | 0/64 | 0/64 | 0/64 | >budget | >budget–>budget | 195 | 0.084 |
| 0.250 | 0/64 | 0/64 | 64/64 | 64/64 | 42,023 | 40,300–43,882 | 198 | 0.986 |
| 0.300 | 0/64 | 64/64 | 64/64 | 64/64 | 14,329 | 13,740–14,817 | 239 | 0.999 |
| 0.350 | 64/64 | 64/64 | 64/64 | 64/64 | 7,397 | 7,189–7,603 | 274 | 1.000 |
| 0.400 | 64/64 | 64/64 | 64/64 | 64/64 | 4,491 | 4,354–4,620 | 285 | 1.000 |

## Boundary: fraction at which 10% / 50% / 90% of runs have grokked by T

| T | f_10 | f_50 (95% CI, crossed bootstrap) | f_90 |
|---|---|---|---|
| 10,000 | – | between 0.300 (none grokked) and 0.350 (all grokked); every fraction is all-or-none, so the grid does not resolve it | – |
| 25,000 | – | between 0.250 (none grokked) and 0.300 (all grokked); every fraction is all-or-none, so the grid does not resolve it | – |
| 50,000 | – | between 0.200 (none grokked) and 0.250 (all grokked); every fraction is all-or-none, so the grid does not resolve it | – |
| 100,000 | – | between 0.200 (none grokked) and 0.250 (all grokked); every fraction is all-or-none, so the grid does not resolve it | – |

## Delay law

Fit to every run at fractions 0.25, 0.3, 0.35, 0.4: t95 = A (f − f_c)^(−γ) with f_c = 0.188 (0.181–0.194), γ = 1.83 (1.72–1.94); rms residual of ln t95 = 0.055 (95% intervals: crossed bootstrap).

| fraction | median t95 | fitted |
|---|---|---|
| 0.25 | 42,023 | 41,946 |
| 0.3 | 14,329 | 14,345 |
| 0.35 | 7,397 | 7,331 |
| 0.4 | 4,491 | 4,493 |

Boundary the fit predicts, f_50(T) = f_c + (A/T)^(1/γ):

| T | predicted f_50 (95% interval) |
|---|---|
| 10,000 | 0.325 (0.323–0.326) |
| 25,000 | 0.270 (0.269–0.272) |
| 50,000 | 0.244 (0.243–0.245) |
| 100,000 | 0.226 (0.225–0.228) |
| 1,000,000 | 0.198 (0.194–0.203) |

## Does a pair's speed carry over to the next (nested) fraction?

Spearman correlation of t95 between fractions 0.25, 0.3, 0.35, 0.4, averaged over pairs of fractions (0 = no carry-over):

- (mask, init) pairs: -0.00
- init averages: 0.29
- mask averages: -0.09

Init effects (% slower than the fraction's mean; rows = fractions, columns = inits 0, 1, 2, 3, 4, 5, 6, 7):

    0.25   -0.8  +4.8  -3.1  +0.7  +0.2  -1.1  -3.8  +3.2
    0.3    -4.2  +1.5  +0.9  +2.3  +2.5  -2.2  -3.5  +2.6
    0.35   -2.0  +1.3  +2.2  -0.9  -4.1  -0.2  +1.4  +2.3
    0.4    -1.8  -1.1  -1.6  +0.6  +0.9  +0.2  -1.0  +3.7

## Mask versus init

Share of the variance in log10 t95 from the mask, the init, and the rest (interaction + noise). With 8 levels and no real effect, a main effect's variance component is ~0%.

| fraction | outcome used | mask | init | rest | largest effects |
|---|---|---|---|---|---|
| 0.100 | 0/64 grokked | – | – | – | |
| 0.125 | 0/64 grokked | – | – | – | |
| 0.150 | 0/64 grokked | – | – | – | |
| 0.175 | 0/64 grokked | – | – | – | |
| 0.200 | 0/64 grokked | – | – | – | |
| 0.250 | all grokked: log10 t95 | 1% (p=0.395) | 5% (p=0.204) | 94% | slowest mask 6 (+6%), slowest init 1 (+5%) |
| 0.300 | all grokked: log10 t95 | 5% (p=0.197) | 17% (p=0.018) | 79% | slowest mask 7 (+3%), slowest init 7 (+3%) |
| 0.350 | all grokked: log10 t95 | 15% (p=0.027) | 12% (p=0.052) | 74% | slowest mask 2 (+3%), slowest init 7 (+2%) |
| 0.400 | all grokked: log10 t95 | 17% (p=0.016) | 8% (p=0.090) | 75% | slowest mask 4 (+3%), slowest init 7 (+4%) |

## Nested masks: does more data ever hurt?

- Pairs that grokked at one fraction but not at the next larger one: 0
- Pairs that grokked at both but more than 200 steps later at the larger fraction: 0 of 192

## Check against step 1 (same mask and init, fraction 0.4, first logged step ≥ 0.95)

| seed | step 1 (margin32) | step 2 |
|---|---|---|
| 0 | 4400 | 4400 |
| 1 | 4700 | 4700 |
| 2 | 4400 | 4400 |
| 3 | 4500 | 4500 |

Figures: p_grok.png (share grokked by T against fraction), t95_vs_frac.png (each (mask, init) pair across nested fractions), grid.png (8 x 8 mask-by-init grid of log10 t95 per fraction), curves.png (test accuracy of every run).
