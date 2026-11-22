# Is a swapped pair just a large perturbation?

320 forks; sd of ln t95 across the grid = 0.0510.

| kind | size | kept | rms d ln t95 | median drift @100 | median drift @300 | median drift @1000 | median drift @2000 | median drift @4000 |
|---|---|---|---|---|---|---|---|---|
| noise | 1e-06 | 0.90 | 0.0227 | 7.8e-07 | 4.4e-05 | 3.3e-04 | 1.1e-03 | 4.1e-03 |
| noise | 0.0001 | 0.87 | 0.0262 | 7.7e-06 | 1.3e-04 | 1.1e-03 | 2.2e-03 | 6.8e-03 |
| noise | 0.01 | 0.48 | 0.0520 | 7.3e-05 | 5.1e-04 | 2.4e-03 | 7.6e-03 | 2.5e-02 |
| swap | 1 | 0.71 | 0.0386 | 5.2e-05 | 3.1e-04 | 2.0e-03 | 4.6e-03 | 1.4e-02 |
| swap | 16 | 0.54 | 0.0489 | 1.1e-04 | 7.6e-04 | 3.1e-03 | 7.9e-03 | 3.4e-02 |
| swap | 256 | 0.09 | 0.0689 | 3.2e-04 | 1.2e-03 | 4.7e-03 | 1.2e-02 | 3.5e-02 |
| ulp | 0 | 0.95 | 0.0169 | 1.1e-08 | 9.0e-06 | 2.1e-04 | 6.7e-04 | 4.0e-03 |
| ulp | 100 | 0.96 | 0.0152 | 0.0e+00 | 3.4e-06 | 1.4e-04 | 6.6e-04 | 2.2e-03 |
| ulp | 1000 | 0.99 | 0.0060 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 7.7e-05 | 3.7e-04 |
| ulp | 10000 | 1.00 | 0.0012 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 |

Over the 256 forks perturbed before step 1000:

- step 1000: Spearman(drift, |d ln t95|) = 0.36 (2 forks with zero drift left out). ln|d| = -3.09 + 0.12 ln drift + kind; at equal drift, relative to noise: swap x1.28, ulp x0.58 (F = 6.6, permutation p = 0.001).
- step 2000: Spearman(drift, |d ln t95|) = 0.36 (2 forks with zero drift left out). ln|d| = -3.25 + 0.12 ln drift + kind; at equal drift, relative to noise: swap x1.31, ulp x0.57 (F = 8.2, permutation p = 0.001).
