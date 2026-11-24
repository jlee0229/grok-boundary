# Step 6, part 4: frequency use over training time

Medians over the first 4 runs of each batch (fewer if the batch has fewer). Shares are of the (p − 1)/2 frequencies or of the hidden units. "above 10%" = frequencies whose amplitude is more than a tenth of the strongest one's. Definitions: analyze_freq.py.

## freqtime: p = 197 (98 frequencies), width 1,040, train fraction 0.2389

Median t95 of the measured runs: 10,345.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 12,500 | 4/4 | 0.998 | 0.197 | 0.82 | 0.97 | 0.038 | 0.98 | 0.31 | 0.13 | 1.11 | 186.6 |
| 25,000 | 4/4 | 1.000 | 0.381 | 0.92 | 1.00 | 0.160 | 1.00 | 0.55 | 0.83 | 1.14 | 173.5 |
| 50,000 | 4/4 | 1.000 | 0.483 | 0.97 | 1.00 | 0.353 | 1.00 | 0.72 | 0.88 | 1.15 | 170.5 |
| 100,000 | 4/4 | 1.000 | 0.522 | 0.98 | 1.00 | 0.475 | 1.00 | 0.81 | 0.88 | 1.14 | 169.9 |
| 150,000 | 4/4 | 1.000 | 0.531 | 0.98 | 1.00 | 0.500 | 1.00 | 0.84 | 0.88 | 1.14 | 169.7 |

## freqtime: p = 401 (200 frequencies), width 512, train fraction 0.2141

Median t95 of the measured runs: 16,777.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 19,000 | 4/4 | 0.987 | 0.155 | 0.43 | 0.56 | 0.000 | 0.58 | 0.39 | 0.12 | 1.15 | 284.2 |
| 38,000 | 4/4 | 1.000 | 0.290 | 0.53 | 0.69 | 0.000 | 0.71 | 0.69 | 0.90 | 1.24 | 258.7 |
| 75,000 | 4/4 | 1.000 | 0.317 | 0.59 | 0.75 | 0.000 | 0.76 | 0.80 | 0.90 | 1.23 | 254.3 |
| 150,000 | 4/4 | 1.000 | 0.327 | 0.63 | 0.79 | 0.000 | 0.79 | 0.86 | 0.91 | 1.22 | 252.7 |

## freqtime: p = 401 (200 frequencies), width 2,117, train fraction 0.1634

Median t95 of the measured runs: 16,047.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 18,000 | 4/4 | 0.994 | 0.130 | 0.62 | 0.74 | 0.010 | 0.80 | 0.15 | 0.05 | 1.07 | 276.8 |
| 36,000 | 4/4 | 1.000 | 0.268 | 0.78 | 0.95 | 0.002 | 0.97 | 0.31 | 0.05 | 1.02 | 251.9 |
| 75,000 | 4/4 | 1.000 | 0.356 | 0.88 | 0.98 | 0.002 | 0.99 | 0.42 | 0.06 | 1.01 | 246.5 |
| 150,000 | 4/4 | 1.000 | 0.386 | 0.91 | 0.99 | 0.094 | 1.00 | 0.46 | 0.07 | 1.01 | 245.4 |

## long: p = 31 (15 frequencies), width 512, train fraction 0.4039

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.010 | 0.173 | 0.99 | 1.00 | 0.754 | 1.00 | 0.36 | 0.39 | 1.16 | 66.2 |
| 30,000 | 0/4 | 0.265 | 0.287 | 1.00 | 1.00 | 0.785 | 1.00 | 0.57 | 0.69 | 1.16 | 64.2 |
| 100,000 | 0/4 | 0.494 | 0.342 | 1.00 | 1.00 | 0.804 | 1.00 | 0.69 | 0.78 | 1.16 | 63.5 |
| 300,000 | 0/4 | 0.542 | 0.351 | 1.00 | 1.00 | 0.819 | 1.00 | 0.71 | 0.79 | 1.16 | 63.4 |
| 1,000,000 | 0/4 | 0.552 | 0.354 | 1.00 | 1.00 | 0.819 | 1.00 | 0.72 | 0.79 | 1.16 | 63.4 |
| 3,000,000 | 0/4 | 0.554 | 0.354 | 1.00 | 1.00 | 0.819 | 1.00 | 0.72 | 0.79 | 1.16 | 63.4 |

## long: p = 31 (15 frequencies), width 512, train fraction 0.4315

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.127 | 0.259 | 0.99 | 1.00 | 0.754 | 1.00 | 0.47 | 0.50 | 1.17 | 66.4 |
| 30,000 | 0/4 | 0.612 | 0.377 | 1.00 | 1.00 | 0.832 | 1.00 | 0.67 | 0.79 | 1.16 | 64.5 |
| 100,000 | 0/4 | 0.812 | 0.427 | 1.00 | 1.00 | 0.831 | 1.00 | 0.78 | 0.82 | 1.16 | 63.9 |
| 300,000 | 0/4 | 0.826 | 0.435 | 1.00 | 1.00 | 0.843 | 1.00 | 0.80 | 0.82 | 1.16 | 63.8 |
| 1,000,000 | 0/4 | 0.839 | 0.439 | 1.00 | 1.00 | 0.852 | 1.00 | 0.81 | 0.82 | 1.16 | 63.7 |
| 3,000,000 | 0/4 | 0.838 | 0.439 | 1.00 | 1.00 | 0.851 | 1.00 | 0.81 | 0.82 | 1.16 | 63.7 |

## long: p = 31 (15 frequencies), width 512, train fraction 0.4544

Median t95 of the measured runs: 92,281.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.370 | 0.328 | 1.00 | 1.00 | 0.797 | 1.00 | 0.54 | 0.60 | 1.17 | 66.5 |
| 30,000 | 0/4 | 0.872 | 0.458 | 1.00 | 1.00 | 0.821 | 1.00 | 0.74 | 0.82 | 1.17 | 64.7 |
| 100,000 | 2/4 | 0.950 | 0.506 | 1.00 | 1.00 | 0.844 | 1.00 | 0.85 | 0.84 | 1.17 | 64.1 |
| 300,000 | 4/4 | 0.959 | 0.510 | 1.00 | 1.00 | 0.843 | 1.00 | 0.86 | 0.84 | 1.16 | 64.1 |
| 1,000,000 | 4/4 | 0.962 | 0.511 | 1.00 | 1.00 | 0.839 | 1.00 | 0.86 | 0.84 | 1.16 | 64.1 |
| 3,000,000 | 4/4 | 0.962 | 0.511 | 1.00 | 1.00 | 0.839 | 1.00 | 0.86 | 0.84 | 1.16 | 64.1 |

## long: p = 97 (48 frequencies), width 512, train fraction 0.1600

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.003 | 0.98 | 1.00 | 0.465 | 0.03 | 0.00 | 0.10 | 1.18 | 122.9 |
| 30,000 | 0/4 | 0.000 | 0.005 | 0.93 | 1.00 | 0.361 | 0.14 | 0.01 | 0.10 | 1.18 | 120.7 |
| 100,000 | 0/4 | 0.000 | 0.008 | 0.88 | 1.00 | 0.273 | 0.44 | 0.04 | 0.11 | 1.18 | 119.1 |
| 300,000 | 0/4 | 0.000 | 0.011 | 0.86 | 1.00 | 0.212 | 0.59 | 0.07 | 0.11 | 1.17 | 118.2 |
| 1,000,000 | 0/4 | 0.000 | 0.012 | 0.86 | 1.00 | 0.215 | 0.61 | 0.08 | 0.11 | 1.17 | 117.9 |
| 3,000,000 | 0/4 | 0.000 | 0.012 | 0.86 | 1.00 | 0.215 | 0.61 | 0.08 | 0.11 | 1.17 | 117.9 |

## long: p = 97 (48 frequencies), width 512, train fraction 0.1740

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.004 | 0.96 | 1.00 | 0.413 | 0.05 | 0.01 | 0.10 | 1.19 | 126.3 |
| 30,000 | 0/4 | 0.000 | 0.008 | 0.88 | 1.00 | 0.296 | 0.36 | 0.04 | 0.11 | 1.19 | 123.5 |
| 100,000 | 0/4 | 0.000 | 0.020 | 0.86 | 1.00 | 0.214 | 0.78 | 0.11 | 0.12 | 1.18 | 120.6 |
| 300,000 | 0/4 | 0.001 | 0.026 | 0.88 | 1.00 | 0.178 | 0.89 | 0.14 | 0.12 | 1.18 | 119.5 |
| 1,000,000 | 0/4 | 0.001 | 0.031 | 0.88 | 1.00 | 0.163 | 0.92 | 0.16 | 0.12 | 1.17 | 119.0 |
| 3,000,000 | 0/4 | 0.001 | 0.031 | 0.88 | 1.00 | 0.162 | 0.92 | 0.16 | 0.12 | 1.17 | 119.0 |

## long: p = 97 (48 frequencies), width 512, train fraction 0.1866

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.006 | 0.92 | 1.00 | 0.356 | 0.18 | 0.02 | 0.11 | 1.20 | 128.8 |
| 30,000 | 0/4 | 0.000 | 0.015 | 0.80 | 1.00 | 0.200 | 0.48 | 0.06 | 0.12 | 1.19 | 125.3 |
| 100,000 | 0/4 | 0.001 | 0.035 | 0.86 | 1.00 | 0.154 | 0.89 | 0.16 | 0.12 | 1.18 | 121.7 |
| 300,000 | 0/4 | 0.017 | 0.055 | 0.91 | 1.00 | 0.142 | 0.96 | 0.24 | 0.13 | 1.17 | 119.6 |
| 1,000,000 | 0/4 | 0.035 | 0.065 | 0.91 | 1.00 | 0.134 | 0.98 | 0.27 | 0.14 | 1.17 | 118.9 |
| 3,000,000 | 0/4 | 0.036 | 0.065 | 0.91 | 1.00 | 0.134 | 0.98 | 0.27 | 0.14 | 1.17 | 118.9 |

## long: p = 97 (48 frequencies), width 512, train fraction 0.1993

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.008 | 0.89 | 1.00 | 0.286 | 0.25 | 0.03 | 0.11 | 1.20 | 131.2 |
| 30,000 | 0/4 | 0.000 | 0.027 | 0.82 | 1.00 | 0.179 | 0.73 | 0.12 | 0.12 | 1.19 | 126.1 |
| 100,000 | 0/4 | 0.057 | 0.072 | 0.90 | 1.00 | 0.209 | 0.99 | 0.27 | 0.14 | 1.18 | 120.9 |
| 300,000 | 0/4 | 0.321 | 0.114 | 0.93 | 1.00 | 0.216 | 1.00 | 0.38 | 0.16 | 1.17 | 118.4 |
| 1,000,000 | 0/4 | 0.465 | 0.132 | 0.94 | 1.00 | 0.291 | 1.00 | 0.43 | 0.18 | 1.17 | 117.6 |
| 3,000,000 | 0/4 | 0.466 | 0.132 | 0.94 | 1.00 | 0.290 | 1.00 | 0.43 | 0.18 | 1.17 | 117.6 |

## long: p = 97 (48 frequencies), width 512, train fraction 0.2046

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.009 | 0.89 | 1.00 | 0.269 | 0.31 | 0.03 | 0.11 | 1.21 | 132.1 |
| 30,000 | 0/4 | 0.001 | 0.036 | 0.85 | 1.00 | 0.169 | 0.85 | 0.15 | 0.13 | 1.19 | 126.1 |
| 100,000 | 0/4 | 0.177 | 0.094 | 0.92 | 1.00 | 0.266 | 1.00 | 0.32 | 0.15 | 1.17 | 120.4 |
| 300,000 | 0/4 | 0.537 | 0.139 | 0.94 | 1.00 | 0.322 | 1.00 | 0.43 | 0.19 | 1.17 | 118.2 |
| 1,000,000 | 0/4 | 0.701 | 0.163 | 0.95 | 1.00 | 0.319 | 1.00 | 0.48 | 0.23 | 1.17 | 117.2 |
| 3,000,000 | 0/4 | 0.701 | 0.163 | 0.95 | 1.00 | 0.320 | 1.00 | 0.48 | 0.23 | 1.17 | 117.2 |

## long: p = 97 (48 frequencies), width 512, train fraction 0.2099

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.010 | 0.90 | 1.00 | 0.316 | 0.31 | 0.03 | 0.11 | 1.21 | 133.2 |
| 30,000 | 0/4 | 0.002 | 0.039 | 0.85 | 1.00 | 0.144 | 0.85 | 0.15 | 0.13 | 1.19 | 126.9 |
| 100,000 | 0/4 | 0.336 | 0.115 | 0.93 | 1.00 | 0.153 | 0.99 | 0.36 | 0.17 | 1.17 | 120.3 |
| 300,000 | 0/4 | 0.737 | 0.170 | 0.95 | 1.00 | 0.317 | 1.00 | 0.47 | 0.26 | 1.17 | 117.9 |
| 1,000,000 | 0/4 | 0.809 | 0.185 | 0.95 | 1.00 | 0.317 | 1.00 | 0.50 | 0.52 | 1.18 | 117.4 |
| 3,000,000 | 0/4 | 0.808 | 0.185 | 0.95 | 1.00 | 0.317 | 1.00 | 0.50 | 0.52 | 1.18 | 117.4 |

## long: p = 97 (48 frequencies), width 512, train fraction 0.2205

Median t95 of the measured runs: 362,119.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.014 | 0.86 | 1.00 | 0.232 | 0.40 | 0.05 | 0.12 | 1.21 | 134.7 |
| 30,000 | 0/4 | 0.022 | 0.059 | 0.87 | 1.00 | 0.155 | 0.96 | 0.21 | 0.14 | 1.19 | 126.6 |
| 100,000 | 0/4 | 0.764 | 0.171 | 0.95 | 1.00 | 0.332 | 1.00 | 0.45 | 0.23 | 1.17 | 119.3 |
| 300,000 | 2/4 | 0.946 | 0.226 | 0.97 | 1.00 | 0.421 | 1.00 | 0.56 | 0.80 | 1.20 | 117.4 |
| 465,500 | 4/4 | 0.955 | 0.232 | 0.97 | 1.00 | 0.395 | 1.00 | 0.57 | 0.81 | 1.20 | 117.2 |

## long: p = 197 (98 frequencies), width 1,040, train fraction 0.1265

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.001 | 0.97 | 1.00 | 0.366 | 0.01 | 0.00 | 0.06 | 1.15 | 194.4 |
| 30,000 | 0/4 | 0.000 | 0.004 | 0.66 | 1.00 | 0.154 | 0.15 | 0.01 | 0.06 | 1.15 | 189.8 |
| 100,000 | 0/4 | 0.000 | 0.015 | 0.62 | 0.82 | 0.088 | 0.47 | 0.06 | 0.06 | 1.14 | 184.0 |
| 300,000 | 0/4 | 0.001 | 0.025 | 0.68 | 0.78 | 0.072 | 0.65 | 0.09 | 0.06 | 1.14 | 180.6 |
| 1,000,000 | 0/4 | 0.002 | 0.029 | 0.72 | 0.80 | 0.065 | 0.73 | 0.11 | 0.06 | 1.13 | 179.3 |
| 1,500,000 | 0/4 | 0.002 | 0.029 | 0.72 | 0.80 | 0.065 | 0.73 | 0.11 | 0.06 | 1.13 | 179.3 |

## long: p = 197 (98 frequencies), width 1,040, train fraction 0.1400

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.002 | 0.92 | 1.00 | 0.228 | 0.02 | 0.00 | 0.06 | 1.16 | 200.7 |
| 30,000 | 0/4 | 0.000 | 0.010 | 0.61 | 1.00 | 0.111 | 0.33 | 0.04 | 0.06 | 1.15 | 193.4 |
| 100,000 | 0/4 | 0.022 | 0.044 | 0.73 | 0.80 | 0.059 | 0.80 | 0.13 | 0.07 | 1.13 | 182.5 |
| 300,000 | 0/4 | 0.441 | 0.084 | 0.82 | 0.96 | 0.039 | 0.96 | 0.22 | 0.07 | 1.12 | 175.8 |
| 1,000,000 | 0/4 | 0.758 | 0.109 | 0.87 | 0.99 | 0.104 | 0.99 | 0.28 | 0.08 | 1.11 | 173.0 |
| 1,500,000 | 0/4 | 0.780 | 0.112 | 0.88 | 0.99 | 0.105 | 0.99 | 0.28 | 0.08 | 1.11 | 172.7 |

## long: p = 401 (200 frequencies), width 2,117, train fraction 0.1009

Most measured runs have not grokked.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.001 | 0.94 | 1.00 | 0.429 | 0.00 | 0.00 | 0.03 | 1.13 | 308.3 |
| 30,000 | 0/4 | 0.000 | 0.003 | 0.37 | 0.28 | 0.079 | 0.05 | 0.00 | 0.03 | 1.13 | 301.1 |
| 100,000 | 0/4 | 0.000 | 0.016 | 0.36 | 0.27 | 0.030 | 0.27 | 0.03 | 0.03 | 1.12 | 287.7 |
| 300,000 | 0/4 | 0.049 | 0.043 | 0.49 | 0.54 | 0.022 | 0.54 | 0.07 | 0.03 | 1.10 | 272.4 |
| 1,000,000 | 0/4 | 0.380 | 0.063 | 0.56 | 0.67 | 0.015 | 0.67 | 0.10 | 0.04 | 1.09 | 264.6 |

## long: p = 401 (200 frequencies), width 2,117, train fraction 0.1111

Median t95 of the measured runs: 222,655.

| step | grokked | test acc | diag share | K_eff, share of all | above 10%, share | weakest / strongest α | with a clean neuron, share | clean neurons, share of width | top-frequency share of the median neuron | balance | L2 norm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0/4 | 0.000 | 0.001 | 0.69 | 0.52 | 0.086 | 0.01 | 0.00 | 0.03 | 1.13 | 317.5 |
| 30,000 | 0/4 | 0.000 | 0.010 | 0.34 | 0.19 | 0.040 | 0.19 | 0.02 | 0.03 | 1.13 | 303.5 |
| 100,000 | 0/4 | 0.231 | 0.060 | 0.50 | 0.56 | 0.016 | 0.56 | 0.08 | 0.04 | 1.10 | 274.9 |
| 289,500 | 4/4 | 0.984 | 0.114 | 0.68 | 0.85 | 0.009 | 0.85 | 0.16 | 0.04 | 1.06 | 256.9 |

