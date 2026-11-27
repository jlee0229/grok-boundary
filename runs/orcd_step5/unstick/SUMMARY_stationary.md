# Is a stuck network at a fixed point of AdamW, and of which objective?

Full-batch AdamW stops where, for every weight, -g = R'(w) with R(w) = (eps / wd) (-wd |w| - ln(1 - wd |w|)): a stationary point of J = loss + sum of R. The learning rate is not in that condition. "Fixed-point error" is |(-g) - R'| / |R'| over the output weights. (Derivation at the top of analyze_stationary.py.)

## Stuck networks against cut networks, on the same training pairs

From scratch = trained at this fraction from the start (the long runs). Cut = grokked on more data, then cut to the same pairs (same mask and init). Medians over the networks; loss, penalty and J in units of 1e-6.

| p | train fraction | networks | from scratch: loss | penalty | J | fixed-point error | cut: loss | penalty | J | fixed-point error | J, cut minus from scratch | cut lower in |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 97 | 0.2099 | 8 | 7.50 | 92.8 | 100.3 | 0.0002 | 6.55 | 85.7 | 92.2 | 0.0001 | -8.3 (-8%) | 8 of 8 |
| 97 | 0.1993 | 8 | 7.67 | 93.9 | 101.6 | 0.0002 | 6.48 | 84.7 | 91.1 | 0.0001 | -10.5 (-10%) | 8 of 8 |
| 97 | 0.1866 | 8 | 7.84 | 95.0 | 102.8 | 0.0002 | 6.37 | 83.2 | 89.6 | 0.0001 | -13.4 (-13%) | 8 of 8 |
| 97 | 0.174 | 8 | 7.92 | 95.4 | 103.4 | 0.0003 | 6.25 | 81.7 | 87.9 | 0.0001 | -15.6 (-15%) | 8 of 8 |
| 97 | 0.16 | 8 | 7.75 | 93.4 | 101.1 | 0.0003 | 6.09 | 79.6 | 85.7 | 0.0002 | -15.4 (-15%) | 8 of 8 |

Input weights and the bound, same networks (medians):

| p | train fraction | from scratch: median (-g) / R' on input weights | pre-activations at the kink | largest weight x wd | cut: median (-g) / R' | at the kink | largest weight x wd |
|---|---|---|---|---|---|---|---|
| 97 | 0.2099 | 1.000 | 0.163 | 0.67 | 1.000 | 0.198 | 0.62 |
| 97 | 0.1993 | 1.000 | 0.152 | 0.68 | 1.000 | 0.192 | 0.62 |
| 97 | 0.1866 | 1.000 | 0.139 | 0.69 | 1.000 | 0.183 | 0.62 |
| 97 | 0.174 | 1.000 | 0.127 | 0.70 | 1.000 | 0.174 | 0.62 |
| 97 | 0.16 | 1.000 | 0.121 | 0.69 | 1.000 | 0.165 | 0.62 |

Per neuron, same networks (medians over the networks of each network's median neuron). Squared norm = a neuron's input and output weights together; surcharge = its penalty divided by what a plain L2 penalty (eps wd w^2 / 2) would charge:

| p | train fraction | from scratch: single-frequency neurons | their squared norm | surcharge | the others: squared norm | surcharge | share of the penalty on single-frequency neurons | cut: single-frequency neurons | squared norm | surcharge | the others: squared norm | surcharge | share of the penalty |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 97 | 0.2099 | 274 | 35.8 | 1.40 | 16.4 | 1.25 | 0.73 | 472 | 26.5 | 1.33 | 11.4 | 1.21 | 0.97 |
| 97 | 0.1993 | 220 | 37.8 | 1.41 | 18.9 | 1.27 | 0.63 | 468 | 26.3 | 1.32 | 12.2 | 1.22 | 0.96 |
| 97 | 0.1866 | 152 | 40.4 | 1.43 | 21.7 | 1.30 | 0.46 | 467 | 25.8 | 1.32 | 12.9 | 1.23 | 0.96 |
| 97 | 0.174 | 89 | 41.8 | 1.44 | 24.5 | 1.32 | 0.28 | 464 | 25.3 | 1.32 | 13.7 | 1.23 | 0.95 |
| 97 | 0.16 | 40 | 41.2 | 1.44 | 25.9 | 1.33 | 0.13 | 458 | 24.8 | 1.31 | 14.7 | 1.24 | 0.94 |

## The straight line from a stuck network to its cut twin

Weights (1 - t) x stuck + t x cut. Medians over the pairs of networks; held-out = pairs neither network trained on. A straight line is the crudest path, so the rise in between is an upper limit on the barrier.

- p = 97, fraction 0.2099: training loss 7.5e-06 at the stuck end, 6.6e-06 at the cut end, highest 0.19 at t = 0.5 (24,804 times the stuck end); lowest training accuracy on the line 1.000; held-out accuracy 0.84, 0.49, 0.36, 0.90, 1.00, 1.00 at t = 0, 0.3, 0.5, 0.7, 0.9, 1.
- p = 97, fraction 0.1993: training loss 7.7e-06 at the stuck end, 6.5e-06 at the cut end, highest 0.18 at t = 0.5 (23,860 times the stuck end); lowest training accuracy on the line 1.000; held-out accuracy 0.48, 0.21, 0.20, 0.82, 1.00, 1.00 at t = 0, 0.3, 0.5, 0.7, 0.9, 1.
- p = 97, fraction 0.1866: training loss 7.8e-06 at the stuck end, 6.4e-06 at the cut end, highest 0.17 at t = 0.5 (21,278 times the stuck end); lowest training accuracy on the line 1.000; held-out accuracy 0.06, 0.03, 0.07, 0.68, 0.99, 1.00 at t = 0, 0.3, 0.5, 0.7, 0.9, 1.
- p = 97, fraction 0.174: training loss 7.9e-06 at the stuck end, 6.2e-06 at the cut end, highest 0.15 at t = 0.5 (19,227 times the stuck end); lowest training accuracy on the line 1.000; held-out accuracy 0.00, 0.00, 0.02, 0.51, 0.97, 0.99 at t = 0, 0.3, 0.5, 0.7, 0.9, 1.
- p = 97, fraction 0.16: training loss 7.7e-06 at the stuck end, 6.1e-06 at the cut end, highest 0.15 at t = 0.5 (19,019 times the stuck end); lowest training accuracy on the line 1.000; held-out accuracy 0.00, 0.00, 0.00, 0.31, 0.91, 0.95 at t = 0, 0.3, 0.5, 0.7, 0.9, 1.

## The unstick batches: each network before and after, at the settings it was continued with

J at the start is the network it started from, scored with the condition's own weight decay and eps (the objective the continued run then descends). "Beyond the bound": the starting network has a weight larger than 1 / wd, where the penalty is infinite. With minibatches the fixed-point condition does not apply (the gradient is noisy), so a large error there is expected. Medians over the networks; J in units of 1e-6.

| p | train fraction | condition | J at the start | J at the end | change | lower in | fixed-point error at the end | largest weight x wd at the end | test accuracy at the start | at the end |
|---|---|---|---|---|---|---|---|---|---|---|
| 97 | 0.16 _wd | control | 101.3 | 101.3 | +0.00 | 4 of 8 | 0.0003 | 0.69 | 0.000 | 0.000 |
| 97 | 0.16 _wd | wd 0.1 | 14.9 | 8.7 | -6.21 | 8 of 8 | 0.0078 | 0.14 | 0.000 | 0.001 |
| 97 | 0.16 _wd | wd 0.2 | 22.4 | 17.1 | -5.25 | 8 of 8 | 0.0057 | 0.25 | 0.000 | 0.001 |
| 97 | 0.16 _wd | wd 0.3 | 30.2 | 25.8 | -4.43 | 8 of 8 | 0.0043 | 0.33 | 0.000 | 0.000 |
| 97 | 0.16 _wd | wd 0.5 | 47.4 | 44.5 | -2.84 | 8 of 8 | 0.0024 | 0.47 | 0.000 | 0.000 |
| 97 | 0.16 _wd | wd 0.7 | 66.7 | 65.2 | -1.44 | 8 of 8 | 0.0006 | 0.57 | 0.000 | 0.000 |
| 97 | 0.174 _wd | control | 103.2 | 103.2 | +0.00 | 4 of 8 | 0.0003 | 0.69 | 0.002 | 0.002 |
| 97 | 0.174 _wd | wd 0.1 | 15.1 | 8.6 | -6.47 | 8 of 8 | 0.0103 | 0.14 | 0.002 | 0.157 |
| 97 | 0.174 _wd | wd 0.2 | 22.7 | 17.0 | -5.65 | 8 of 8 | 0.0084 | 0.25 | 0.002 | 0.152 |
| 97 | 0.174 _wd | wd 0.3 | 30.7 | 25.8 | -4.88 | 8 of 8 | 0.0055 | 0.34 | 0.002 | 0.102 |
| 97 | 0.174 _wd | wd 0.5 | 48.1 | 44.7 | -3.33 | 8 of 8 | 0.0036 | 0.47 | 0.002 | 0.038 |
| 97 | 0.174 _wd | wd 0.7 | 67.8 | 65.8 | -1.87 | 8 of 8 | 0.0014 | 0.58 | 0.002 | 0.012 |
| 97 | 0.1866 | control | 103.1 | 103.1 | -0.00 | 6 of 8 | 0.0002 | 0.69 | 0.066 | 0.066 |
| 97 | 0.1866 | lr x3 | 103.1 | 103.1 | +0.00 | 0 of 8 | 0.0007 | 0.69 | 0.066 | 0.066 |
| 97 | 0.1866 | lr x10 | 103.1 | 103.1 | +0.01 | 2 of 8 | 0.0026 | 0.69 | 0.066 | 0.065 |
| 97 | 0.1866 | wd 0.3 | 30.6 | 25.5 | -5.14 | 8 of 8 | 0.0045 | 0.33 | 0.066 | 0.654 |
| 97 | 0.1866 | wd 3 | beyond the bound | 989.7 | – | – | 0.0026 | 0.99 | 0.066 | 0.007 |
| 97 | 0.1866 | eps 1e-10 | 8.8 | 1.4 | -7.42 | 8 of 8 | 0.0010 | 0.73 | 0.066 | 0.080 |
| 97 | 0.1866 | eps 1e-6 | 9529.6 | 6908.6 | -2620.44 | 8 of 8 | 0.0002 | 0.63 | 0.066 | 0.053 |
| 97 | 0.1866 | batch 1/4 | 103.1 | 106.6 | +3.52 | 0 of 8 | 0.8078 | 0.76 | 0.066 | 0.155 |
| 97 | 0.1866 | batch 1/16 | 103.1 | 761.3 | +658.33 | 0 of 8 | 23.6456 | 0.94 | 0.066 | 0.047 |
| 97 | 0.1866 | noise 3% | 103.1 | 103.0 | -0.05 | 8 of 8 | 0.0002 | 0.69 | 0.066 | 0.066 |
| 97 | 0.1866 | noise 10% | 103.1 | 102.3 | -0.63 | 8 of 8 | 0.0002 | 0.68 | 0.066 | 0.091 |
| 97 | 0.1866 | noise 30% | 103.1 | 101.4 | -1.94 | 8 of 8 | 0.0003 | 0.68 | 0.066 | 0.127 |
| 97 | 0.1866 _back | after wd 0.3: control | beyond the bound | 98.9 | – | – | 0.0003 | 0.68 | 0.654 | 0.288 |
| 97 | 0.1866 _back | after wd 3: control | 357.5 | 101.1 | -256.39 | 8 of 8 | 0.0004 | 0.68 | 0.007 | 0.127 |
| 97 | 0.1866 _back | after eps 1e-10: control | 131.6 | 102.6 | -29.01 | 8 of 8 | 0.0002 | 0.69 | 0.080 | 0.080 |
| 97 | 0.1866 _back | after eps 1e-6: control | 746.6 | 102.1 | -644.63 | 8 of 8 | 0.0003 | 0.68 | 0.053 | 0.092 |
| 97 | 0.1866 _back | after batch 1/4: control | 106.6 | 99.9 | -6.66 | 8 of 8 | 0.0002 | 0.68 | 0.155 | 0.191 |
| 97 | 0.1866 _back | after batch 1/16: control | 761.3 | 97.1 | -664.51 | 8 of 8 | 0.0007 | 0.66 | 0.047 | 0.452 |
| 97 | 0.1866 _back | after noise 30%: control | 101.4 | 101.3 | -0.00 | 7 of 8 | 0.0002 | 0.68 | 0.127 | 0.127 |
| 97 | 0.1866 _more | after wd 0.3: wd 0.3 | 25.5 | 25.1 | -0.32 | 8 of 8 | 0.0023 | 0.32 | 0.654 | 0.783 |
| 97 | 0.1866 _shape | bound only | 83.6 | 79.3 | -4.14 | 8 of 8 | 0.0073 | 0.32 | 0.066 | 0.572 |
| 97 | 0.1866 _shape | strength only | 36.4 | 33.7 | -2.68 | 8 of 8 | 0.0003 | 0.70 | 0.066 | 0.071 |
| 97 | 0.1866 _wd | wd 0.1 | 15.1 | 8.5 | -6.53 | 8 of 8 | 0.0116 | 0.14 | 0.066 | 0.707 |
| 97 | 0.1866 _wd | wd 0.2 | 22.6 | 16.8 | -5.80 | 8 of 8 | 0.0076 | 0.24 | 0.066 | 0.725 |
| 97 | 0.1866 _wd | wd 0.5 | 48.0 | 44.3 | -3.71 | 8 of 8 | 0.0035 | 0.46 | 0.066 | 0.446 |
| 97 | 0.1866 _wd | wd 0.7 | 67.7 | 65.6 | -2.04 | 8 of 8 | 0.0016 | 0.57 | 0.066 | 0.214 |
| 97 | 0.1866 _wd | wd 2 | beyond the bound | 300.3 | – | – | 0.0005 | 0.90 | 0.066 | 0.015 |
| 97 | 0.1993 | control | 101.9 | 101.9 | -0.00 | 5 of 8 | 0.0002 | 0.68 | 0.466 | 0.466 |
| 97 | 0.1993 | lr x3 | 101.9 | 101.9 | +0.00 | 1 of 8 | 0.0006 | 0.68 | 0.466 | 0.472 |
| 97 | 0.1993 | lr x10 | 101.9 | 101.8 | +0.01 | 3 of 8 | 0.0022 | 0.68 | 0.466 | 0.473 |
| 97 | 0.1993 | wd 0.3 | 30.2 | 25.2 | -4.96 | 8 of 8 | 0.0055 | 0.30 | 0.466 | 0.943 |
| 97 | 0.1993 | wd 3 | beyond the bound | 977.9 | – | – | 0.0025 | 0.99 | 0.466 | 0.083 |
| 97 | 0.1993 | eps 1e-10 | 8.6 | 1.4 | -7.28 | 8 of 8 | 0.0003 | 0.72 | 0.466 | 0.557 |
| 97 | 0.1993 | eps 1e-6 | 9425.3 | 6867.1 | -2559.42 | 8 of 8 | 0.0003 | 0.61 | 0.466 | 0.414 |
| 97 | 0.1993 | batch 1/4 | 101.9 | 104.4 | +2.36 | 0 of 8 | 0.7078 | 0.74 | 0.466 | 0.668 |
| 97 | 0.1993 | batch 1/16 | 101.9 | 373.5 | +271.68 | 0 of 8 | 9.5792 | 0.93 | 0.466 | 0.442 |
| 97 | 0.1993 | noise 3% | 101.9 | 101.6 | -0.27 | 8 of 8 | 0.0002 | 0.68 | 0.466 | 0.488 |
| 97 | 0.1993 | noise 10% | 101.9 | 101.3 | -0.63 | 8 of 8 | 0.0002 | 0.67 | 0.466 | 0.522 |
| 97 | 0.1993 | noise 30% | 101.9 | 100.3 | -1.63 | 8 of 8 | 0.0002 | 0.67 | 0.466 | 0.617 |
| 97 | 0.1993 _back | after wd 0.3: control | beyond the bound | 97.8 | – | – | 0.0004 | 0.66 | 0.943 | 0.800 |
| 97 | 0.1993 _back | after wd 3: control | 348.4 | 99.9 | -248.41 | 8 of 8 | 0.0019 | 0.66 | 0.083 | 0.613 |
| 97 | 0.1993 _back | after eps 1e-10: control | 129.4 | 101.2 | -28.15 | 8 of 8 | 0.0002 | 0.67 | 0.557 | 0.537 |
| 97 | 0.1993 _back | after eps 1e-6: control | 733.4 | 100.9 | -632.41 | 8 of 8 | 0.0002 | 0.66 | 0.414 | 0.555 |
| 97 | 0.1993 _back | after batch 1/4: control | 104.4 | 98.9 | -5.56 | 8 of 8 | 0.0002 | 0.66 | 0.668 | 0.740 |
| 97 | 0.1993 _back | after batch 1/16: control | 373.5 | 96.4 | -277.10 | 8 of 8 | 0.0005 | 0.65 | 0.442 | 0.881 |
| 97 | 0.1993 _back | after noise 30%: control | 100.3 | 100.3 | -0.00 | 7 of 8 | 0.0002 | 0.67 | 0.617 | 0.617 |
| 97 | 0.1993 _more | after wd 0.3: wd 0.3 | 25.2 | 24.9 | -0.23 | 8 of 8 | 0.0009 | 0.30 | 0.943 | 0.971 |
| 97 | 0.1993 _shape | bound only | 82.6 | 78.6 | -3.92 | 8 of 8 | 0.0068 | 0.30 | 0.466 | 0.908 |
| 97 | 0.1993 _shape | strength only | 36.0 | 33.3 | -2.67 | 8 of 8 | 0.0003 | 0.69 | 0.466 | 0.492 |
| 97 | 0.1993 _wd | wd 0.1 | 14.8 | 8.4 | -6.40 | 8 of 8 | 0.0109 | 0.13 | 0.466 | 0.954 |
| 97 | 0.1993 _wd | wd 0.2 | 22.3 | 16.6 | -5.64 | 8 of 8 | 0.0064 | 0.22 | 0.466 | 0.957 |
| 97 | 0.1993 _wd | wd 0.5 | 47.4 | 43.8 | -3.56 | 8 of 8 | 0.0042 | 0.44 | 0.466 | 0.875 |
| 97 | 0.1993 _wd | wd 0.7 | 66.8 | 64.9 | -1.99 | 8 of 8 | 0.0014 | 0.55 | 0.466 | 0.737 |
| 97 | 0.1993 _wd | wd 2 | beyond the bound | 297.6 | – | – | 0.0004 | 0.90 | 0.466 | 0.174 |

Where the weight sits, same batches (medians over the networks; a neuron's squared norm = its input and output weights together; "share" = the part of all squared weight that is in single-frequency neurons; surcharge = a single-frequency neuron's penalty divided by what a plain L2 penalty would charge, under the condition's settings):

| p | train fraction | condition | single-frequency neurons: start | end | their squared norm: start | end | the others' squared norm: start | end | share: start | end | surcharge at the end | test accuracy at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 97 | 0.16 _wd | control | 38 | 38 | 41.4 | 41.4 | 25.9 | 25.9 | 0.11 | 0.11 | 1.44 | 0.000 |
| 97 | 0.16 _wd | wd 0.1 | 38 | 44 | 41.4 | 85.4 | 25.9 | 25.5 | 0.11 | 0.24 | 1.05 | 0.001 |
| 97 | 0.16 _wd | wd 0.2 | 38 | 50 | 41.4 | 73.2 | 25.9 | 24.6 | 0.11 | 0.24 | 1.09 | 0.001 |
| 97 | 0.16 _wd | wd 0.3 | 38 | 55 | 41.4 | 65.1 | 25.9 | 24.2 | 0.11 | 0.24 | 1.13 | 0.000 |
| 97 | 0.16 _wd | wd 0.5 | 38 | 52 | 41.4 | 54.2 | 25.9 | 25.1 | 0.11 | 0.19 | 1.22 | 0.000 |
| 97 | 0.16 _wd | wd 0.7 | 38 | 45 | 41.4 | 48.0 | 25.9 | 25.5 | 0.11 | 0.15 | 1.30 | 0.000 |
| 97 | 0.174 _wd | control | 93 | 93 | 41.8 | 41.8 | 24.3 | 24.3 | 0.28 | 0.28 | 1.44 | 0.002 |
| 97 | 0.174 _wd | wd 0.1 | 93 | 110 | 41.8 | 78.7 | 24.3 | 17.5 | 0.28 | 0.54 | 1.05 | 0.157 |
| 97 | 0.174 _wd | wd 0.2 | 93 | 121 | 41.8 | 68.0 | 24.3 | 17.4 | 0.28 | 0.54 | 1.09 | 0.152 |
| 97 | 0.174 _wd | wd 0.3 | 93 | 121 | 41.8 | 61.8 | 24.3 | 18.3 | 0.28 | 0.50 | 1.13 | 0.102 |
| 97 | 0.174 _wd | wd 0.5 | 93 | 116 | 41.8 | 52.8 | 24.3 | 20.7 | 0.28 | 0.43 | 1.21 | 0.038 |
| 97 | 0.174 _wd | wd 0.7 | 93 | 110 | 41.8 | 47.2 | 24.3 | 22.3 | 0.28 | 0.36 | 1.30 | 0.012 |
| 97 | 0.1866 | control | 152 | 152 | 40.4 | 40.4 | 21.9 | 21.9 | 0.44 | 0.44 | 1.43 | 0.066 |
| 97 | 0.1866 | lr x3 | 152 | 152 | 40.4 | 40.4 | 21.9 | 21.9 | 0.44 | 0.44 | 1.43 | 0.066 |
| 97 | 0.1866 | lr x10 | 152 | 152 | 40.4 | 40.3 | 21.9 | 21.9 | 0.44 | 0.44 | 1.43 | 0.065 |
| 97 | 0.1866 | wd 0.3 | 152 | 192 | 40.4 | 54.6 | 21.9 | 12.7 | 0.44 | 0.72 | 1.12 | 0.654 |
| 97 | 0.1866 | wd 3 | 152 | 154 | 40.4 | 25.7 | 21.9 | 24.1 | 0.44 | 0.32 | 3.95 | 0.007 |
| 97 | 0.1866 | eps 1e-10 | 152 | 154 | 40.4 | 50.8 | 21.9 | 29.7 | 0.44 | 0.42 | 1.51 | 0.080 |
| 97 | 0.1866 | eps 1e-6 | 152 | 158 | 40.4 | 29.1 | 21.9 | 14.4 | 0.44 | 0.47 | 1.35 | 0.053 |
| 97 | 0.1866 | batch 1/4 | 152 | 184 | 40.4 | 35.7 | 21.9 | 20.5 | 0.44 | 0.49 | 1.46 | 0.155 |
| 97 | 0.1866 | batch 1/16 | 152 | 195 | 40.4 | 27.3 | 21.9 | 17.8 | 0.44 | 0.48 | 1.91 | 0.047 |
| 97 | 0.1866 | noise 3% | 152 | 152 | 40.4 | 40.3 | 21.9 | 21.8 | 0.44 | 0.44 | 1.43 | 0.066 |
| 97 | 0.1866 | noise 10% | 152 | 161 | 40.4 | 39.8 | 21.9 | 21.5 | 0.44 | 0.46 | 1.43 | 0.091 |
| 97 | 0.1866 | noise 30% | 152 | 170 | 40.4 | 39.1 | 21.9 | 21.0 | 0.44 | 0.48 | 1.42 | 0.127 |
| 97 | 0.1866 _back | after wd 0.3: control | 192 | 204 | 54.6 | 37.4 | 12.7 | 19.2 | 0.72 | 0.56 | 1.41 | 0.288 |
| 97 | 0.1866 _back | after wd 3: control | 154 | 174 | 25.7 | 38.8 | 24.1 | 21.1 | 0.32 | 0.49 | 1.42 | 0.127 |
| 97 | 0.1866 _back | after eps 1e-10: control | 154 | 158 | 50.8 | 40.0 | 29.7 | 21.6 | 0.42 | 0.45 | 1.43 | 0.080 |
| 97 | 0.1866 _back | after eps 1e-6: control | 158 | 162 | 29.1 | 39.6 | 14.4 | 21.3 | 0.47 | 0.46 | 1.43 | 0.092 |
| 97 | 0.1866 _back | after batch 1/4: control | 184 | 186 | 35.7 | 37.9 | 20.5 | 20.2 | 0.49 | 0.52 | 1.41 | 0.191 |
| 97 | 0.1866 _back | after batch 1/16: control | 195 | 238 | 27.3 | 35.0 | 17.8 | 18.4 | 0.48 | 0.62 | 1.39 | 0.452 |
| 97 | 0.1866 _back | after noise 30%: control | 170 | 170 | 39.1 | 39.1 | 21.0 | 21.0 | 0.48 | 0.48 | 1.42 | 0.127 |
| 97 | 0.1866 _more | after wd 0.3: wd 0.3 | 192 | 218 | 54.6 | 50.9 | 12.7 | 10.9 | 0.72 | 0.77 | 1.12 | 0.783 |
| 97 | 0.1866 _shape | bound only | 152 | 184 | 40.4 | 51.9 | 21.9 | 12.3 | 0.44 | 0.70 | 1.12 | 0.572 |
| 97 | 0.1866 _shape | strength only | 152 | 154 | 40.4 | 43.1 | 21.9 | 23.8 | 0.44 | 0.44 | 1.45 | 0.071 |
| 97 | 0.1866 _wd | wd 0.1 | 152 | 176 | 40.4 | 68.2 | 21.9 | 10.5 | 0.44 | 0.76 | 1.04 | 0.707 |
| 97 | 0.1866 _wd | wd 0.2 | 152 | 194 | 40.4 | 59.0 | 21.9 | 10.7 | 0.44 | 0.76 | 1.08 | 0.725 |
| 97 | 0.1866 _wd | wd 0.5 | 152 | 184 | 40.4 | 48.4 | 21.9 | 16.1 | 0.44 | 0.63 | 1.20 | 0.446 |
| 97 | 0.1866 _wd | wd 0.7 | 152 | 168 | 40.4 | 44.6 | 21.9 | 19.0 | 0.44 | 0.53 | 1.29 | 0.214 |
| 97 | 0.1866 _wd | wd 2 | 152 | 158 | 40.4 | 30.5 | 21.9 | 24.6 | 0.44 | 0.36 | 2.09 | 0.015 |
| 97 | 0.1993 | control | 214 | 214 | 38.2 | 38.2 | 19.0 | 19.0 | 0.59 | 0.59 | 1.42 | 0.466 |
| 97 | 0.1993 | lr x3 | 214 | 216 | 38.2 | 38.1 | 19.0 | 19.0 | 0.59 | 0.59 | 1.42 | 0.472 |
| 97 | 0.1993 | lr x10 | 214 | 216 | 38.2 | 38.0 | 19.0 | 19.0 | 0.59 | 0.59 | 1.42 | 0.473 |
| 97 | 0.1993 | wd 0.3 | 214 | 256 | 38.2 | 48.5 | 19.0 | 8.2 | 0.59 | 0.85 | 1.11 | 0.943 |
| 97 | 0.1993 | wd 3 | 214 | 217 | 38.2 | 25.6 | 19.0 | 23.8 | 0.59 | 0.44 | 3.91 | 0.083 |
| 97 | 0.1993 | eps 1e-10 | 214 | 222 | 38.2 | 47.8 | 19.0 | 25.8 | 0.59 | 0.58 | 1.49 | 0.557 |
| 97 | 0.1993 | eps 1e-6 | 214 | 223 | 38.2 | 27.1 | 19.0 | 12.3 | 0.59 | 0.63 | 1.33 | 0.414 |
| 97 | 0.1993 | batch 1/4 | 214 | 250 | 38.2 | 33.8 | 19.0 | 18.2 | 0.59 | 0.64 | 1.43 | 0.668 |
| 97 | 0.1993 | batch 1/16 | 214 | 266 | 38.2 | 28.1 | 19.0 | 17.5 | 0.59 | 0.63 | 1.90 | 0.442 |
| 97 | 0.1993 | noise 3% | 214 | 220 | 38.2 | 37.7 | 19.0 | 18.8 | 0.59 | 0.60 | 1.41 | 0.488 |
| 97 | 0.1993 | noise 10% | 214 | 223 | 38.2 | 37.5 | 19.0 | 18.7 | 0.59 | 0.61 | 1.41 | 0.522 |
| 97 | 0.1993 | noise 30% | 214 | 236 | 38.2 | 36.8 | 19.0 | 18.2 | 0.59 | 0.63 | 1.41 | 0.617 |
| 97 | 0.1993 _back | after wd 0.3: control | 256 | 274 | 48.5 | 34.7 | 8.2 | 16.3 | 0.85 | 0.71 | 1.39 | 0.800 |
| 97 | 0.1993 _back | after wd 3: control | 217 | 240 | 25.6 | 36.3 | 23.8 | 18.1 | 0.44 | 0.64 | 1.40 | 0.613 |
| 97 | 0.1993 _back | after eps 1e-10: control | 222 | 222 | 47.8 | 37.5 | 25.8 | 18.7 | 0.58 | 0.61 | 1.41 | 0.537 |
| 97 | 0.1993 _back | after eps 1e-6: control | 223 | 228 | 27.1 | 37.3 | 12.3 | 18.4 | 0.63 | 0.62 | 1.41 | 0.555 |
| 97 | 0.1993 _back | after batch 1/4: control | 250 | 258 | 33.8 | 35.2 | 18.2 | 17.4 | 0.64 | 0.67 | 1.39 | 0.740 |
| 97 | 0.1993 _back | after batch 1/16: control | 266 | 310 | 28.1 | 32.6 | 17.5 | 15.6 | 0.63 | 0.76 | 1.37 | 0.881 |
| 97 | 0.1993 _back | after noise 30%: control | 236 | 236 | 36.8 | 36.7 | 18.2 | 18.2 | 0.63 | 0.63 | 1.41 | 0.617 |
| 97 | 0.1993 _more | after wd 0.3: wd 0.3 | 256 | 282 | 48.5 | 44.9 | 8.2 | 7.0 | 0.85 | 0.88 | 1.11 | 0.971 |
| 97 | 0.1993 _shape | bound only | 214 | 242 | 38.2 | 46.3 | 19.0 | 8.2 | 0.59 | 0.83 | 1.11 | 0.908 |
| 97 | 0.1993 _shape | strength only | 214 | 216 | 38.2 | 40.7 | 19.0 | 20.8 | 0.59 | 0.59 | 1.43 | 0.492 |
| 97 | 0.1993 _wd | wd 0.1 | 214 | 243 | 38.2 | 58.5 | 19.0 | 5.3 | 0.59 | 0.90 | 1.04 | 0.954 |
| 97 | 0.1993 _wd | wd 0.2 | 214 | 256 | 38.2 | 51.5 | 19.0 | 6.3 | 0.59 | 0.89 | 1.08 | 0.957 |
| 97 | 0.1993 _wd | wd 0.5 | 214 | 250 | 38.2 | 43.5 | 19.0 | 11.9 | 0.59 | 0.77 | 1.19 | 0.875 |
| 97 | 0.1993 _wd | wd 0.7 | 214 | 233 | 38.2 | 41.1 | 19.0 | 15.5 | 0.59 | 0.69 | 1.27 | 0.737 |
| 97 | 0.1993 _wd | wd 2 | 214 | 220 | 38.2 | 29.8 | 19.0 | 23.5 | 0.59 | 0.49 | 2.07 | 0.174 |

p = 97, fraction 0.1993: over all 216 end states, the rank correlation between the share of squared weight in single-frequency neurons and test accuracy is +0.95.

p = 97, fraction 0.1866: over all 216 end states, the rank correlation between the share of squared weight in single-frequency neurons and test accuracy is +0.97.

p = 97, fraction 0.174: over all 48 end states, the rank correlation between the share of squared weight in single-frequency neurons and test accuracy is +1.00.

p = 97, fraction 0.16: over all 48 end states, the rank correlation between the share of squared weight in single-frequency neurons and test accuracy is +0.89.

The weight decay series alone (control and the 'wd' conditions, 224 end states over 4 train fractions): rank correlation between that share and test accuracy +0.99 over all of them; inside each fraction +0.99 (0.1993), +0.99 (0.1866), +1.00 (0.174), +0.89 (0.16). Medians per fraction and weight decay:

| train fraction | wd 0.1: share, test accuracy | wd 0.2: share, test accuracy | wd 0.3: share, test accuracy | wd 0.5: share, test accuracy | wd 0.7: share, test accuracy | wd 1: share, test accuracy | wd 2: share, test accuracy | wd 3: share, test accuracy |
|---|---|---|---|---|---|---|---|---|
| 0.1993 | 0.90, 0.954 | 0.89, 0.957 | 0.85, 0.943 | 0.77, 0.875 | 0.69, 0.737 | 0.59, 0.466 | 0.49, 0.174 | 0.44, 0.083 |
| 0.1866 | 0.76, 0.707 | 0.76, 0.725 | 0.72, 0.654 | 0.63, 0.446 | 0.53, 0.214 | 0.44, 0.066 | 0.36, 0.015 | 0.32, 0.007 |
| 0.174 | 0.54, 0.157 | 0.54, 0.152 | 0.50, 0.102 | 0.43, 0.038 | 0.36, 0.012 | 0.28, 0.002 | – | – |
| 0.16 | 0.24, 0.001 | 0.24, 0.001 | 0.24, 0.000 | 0.19, 0.000 | 0.15, 0.000 | 0.11, 0.000 | – | – |

## End states under the long runs' own settings, beside the stuck network each came from

Only conditions that end under weight decay 1, eps 1e-8, full batch, so every row is scored with the same J as the stuck network (a learning rate does not enter J). "after X: control" = second stage: the network as condition X left it, continued under the long runs' settings. Medians over the networks; J in units of 1e-6.

| p | train fraction | condition | networks | J, end minus stuck | lower in | fixed-point error at the end | single-frequency neurons, stuck | at the end | test accuracy, stuck | at the end |
|---|---|---|---|---|---|---|---|---|---|---|
| 97 | 0.1993 | control | 8 | -0.00 (-0.0%) | 5 of 8 | 0.0002 | 214 | 214 | 0.466 | 0.466 |
| 97 | 0.1993 | lr x3 | 8 | +0.00 (+0.0%) | 1 of 8 | 0.0006 | 214 | 216 | 0.466 | 0.472 |
| 97 | 0.1993 | lr x10 | 8 | +0.01 (+0.0%) | 3 of 8 | 0.0022 | 214 | 216 | 0.466 | 0.473 |
| 97 | 0.1993 | noise 3% | 8 | -0.27 (-0.3%) | 8 of 8 | 0.0002 | 214 | 220 | 0.466 | 0.488 |
| 97 | 0.1993 | noise 10% | 8 | -0.63 (-0.6%) | 8 of 8 | 0.0002 | 214 | 223 | 0.466 | 0.522 |
| 97 | 0.1993 | noise 30% | 8 | -1.63 (-1.6%) | 8 of 8 | 0.0002 | 214 | 236 | 0.466 | 0.617 |
| 97 | 0.1993 | after wd 0.3: control | 8 | -4.12 (-4.0%) | 8 of 8 | 0.0004 | 214 | 274 | 0.466 | 0.800 |
| 97 | 0.1993 | after wd 3: control | 8 | -1.92 (-1.9%) | 8 of 8 | 0.0019 | 214 | 240 | 0.466 | 0.613 |
| 97 | 0.1993 | after eps 1e-10: control | 8 | -0.78 (-0.8%) | 8 of 8 | 0.0002 | 214 | 222 | 0.466 | 0.537 |
| 97 | 0.1993 | after eps 1e-6: control | 8 | -1.02 (-1.0%) | 8 of 8 | 0.0002 | 214 | 228 | 0.466 | 0.555 |
| 97 | 0.1993 | after batch 1/4: control | 8 | -2.98 (-2.9%) | 8 of 8 | 0.0002 | 214 | 258 | 0.466 | 0.740 |
| 97 | 0.1993 | after batch 1/16: control | 8 | -5.41 (-5.3%) | 8 of 8 | 0.0005 | 214 | 310 | 0.466 | 0.881 |
| 97 | 0.1993 | after noise 30%: control | 8 | -1.63 (-1.6%) | 8 of 8 | 0.0002 | 214 | 236 | 0.466 | 0.617 |
| 97 | 0.1866 | control | 8 | -0.00 (-0.0%) | 6 of 8 | 0.0002 | 152 | 152 | 0.066 | 0.066 |
| 97 | 0.1866 | lr x3 | 8 | +0.00 (+0.0%) | 0 of 8 | 0.0007 | 152 | 152 | 0.066 | 0.066 |
| 97 | 0.1866 | lr x10 | 8 | +0.01 (+0.0%) | 2 of 8 | 0.0026 | 152 | 152 | 0.066 | 0.065 |
| 97 | 0.1866 | noise 3% | 8 | -0.05 (-0.0%) | 8 of 8 | 0.0002 | 152 | 152 | 0.066 | 0.066 |
| 97 | 0.1866 | noise 10% | 8 | -0.63 (-0.6%) | 8 of 8 | 0.0002 | 152 | 161 | 0.066 | 0.091 |
| 97 | 0.1866 | noise 30% | 8 | -1.94 (-1.9%) | 8 of 8 | 0.0003 | 152 | 170 | 0.066 | 0.127 |
| 97 | 0.1866 | after wd 0.3: control | 8 | -4.22 (-4.1%) | 8 of 8 | 0.0003 | 152 | 204 | 0.066 | 0.288 |
| 97 | 0.1866 | after wd 3: control | 8 | -2.10 (-2.0%) | 8 of 8 | 0.0004 | 152 | 174 | 0.066 | 0.127 |
| 97 | 0.1866 | after eps 1e-10: control | 8 | -0.65 (-0.6%) | 8 of 8 | 0.0002 | 152 | 158 | 0.066 | 0.080 |
| 97 | 0.1866 | after eps 1e-6: control | 8 | -0.88 (-0.9%) | 8 of 8 | 0.0003 | 152 | 162 | 0.066 | 0.092 |
| 97 | 0.1866 | after batch 1/4: control | 8 | -3.11 (-3.0%) | 8 of 8 | 0.0002 | 152 | 186 | 0.066 | 0.191 |
| 97 | 0.1866 | after batch 1/16: control | 8 | -6.04 (-5.9%) | 8 of 8 | 0.0007 | 152 | 238 | 0.066 | 0.452 |
| 97 | 0.1866 | after noise 30%: control | 8 | -1.97 (-1.9%) | 8 of 8 | 0.0002 | 152 | 170 | 0.066 | 0.127 |

p = 97, fraction 0.1993: over the 96 settled end states other than the control, the rank correlation between the change in J and the change in test accuracy is -0.99 (J lower in 84, test accuracy higher in 83, both in 82). Inside one condition, over its networks: noise 3% -0.93, noise 10% -0.98, noise 30% -0.93, after wd 0.3: control -0.90, after wd 3: control -0.98, after eps 1e-10: control -0.88, after eps 1e-6: control -0.98, after batch 1/4: control -0.98, after batch 1/16: control -0.74, after noise 30%: control -0.90.

p = 97, fraction 0.1866: over the 96 settled end states other than the control, the rank correlation between the change in J and the change in test accuracy is -0.96 (J lower in 82, test accuracy higher in 80, both in 78). Inside one condition, over its networks: noise 3% -0.60, noise 10% -0.83, noise 30% -0.45, after wd 0.3: control +0.29, after wd 3: control +0.02, after eps 1e-10: control -0.81, after eps 1e-6: control -0.40, after batch 1/4: control -0.33, after batch 1/16: control +0.24, after noise 30%: control -0.64.
