# Can a stuck network be unstuck?

Networks that stopped at a partial test accuracy in the long runs, trained further on the same training pairs with one optimizer setting changed (unstick.py). The long run used learning rate 1e-3, weight decay 1, Adam eps 1e-8, full batch; "control" keeps all of that. Only the weights were saved, so Adam's moment estimates start from zero in every condition, the control included.

## p = 97, width 512, train fraction 0.16 _wd

8 stuck networks (numbers 0 1 4 5 8 9 12 13 of the long run), each continued for 500,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+500,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | 0.000 | 0.000 | 0.000 | 0.000 | **0.000** | 0.000 – 0.000 | 0 of 8 | 0 | 0 | 1.000 | 7.76 | 117.9 | +0.000 |
| wd 0.1 | 0.000 | 0.000 | 0.000 | 0.000 | **0.001** | 0.000 – 0.005 | 0 of 8 | 0 | 0 | 1.000 | 0.49 | 126.0 | +0.000 |
| wd 0.2 | 0.000 | 0.000 | 0.000 | 0.000 | **0.001** | 0.000 – 0.003 | 0 of 8 | 0 | 0 | 1.000 | 1.01 | 123.0 | +0.000 |
| wd 0.3 | 0.000 | 0.000 | 0.000 | 0.000 | **0.000** | 0.000 – 0.001 | 0 of 8 | 0 | 0 | 1.000 | 1.59 | 121.4 | +0.000 |
| wd 0.5 | 0.000 | 0.000 | 0.000 | 0.000 | **0.000** | 0.000 – 0.001 | 0 of 8 | 0 | 0 | 1.000 | 2.93 | 119.8 | +0.000 |
| wd 0.7 | 0.000 | 0.000 | 0.000 | 0.000 | **0.000** | 0.000 – 0.000 | 0 of 8 | 0 | 0 | 1.000 | 4.56 | 118.8 | +0.000 |

At the start: training loss 7.76 x 1e-6, weight norm 117.9 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 38 | 0.01 | 0.000 |
| control | 38 | 0.01 | 0.000 |
| wd 0.1 | 44 | 0.03 | 0.001 |
| wd 0.2 | 50 | 0.03 | 0.001 |
| wd 0.3 | 55 | 0.03 | 0.000 |
| wd 0.5 | 52 | 0.02 | 0.000 |
| wd 0.7 | 45 | 0.02 | 0.000 |

## p = 97, width 512, train fraction 0.174 _wd

8 stuck networks (numbers 0 1 4 5 8 9 12 13 of the long run), each continued for 500,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+500,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | 0.002 | 0.002 | 0.002 | 0.002 | **0.002** | 0.000 – 0.008 | 0 of 8 | 0 | 0 | 1.000 | 7.91 | 118.6 | +0.000 |
| wd 0.1 | 0.002 | 0.002 | 0.007 | 0.067 | **0.157** | 0.062 – 0.279 | 0 of 8 | 8 | 0 | 1.000 | 0.48 | 125.5 | +0.024 |
| wd 0.2 | 0.002 | 0.002 | 0.011 | 0.055 | **0.152** | 0.058 – 0.254 | 0 of 8 | 8 | 0 | 1.000 | 1.00 | 122.5 | +0.016 |
| wd 0.3 | 0.002 | 0.002 | 0.012 | 0.039 | **0.102** | 0.045 – 0.207 | 0 of 8 | 8 | 0 | 1.000 | 1.58 | 121.1 | +0.011 |
| wd 0.5 | 0.002 | 0.002 | 0.009 | 0.017 | **0.038** | 0.017 – 0.078 | 0 of 8 | 7 | 0 | 1.000 | 2.92 | 119.7 | +0.004 |
| wd 0.7 | 0.002 | 0.002 | 0.005 | 0.007 | **0.012** | 0.003 – 0.022 | 0 of 8 | 0 | 0 | 1.000 | 4.59 | 119.0 | +0.000 |

At the start: training loss 7.91 x 1e-6, weight norm 118.6 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 93 | 0.03 | 0.002 |
| control | 93 | 0.03 | 0.002 |
| wd 0.1 | 110 | 0.08 | 0.157 |
| wd 0.2 | 121 | 0.08 | 0.152 |
| wd 0.3 | 121 | 0.08 | 0.102 |
| wd 0.5 | 116 | 0.06 | 0.038 |
| wd 0.7 | 110 | 0.05 | 0.012 |

## p = 97, width 512, train fraction 0.1866

8 stuck networks (numbers 0 1 4 5 8 9 12 13 of the long run), each continued for 500,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+500,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | 0.066 | 0.066 | 0.066 | 0.066 | **0.066** | 0.022 – 0.162 | 0 of 8 | 0 | 0 | 1.000 | 7.87 | 118.4 | +0.000 |
| lr x3 | 0.066 | 0.066 | 0.066 | 0.066 | **0.066** | 0.023 – 0.162 | 0 of 8 | 0 | 0 | 1.000 | 7.87 | 118.4 | +0.000 |
| lr x10 | 0.066 | 0.065 | 0.065 | 0.065 | **0.065** | 0.022 – 0.162 | 0 of 8 | 0 | 0 | 1.000 | 7.87 | 118.4 | +0.000 |
| wd 0.3 | 0.066 | 0.087 | 0.243 | 0.425 | **0.654** | 0.517 – 0.763 | 0 of 8 | 8 | 0 | 1.000 | 1.54 | 120.2 | +0.024 |
| wd 3 | 0.066 | 0.010 | 0.007 | 0.007 | **0.007** | 0.002 – 0.023 | 0 of 8 | 0 | 8 | 1.000 | 278.36 | 112.1 | +0.000 |
| eps 1e-10 | 0.066 | 0.049 | 0.072 | 0.079 | **0.080** | 0.043 – 0.204 | 0 of 8 | 4 | 0 | 1.000 | 0.09 | 135.8 | +0.000 |
| eps 1e-6 | 0.066 | 0.047 | 0.046 | 0.048 | **0.053** | 0.018 – 0.123 | 0 of 8 | 0 | 1 | 1.000 | 684.32 | 98.3 | +0.000 |
| batch 1/4 | 0.066 | 0.065 | 0.060 | 0.104 | **0.155** | 0.105 – 0.260 | 0 of 8 | 8 | 0 | 1.000 | 13.67 | 115.3 | +0.006 |
| batch 1/16 | 0.066 | 0.051 | 0.017 | 0.025 | **0.047** | 0.022 – 0.120 | 0 of 8 | 0 | 3 | 1.000 | 656.59 | 104.8 | +0.001 |
| noise 3% | 0.066 | 0.065 | 0.066 | 0.066 | **0.066** | 0.024 – 0.180 | 0 of 8 | 0 | 0 | 1.000 | 7.86 | 118.4 | +0.000 |
| noise 10% | 0.066 | 0.066 | 0.069 | 0.078 | **0.091** | 0.030 – 0.186 | 0 of 8 | 5 | 0 | 1.000 | 7.79 | 118.0 | +0.000 |
| noise 30% | 0.066 | 0.060 | 0.075 | 0.105 | **0.127** | 0.053 – 0.291 | 0 of 8 | 8 | 0 | 1.000 | 7.69 | 117.6 | +0.001 |

At the start: training loss 7.87 x 1e-6, weight norm 118.4 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 152 | 0.07 | 0.066 |
| control | 152 | 0.07 | 0.066 |
| lr x3 | 152 | 0.07 | 0.066 |
| lr x10 | 152 | 0.07 | 0.065 |
| wd 0.3 | 192 | 0.15 | 0.654 |
| wd 3 | 154 | 0.04 | 0.007 |
| eps 1e-10 | 154 | 0.08 | 0.080 |
| eps 1e-6 | 158 | 0.07 | 0.053 |
| batch 1/4 | 184 | 0.09 | 0.155 |
| batch 1/16 | 195 | 0.06 | 0.047 |
| noise 3% | 152 | 0.07 | 0.066 |
| noise 10% | 161 | 0.08 | 0.091 |
| noise 30% | 170 | 0.08 | 0.127 |

## p = 97, width 512, train fraction 0.1866 _back

8 networks 0 1 4 5 8 9 12 13 of the long run, as an earlier batch left them ("after <its condition>"), each continued for 300,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+300,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| after wd 0.3: control | 0.654 | 0.520 | 0.246 | 0.277 | **0.288** | 0.192 – 0.429 | 0 of 8 | 0 | 8 | 1.000 | 7.45 | 116.3 | +0.001 |
| after wd 3: control | 0.007 | 0.014 | 0.074 | 0.121 | **0.127** | 0.067 – 0.279 | 0 of 8 | 8 | 0 | 1.000 | 7.66 | 117.6 | +0.001 |
| after eps 1e-10: control | 0.080 | 0.071 | 0.074 | 0.077 | **0.080** | 0.039 – 0.186 | 0 of 8 | 0 | 0 | 1.000 | 7.81 | 118.2 | +0.000 |
| after eps 1e-6: control | 0.053 | 0.046 | 0.077 | 0.090 | **0.092** | 0.037 – 0.180 | 0 of 8 | 6 | 0 | 1.000 | 7.78 | 117.9 | +0.000 |
| after batch 1/4: control | 0.155 | 0.163 | 0.178 | 0.189 | **0.191** | 0.136 – 0.302 | 0 of 8 | 8 | 0 | 1.000 | 7.55 | 116.8 | +0.000 |
| after batch 1/16: control | 0.047 | 0.136 | 0.282 | 0.424 | **0.452** | 0.357 – 0.569 | 0 of 8 | 8 | 0 | 1.000 | 7.28 | 115.5 | +0.003 |
| after noise 30%: control | 0.127 | 0.127 | 0.127 | 0.127 | **0.127** | 0.053 – 0.294 | 0 of 8 | 0 | 0 | 1.000 | 7.69 | 117.6 | +0.000 |

At the start: training loss 1.54 x 1e-6, weight norm 120.2 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 192 | 0.15 | 0.654 |
| after wd 0.3: control | 204 | 0.11 | 0.288 |
| after wd 3: control | 174 | 0.08 | 0.127 |
| after eps 1e-10: control | 158 | 0.08 | 0.080 |
| after eps 1e-6: control | 162 | 0.08 | 0.092 |
| after batch 1/4: control | 186 | 0.09 | 0.191 |
| after batch 1/16: control | 238 | 0.12 | 0.452 |
| after noise 30%: control | 170 | 0.09 | 0.127 |

## p = 97, width 512, train fraction 0.1866 _more

8 networks 0 1 4 5 8 9 12 13 of the long run, as an earlier batch left them ("after <its condition>"), each continued for 1,000,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+1,000,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| after wd 0.3: wd 0.3 | 0.654 | 0.654 | 0.655 | 0.681 | **0.783** | 0.716 – 0.820 | 0 of 8 | 8 | 0 | 1.000 | 1.51 | 119.4 | +0.013 |

At the start: training loss 1.54 x 1e-6, weight norm 120.2 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 192 | 0.15 | 0.654 |
| after wd 0.3: wd 0.3 | 218 | 0.18 | 0.783 |

## p = 97, width 512, train fraction 0.1866 _shape

8 stuck networks (numbers 0 1 4 5 8 9 12 13 of the long run), each continued for 300,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+300,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bound only | 0.066 | 0.083 | 0.228 | 0.403 | **0.572** | 0.390 – 0.695 | 0 of 8 | 8 | 0 | 1.000 | 5.13 | 116.1 | +0.039 |
| strength only | 0.066 | 0.065 | 0.068 | 0.069 | **0.071** | 0.028 – 0.167 | 0 of 8 | 0 | 0 | 1.000 | 2.43 | 123.1 | +0.000 |

At the start: training loss 7.87 x 1e-6, weight norm 118.4 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 152 | 0.07 | 0.066 |
| bound only | 184 | 0.14 | 0.572 |
| strength only | 154 | 0.07 | 0.071 |

## p = 97, width 512, train fraction 0.1866 _wd

8 stuck networks (numbers 0 1 4 5 8 9 12 13 of the long run), each continued for 500,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+500,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wd 0.1 | 0.066 | 0.079 | 0.180 | 0.526 | **0.707** | 0.590 – 0.801 | 0 of 8 | 8 | 0 | 1.000 | 0.47 | 124.6 | +0.034 |
| wd 0.2 | 0.066 | 0.085 | 0.231 | 0.490 | **0.725** | 0.597 – 0.804 | 0 of 8 | 8 | 0 | 1.000 | 0.97 | 121.5 | +0.036 |
| wd 0.5 | 0.066 | 0.087 | 0.201 | 0.279 | **0.446** | 0.309 – 0.631 | 0 of 8 | 8 | 0 | 1.000 | 2.87 | 119.0 | +0.020 |
| wd 0.7 | 0.066 | 0.081 | 0.135 | 0.153 | **0.214** | 0.117 – 0.414 | 0 of 8 | 8 | 0 | 1.000 | 4.55 | 118.7 | +0.012 |
| wd 2 | 0.066 | 0.021 | 0.013 | 0.015 | **0.015** | 0.004 – 0.046 | 0 of 8 | 0 | 7 | 1.000 | 33.97 | 116.2 | +0.000 |

At the start: training loss 7.87 x 1e-6, weight norm 118.4 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 152 | 0.07 | 0.066 |
| wd 0.1 | 176 | 0.16 | 0.707 |
| wd 0.2 | 194 | 0.16 | 0.725 |
| wd 0.5 | 184 | 0.12 | 0.446 |
| wd 0.7 | 168 | 0.10 | 0.214 |
| wd 2 | 158 | 0.05 | 0.015 |

## p = 97, width 512, train fraction 0.1993

8 stuck networks (numbers 0 1 4 5 8 9 12 13 of the long run), each continued for 500,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+500,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | 0.466 | 0.466 | 0.466 | 0.466 | **0.466** | 0.319 – 0.641 | 0 of 8 | 0 | 0 | 1.000 | 7.70 | 117.7 | +0.000 |
| lr x3 | 0.466 | 0.466 | 0.466 | 0.466 | **0.472** | 0.319 – 0.641 | 0 of 8 | 1 | 0 | 1.000 | 7.70 | 117.7 | +0.000 |
| lr x10 | 0.466 | 0.465 | 0.471 | 0.472 | **0.473** | 0.319 – 0.639 | 0 of 8 | 1 | 0 | 1.000 | 7.69 | 117.7 | -0.000 |
| wd 0.3 | 0.466 | 0.527 | 0.746 | 0.869 | **0.943** | 0.936 – 0.970 | 3 of 8 | 8 | 0 | 1.000 | 1.51 | 119.7 | +0.008 |
| wd 3 | 0.466 | 0.102 | 0.082 | 0.083 | **0.083** | 0.042 – 0.164 | 0 of 8 | 0 | 8 | 1.000 | 269.22 | 112.1 | -0.000 |
| eps 1e-10 | 0.466 | 0.399 | 0.500 | 0.530 | **0.557** | 0.397 – 0.709 | 0 of 8 | 8 | 0 | 1.000 | 0.09 | 134.7 | -0.000 |
| eps 1e-6 | 0.466 | 0.383 | 0.370 | 0.389 | **0.414** | 0.290 – 0.562 | 0 of 8 | 0 | 7 | 1.000 | 671.45 | 98.0 | +0.000 |
| batch 1/4 | 0.466 | 0.464 | 0.454 | 0.555 | **0.668** | 0.598 – 0.793 | 0 of 8 | 8 | 0 | 1.000 | 12.51 | 115.1 | +0.010 |
| batch 1/16 | 0.466 | 0.412 | 0.238 | 0.342 | **0.442** | 0.326 – 0.628 | 0 of 8 | 1 | 4 | 1.000 | 263.37 | 108.3 | +0.012 |
| noise 3% | 0.466 | 0.466 | 0.467 | 0.479 | **0.488** | 0.359 – 0.656 | 0 of 8 | 4 | 0 | 1.000 | 7.67 | 117.6 | +0.000 |
| noise 10% | 0.466 | 0.467 | 0.475 | 0.512 | **0.522** | 0.423 – 0.656 | 0 of 8 | 6 | 0 | 1.000 | 7.64 | 117.4 | +0.000 |
| noise 30% | 0.466 | 0.439 | 0.493 | 0.590 | **0.617** | 0.535 – 0.764 | 0 of 8 | 8 | 0 | 1.000 | 7.54 | 117.0 | -0.000 |

At the start: training loss 7.70 x 1e-6, weight norm 117.7 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 214 | 0.13 | 0.466 |
| control | 214 | 0.13 | 0.466 |
| lr x3 | 216 | 0.13 | 0.472 |
| lr x10 | 216 | 0.13 | 0.473 |
| wd 0.3 | 256 | 0.23 | 0.943 |
| wd 3 | 217 | 0.07 | 0.083 |
| eps 1e-10 | 222 | 0.14 | 0.557 |
| eps 1e-6 | 223 | 0.12 | 0.414 |
| batch 1/4 | 250 | 0.16 | 0.668 |
| batch 1/16 | 266 | 0.12 | 0.442 |
| noise 3% | 220 | 0.13 | 0.488 |
| noise 10% | 223 | 0.14 | 0.522 |
| noise 30% | 236 | 0.15 | 0.617 |

## p = 97, width 512, train fraction 0.1993 _back

8 networks 0 1 4 5 8 9 12 13 of the long run, as an earlier batch left them ("after <its condition>"), each continued for 300,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+300,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| after wd 0.3: control | 0.943 | 0.910 | 0.755 | 0.786 | **0.800** | 0.777 – 0.887 | 0 of 8 | 0 | 8 | 1.000 | 7.28 | 115.7 | +0.001 |
| after wd 3: control | 0.083 | 0.176 | 0.468 | 0.573 | **0.613** | 0.535 – 0.736 | 0 of 8 | 8 | 0 | 1.000 | 7.49 | 116.9 | +0.007 |
| after eps 1e-10: control | 0.557 | 0.521 | 0.528 | 0.536 | **0.537** | 0.374 – 0.705 | 0 of 8 | 0 | 5 | 1.000 | 7.62 | 117.4 | +0.000 |
| after eps 1e-6: control | 0.414 | 0.398 | 0.512 | 0.532 | **0.555** | 0.423 – 0.695 | 0 of 8 | 8 | 0 | 1.000 | 7.61 | 117.2 | +0.000 |
| after batch 1/4: control | 0.668 | 0.679 | 0.702 | 0.729 | **0.740** | 0.660 – 0.825 | 0 of 8 | 8 | 0 | 1.000 | 7.39 | 116.3 | +0.000 |
| after batch 1/16: control | 0.442 | 0.653 | 0.789 | 0.869 | **0.881** | 0.809 – 0.933 | 0 of 8 | 8 | 0 | 1.000 | 7.13 | 115.2 | +0.001 |
| after noise 30%: control | 0.617 | 0.617 | 0.617 | 0.616 | **0.617** | 0.538 – 0.763 | 0 of 8 | 0 | 0 | 1.000 | 7.54 | 117.0 | +0.000 |

At the start: training loss 1.51 x 1e-6, weight norm 119.7 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 256 | 0.23 | 0.943 |
| after wd 0.3: control | 274 | 0.18 | 0.800 |
| after wd 3: control | 240 | 0.15 | 0.613 |
| after eps 1e-10: control | 222 | 0.14 | 0.537 |
| after eps 1e-6: control | 228 | 0.14 | 0.555 |
| after batch 1/4: control | 258 | 0.17 | 0.740 |
| after batch 1/16: control | 310 | 0.20 | 0.881 |
| after noise 30%: control | 236 | 0.15 | 0.617 |

## p = 97, width 512, train fraction 0.1993 _more

8 networks 0 1 4 5 8 9 12 13 of the long run, as an earlier batch left them ("after <its condition>"), each continued for 1,000,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+1,000,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| after wd 0.3: wd 0.3 | 0.943 | 0.943 | 0.944 | 0.951 | **0.971** | 0.959 – 0.980 | 8 of 8 | 4 | 0 | 1.000 | 1.48 | 119.2 | +0.001 |

At the start: training loss 1.51 x 1e-6, weight norm 119.7 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 256 | 0.23 | 0.943 |
| after wd 0.3: wd 0.3 | 282 | 0.26 | 0.971 |

## p = 97, width 512, train fraction 0.1993 _shape

8 stuck networks (numbers 0 1 4 5 8 9 12 13 of the long run), each continued for 300,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+300,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bound only | 0.466 | 0.515 | 0.727 | 0.854 | **0.908** | 0.880 – 0.944 | 0 of 8 | 8 | 0 | 1.000 | 5.03 | 115.6 | +0.013 |
| strength only | 0.466 | 0.466 | 0.479 | 0.487 | **0.492** | 0.368 – 0.655 | 0 of 8 | 5 | 0 | 1.000 | 2.38 | 122.4 | +0.000 |

At the start: training loss 7.70 x 1e-6, weight norm 117.7 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 214 | 0.13 | 0.466 |
| bound only | 242 | 0.22 | 0.908 |
| strength only | 216 | 0.13 | 0.492 |

## p = 97, width 512, train fraction 0.1993 _wd

8 stuck networks (numbers 0 1 4 5 8 9 12 13 of the long run), each continued for 500,000 steps. Medians over the networks; "up" / "down" = networks ending more than 0.02 above / below their start.

Check: test accuracy at step 0 differs from the last log of the run the networks came from by at most 0.0e+00.

| condition | start | +1,000 | +10,000 | +100,000 | end (+500,000) | end, lowest – highest | at or above 0.95 | up | down | lowest training accuracy on the way | training loss at end (x 1e-6) | weight norm at end | change over the last fifth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wd 0.1 | 0.466 | 0.507 | 0.680 | 0.900 | **0.954** | 0.940 – 0.973 | 7 of 8 | 8 | 0 | 1.000 | 0.46 | 123.9 | +0.010 |
| wd 0.2 | 0.466 | 0.519 | 0.733 | 0.893 | **0.957** | 0.948 – 0.978 | 7 of 8 | 8 | 0 | 1.000 | 0.96 | 121.1 | +0.008 |
| wd 0.5 | 0.466 | 0.527 | 0.712 | 0.792 | **0.875** | 0.858 – 0.929 | 0 of 8 | 8 | 0 | 1.000 | 2.81 | 118.4 | +0.012 |
| wd 0.7 | 0.466 | 0.512 | 0.623 | 0.671 | **0.737** | 0.671 – 0.857 | 0 of 8 | 8 | 0 | 1.000 | 4.45 | 118.0 | +0.008 |
| wd 2 | 0.466 | 0.223 | 0.157 | 0.165 | **0.174** | 0.102 – 0.328 | 0 of 8 | 0 | 8 | 1.000 | 33.38 | 115.9 | +0.000 |

At the start: training loss 7.70 x 1e-6, weight norm 117.7 (medians).

Frequency use at the end (medians; 512 neurons). Single-frequency neurons: input and output weights all on one frequency. Diagonal share: the part of the logits that depends on a + b only.

| condition | single-frequency neurons | diagonal share | test accuracy |
|---|---|---|---|
| (the networks at the start) | 214 | 0.13 | 0.466 |
| wd 0.1 | 243 | 0.24 | 0.954 |
| wd 0.2 | 256 | 0.25 | 0.957 |
| wd 0.5 | 250 | 0.20 | 0.875 |
| wd 0.7 | 233 | 0.17 | 0.737 |
| wd 2 | 220 | 0.09 | 0.174 |

Figures: unstick_p97_f0.1600_wd.png, unstick_p97_f0.1740_wd.png, unstick_p97_f0.1866.png, unstick_p97_f0.1866_back.png, unstick_p97_f0.1866_more.png, unstick_p97_f0.1866_shape.png, unstick_p97_f0.1866_wd.png, unstick_p97_f0.1993.png, unstick_p97_f0.1993_back.png, unstick_p97_f0.1993_more.png, unstick_p97_f0.1993_shape.png, unstick_p97_f0.1993_wd.png
