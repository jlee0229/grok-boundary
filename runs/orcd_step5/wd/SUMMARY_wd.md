# Fresh networks at another weight decay (p = 97, width 512)

Same masks and inits as the long runs at weight decay 1, trained from scratch. "Reached 0.95" counts runs whose test accuracy was at or above 0.95 at some logged step; "end" is the median test accuracy at the last step.


## Weight decay 0.3

| train fraction | runs | reached 0.95 | end (lowest – highest) | change over the last fifth | median step to 0.95 | steps run | weight decay 1: reached 0.95 | end | steps run |
|---|---|---|---|---|---|---|---|---|---|
| 0.2205 | 16 | 16 | 0.980 (0.962 – 0.989) | +0.037 | 181,500 | 220,500 | 16 of 16 | 0.972 | 3,000,000 |
| 0.2099 | 16 | 16 | 0.970 (0.957 – 0.976) | +0.027 | 306,000 | 365,500 | 0 of 16 | 0.843 | 3,000,000 |
| 0.1993 | 16 | 16 | 0.965 (0.951 – 0.981) | +0.008 | 701,500 | 952,000 | 0 of 16 | 0.490 | 3,000,000 |
| 0.1866 | 16 | 0 | 0.800 (0.716 – 0.850) | +0.010 | – | 2,000,000 | 0 of 16 | 0.064 | 3,000,000 |
| 0.174 | 16 | 0 | 0.214 (0.139 – 0.400) | +0.018 | – | 2,000,000 | 0 of 16 | 0.001 | 3,000,000 |
| 0.16 | 16 | 0 | 0.003 (0.001 – 0.011) | +0.000 | – | 2,000,000 | 0 of 16 | 0.000 | 3,000,000 |
| 0.14 | 16 | 0 | 0.000 (0.000 – 0.000) | +0.000 | – | 2,000,000 | – | – | – |

Boundary (median end test accuracy crosses 0.95): 0.1981 at weight decay 0.3; 0.2187 at weight decay 1 in the long runs.
