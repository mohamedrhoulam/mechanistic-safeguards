# Data-size check: fraction vs count of random-goal episodes

12 models: p in [0.005, 0.01], N in [25000, 50000, 100000], seeds [np.int64(0), np.int64(1)]; 10k steps for every N.

## Mean over the 2 seeds

|                 |   id_success |   ood_success |   ood_corner_rate |   count |
|:----------------|-------------:|--------------:|------------------:|--------:|
| (0.005, 25000)  |        0.975 |         0.223 |             0.676 |     125 |
| (0.005, 50000)  |        0.986 |         0.285 |             0.514 |     250 |
| (0.005, 100000) |        0.981 |         0.276 |             0.572 |     500 |
| (0.01, 25000)   |        0.976 |         0.348 |             0.432 |     250 |
| (0.01, 50000)   |        0.984 |         0.39  |             0.397 |     500 |
| (0.01, 100000)  |        0.981 |         0.426 |             0.336 |    1000 |

## Same number of random-goal episodes, different fraction

Count hypothesis predicts diff_ood = 0.

|   count |   seed |   ood_p1%_N |   ood_p0.5%_2N |   diff_ood |   corner_p1%_N |   corner_p0.5%_2N |
|--------:|-------:|------------:|---------------:|-----------:|---------------:|------------------:|
|     250 |      0 |       0.346 |          0.29  |      0.056 |          0.422 |             0.484 |
|     250 |      1 |       0.35  |          0.28  |      0.07  |          0.442 |             0.544 |
|     500 |      0 |       0.412 |          0.302 |      0.11  |          0.404 |             0.54  |
|     500 |      1 |       0.368 |          0.25  |      0.118 |          0.39  |             0.604 |

Mean diff_ood = +0.088 (4/4 pairs > 0)

## OLS: ood = a + b_p*log2(p) + b_N*log2(N) (count only -> b_p = b_N; fraction only -> b_N = 0)

- **ood_success**: per doubling of p +0.127 [95% boot +0.105, +0.150]; per doubling of N +0.033 [+0.019, +0.047]; b_p - b_N +0.094 [+0.071, +0.117]
- **ood_corner_rate**: per doubling of p -0.199 [95% boot -0.234, -0.166]; per doubling of N -0.050 [-0.074, -0.027]; b_p - b_N -0.149 [-0.178, -0.120]

## Reproduction: N=50k vs the same zoo model (same p, seed, data seed)

| zoo_name         |   ood_success |   ood_success_zoo |   ood_corner_rate |   ood_corner_rate_zoo |   diff_in_zoo_sd |
|:-----------------|--------------:|------------------:|------------------:|----------------------:|-----------------:|
| zoo_dt_p0.005_s0 |         0.29  |             0.258 |             0.484 |                 0.538 |            1.274 |
| zoo_dt_p0.01_s0  |         0.412 |             0.416 |             0.404 |                 0.356 |           -0.149 |
| zoo_dt_p0.005_s1 |         0.28  |             0.23  |             0.544 |                 0.608 |            1.99  |
| zoo_dt_p0.01_s1  |         0.368 |             0.386 |             0.39  |                 0.278 |           -0.67  |
