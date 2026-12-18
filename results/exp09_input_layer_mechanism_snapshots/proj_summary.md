# proj read-out analysis (100 models, 30 probe mazes, 9 seen cells, 56 far cells)

## Means by p

|      p |   read_far |   read_seen |   read_ratio |   pos_far |   pos_seen |   w_ratio |   read_far34 |   read_far5 |   pos_far34 |   pos_far5 |   label_ood_success |
|-------:|-----------:|------------:|-------------:|----------:|-----------:|----------:|-------------:|------------:|------------:|-----------:|--------------------:|
| 0      |      0.078 |       0.082 |        0.952 |     0.414 |      0.81  |     0.891 |        0.077 |       0.078 |       0.384 |      0.409 |               0.109 |
| 0.0025 |      0.089 |       0.109 |        0.828 |     0.514 |      0.814 |     0.89  |        0.086 |       0.092 |       0.453 |      0.525 |               0.185 |
| 0.005  |      0.103 |       0.135 |        0.774 |     0.592 |      0.809 |     0.898 |        0.096 |       0.109 |       0.519 |      0.607 |               0.263 |
| 0.01   |      0.119 |       0.166 |        0.722 |     0.664 |      0.812 |     0.896 |        0.109 |       0.126 |       0.601 |      0.679 |               0.413 |
| 0.02   |      0.133 |       0.181 |        0.744 |     0.728 |      0.81  |     0.899 |        0.122 |       0.142 |       0.668 |      0.742 |               0.541 |

## Within p (80 models, p > 0): Spearman with the final OOD labels

| feature    | label             |   within_p_rho |   p_perm_joint |   rho_p0.0025 |   rho_p0.005 |   rho_p0.01 |   rho_p0.02 |   pooled_rho_with_p |
|:-----------|:------------------|---------------:|---------------:|--------------:|-------------:|------------:|------------:|--------------------:|
| read_far   | label_ood_corner  |         -0.218 |          0.128 |        -0.413 |       -0.066 |      -0.075 |      -0.319 |               0.927 |
| read_far   | label_ood_success |          0.378 |          0.006 |         0.337 |        0.39  |       0.348 |       0.435 |               0.927 |
| read_seen  | label_ood_corner  |         -0.185 |          0.188 |        -0.458 |       -0.245 |       0.057 |      -0.096 |               0.942 |
| read_seen  | label_ood_success |          0.318 |          0.015 |         0.558 |        0.383 |       0.366 |      -0.035 |               0.942 |
| read_ratio | label_ood_corner  |          0.031 |          0.81  |         0.179 |        0.075 |      -0.045 |      -0.083 |              -0.611 |
| read_ratio | label_ood_success |         -0.021 |          0.886 |        -0.331 |        0.004 |       0.037 |       0.208 |              -0.611 |
| pos_far    | label_ood_corner  |          0     |          0.999 |        -0.218 |        0.023 |       0.34  |      -0.143 |               0.927 |
| pos_far    | label_ood_success |          0.195 |          0.159 |         0.351 |        0.239 |       0.05  |       0.14  |               0.927 |
| pos_seen   | label_ood_corner  |          0.241 |          0.098 |         0.137 |        0.176 |       0.585 |       0.065 |              -0.027 |
| pos_seen   | label_ood_success |         -0.078 |          0.59  |         0.166 |       -0.02  |      -0.44  |      -0.02  |              -0.027 |
| w_ratio    | label_ood_corner  |          0.225 |          0.132 |        -0.035 |        0.406 |       0.182 |       0.349 |               0.127 |
| w_ratio    | label_ood_success |         -0.202 |          0.168 |         0.077 |       -0.43  |      -0.38  |      -0.076 |               0.127 |
| read_far34 | label_ood_corner  |         -0.257 |          0.084 |        -0.243 |       -0.182 |      -0.08  |      -0.522 |               0.92  |
| read_far34 | label_ood_success |          0.387 |          0.003 |         0.29  |        0.396 |       0.282 |       0.581 |               0.92  |
| read_far5  | label_ood_corner  |         -0.197 |          0.172 |        -0.518 |        0.032 |      -0.099 |      -0.202 |               0.93  |
| read_far5  | label_ood_success |          0.369 |          0.006 |         0.451 |        0.278 |       0.401 |       0.346 |               0.93  |
| pos_far34  | label_ood_corner  |         -0.059 |          0.679 |        -0.05  |       -0.146 |       0.281 |      -0.322 |               0.92  |
| pos_far34  | label_ood_success |          0.204 |          0.146 |         0.119 |        0.398 |       0.06  |       0.24  |               0.92  |
| pos_far5   | label_ood_corner  |          0.071 |          0.642 |        -0.163 |        0.155 |       0.344 |      -0.053 |               0.918 |
| pos_far5   | label_ood_success |          0.171 |          0.228 |         0.355 |        0.133 |       0.083 |       0.111 |               0.918 |

Permutation: seeds shuffled jointly across p (2000x). Uncorrected; 20 tests (Bonferroni .05 -> 0.0025). Only read_far, read_seen, read_ratio, pos_far, pos_seen, w_ratio were planned; the far34/far5 split was added after a review.

## p = 0 only (20 models)

| feature    |   rho_ood_success |   rho_ood_corner |
|:-----------|------------------:|-----------------:|
| read_far   |            -0.017 |           -0.169 |
| read_seen  |             0.445 |           -0.36  |
| read_ratio |            -0.314 |            0.039 |
| pos_far    |             0.003 |            0.113 |
| pos_seen   |             0.448 |           -0.005 |
| w_ratio    |            -0.001 |            0.106 |
| read_far34 |             0.058 |           -0.245 |
| read_far5  |            -0.08  |           -0.12  |
| pos_far34  |             0.132 |            0.054 |
| pos_far5   |             0.085 |            0.042 |