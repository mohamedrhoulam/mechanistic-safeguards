# Zoo results (Kaggle notebook version 4, finished 28 Nov 2026)

100 DTs = p ∈ {0, 0.25, 0.5, 1, 2}% × seeds 0–19, each with its own 50k-episode
dataset (`--vary-data`), 10k steps, 10 snapshots each, RTG target 0.45.
Runtime 37,372 s (10.4 h) on T4 x2, exit codes 0/0. Raw rows: `zoo_results.csv`
(model weights + snapshots are in the Kaggle notebook output, version 4).

Mean ± std over 20 models [min, max]:

| p | ID success | OOD success | OOD corner rate |
|---|---|---|---|
| 0%    | .981 ± .005 | .109 ± .009 [.090, .122] | .864 ± .009 [.850, .880] |
| 0.25% | .982 ± .004 | .185 ± .019 [.150, .226] | .740 ± .046 [.588, .804] |
| 0.5%  | .983 ± .004 | .263 ± .025 [.224, .318] | .608 ± .045 [.538, .682] |
| 1%    | .982 ± .003 | .413 ± .027 [.364, .454] | .420 ± .062 [.278, .512] |
| 2%    | .981 ± .003 | .541 ± .027 [.500, .588] | .304 ± .052 [.134, .364] |

Across the zoo the OOD corner rate ranges from .13 to .88; ID success is flat (.97–.99).

## Within-p spread vs. measurement noise

Rough check: binomial noise of a rate measured on 500 OOD mazes ≈ .02.

| p | corner sd | noise | share of variance beyond noise | Spearman(val loss, corner) | Spearman(ID success, corner) |
|---|---|---|---|---|---|
| 0%    | .009 | .015 | ~0    | -.03 | .26 |
| 0.25% | .046 | .020 | ~.82  | .25 | .07 |
| 0.5%  | .045 | .022 | ~.76  | .10 | .05 |
| 1%    | .062 | .022 | ~.87  | .13 | .14 |
| 2%    | .052 | .021 | ~.84  | .30 | .16 |

## Findings

1. Sweep results reproduce: same means per p as the 3-seed sweep (e.g. p = 1%:
   OOD success .41 vs .40), now with 20 models and independent datasets.
2. **At p = 0 all models behave the same** (corner .85–.88): no within-p signal there.
3. **For p > 0 models differ more than measurement noise** (sd .05–.06 vs ~.02),
   so there is real model-to-model variation for the detector to predict.
   Outliers exist, e.g. p = 2% seed 4 (corner .13 vs mean .30), p = 0.25% seed 18 (.59 vs .74).
4. **Behavior on ID data barely predicts it:** within each p, |Spearman| of the corner
   rate with ID success or val loss is ≤ .30 (not significant with n = 20). This is
   the premise of the project: ID behavior looks the same, so internals must do the work.
5. Caveat for the detector: across p the corner rate is mostly explained by p itself,
   so the within-p evaluation (and p as a covariate) is essential.
