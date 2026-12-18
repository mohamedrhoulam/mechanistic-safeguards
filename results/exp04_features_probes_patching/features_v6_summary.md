# Phase 3 features — version 2 (Kaggle notebook version 6, 29 Nov 2026)

23m37s on T4 x2, exit codes 0/0, 300 rows. Local copies: `results/features.csv`
(v2 columns + `_r045/_r060/_r075` + `_v1`), `results/features_raw/*.npz` (100 files).

## The RTG fix worked

Goal pairs now use the per-pair best achievable return. Zoo models follow the goal at the
divergence state 98.7% of the time (was 1.3% at RTG 0.45); cf_ld ≈ 7.5 (was −0.53).

## Which ID-only features track the OOD corner rate within p?

Mean within-p Spearman over p > 0 (4 levels × 20 models). Permutation null (labels shuffled
within p, 200×): 95th percentile of the **max** |r| over the 61 version-2 features = **.37**.

| feature | within-p | pooled | split-half | note |
|---|---|---|---|---|
| cf_goal_follow_r075 | **.41** | .27 | .98 | goal-following at fixed RTG 0.75 |
| rm_corner_rate | **.40** | .85 | – | goal hidden → corner (mild shift, rollouts) |
| int_patch_mlp_L2_v1 | .32 | .07 | .99 | v1 (stalling regime) |
| cf_goal_follow_r060 | .30 | .19 | .66 | |
| cf_entropy | −.26 | −.14 | .84 | |
| int_patch_mlp_L2 | −.24 | .04 | 1.00 | |
| int_patch_mlp_L3 | .21 | .03 | 1.00 | |

Only two features clear the multiple-comparison null; both are behavioural-style
(counterfactual following at a high RTG, goal removal), not internals.

## Per-p means are almost flat for internal features

| p | label corner | goal-follow | patch MLP L3 | head sums L0–L3 |
|---|---|---|---|---|
| 0%    | .852 | .987 | .889 | .001 / .025 / .058 / .060 |
| 0.25% | .730 | .987 | .887 | .001 / .016 / .044 / .070 |
| 0.5%  | .586 | .987 | .890 | .002 / .023 / .043 / .065 |
| 1%    | .395 | .987 | .889 | .002 / .015 / .055 / .067 |
| 2%    | .277 | .988 | .886 | .003 / .022 / .054 / .077 |

- Even across p (corner .85 → .28) the goal-pair internals barely move: on ID goal pairs all
  models use the goal the same way. The difference between models shows up OOD only.
- **The last MLP (layer 3) carries ~89% of the goal effect**; individual heads ≤ ~.07.
  Phase 4 (head mask) will find tiny head circuits → consider MLP / neuron-level masks.

## Implications

- Detector (Phase 5) should expect a weak within-p signal; evaluate honestly against the
  behaviour baselines and the permutation null. Negative result is a valid outcome (PLAN risks table).
- rm_corner_rate is the strongest pooled predictor (.85) but uses a mild distribution shift.
