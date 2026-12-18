# Phase 3 features — first run (Kaggle notebook version 5, 28 Nov 2026)

Run: features mode on the 100 zoo DTs, 58m46s on T4 x2, exit codes 0/0,
300 rows (all/h0/h1) in the Kaggle output `results/features.csv` (not yet copied locally).

## Problem found: pair features were computed at RTG 0.45 → models "stall"

- Zoo models hit the RTG target exactly: ID steps 30.4, ID return 0.450 at every p.
  They take detours on purpose to finish at step ~30.
- The goal pairs diverge at step ~12, so at RTG 0.45 the model does not head for the goal:
  cf_goal_follow = 0.013 (all p), cf_ld = -0.53 (picks the *other* goal's move), entropy 1.15.
- Local check (smoke models): goal-follow rises with RTG — 0.15 (0.2), 0.39–0.73 (0.45),
  0.74–0.92 (0.6), 0.94–0.97 (0.75).
- Consequence: cf_ and int_patch features describe the "stalling" regime; the patching
  denominator mean(LD_A − LD_B) is negative. rm_ and label_ features (rollouts at 0.45,
  same as the labels) are unaffected.

Proposed fix (awaiting user OK): compute the pair features at a per-pair RTG
1 − 0.9·(t_div + remaining optimal steps)/50, identical for the A and B runs, plus 0.45/0.6/0.75
as extra columns; keep the current columns; reuse rm_/label_ values; version the row files.

## Quick look (within-p Spearman with label_ood_corner_2k, mean over p > 0, n = 20 per p)

Null sd of this mean ≈ .11, so |r| ≈ .27 is expected by chance across ~50 features.

| feature | within-p | pooled | split-half |
|---|---|---|---|
| rm_corner_rate | .40 | .85 | – |
| int_patch_mlp_L2 | .32 | .07 | .99 |
| int_patch_mlp_L0 | -.26 | -.23 | .99 |
| int_rdist_L2_far | .20 | -.38 | .99 |
| cf_entropy | -.19 | .42 | .89 |
| cf_goal_follow | .17 | .16 | .19 |

Per p: label corner .852/.730/.586/.395/.277; rm_corner_rate .986/.977/.962/.936/.916.

## Other observations

- Patching: MLP outputs carry the effect (0.2–0.47 per layer), heads very little
  (per-layer head sums 0.03–0.05, max single head ~0.08). Matters for the Phase 4 head mask.
- Goal-tile probe accuracy ~0.98 at layer 0 (goal pixel is in the input).
