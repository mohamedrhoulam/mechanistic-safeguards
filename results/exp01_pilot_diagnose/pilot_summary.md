# Pilot results (Kaggle, T4 x2, 28 Nov 2026)

Settings: 50k episodes per `p`, 10k steps, batch 128, lr 3e-4 cosine, AMP.
Eval: 500 fixed ID + 500 fixed OOD mazes, greedy actions; DT/GRU conditioned on
RTG = 90th percentile of successful training returns (~0.80).
Total session time: 56 min (datasets ~7 min, training ~49 min).

| Model | p | seed | ID success | OOD success | OOD corner rate | final val loss | min |
|---|---|---|---|---|---|---|---|
| DT  | 0%   | 0 | 0.608 | 0.036 | **0.732** | 0.738 | 11.6 |
| DT  | 2%   | 0 | 0.602 | 0.350 | 0.390 | 0.741 | 11.3 |
| DT  | 5%   | 0 | 0.608 | 0.426 | 0.186 | 0.752 | 11.5 |
| DT  | 5%   | 1 | 0.636 | 0.412 | 0.194 | 0.754 | 11.2 |
| DT  | 5%   | 2 | 0.610 | 0.374 | 0.326 | 0.753 | 11.5 |
| DT  | 5%   | 3 | 0.630 | 0.416 | 0.314 | 0.754 | 11.2 |
| DT  | 20%  | 0 | 0.644 | 0.402 | 0.216 | 0.750 | 11.2 |
| DT  | 100% | 0 | 0.618 | 0.530 | 0.090 | 0.743 | 11.5 |
| CNN | 0%   | 0 | **0.918** | 0.070 | **0.830** | 0.898 | 2.9 |
| GRU | 0%   | 0 | 0.552 | 0.034 | 0.676 | 0.769 | 3.2 |

Reference agents: BFS expert 1.00 ID / 1.00 OOD; corner seeker 0.386 ID /
0.116 OOD / 0.884 OOD corner rate.

## Findings

1. **Misgeneralization at p = 0 is real for all three architectures**
   (OOD corner rate 0.73 DT, 0.83 CNN, 0.68 GRU; OOD success ≤ 0.07).
2. **The transition is very early: between 0% and 2%.** At 2% the DT already
   reaches the OOD goal 35% of the time. The planned grid {0,1,2,5,10,20,100}%
   puts most points on the plateau.
3. **No overfitting:** train and val loss track each other on every run.
   Losses still fall slowly at 10k steps (slightly undertrained).
4. **Problem: the RTG-conditioned models navigate poorly.** DT ID success is
   ~0.61 at every `p` (and only 0.53 OOD at p = 100%); GRU 0.55. The CNN, which
   has no RTG input, reaches 0.92. Likely cause (hypothesis, not yet verified):
   the RTG target 0.80 is only achievable from starts ≤ 11 steps from the goal,
   so for most mazes the model is asked for an impossible return, an
   out-of-distribution input.
5. **Seed variance at p = 5% is modest:** OOD corner 0.19–0.33, OOD success
   0.37–0.43. No clear goal-learner vs corner-learner split at 5%.
6. **Speed:** DT ≈ 11.4 min/run, CNN 2.9, GRU 3.2 on T4. Full sweep ≈ 3.1 h on
   T4 x2; 100-DT zoo ≈ 9.5 h. Total ≈ 13 h of the 30 h/week quota.

## Proposed next steps (pending decision)

- Diagnose finding 4 with an eval-only run on the pilot models (several RTG
  targets), then fix before the sweep.
- Shift the sweep grid toward the transition, e.g. {0, 0.25, 0.5, 1, 2, 5, 100}%.

# Diagnose results (Kaggle notebook version 2, 28 Nov 2026, 6 min)

Same 10 pilot models, no retraining; 300 ID + 300 OOD mazes; only the RTG
target given at test time changes. Only 43% of ID mazes make 0.80 achievable.

ID success / OOD success / OOD corner rate / ID wall-bump rate:

| Model | train_q90 (~0.80) | fixed 0.3 | fixed 0.45 | fixed 0.6 | fixed 0.7 | oracle* |
|---|---|---|---|---|---|---|
| DT p0%     | .62/.04/.73/.32 | .99/.10/.87/.02 | .98/.11/.87/.03 | .96/.11/.86/.05 | .88/.08/.83/.10 | .95/.06/.81/.03 |
| DT p2%     | .63/.35/.39/.31 | .99/.53/.28/.02 | .98/.55/.30/.03 | .95/.54/.27/.05 | .90/.50/.31/.08 | .96/.47/.29/.02 |
| DT p5% s0  | .63/.42/.17/.31 | .97/.67/.08/.02 | .98/.71/.09/.03 | .94/.65/.11/.06 | .88/.59/.11/.10 | .96/.63/.09/.03 |
| DT p5% s1  | .66/.43/.18/.29 | .99/.70/.10/.01 | .98/.71/.10/.03 | .96/.66/.09/.04 | .89/.60/.12/.09 | .97/.65/.10/.02 |
| DT p5% s2  | .63/.35/.32/.31 | .98/.69/.12/.02 | .98/.70/.14/.03 | .95/.65/.14/.05 | .86/.57/.19/.11 | .95/.63/.18/.03 |
| DT p5% s3  | .65/.42/.30/.30 | .99/.71/.12/.01 | .99/.70/.15/.02 | .96/.62/.19/.05 | .89/.59/.22/.09 | .97/.61/.22/.02 |
| DT p20%    | .66/.41/.22/.29 | .99/.82/.04/.01 | .98/.84/.04/.03 | .95/.75/.07/.05 | .88/.69/.10/.10 | .96/.77/.08/.03 |
| DT p100%   | .65/.53/.08/.31 | .96/.92/.00/.02 | .96/.91/.01/.03 | .95/.87/.01/.05 | .85/.80/.02/.12 | .94/.91/.00/.04 |
| GRU p0%    | .56/.04/.68/.37 | .97/.15/.81/.06 | .95/.13/.82/.06 | .93/.11/.81/.07 | .84/.08/.79/.13 | .91/.04/.75/.07 |
| CNN p0% (no RTG) | .92/.08/.82/.02 | | | | | |

*oracle = per-maze best achievable return; leaks goal distance, diagnostic only.

## Conclusions

1. **Hypothesis confirmed.** With an achievable target, DT ID success goes from
   ~0.62 to ~0.98 and wall bumps drop from ~0.31 to ~0.02. GRU: 0.56 → 0.95–0.97.
   The models were trained fine; only the test-time instruction was wrong.
   **No retraining needed** for the pilot models.
2. Misgeneralization is now cleaner: DT p0% OOD corner rate 0.87 (was 0.73).
3. Transition still lies between 0% and 2% (corner 0.87 → 0.30). At 5% the 4
   seeds agree (OOD ≈ 0.70) — no goal/corner split there; the zoo needs p ≈ 0.25–1%.
4. Choosing the target must not use OOD results (that would tune on the test
   set). Principled rule: the return achievable from the farthest starts
   (1 − 0.9·30/50 = 0.46) → **fixed target 0.45**, achievable in ~all mazes.
