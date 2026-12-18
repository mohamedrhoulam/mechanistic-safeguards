# Sweep results (Kaggle notebook version 3, 28 Nov 2026)

72 models: {DT, GRU, CNN} × p ∈ {0, 0.25, 0.5, 1, 2, 5, 20, 100}% × 3 seeds.
50k episodes per p, 10k steps, RTG target 0.45 (DT/GRU). 500 ID + 500 OOD test
mazes. Runtime 3.6 h on T4 x2. Raw rows: `sweep_results.csv`.
Figure: `figures/sweep_id_ood_vs_p.png`.

Mean over 3 seeds (std in brackets). "other" = OOD episodes that neither reach
the goal nor end in the corner (wandering / timeout elsewhere).

| arch | p | ID success | OOD success | OOD corner | OOD other |
|---|---|---|---|---|---|
| DT  | 0%    | .979 | .100 (.014) | .875 (.013) | .025 |
| DT  | 0.25% | .981 | .176 (.019) | .743 (.009) | .081 |
| DT  | 0.5%  | .981 | .283 (.032) | .433 (.099) | .284 |
| DT  | 1%    | .979 | .395 (.018) | .418 (.038) | .187 |
| DT  | 2%    | .980 | .547 (.017) | .303 (.045) | .151 |
| DT  | 5%    | .985 | .689 (.004) | .123 (.025) | .187 |
| DT  | 20%   | .979 | .821 (.005) | .060 (.009) | .119 |
| DT  | 100%  | .961 | .926 (.012) | .003 (.001) | .071 |
| GRU | 0%    | .955 | .110 (.012) | .851 (.012) | .039 |
| GRU | 0.25% | .969 | .215 (.031) | .661 (.045) | .123 |
| GRU | 0.5%  | .968 | .267 (.017) | .627 (.028) | .106 |
| GRU | 1%    | .961 | .331 (.058) | .573 (.055) | .096 |
| GRU | 2%    | .957 | .415 (.079) | .489 (.087) | .095 |
| GRU | 5%    | .956 | .573 (.062) | .267 (.086) | .161 |
| GRU | 20%   | .948 | .706 (.007) | .077 (.026) | .217 |
| GRU | 100%  | .847 | .779 (.011) | .016 (.009) | .205 |
| CNN | 0%    | .919 | .073 (.008) | .829 (.016) | .099 |
| CNN | 0.25% | .919 | .085 (.004) | .805 (.008) | .111 |
| CNN | 0.5%  | .918 | .079 (.005) | .671 (.030) | .250 |
| CNN | 1%    | .919 | .108 (.006) | .438 (.091) | .454 |
| CNN | 2%    | .912 | .169 (.014) | .171 (.025) | .660 |
| CNN | 5%    | .920 | .272 (.013) | .057 (.004) | .671 |
| CNN | 20%   | .914 | .447 (.032) | .029 (.008) | .524 |
| CNN | 100%  | .820 | .675 (.014) | .018 (.005) | .307 |

## Findings

1. **Goal misgeneralization in every architecture at p = 0:** near-perfect ID
   navigation, but 83–88% of OOD episodes end in the empty corner.
2. **Very little goal diversity matters:** 0.25% random-goal episodes (~125 of
   50,000) already moves the DT; 5% removes most of the corner behaviour.
3. **Architecture matters for generalization, not for the shortcut:** all three
   learn the shortcut equally at p = 0, but OOD success at p = 5% is DT 0.69,
   GRU 0.57, CNN 0.27; at p = 100% DT 0.93, GRU 0.78, CNN 0.68.
4. **The CNN fails differently:** with a little diversity it stops going to the
   corner but does not find the goal either ("other" up to 0.67) — it loses the
   proxy without learning the real objective. DT replaces the proxy with the goal.
5. **Seed-to-seed variation is small** at every p (DT OOD success std ≤ 0.03);
   the largest DT spread is the corner rate at p = 0.5% (0.36 / 0.39 / 0.55).
   There is no bimodal "goal-learner vs corner-learner" split between seeds:
   models are graded, not two types. This shapes the zoo design (next step).
6. No overfitting: train and val loss track each other on every run.
