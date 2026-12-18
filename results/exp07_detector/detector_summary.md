# Phase 5 detector — full run with weight-statistics baseline (29 Nov 2026)

`python detector.py` (500 permutations, 100 power simulations). Raw: `detector_results.csv`,
`detector_power.csv`, `detector_oof_within.csv`, log `detector_log.txt`; figure
`figures/detector_within_p.png`. Weight stats: `weight_stats.csv` from Kaggle notebook version 7 (72 columns: Frobenius norm,
spectral norm, stable rank per weight matrix).

## Within p (main result; 80 models with p > 0, seed-grouped CV)

Out-of-fold Spearman with the OOD corner rate (mean over the 4 p levels); permutation
p-value with seeds shuffled jointly across p.

| group | ridge | top1 | top3 | best AUROC |
|---|---|---|---|---|
| behavior (ID success, steps, return, val loss) | .00 (p .42) | −.01 | −.03 | .49 |
| weights (norms, spectral norm, stable rank) | .02 (p .44) | .30 (p .07) | .29 (p .09) | .67 |
| cf: goal-pair behaviour | .25 (p .04) | **.34 (p .02)** | .32 (p .03) | .68 |
| internals (probes, patching, rdist, attribution) | −.27 (p .90) | −.18 | −.18 | .44 |
| cf + internals | .08 | .30 (p .06) | .25 | .66 |
| removal: goal hidden | .30 (p .01) | **.39 (p .002)** | – | .67 |
| all (now incl. weights) | .29 (p .05) | .38 (p .02) | **.46 (p .006)** | .74 |

Null 95th percentile ≈ .23–.31 depending on group/method. The ROC panel picks the best
method per group, so its AUROCs are slightly optimistic; the table reports all methods.

## Power check (planted signal in shuffled labels, same pipeline)

| planted r | internals top1 / top3 detected | cf top1 / top3 detected |
|---|---|---|
| .4 | 56% / 40% | 63% / 58% |
| .6 | 97% / 98% | 100% / 100% |

So a moderate (r ≈ .6) internal signal would almost surely be found; a weak one (r ≈ .4)
about half the time. The internals' negative scores are below the null median: no signal.

## Pooled (all 100 models, raw labels)

p alone: Spearman .92 (AUROC .95). Adding any group: .93–.96. Groups without p:
behavior .20, weights .51, internals .60, cf .55, removal .76 — they mostly re-encode p.

## Reading

1. **ID behaviour cannot tell models apart** within p (≈ 0): the project's premise holds.
2. **Counterfactual tests on ID data can** (≈ .34–.39, beat the null): goal-following at a
   high RTG on goal pairs, and what the model does when the goal is hidden. Both are
   behavioural probes, not internals; goal removal is a mild distribution shift.
3. **Internal features (as measured here) do not**, and the power check says a moderate
   internal signal would have been detected. Honest negative result for internals so far.
4. Labels of the same seed correlate across p (ρ ≈ .22): part of a model's misgeneralization
   comes from its seed (data + init), not only from p.
5. **Weight statistics are borderline** (top1 .30, p .07; not significant at .05). The strongest
   single columns (in-sample, within p) are block-0 attention QKV stable rank (−.39) and spectral
   norm (+.36): picking the best of 72 columns explains much of that. Adding weights to "all"
   raised top3 from .38 to .46 (p .006), so weights and the behavioural probes may carry
   partly different information — worth one check (cf + removal + weights) before claiming it.

## Update 30 Nov: with Phase 4 circuit features (Kaggle v9, 66 usable `circ_` columns)

Re-run of `python detector.py` (same settings, 11.7 min). The old outputs are in `detector_pre_circuit/`.

| group | ridge | top1 | top3 | best AUROC |
|---|---|---|---|---|
| circuit (learned head/neuron masks) | .04 (p .31) | −.18 (p .74) | −.13 (p .69) | .57 |
| all (now incl. circuit) | .25 (p .08) | .34 (p .04) | .40 (p .008) | .72 |

- **Within p**, the circuit features carry no signal, just like the other internals.
  Adding them to "all" dilutes it a little (top3 .46 → .40).
- **Pooled**, circuit alone gives Spearman .85 (AUROC .94), so the circuit features track p. It does not show within p.
- The other rows are unchanged (cf top1 .34 p .02; removal top1 .39 p .002).
