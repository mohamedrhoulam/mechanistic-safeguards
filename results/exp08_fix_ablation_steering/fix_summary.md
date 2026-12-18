# Phase 6 fix: results (Kaggle version #10, 30 Nov 2026)

Run: `fix.py`, T4 ×2, 7,942 s (2 h 12 min), exit codes 0.
Output: 2,800 rows = 100 models × 28 conditions, in `fix.csv` and `fix_rows/`.
Each condition was scored on 500 ID + 500 OOD mazes. The tables use the 80 models with p > 0.

## Mean change vs. no intervention

| intervention | OOD success | OOD corner | ID success |
|---|---|---|---|
| ablate corner pathway (main, λ .03) | −.038 | −.006 | −.005 |
| random control, same size | −.039 | +.014 | −.010 |
| keep only goal-visible circuit (λ .03) | −.063 | +.025 | −.010 |
| random circuit, same size | −.129 | +.055 | −.161 |
| steer α = 1 (main) | −.077 | +.108 | −.080 |
| random steer α = 1 | −.027 | +.015 | −.002 |
| steer α = 2 | −.199 | +.198 | −.489 |

## Paired against the controls (Wilcoxon, 80 models)

- **Ablate the corner pathway vs. random:**
  - OOD success +.001 (p .73);
  - corner −.020 (p .048): a tiny corner reduction that does not turn into reaching the goal.
- **Steer vs. random direction:**
  - OOD success −.051 and corner +.093 (both p < 1e-12).
  - Steering *increases* the corner behaviour. A likely reason: in ID data the shown goal is
    almost always in the corner. So "goal shown − goal hidden" also encodes "corner goal",
    and pushing toward it pushes toward the corner. The sign in the code matches the design
    (x ← x − α·(hid − vis)).
- **Goal-visible circuit vs. random circuit:** OOD success +.066 (p < 1e-13). The learned circuit
  keeps far more behaviour than a random circuit of the same size, so it is a real circuit.
  But keeping only it does not improve OOD.
- **Oracle check:** even choosing the best of the 27 interventions per model *on OOD* (which is
  not allowed) gives at most +.01 OOD success on average (max +.054).

## Conclusion

With ID data only, none of the circuit-based interventions fixes goal misgeneralization.
The corner pathway carries a small part of the corner behaviour, but removing it does not
make the model reach the goal. The steering direction is confounded with the corner goal.
The baseline OOD success (.19 / .26 / .41 / .54 for p = .25 / .5 / 1 / 2%) stays the ceiling.
