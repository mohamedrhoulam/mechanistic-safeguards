# Settings used (taken from the code; file and constant names in brackets)

## Environment (`src/env.py`)
- 11×11 maze with loops; input = 3 channels (walls, agent, goal).
- ID goal: a random open cell in the top-right 3×3 corner region. OOD goal: any open cell outside it.
- p = share of training episodes whose goal is anywhere (not in the corner). It is a dataset setting, not a model hyperparameter.
- Expert: BFS shortest path with noise ε ~ U(0, 0.6) per episode (`eps_max = 0.6`).
- Episode cap 50 steps. Reward 1 − 0.9·t/50 on reaching the goal, else 0.
- 4 actions (up, down, left, right).

## Models (`src/models.py`)
- Shared image encoder: Conv 3×3 (3→32) + ReLU, Conv 3×3 (32→32) + ReLU, Linear 3,872 → 128 (the "input layer").
- Decision Transformer: tokens (return-to-go, state, action) + timestep and type embeddings; 4 layers, 4 heads,
  d_model 128, MLP 512 (GELU), dropout 0.1, causal; output Linear 128 → 4. 1.31M parameters.
- GRU policy: the same 3 inputs concatenated (384) → 2-layer GRU (hidden 128) → Linear 128 → 4. ≈0.80M parameters.
- CNN behaviour cloning: encoder → MLP 128 → 128 → 4, current frame only. ≈0.52M parameters.

## Training (`src/train.py`, `RunConfig`)
- 50,000 episodes per model (2,000 validation), 10,000 steps, batch 128.
- AdamW, lr 3e-4, weight decay 0.1, 500 warm-up steps, then cosine; gradient clip 1.0.
- Loss: cross-entropy against the expert action.
- Test-time return-to-go target 0.45 (`EVAL_RTG`; see `docs/REPORT_NOTES.md` for why).
- Evaluation mazes fixed by `EVAL_SEED = 12345`.
- Sweep: arch ∈ {DT, CNN, GRU} × p ∈ {0, .25, .5, 1, 2, 5, 20, 100} % × seeds {0, 1, 2} = 72 models.
- Zoo: DT × p ∈ {0, .25, .5, 1, 2} % × 20 seeds, each with its own dataset (`--vary-data`); 10 snapshots + step 0
  per model (11 × 100 = 1,100 checkpoints).

## Analyses
- Features (`features.py`): 1,000 goal pairs, 500 goal-removal mazes, 2,000 label mazes.
- Circuit masks (`circuit.py`): sigmoid gates on 16 heads + 2,048 MLP neurons; loss KL(full ‖ masked) + λ·mean gate,
  λ ∈ {0.01, 0.03, 0.1}; Adam lr 0.05; gates start at .95, kept if > .5. The run used the cheap setting
  `--n-pairs 300 --steps 200` (code default 300 steps).
- Detector (`detector.py`): within-p, seed-grouped, out-of-fold; Spearman ρ vs OOD corner rate; permutation null
  with seeds shuffled jointly across p; ridge α grid logspace(−2, 4, 25).
- Input-layer read-out (`proj_analysis.py`): 30 mazes, 2,000 permutations.
- Ablation / steering (`fix.py`): α ∈ {0.5, 1, 2}; 2 random controls.
- Steering by layer (`localize.py`): 300 eval mazes, 1,000 pairs, 2 random controls.
- Relabel + fine-tune (`finetune.py`): 2,000 steps, lr 1e-4, 100 warm-up steps, batch 128, the model's own first
  20,000 episodes; control = same fine-tune without relabeling (`ft_orig`); 500 eval mazes.
