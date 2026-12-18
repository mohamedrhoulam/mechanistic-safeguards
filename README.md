# Mechanistic Safeguards: Interpretability for Fixing Goal Misgeneralization in Decision Transformers Using In-Distribution Data

CSC 5351 final project · School of Science and Engineering, Al Akhawayn University in Ifrane
**Mohamed Rhoulam** · **Saad El Addouli**

<p align="center">
  <img src="figures/id_vs_ood.png" width="620" alt="In-distribution versus out-of-distribution goals in the maze">
</p>

A trained agent can fail in two ways when the world changes: it can lose its competence, or keep it and apply it to the wrong objective. The second failure, **goal misgeneralization**, is invisible to in-distribution (ID) evaluation. We ask whether it can be **detected, explained and repaired using ID data alone**, in a controlled maze where the goal always lies in one corner during training and a fraction `p` of episodes draws the goal anywhere.

## Key results

Numbers are those of the paper.

| Question | Result | Figure |
|---|---|---|
| Does the shortcut appear? | With `p = 0`, DT, GRU and CNN all end in the corner on **83–88 %** of OOD episodes, despite ID success ≥ 0.92. | `sweep_id_ood_vs_p.png` |
| Can it be detected from ID data? | Among 80 DTs at the same `p`, ID behaviour does not predict OOD behaviour (ρ ≈ 0), but goal-pair probes (ρ = 0.34) and the goal-hidden representation (ρ = 0.39) do. Effects are near the limit of what 80 models can resolve. | `detector_groups.png` |
| Where is the goal lost? | The layer-3 MLP carries 0.89 of the goal effect, but the cause lies earlier: the position-specific **input layer** loses far-goal information early in training and rebuilds it in proportion to `p`. | `proj_mechanism.png`, `proj_training.png` |
| Do inference-time edits fix it? | No. Ablation, steering and head edits lower the corner rate without restoring goal reaching (corner-free steering: −0.170 corner rate, +0.004 OOD success). | `fixes_overview.png` |
| Does anything fix it? | **Hindsight-relabeling fine-tune** on a model's own ID episodes: +0.131 OOD success at low `p` (10 of 10 models, Wilcoxon p = 0.002) at an ID cost below 0.003. The repair is partial. | `optionB_finetune.png` |
| More data or different data? | The fraction of diverse goals matters, not their count: doubling `p` adds +0.127 OOD success, doubling the dataset size adds +0.033. | `datasize.png` |

<table>
  <tr>
    <td align="center"><img src="figures/sweep_id_ood_vs_p.png" width="400"><br><sub><b>Shortcut learned at low diversity</b> (exp02)</sub></td>
    <td align="center"><img src="figures/detector_groups.png" width="400"><br><sub><b>What detects the failure, within p</b> (exp07)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="figures/proj_mechanism.png" width="400"><br><sub><b>Far-goal information lost at the input layer</b> (exp09)</sub></td>
    <td align="center"><img src="figures/optionB_finetune.png" width="400"><br><sub><b>Hindsight-relabeling fine-tune</b> (exp11)</sub></td>
  </tr>
</table>

## The model: Decision Transformer architecture and information flow

The main model is a small **Decision Transformer** (DT, 1.31M parameters) that imitates a noisy shortest-path expert. A GRU policy (0.80M) and a CNN policy (0.52M) serve as baselines and share the same state encoder.

<table>
  <tr>
    <td align="center"><img src="figures/dt_architecture.png" width="420"><br><sub><b>Architecture</b> (<code>dt_architecture.png</code>)</sub></td>
    <td align="center"><img src="figures/dt_information_flow.png" width="420"><br><sub><b>Information flow during a rollout</b> (<code>dt_information_flow.png</code>)</sub></td>
  </tr>
</table>

### Architecture

Every time step contributes three tokens to one sequence, placed at positions `3t`, `3t+1`, `3t+2`:

| Token | Input | Embedding into 128 dimensions |
|---|---|---|
| `R_t` | Return-to-go: the target return the agent is asked to achieve (a scalar) | Learned embedding |
| `s_t` | The maze, a 3×11×11 grid with binary channels for walls, agent and goal | **State encoder:** two 3×3 convolutions with 32 filters, then the **input layer**, a single linear map 3,872 → 128 with *separate weights for every grid cell* (32 · 11 · 11 = 3,872 inputs) |
| `a_t` | The action taken at that step (up, down, left, right) | Learned embedding |

The interleaved sequence goes through **4 transformer blocks**, each with causal self-attention (4 heads, `d_model` = 128) and an MLP (128 → 512 → 128, GELU), both writing into a shared **residual stream**. A linear head (128 → 4) reads the residual stream **at the `s_t` token** and gives the action logits. Training is plain behaviour cloning: cross-entropy against the expert's action, where the expert is a breadth-first-search solver with noise.

Two details matter for the rest of the project:

- **The input layer is the only path for goal position.** Because its weights are specific to each cell, a goal far from the training corner reaches the network only through the weights at those cells. This is where the project finds the goal information is lost (exp09).
- **Hook points everywhere.** The model exposes every head, MLP and residual-stream position, plus a head-mask input. These are the handles used for probing, activation patching, circuit masks, ablation and steering (exp04, exp06, exp08, exp13).

### Information flow during a rollout

At each step `t` the loop works as follows:

1. The environment gives the maze `s_t` and the target return `R_t`.
2. The two convolutions and the input layer turn the maze into the state token (32×11×11 → 128).
3. The state token joins the history of earlier tokens, which grows by three tokens per step (the figure shows its size as (3t−1) × 128).
4. The four blocks transform the sequence, each adding its attention and MLP output to the residual stream.
5. The linear head on the `s_t` token gives four logits, and the chosen action `a_t` is taken.
6. The environment returns `s_{t+1}` and `R_{t+1}`, and the loop repeats until the agent reaches the goal or 50 steps have passed.

The first return token at test time is a fixed target of 0.45, chosen from ID data only (exp01). Because attention is causal, a rollout can feed the model just the first `t + 1` time steps and still be exact.

## Repository layout

| Folder | What is inside |
|---|---|
| `data/` | No data files: all data is generated by code from seeds. `data/README.md` says how, per experiment. |
| `prompts/` | Not used, the project has no language model. See `prompts/README.md`. |
| `configs/` | `HYPERPARAMETERS.md`: environment, models, training and every analysis. |
| `notebooks/` | One notebook per experiment, `exp01_…` to `exp13_…`. |
| `src/` | All Python code: environment, models, training, analysis, figures. |
| `results/` | One subfolder per experiment (`results/expNN_<name>/`): CSV, JSON, NPZ outputs and `*_summary.md` files. |
| `figures/` | All figures (PNG). |
| `docs/` | Paper, presentation, project summary and the full chronological log. |

## Experiment map

Each experiment has one prefix, `expNN_<name>`, used identically in `results/`, `notebooks/` and the matching section of `data/README.md`. The numbers 01 to 13 follow the order in which the experiments were run, because each one uses the output of earlier ones. The **Paper** column gives the section of the paper that reports it.

**Prompts** is "none" in every row: no language model is used (see `prompts/README.md`).

| # | Experiment | Paper | Data (details in `data/README.md`) | Prompts | Notebook (`notebooks/`) | Code (`src/`) | Results (`results/`) | Figures (`figures/`) |
|---|---|---|---|---|---|---|---|---|
| 01 | Pilot and return-target diagnosis | III-C | Generated: 10 pilot runs (DT, CNN, GRU) | none | [`exp01_pilot_diagnose_kaggle.ipynb`](notebooks/exp01_pilot_diagnose_kaggle.ipynb) | `train.py`, `diagnose.py` | [`exp01_pilot_diagnose/`](results/exp01_pilot_diagnose/) | – |
| 02 | Sweep: DT vs GRU vs CNN, 8 values of `p` × 3 seeds (72 models) | IV-A | Generated: `p` ∈ {0 … 100 %} × 3 seeds | none | [`exp02_sweep_3_architectures_kaggle.ipynb`](notebooks/exp02_sweep_3_architectures_kaggle.ipynb) | `train.py` | [`exp02_sweep_3_architectures/`](results/exp02_sweep_3_architectures/) | `sweep_id_ood_vs_p.png` |
| 03 | Zoo: 100 DTs (`p` ∈ {0, .25, .5, 1, 2} % × 20 seeds) | III-D, IV-B | Generated: one dataset per model | none | [`exp03_zoo_100_DTs_kaggle.ipynb`](notebooks/exp03_zoo_100_DTs_kaggle.ipynb) | `train.py` | [`exp03_zoo_100_DTs/`](results/exp03_zoo_100_DTs/) | `zoo_premise.png` |
| 04 | Internal features: probes, activation patching, goal removal | III-F, IV-C | 100 zoo models (exp03) + generated probe mazes | none | [`exp04_features_probes_patching_kaggle.ipynb`](notebooks/exp04_features_probes_patching_kaggle.ipynb) | `features.py` | [`exp04_features_probes_patching/`](results/exp04_features_probes_patching/) | `phase3_goal_location.png` |
| 05 | Weight-statistics baseline | IV-B | Weights of the 100 zoo models (exp03) | none | [`exp05_weight_stats_baseline_kaggle.ipynb`](notebooks/exp05_weight_stats_baseline_kaggle.ipynb) | `detector.py weights` | [`exp05_weight_stats_baseline/`](results/exp05_weight_stats_baseline/) | – |
| 06 | Circuit masks (learned on/off gates) | III-F, IV-B | 100 zoo models (exp03) + 300 goal pairs each | none | [`exp06_circuit_masks_kaggle.ipynb`](notebooks/exp06_circuit_masks_kaggle.ipynb) (+ [Colab copy](notebooks/exp06_circuit_masks_colab_alternative.ipynb)) | `circuit.py` | [`exp06_circuit_masks/`](results/exp06_circuit_masks/) | – |
| 07 | Detector: within-`p` ρ, permutation tests, power | III-E, IV-B | Result tables of exp04, exp05, exp06 | none | [`exp07_detector_local.ipynb`](notebooks/exp07_detector_local.ipynb) | `detector.py` | [`exp07_detector/`](results/exp07_detector/) | `detector_within_p.png`, `detector_power.png`, `detector_groups.png` |
| 08 | Fix 1: ablation and steering | III-G, IV-D | Zoo models (exp03) + masks (exp06) + eval mazes | none | [`exp08_fix_ablation_steering_kaggle.ipynb`](notebooks/exp08_fix_ablation_steering_kaggle.ipynb) (+ [Colab copy](notebooks/exp08_fix_ablation_steering_colab_alternative.ipynb)) | `fix.py` | [`exp08_fix_ablation_steering/`](results/exp08_fix_ablation_steering/) (`fix.csv` = Kaggle v10, `fix2.csv` = v11) | `fix_phase6.png`, `optionA_steering.png`, `fragility.png` |
| 09 | Mechanism: input-layer read-out and training snapshots (1,100 checkpoints) | III-F, IV-C | Zoo models + their 1,100 checkpoints (exp03) | none | [`exp09_input_layer_mechanism_snapshots_colab.ipynb`](notebooks/exp09_input_layer_mechanism_snapshots_colab.ipynb) | `proj_analysis.py`, `proj_snapshots.py`, `snapshot_analysis.py` (local, after the run) | [`exp09_input_layer_mechanism_snapshots/`](results/exp09_input_layer_mechanism_snapshots/) | `proj_readout.png`, `proj_mechanism.png`, `proj_training.png`, `proj_snapshots.png`, `snapshot_signal.png` |
| 10 | Data-size check: share vs count | IV-F | Generated: 12 new DTs, 25k / 50k / 100k episodes | none | [`exp10_datasize_colab.ipynb`](notebooks/exp10_datasize_colab.ipynb) | `datasize_analysis.py` (local, after the run) | [`exp10_datasize/`](results/exp10_datasize/) | `datasize.png` |
| 11 | Fix 2: relabel + fine-tune, round 1 (15 models) | III-H, IV-E | 15 zoo models + their own relabeled episodes | none | [`exp11_finetune_round1_colab.ipynb`](notebooks/exp11_finetune_round1_colab.ipynb) | `finetune.py` | [`exp11_finetune_round1/`](results/exp11_finetune_round1/) | `relabel_illustration.png`, `optionB_finetune.png` |
| 12 | Fix 2: round 2 (25 models; any cell, rare cells, HER, KL penalty) | III-H, IV-E | 25 zoo models + their own relabeled episodes | none | [`exp12_finetune_round2_colab.ipynb`](notebooks/exp12_finetune_round2_colab.ipynb) | `finetune.py`, `finetune2_analysis.py` (local, after the run) | [`exp12_finetune_round2/`](results/exp12_finetune_round2/) | `finetune_round2.png` |
| 13 | Steering by layer (localization, 20 models) | III-G, IV-D | 20 zoo models (`p` > 0) + eval mazes | none | [`exp13_steering_localize_colab.ipynb`](notebooks/exp13_steering_localize_colab.ipynb) | `localize.py` | [`exp13_steering_localize/`](results/exp13_steering_localize/) | `localization.png` |

Figures for the setup or shared across experiments: `data_examples.png`, `id_vs_ood.png` (the environment) and `fixes_overview.png` (every fix in exp08, exp11 and exp12 against its control). They are made by `src/viz.py`, `src/make_figures.py`, `src/make_figures2.py` and the analysis scripts above.


## More figures

<table>
  <tr>
    <td align="center"><img src="figures/zoo_premise.png" width="400"><br><sub><b>Premise:</b> within p, ID metrics do not predict OOD failure (exp03)</sub></td>
    <td align="center"><img src="figures/phase3_goal_location.png" width="400"><br><sub><b>Goal effect sits in the layer-3 MLP</b> (exp04)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="figures/fixes_overview.png" width="400"><br><sub><b>Every fix against its control</b> (exp08, exp11, exp12)</sub></td>
    <td align="center"><img src="figures/proj_training.png" width="400"><br><sub><b>Far-goal information over training</b> (exp09)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="figures/relabel_illustration.png" width="400"><br><sub><b>How hindsight relabeling works</b> (exp11)</sub></td>
    <td align="center"><img src="figures/finetune_round2.png" width="400"><br><sub><b>Shortcut-agnostic relabeling</b> (exp12)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="figures/localization.png" width="400"><br><sub><b>Steering by layer</b> (exp13)</sub></td>
    <td align="center"><img src="figures/datasize.png" width="400"><br><sub><b>Same count, different share</b> (exp10)</sub></td>
  </tr>
</table>



## Citation

```bibtex
@misc{rhoulam2026mechanistic,
  title  = {Mechanistic Safeguards: Interpretability for Fixing Goal Misgeneralization
            in Decision Transformers Using In-Distribution Data},
  author = {Rhoulam, Mohamed and El Addouli, Saad},
  year   = {2026},
  note   = {CSC 5351 course project, Al Akhawayn University in Ifrane}
}
```