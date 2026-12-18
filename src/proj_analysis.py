"""Mechanism-derived detector: how well does each model's input layer READ a goal at each cell?

Hypothesis (from the architecture, models.py StateEncoder): two shared 3x3 convs (receptive field
5x5) feed ONE position-specific linear layer `proj` (32*11*11 -> 128). A goal far from the
training-goal region only reaches the model through proj weights at those far cells. In models
that rarely saw non-corner goals (low p), those weights were never trained to read a goal, so
the "go to a non-corner goal" skill is missing at the input.

Measure (encoder only: conv + proj, no transformer, no rollouts, no training):
    delta(maze, X) = E(state with goal at X) - E(same state with no goal)
for every open cell X, on N_MAZES random mazes with the agent at a fixed open cell.
    seen   = training-goal region (the 3x3 corner region; the only goal cells at p = 0)
    far    = cells at Chebyshev distance >= 3 from it: the goal's conv features there do not overlap
             the goal's conv features at seen cells; but at distance 3-4 the 5x5 fields still
             cover some of the same proj input positions, so far is also split into
             far34 (distance 3-4) and far5 (distance >= 5: no shared proj positions at all)
Features per model:
    read_far, read_seen     mean ||delta|| (strength of the goal signal)
    read_ratio              read_far / read_seen
    pos_far, pos_seen       fraction of delta variance explained by WHICH cell the goal is at
                            (between-cell / total, over mazes): is the position readable?
    w_ratio                 weight-only: mean proj column norm at far cells / at seen cells
Then: by p, and within-p Spearman with the final OOD labels (permutation null, seeds shuffled
within p). Inputs with a goal at a far cell are synthetic probes of the encoder; no OOD episodes,
rollouts or labels are used to compute the features.

Usage: python proj_analysis.py --runs <dir with zoo_dt_* folders>
Output: results/proj_features.csv, results/proj_summary.md, figures/proj_readout.png
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from env import MazeConfig, MazeEnv, corner_region, render
from train import load_run

HERE = os.path.dirname(os.path.abspath(__file__))
N_MAZES = 30
SEED = 4242
N_PERM = 2000


def cell_sets(size):
    seen = corner_region(size)
    far = [(r, c) for r in range(1, size - 1) for c in range(1, size - 1)
           if min(max(abs(r - a), abs(c - b)) for a, b in seen) >= 3]
    return seen, far


def make_probe_states(size):
    """Fixed probe set (same for every model): for each maze, the no-goal state and one state per
    open cell with the goal there. Agent at a random open cell, not in the corner region."""
    rng = np.random.default_rng(SEED)
    env = MazeEnv(MazeConfig(size=size), seed=SEED)
    mazes = []
    for _ in range(N_MAZES):
        env.reset(goal_mode="id")
        walls = env.walls.copy()
        agent = env.agent
        cells = [(r, c) for r in range(1, size - 1) for c in range(1, size - 1)
                 if not walls[r, c] and (r, c) != agent]
        base = render(walls, agent, agent)
        base[2] = 0.0                                   # no goal
        states = [base]
        for x in cells:
            s = base.copy()
            s[2][x] = 1.0
            states.append(s)
        mazes.append((cells, np.stack(states)))
    return mazes


@torch.no_grad()
def encoder_features(model, mazes, seen, far):
    enc = model.embed_state
    seen_s, far_s = set(seen), set(far)
    per_cell = {}                                       # cell -> list of delta vectors
    for cells, states in mazes:
        e = enc.proj(enc.conv(torch.from_numpy(states)).flatten(1)).numpy()
        d = e[1:] - e[0]
        for x, v in zip(cells, d):
            per_cell.setdefault(x, []).append(v)

    def stats(group):
        cells = [x for x in group if x in per_cell and len(per_cell[x]) >= 3]
        vecs = [np.stack(per_cell[x]) for x in cells]
        norm = float(np.mean([np.linalg.norm(v, axis=1).mean() for v in vecs]))
        allv = np.concatenate(vecs)
        total = ((allv - allv.mean(0)) ** 2).sum(1).mean()
        within = np.mean([((v - v.mean(0)) ** 2).sum(1).mean() for v in vecs])
        return norm, float(1 - within / total)

    read_seen, pos_seen = stats(seen_s)
    read_far, pos_far = stats(far_s)
    W = enc.proj.weight.detach().numpy().reshape(enc.proj.weight.shape[0], -1, MazeConfig().size,
                                                 MazeConfig().size)        # (128, 32, S, S)
    col = np.linalg.norm(W, axis=(0, 1))                                   # (S, S)
    w_seen = np.mean([col[x] for x in seen])
    w_far = np.mean([col[x] for x in far])
    near_s = {x for x in far_s if min(max(abs(x[0] - a), abs(x[1] - b)) for a, b in seen) <= 4}
    read_far34, pos_far34 = stats(near_s)
    read_far5, pos_far5 = stats(far_s - near_s)
    out = {"read_seen": read_seen, "read_far": read_far, "read_ratio": read_far / read_seen,
           "pos_seen": pos_seen, "pos_far": pos_far, "w_ratio": w_far / w_seen,
           "read_far34": read_far34, "pos_far34": pos_far34, "read_far5": read_far5, "pos_far5": pos_far5}
    return {k: float(v) for k, v in out.items()}


def within_p(d, col, label, perm=None, per_p=False):
    """Mean over p levels of the Spearman between col and label. perm: a permutation of seeds
    applied JOINTLY to every p level (same-seed models share init and data across p, so the
    null must keep that structure, as in detector.py)."""
    rs = {}
    for p, g in d.groupby("p"):
        g = g.set_index("seed").sort_index()
        y = g[label]
        if perm is not None:
            y = y.reindex([perm[s] for s in g.index]).to_numpy()
        rs[p] = spearmanr(g[col].to_numpy(), np.asarray(y)).statistic
    return rs if per_p else float(np.mean(list(rs.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    size = MazeConfig().size
    seen, far = cell_sets(size)
    mazes = make_probe_states(size)
    rows = []
    for d in sorted(glob.glob(os.path.join(a.runs, "zoo_dt_*"))):
        model, cfg, _ = load_run(d, "cpu")
        rows.append({"run": os.path.basename(d), "p": cfg["p"], "seed": cfg["seed"],
                     **encoder_features(model, mazes, seen, far)})
    f = pd.DataFrame(rows)
    lab = pd.read_csv(os.path.join(HERE, "results", "features.csv"))
    lab = lab[lab.subset == "all"][["run", "label_ood_corner", "label_ood_success"]]
    f = f.merge(lab, on="run")
    f.to_csv(os.path.join(HERE, "results", "proj_features.csv"), index=False)

    feats = ["read_far", "read_seen", "read_ratio", "pos_far", "pos_seen", "w_ratio",
             "read_far34", "read_far5", "pos_far34", "pos_far5"]
    lines = [f"# proj read-out analysis ({len(f)} models, {N_MAZES} probe mazes, "
             f"{len(seen)} seen cells, {len(far)} far cells)\n", "## Means by p\n",
             f.groupby("p")[feats + ["label_ood_success"]].mean().round(3).to_markdown(), ""]
    rng = np.random.default_rng(0)
    pos = f[f.p > 0]
    res = []
    for c in feats:
        for lbl in ("label_ood_corner", "label_ood_success"):
            r = within_p(pos, c, lbl)
            seeds = np.sort(pos.seed.unique())
            null = np.array([within_p(pos, c, lbl, dict(zip(seeds, rng.permutation(seeds))))
                             for _ in range(N_PERM)])
            per = within_p(pos, c, lbl, per_p=True)
            res.append({"feature": c, "label": lbl, "within_p_rho": r,
                        "p_perm_joint": float((np.abs(null) >= abs(r)).mean()),
                        **{f"rho_p{p:g}": v for p, v in per.items()},
                        "pooled_rho_with_p": spearmanr(f[c], f.p).statistic})
    res = pd.DataFrame(res)
    lines += ["## Within p (80 models, p > 0): Spearman with the final OOD labels\n",
              res.round(3).to_markdown(index=False), "",
              f"Permutation: seeds shuffled jointly across p ({N_PERM}x). Uncorrected; {len(res)} tests "
              f"(Bonferroni .05 -> {0.05 / len(res):.4f}). Only read_far, read_seen, read_ratio, pos_far, "
              f"pos_seen, w_ratio were planned; the far34/far5 split was added after a review.", ""]
    p0 = f[f.p == 0]
    lines += ["## p = 0 only (20 models)\n",
              pd.DataFrame([{"feature": c, "rho_ood_success": spearmanr(p0[c], p0.label_ood_success).statistic,
                             "rho_ood_corner": spearmanr(p0[c], p0.label_ood_corner).statistic}
                            for c in feats]).round(3).to_markdown(index=False)]
    out = "\n".join(lines)
    open(os.path.join(HERE, "results", "proj_summary.md"), "w", encoding="utf-8").write(out)
    print(out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for p, g in f.groupby("p"):
        ax[0].scatter(g.read_ratio, g.label_ood_success, s=14, label=f"p={p:g}")
        ax[1].scatter(g.pos_far, g.label_ood_success, s=14, label=f"p={p:g}")
    ax[0].set_xlabel("goal read-out far / seen (encoder)")
    ax[1].set_xlabel("goal position info at far cells (encoder)")
    for x in ax:
        x.set_ylabel("final OOD success")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", "proj_readout.png"), dpi=150)


if __name__ == "__main__":
    main()
