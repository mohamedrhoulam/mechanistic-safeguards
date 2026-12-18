"""Diagnose why RTG-conditioned models (DT, GRU) navigate worse than the CNN.

Hypothesis: the eval RTG target (~0.80) is only achievable when the goal is
<= ~11 steps away, so for most mazes the model receives an out-of-distribution
"impossible" instruction.

Tests, on already-trained runs (no training):
  1. RTG sweep: evaluate each model with several fixed targets.
     If a lower target raises ID success a lot -> hypothesis confirmed.
  2. 'oracle' target: per maze, the best achievable return
     1 - 0.9 * (BFS distance) / max_steps. DIAGNOSTIC ONLY: it leaks the
     goal distance, so it cannot be the fix for the main experiments.
  3. Success by start distance (at the original target): failures concentrated
     on long distances also support the hypothesis.
  4. Wall-bump rate: a model that keeps walking into walls is confused.

    python diagnose.py --runs runs [--n 300] [--shard 0/2]
Outputs: results/diagnose_targets[_shardI].csv, results/diagnose_distance[_shardI].csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import torch

from env import MazeConfig, bfs_distances
from train import apply_shard, eval_set, load_run, rollout_model

FIXED_TARGETS = [0.3, 0.45, 0.6, 0.7]
DIST_BINS = [(8, 11), (12, 15), (16, 19), (20, 99)]


def oracle_targets(mazes) -> np.ndarray:
    cfg = MazeConfig()
    d = np.array([bfs_distances(w, g)[s] for w, g, s in mazes])
    return 1.0 - 0.9 * d / cfg.max_steps, d


def summarize(tag, run, target_name, target_val, id_r, ood_r):
    return {
        "run": run, "target": target_name, "target_value": target_val,
        "id_success": id_r["success"].mean(), "ood_success": ood_r["success"].mean(),
        "ood_corner_rate": ood_r["end_in_corner"].mean(),
        "id_bump_rate": (id_r["bumps"] / id_r["steps"]).mean(),
        "id_steps": id_r["steps"].mean(), **tag,
    }


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--n", type=int, default=300, help="mazes per eval set")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    run_dirs = sorted(d for d in os.listdir(a.runs)
                      if os.path.exists(os.path.join(a.runs, d, "metrics.json")))
    run_dirs = apply_shard(run_dirs, a.shard)
    id_mazes, ood_mazes = eval_set("id")[:a.n], eval_set("ood")[:a.n]
    id_oracle, id_dist = oracle_targets(id_mazes)
    ood_oracle, _ = oracle_targets(ood_mazes)
    print(f"{len(run_dirs)} runs | {a.n} mazes per set | ID start distance: "
          f"mean {id_dist.mean():.1f}, min {id_dist.min()}, max {id_dist.max()} | "
          f"share of ID mazes where 0.80 is achievable: {(id_oracle >= 0.80).mean():.2f}")

    rows, dist_rows = [], []
    for d in run_dirs:
        model, cfg, metrics = load_run(os.path.join(a.runs, d), a.device)
        tag = {"arch": cfg["arch"], "p": cfg["p"], "seed": cfg["seed"]}
        orig = metrics["rtg_target"]
        uses_rtg = cfg["arch"] in ("dt", "gru")
        targets = ([("run_target", orig)] + [(f"fixed_{t}", t) for t in FIXED_TARGETS]
                   + [("oracle", None)]) if uses_rtg else [("none", orig)]
        for name, val in targets:
            id_t = id_oracle if name == "oracle" else val
            ood_t = ood_oracle if name == "oracle" else val
            id_r = rollout_model(model, id_mazes, id_t, a.device)
            ood_r = rollout_model(model, ood_mazes, ood_t, a.device)
            row = summarize(tag, d, name, "per-maze" if val is None else round(val, 3), id_r, ood_r)
            rows.append(row)
            print(f"{d:24s} {name:11s} ID {row['id_success']:.3f} | OOD {row['ood_success']:.3f} "
                  f"| corner {row['ood_corner_rate']:.3f} | bumps {row['id_bump_rate']:.3f}")
            if name in ("run_target", "none"):
                for lo, hi in DIST_BINS:
                    m = (id_dist >= lo) & (id_dist <= hi)
                    if m.any():
                        dist_rows.append({"run": d, **tag, "dist_bin": f"{lo}-{hi}",
                                          "n": int(m.sum()),
                                          "id_success": id_r["success"][m].mean()})

    os.makedirs(a.out, exist_ok=True)
    sfx = f"_shard{a.shard.split('/')[0]}" if a.shard else ""
    for name, data in ((f"diagnose_targets{sfx}.csv", rows), (f"diagnose_distance{sfx}.csv", dist_rows)):
        if data:
            with open(os.path.join(a.out, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
                w.writeheader()
                w.writerows(data)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
