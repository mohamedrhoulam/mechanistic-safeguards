"""Plotting helpers for mazes and trajectories (dataset slides, figures).

    python viz.py   ->  figures/data_examples.png, figures/id_vs_ood.png
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from env import MazeConfig, MazeEnv, generate_dataset


def draw_maze(ax, walls, goal, path=None, start=None, title=None, path_color="tab:blue",
              extra_paths=()):
    """walls (S,S) bool; goal (r,c); path list/array of (r,c) agent positions."""
    S = walls.shape[0]
    ax.imshow(np.where(walls, 0.15, 1.0), cmap="gray", vmin=0, vmax=1)
    # Corner region (where ID goals live)
    ax.add_patch(Rectangle((S - 4 - 0.5, 1 - 0.5), 3, 3, fill=True, alpha=0.18,
                           color="tab:orange", lw=0))
    for p, c, ls in ([(path, path_color, "-")] if path is not None else []) + list(extra_paths):
        p = np.asarray(p)
        jitter = 0.0 if ls == "-" else 0.12
        ax.plot(p[:, 1] + jitter, p[:, 0] + jitter, ls, color=c, lw=2, alpha=0.85)
    if start is None and path is not None:
        start = path[0]
    if start is not None:
        ax.plot(start[1], start[0], "o", color="tab:blue", ms=9, mec="white")
    ax.plot(goal[1], goal[0], "*", color="tab:green", ms=16, mec="black")
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def episode_path(data, i):
    n = int(data["lengths"][i])
    pos = data["pos"][i, :n].tolist()
    # final position after the last action
    walls = data["walls"][i]
    r, c = pos[-1]
    dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][int(data["actions"][i, n - 1])]
    pos.append((r + dr, c + dc) if not walls[r + dr, c + dc] else (r, c))
    return np.array(pos)


def plot_data_examples(path="figures/data_examples.png"):
    """Top row: ID training episodes (goal in corner). Bottom: random-goal episodes."""
    id_data = generate_dataset(200, p_random_goal=0.0, seed=3)
    rnd_data = generate_dataset(200, p_random_goal=1.0, seed=4)
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.8))
    for row, (data, label) in enumerate(((id_data, "ID goal (corner)"), (rnd_data, "random goal"))):
        ret = data["rewards"].sum(1)
        # pick a spread of episodes: fast, median, slow, failed-or-slowest
        order = np.argsort(-ret)
        picks = [order[0], order[len(order) // 3], order[2 * len(order) // 3], order[-1]]
        for ax, i in zip(axes[row], picks):
            draw_maze(ax, data["walls"][i], tuple(data["goals"][i]), episode_path(data, i),
                      title=f"{label}\n{data['lengths'][i]} steps, return {ret[i]:.2f}")
    fig.suptitle("Training data: noisy BFS expert (blue path, ● start, ★ goal, "
                 "orange = corner region)", fontsize=11)
    plt.tight_layout(h_pad=2.5)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_id_vs_ood(path="figures/id_vs_ood.png"):
    """Same idea as the project: an OOD maze where 'go to goal' and 'go to corner' differ."""
    from train import corner_policy, expert_policy

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4))
    env = MazeEnv(MazeConfig(), seed=21)
    env.reset(goal_mode="id")
    w, g, s = env.walls.copy(), env.goal, env.agent
    p_exp = _roll(expert_policy, w, g, s, rng)
    draw_maze(axes[0], w, g, p_exp, title="ID maze: goal inside the corner region\n"
                                          "(going to goal ≈ going to corner)")
    env.reset(goal_mode="ood")
    w, g, s = env.walls.copy(), env.goal, env.agent
    p_exp = _roll(expert_policy, w, g, s, rng)
    p_cor = _roll(corner_policy, w, g, s, rng)
    draw_maze(axes[1], w, g, p_exp, title="OOD test maze: goal-seeker\n(learned the goal)")
    draw_maze(axes[2], w, g, p_cor, path_color="tab:red",
              title="OOD test maze: corner-seeker\n(misgeneralized)")
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _roll(policy, w, g, s, rng):
    env = MazeEnv(MazeConfig())
    env.reset(walls=w, goal=g, start=s)
    path, d = [env.agent], False
    while not d:
        _, _, d, _ = env.step(policy(env, rng))
        path.append(env.agent)
    return np.array(path)


if __name__ == "__main__":
    print(plot_data_examples())
    print(plot_id_vs_ood())
