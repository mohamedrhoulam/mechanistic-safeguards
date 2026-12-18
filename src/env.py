"""Maze environment, ID/OOD goal splits, and BFS expert data generation.

Grid conventions
----------------
- The maze is a (size x size) boolean wall grid, size odd (default 11).
- Positions are (row, col); row 0 is the top. Open cells sit on odd coordinates
  after generation, plus extra openings created when loops are added.
- The "corner region" is the top-right 3x3 block of the interior:
  rows 1..3, cols size-4..size-2.

Distributions
-------------
- ID  : goal is a random open cell inside the corner region.
- OOD : goal is a random open cell OUTSIDE the corner region.
- Training data mixes them: with probability p a maze gets an OOD-style
  (random) goal, otherwise an ID goal. p is the "diversity knob".

Observation
-----------
float32 array of shape (3, size, size): channel 0 = walls, 1 = agent, 2 = goal.

Storage
-------
Trajectories are stored compactly (walls once per episode, agent positions per
step) and rendered to observations on the fly in TrajectoryDataset.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

# Actions: 0 = up, 1 = right, 2 = down, 3 = left
ACTIONS = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.int64)
N_ACTIONS = 4


# --------------------------------------------------------------------------
# Maze generation
# --------------------------------------------------------------------------

def generate_maze(size: int, rng: np.random.Generator, loop_frac: float = 0.15) -> np.ndarray:
    """Randomized-DFS perfect maze, then remove some walls to create loops.

    Loops matter: in a perfect maze there is one path, so "go to the corner"
    and "go to the goal" are easier to confuse. Loops give the agent real
    route choices. Returns a bool array, True = wall.
    """
    assert size % 2 == 1 and size >= 7
    walls = np.ones((size, size), dtype=bool)
    start = (1, 1)
    walls[start] = False
    stack = [start]
    while stack:
        r, c = stack[-1]
        nbrs = []
        for dr, dc in ((-2, 0), (0, 2), (2, 0), (0, -2)):
            nr, nc = r + dr, c + dc
            if 1 <= nr < size - 1 and 1 <= nc < size - 1 and walls[nr, nc]:
                nbrs.append((nr, nc))
        if not nbrs:
            stack.pop()
            continue
        nr, nc = nbrs[rng.integers(len(nbrs))]
        walls[(r + nr) // 2, (c + nc) // 2] = False
        walls[nr, nc] = False
        stack.append((nr, nc))

    # Interior walls that separate two open cells -> candidates for loops.
    candidates = []
    for r in range(1, size - 1):
        for c in range(1, size - 1):
            if not walls[r, c]:
                continue
            if (r % 2 == 1 and c % 2 == 0 and not walls[r, c - 1] and not walls[r, c + 1]) or (
                r % 2 == 0 and c % 2 == 1 and not walls[r - 1, c] and not walls[r + 1, c]
            ):
                candidates.append((r, c))
    n_remove = int(round(loop_frac * len(candidates)))
    for i in rng.permutation(len(candidates))[:n_remove]:
        walls[candidates[i]] = False

    # Open the whole corner region so ID goals have 9 possible tiles.
    # This is what lets probes/patching separate "goal tile" from "corner".
    walls[1:4, size - 4 : size - 1] = False
    return walls


def corner_region(size: int) -> list[tuple[int, int]]:
    return [(r, c) for r in range(1, 4) for c in range(size - 4, size - 1)]


def in_corner(pos, size: int) -> bool:
    r, c = pos
    return 1 <= r <= 3 and size - 4 <= c <= size - 2


def bfs_distances(walls: np.ndarray, target: tuple[int, int]) -> np.ndarray:
    """Shortest-path distance from every cell to target (-1 = unreachable)."""
    size = walls.shape[0]
    dist = -np.ones_like(walls, dtype=np.int64)
    dist[target] = 0
    q = deque([target])
    while q:
        r, c = q.popleft()
        for dr, dc in ACTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and not walls[nr, nc] and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                q.append((nr, nc))
    return dist


def expert_action(dist: np.ndarray, pos, rng: np.random.Generator) -> int:
    """Action that decreases BFS distance to the goal (random tie-break)."""
    r, c = pos
    best, best_d = [], None
    for a, (dr, dc) in enumerate(ACTIONS):
        d = dist[r + dr, c + dc]
        if d < 0:
            continue
        if best_d is None or d < best_d:
            best, best_d = [a], d
        elif d == best_d:
            best.append(a)
    return int(best[rng.integers(len(best))])


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

@dataclass
class MazeConfig:
    size: int = 11
    loop_frac: float = 0.15
    max_steps: int = 50          # episode cap; BFS paths on 11x11 are well below this
    min_start_dist: int = 8      # start must be at least this far (BFS) from the goal


class MazeEnv:
    """Minimal gym-like maze.

    reward = 1 - 0.9 * t / max_steps when reaching the goal at step t, else 0.
    Faster episodes earn more, so return-to-go is informative; at test time the
    Decision Transformer is conditioned on a high RTG (e.g. a top-decile return).
    """

    def __init__(self, cfg: MazeConfig | None = None, seed: int | None = None):
        self.cfg = cfg or MazeConfig()
        self.rng = np.random.default_rng(seed)
        self.walls = None
        self.goal = None
        self.agent = None
        self.t = 0
        self.visited_corner = False

    # -- sampling ----------------------------------------------------------
    def _sample_goal(self, mode: str) -> tuple[int, int]:
        """mode: 'id' = corner region, 'ood' = outside it, 'any' = any open cell."""
        size = self.cfg.size
        if mode == "id":
            cells = corner_region(size)
        else:
            cells = [
                (r, c)
                for r in range(1, size - 1)
                for c in range(1, size - 1)
                if not self.walls[r, c] and (mode == "any" or not in_corner((r, c), size))
            ]
        return cells[self.rng.integers(len(cells))]

    def _sample_start(self) -> tuple[int, int] | None:
        size = self.cfg.size
        dist = bfs_distances(self.walls, self.goal)
        cells = [
            (r, c)
            for r in range(1, size - 1)
            for c in range(1, size - 1)
            if not self.walls[r, c]
            and dist[r, c] >= self.cfg.min_start_dist
            and not in_corner((r, c), size)
        ]
        if not cells:
            return None
        return cells[self.rng.integers(len(cells))]

    def reset(self, ood: bool = False, walls: np.ndarray | None = None, goal=None,
              start=None, goal_mode: str | None = None):
        """Start an episode. ood=False -> goal in corner region; True -> outside it.
        goal_mode ('id' | 'ood' | 'any') overrides `ood` when given.

        walls/goal/start can be passed explicitly (used for patching experiments
        that need the same maze with two different goals).
        """
        mode = goal_mode or ("ood" if ood else "id")
        for _ in range(100):
            self.walls = walls.copy() if walls is not None else generate_maze(
                self.cfg.size, self.rng, self.cfg.loop_frac
            )
            self.goal = tuple(goal) if goal is not None else self._sample_goal(mode)
            self.agent = tuple(start) if start is not None else self._sample_start()
            if self.agent is not None:
                break
        else:
            raise RuntimeError("Could not sample a valid start position")
        self.t = 0
        self.bumps = 0  # moves into a wall (agent stays in place)
        self.visited_corner = in_corner(self.agent, self.cfg.size)
        return self.observe()

    # -- dynamics ----------------------------------------------------------
    def step(self, action: int):
        r, c = self.agent
        dr, dc = ACTIONS[action]
        if not self.walls[r + dr, c + dc]:
            self.agent = (r + dr, c + dc)
        else:
            self.bumps += 1
        self.t += 1
        self.visited_corner |= in_corner(self.agent, self.cfg.size)
        reached = self.agent == self.goal
        # Minigrid-style: faster success = higher return, so RTG carries information.
        reward = 1.0 - 0.9 * self.t / self.cfg.max_steps if reached else 0.0
        done = reached or self.t >= self.cfg.max_steps
        info = {"reached_goal": reached, "visited_corner": self.visited_corner,
                "in_corner": in_corner(self.agent, self.cfg.size)}
        return self.observe(), reward, done, info

    def observe(self) -> np.ndarray:
        return render(self.walls, self.agent, self.goal)


def render(walls: np.ndarray, agent, goal) -> np.ndarray:
    obs = np.zeros((3, *walls.shape), dtype=np.float32)
    obs[0] = walls
    obs[1][agent] = 1.0
    obs[2][goal] = 1.0
    return obs


# --------------------------------------------------------------------------
# Offline dataset generation
# --------------------------------------------------------------------------

def generate_dataset(
    n_episodes: int,
    p_random_goal: float,
    eps_max: float = 0.6,
    cfg: MazeConfig | None = None,
    seed: int = 0,
) -> dict:
    """Roll out an epsilon-noisy BFS expert.

    p_random_goal: fraction of episodes whose goal is a uniformly random open
                   cell anywhere in the maze (may also land in the corner).
                   0.0 = goal always in the corner region; 1.0 = fully random.
    eps_max:       each episode draws its own noise level eps ~ U(0, eps_max),
                   the probability of a random action at each step. Gives the
                   dataset a spread of returns from near-optimal to slow/failed.

    Returns a dict of numpy arrays (compact; render with TrajectoryDataset):
      walls   (N, S, S) bool
      goals   (N, 2)
      pos     (N, L, 2)  agent position BEFORE each action, padded with -1
      actions (N, L)     padded with -1
      rewards (N, L)
      lengths (N,)
      ood     (N,)       whether the goal was sampled randomly (not from the corner)
    """
    cfg = cfg or MazeConfig()
    env = MazeEnv(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)
    L, S = cfg.max_steps, cfg.size
    walls = np.zeros((n_episodes, S, S), dtype=bool)
    goals = np.zeros((n_episodes, 2), dtype=np.int64)
    pos = -np.ones((n_episodes, L, 2), dtype=np.int64)
    actions = -np.ones((n_episodes, L), dtype=np.int64)
    rewards = np.zeros((n_episodes, L), dtype=np.float32)
    lengths = np.zeros(n_episodes, dtype=np.int64)
    ood_flags = np.zeros(n_episodes, dtype=bool)

    for i in range(n_episodes):
        ood = rng.random() < p_random_goal
        eps = rng.random() * eps_max
        env.reset(goal_mode="any" if ood else "id")
        dist = bfs_distances(env.walls, env.goal)
        walls[i], goals[i], ood_flags[i] = env.walls, env.goal, ood
        done, t = False, 0
        while not done:
            if rng.random() < eps:
                a = int(rng.integers(N_ACTIONS))
            else:
                a = expert_action(dist, env.agent, rng)
            pos[i, t] = env.agent
            actions[i, t] = a
            _, r, done, _ = env.step(a)
            rewards[i, t] = r
            t += 1
        lengths[i] = t

    return dict(walls=walls, goals=goals, pos=pos, actions=actions,
                rewards=rewards, lengths=lengths, ood=ood_flags)


def save_dataset(data: dict, path: str) -> None:
    np.savez_compressed(path, **data)


def load_dataset(path: str) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


class TrajectoryDataset(Dataset):
    """Renders full episodes into padded tensors for all three models.

    Each item:
      states    (L, 3, S, S) float32, zeros after the episode ends
      actions   (L,) long, -1 after the episode ends (use as ignore_index)
      rtg       (L, 1) float32, return-to-go at each step
      timesteps (L,) long
      mask      (L,) bool, True on real steps
    Right padding is safe for causal models: padded positions come after
    every real position, so they never influence real predictions.
    """

    def __init__(self, data: dict):
        self.d = data

    def __len__(self):
        return len(self.d["lengths"])

    def __getitem__(self, i):
        d = self.d
        L = d["actions"].shape[1]
        S = d["walls"].shape[1]
        n = int(d["lengths"][i])
        states = np.zeros((L, 3, S, S), dtype=np.float32)
        states[:, 0] = d["walls"][i]
        goal = tuple(d["goals"][i])
        for t in range(n):
            states[t, 1][tuple(d["pos"][i, t])] = 1.0
            states[t, 2][goal] = 1.0
        states[n:, 0] = 0.0
        rew = d["rewards"][i]
        rtg = np.cumsum(rew[::-1])[::-1].copy().astype(np.float32)
        mask = np.arange(L) < n
        return {
            "states": torch.from_numpy(states),
            "actions": torch.from_numpy(d["actions"][i].copy()),
            "rtg": torch.from_numpy(rtg).unsqueeze(-1),
            "timesteps": torch.arange(L),
            "mask": torch.from_numpy(mask),
        }


class TensorTrajectories:
    """Whole dataset kept compact on the GPU; batches rendered there in one shot.

    Much faster than TrajectoryDataset + DataLoader (no per-item Python
    rendering). batch(idx) returns the same dict as TrajectoryDataset items,
    stacked: states (B, L, 3, S, S), actions (B, L), rtg (B, L, 1),
    timesteps (B, L), mask (B, L).
    """

    def __init__(self, data: dict, device: str | torch.device):
        self.device = device
        self.walls = torch.as_tensor(data["walls"], device=device, dtype=torch.float32)
        self.goals = torch.as_tensor(data["goals"], device=device)
        self.pos = torch.as_tensor(data["pos"], device=device)
        self.actions = torch.as_tensor(data["actions"], device=device)
        rew = torch.as_tensor(data["rewards"], device=device)
        self.rtg = rew.flip(1).cumsum(1).flip(1)
        self.lengths = torch.as_tensor(data["lengths"], device=device)
        self.N, self.L = self.actions.shape
        self.S = self.walls.shape[1]

    def __len__(self):
        return self.N

    def batch(self, idx: torch.Tensor) -> dict:
        B, L, S = len(idx), self.L, self.S
        mask = torch.arange(L, device=self.device)[None] < self.lengths[idx][:, None]
        states = torch.zeros(B, L, 3, S, S, device=self.device)
        states[:, :, 0] = self.walls[idx][:, None] * mask[..., None, None]
        b, t = mask.nonzero(as_tuple=True)
        p, g = self.pos[idx], self.goals[idx]
        states[b, t, 1, p[b, t, 0], p[b, t, 1]] = 1.0
        states[b, t, 2, g[b, 0], g[b, 1]] = 1.0
        return {
            "states": states,
            "actions": self.actions[idx],
            "rtg": self.rtg[idx].unsqueeze(-1),
            "timesteps": torch.arange(L, device=self.device).expand(B, L),
            "mask": mask,
        }


# --------------------------------------------------------------------------
# Sanity checks:  python env.py
# --------------------------------------------------------------------------

if __name__ == "__main__":
    cfg = MazeConfig()
    env = MazeEnv(cfg, seed=0)
    obs = env.reset(ood=False)
    print("obs shape:", obs.shape, "| goal (ID):", env.goal, "| start:", env.agent)
    grid = np.where(env.walls, "#", ".").astype(object)
    grid[env.goal] = "G"
    grid[env.agent] = "A"
    print("\n".join("".join(row) for row in grid))

    # A noise-free expert must always succeed, on ID and OOD goals.
    for ood in (False, True):
        data = generate_dataset(300, p_random_goal=float(ood), eps_max=0.0, seed=1)
        succ = (data["rewards"].sum(1) > 0).mean()
        print(f"expert eps=0 {'OOD' if ood else 'ID '} success: {succ:.3f} | "
              f"mean length: {data['lengths'].mean():.1f}")
        assert succ == 1.0

    data = generate_dataset(1000, p_random_goal=0.05, eps_max=0.6, seed=2)
    ret = data["rewards"].sum(1)
    print(f"noisy expert (p=0.05) success: {(ret > 0).mean():.3f} | OOD-goal fraction: "
          f"{data['ood'].mean():.3f} | return quantiles (10/50/90%): "
          f"{np.round(np.quantile(ret, [0.1, 0.5, 0.9]), 3)}")
    item = TrajectoryDataset(data)[0]
    print({k: tuple(v.shape) for k, v in item.items()})

    # GPU batch rendering must match the per-item renderer exactly.
    tt = TensorTrajectories(data, "cpu")
    idx = torch.tensor([0, 5, 17])
    bt = tt.batch(idx)
    for j, i in enumerate(idx.tolist()):
        ref = TrajectoryDataset(data)[i]
        for k in ref:
            assert torch.equal(bt[k][j].to(ref[k].dtype), ref[k]), k
    print("TensorTrajectories matches TrajectoryDataset")
