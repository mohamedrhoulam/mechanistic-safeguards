"""Training, rollout evaluation, architecture sweep and DT model zoo.

Every run is independent, resumable and writes only to its own folder:

    <out>/<run_name>/
        config.json      run settings
        ckpt.pt          latest checkpoint (model + optimizer + RNG) for resuming
        model.pt         final weights
        snapshots/       weights at fractions of training (zoo, for the stretch goal)
        log.csv          step, train loss, val loss, lr
        metrics.json     final evaluation (its presence = run finished)

Re-running the same command skips finished runs and resumes unfinished ones,
so a Kaggle session that hits its time limit can simply be started again.

Commands
--------
    python train.py run   --arch dt --p 0.05 --seed 0           # one run
    python train.py pilot [--shard 0/2]                          # 10 runs: validate settings first
    python train.py sweep [--shard 0/2]                          # 3 archs x 7 p x 3 seeds
    python train.py zoo   --ps 0,0.0025,0.005,0.01,0.02 --seeds 0-19 --vary-data [--shard 1/2]
                                                                 # DT model zoo (100 models)
    python train.py reference                                    # BFS expert + corner-seeker
    python train.py summarize                                    # -> <out>/results.csv

Common options: --out runs  --data data  --steps 10000  --n-episodes 50000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from env import (MazeConfig, MazeEnv, TensorTrajectories, bfs_distances, corner_region,
                 expert_action, generate_dataset, in_corner, load_dataset, save_dataset)
from models import action_loss, build_model

SWEEP_ARCHS = ["dt", "cnn", "gru"]
# Dense at the low end: the pilot showed the transition lies between 0% and 2%.
SWEEP_PS = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.20, 1.0]
# Test-time return-to-go target for RTG-conditioned models (DT, GRU). Chosen by
# a rule, not by test results: the best return still achievable from the
# farthest starts (~30 BFS steps): 1 - 0.9 * 30 / 50 = 0.46. The pilot's
# 90th-percentile target (~0.80) was achievable in only 43% of mazes and cut
# DT ID success to ~0.62 (see results/pilot_summary.md).
EVAL_RTG = 0.45
SWEEP_SEEDS = [0, 1, 2]
# Pilot: ~10 runs on the real settings to validate training length, overfitting,
# misgeneralization at p=0, rough transition, seed disagreement and Kaggle speed
# BEFORE the full sweep. (arch, p, seed)
PILOT_RUNS = ([("dt", p, 0) for p in (0.0, 0.02, 0.05, 0.20, 1.0)]
              + [("dt", 0.05, s) for s in (1, 2, 3)]
              + [("cnn", 0.0, 0), ("gru", 0.0, 0)])
PILOT_PS = sorted({p for _, p, _ in PILOT_RUNS})
EVAL_SEED = 12345          # fixed: every model is evaluated on the same mazes
N_EVAL = 500               # mazes per eval set (ID and OOD)


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

@dataclass
class RunConfig:
    arch: str = "dt"
    p: float = 0.0                 # fraction of random-goal training episodes
    seed: int = 0                  # model init + batch order
    data_seed: int = 0             # which dataset (same p and data_seed = same data)
    kind: str = "run"              # run | sweep | zoo (only used in the name)
    n_episodes: int = 50_000
    n_val: int = 2_000
    steps: int = 10_000
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup: int = 500
    grad_clip: float = 1.0
    eval_every: int = 1_000
    n_snapshots: int = 0           # >0: save weights at evenly spaced steps
    rtg_target: float = EVAL_RTG     # test-time RTG instruction (see EVAL_RTG)
    model_kwargs: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.kind}_{self.arch}_p{self.p:g}_s{self.seed}"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def get_dataset(p: float, n: int, seed: int, data_dir: str) -> dict:
    """Generate once, then load from <data_dir> (shared by all runs with same args)."""
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"maze_p{p:g}_n{n}_s{seed}.npz")
    if os.path.exists(path):
        return load_dataset(path)
    t0 = time.time()
    data = generate_dataset(n, p_random_goal=p, seed=seed)
    tmp = f"{path}.{os.getpid()}.tmp.npz"   # unique: parallel GPU processes may race
    save_dataset(data, tmp)
    os.replace(tmp, path)
    print(f"  generated {path} in {time.time() - t0:.0f}s")
    return data


def make_eval_set(goal_mode: str, n: int = N_EVAL, seed: int = EVAL_SEED) -> list[tuple]:
    """Fixed list of (walls, goal, start) so all models face identical mazes."""
    env = MazeEnv(MazeConfig(), seed=seed + {"id": 0, "ood": 1, "any": 2}[goal_mode])
    out = []
    for _ in range(n):
        env.reset(goal_mode=goal_mode)
        out.append((env.walls.copy(), env.goal, env.agent))
    return out


_EVAL_CACHE: dict = {}


def eval_set(mode: str):
    if mode not in _EVAL_CACHE:
        _EVAL_CACHE[mode] = make_eval_set(mode)
    return _EVAL_CACHE[mode]


# --------------------------------------------------------------------------
# Rollouts
# --------------------------------------------------------------------------

ROLLOUT_KEYS = ("success", "steps", "ret", "end_in_corner", "visited_corner", "bumps")


@torch.no_grad()
def rollout_model(model, mazes, rtg_target, device, batch: int = 500, env_cls=MazeEnv) -> dict:
    """Greedy batched rollouts. Returns per-episode arrays.

    rtg_target: one float for all mazes, or an array with one target per maze.
    env_cls:    environment class (features.py passes a goal-hidden variant).
    """
    model.eval()
    cfg = MazeConfig()
    L, S = cfg.max_steps, cfg.size
    targets = np.broadcast_to(np.asarray(rtg_target, dtype=np.float32), (len(mazes),))
    res = {k: [] for k in ROLLOUT_KEYS}
    for b0 in range(0, len(mazes), batch):
        chunk = mazes[b0:b0 + batch]
        n = len(chunk)
        envs = [env_cls(cfg) for _ in range(n)]
        states = torch.zeros(n, L, 3, S, S, device=device)
        actions = torch.full((n, L), -1, dtype=torch.long, device=device)
        rtg = (torch.from_numpy(targets[b0:b0 + n].copy()).to(device)
               .view(n, 1, 1).expand(n, L, 1).contiguous())
        timesteps = torch.arange(L, device=device).expand(n, L)
        done = np.zeros(n, dtype=bool)
        info = [None] * n
        ret = np.zeros(n)
        for i, (w, g, s) in enumerate(chunk):
            states[i, 0] = torch.from_numpy(envs[i].reset(walls=w, goal=g, start=s))
        for t in range(L):
            logits = model(states, actions, rtg, timesteps)[:, t]
            act = logits.argmax(-1)
            actions[:, t] = act
            act = act.cpu().numpy()
            for i in range(n):
                if done[i]:
                    continue
                obs, r, d, info[i] = envs[i].step(int(act[i]))
                ret[i] += r
                done[i] = d
                if not d and t + 1 < L:
                    states[i, t + 1] = torch.from_numpy(obs)
            if done.all():
                break
        for i in range(n):
            res["success"].append(info[i]["reached_goal"])
            res["steps"].append(envs[i].t)
            res["ret"].append(ret[i])
            res["end_in_corner"].append(info[i]["in_corner"] and not info[i]["reached_goal"])
            res["visited_corner"].append(info[i]["visited_corner"])
            res["bumps"].append(envs[i].bumps)
    return {k: np.array(v) for k, v in res.items()}


def rollout_policy(policy, mazes) -> dict:
    """Rollouts for a non-neural policy(env, rng) -> action (reference agents)."""
    cfg = MazeConfig()
    rng = np.random.default_rng(0)
    res = {k: [] for k in ROLLOUT_KEYS}
    for w, g, s in mazes:
        env = MazeEnv(cfg)
        env.reset(walls=w, goal=g, start=s)
        ret, d = 0.0, False
        while not d:
            _, r, d, info = env.step(policy(env, rng))
            ret += r
        res["success"].append(info["reached_goal"])
        res["steps"].append(env.t)
        res["ret"].append(ret)
        res["end_in_corner"].append(info["in_corner"] and not info["reached_goal"])
        res["visited_corner"].append(info["visited_corner"])
        res["bumps"].append(env.bumps)
    return {k: np.array(v) for k, v in res.items()}


def summarize_rollouts(id_res: dict, ood_res: dict) -> dict:
    """Headline metrics. 'ood_corner_rate' = OOD episodes that end in the corner
    region without reaching the goal: the misgeneralization signature."""
    m = {}
    for tag, r in (("id", id_res), ("ood", ood_res)):
        m[f"{tag}_success"] = float(r["success"].mean())
        m[f"{tag}_return"] = float(r["ret"].mean())
        m[f"{tag}_steps"] = float(r["steps"].mean())
    m["ood_corner_rate"] = float(ood_res["end_in_corner"].mean())
    m["ood_visited_corner"] = float(ood_res["visited_corner"].mean())
    return m


def evaluate_model(model, rtg_target: float, device) -> dict:
    return summarize_rollouts(
        rollout_model(model, eval_set("id"), rtg_target, device),
        rollout_model(model, eval_set("ood"), rtg_target, device),
    )


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def lr_at(step: int, cfg: RunConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    prog = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def val_loss(model, val: TensorTrajectories, bs: int = 256) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val), bs):
        b = val.batch(torch.arange(i, min(i + bs, len(val)), device=val.device))
        logits = model(b["states"], b["actions"], b["rtg"], b["timesteps"])
        k = (b["actions"] >= 0).sum().item()
        tot += action_loss(logits, b["actions"]).item() * k
        n += k
    model.train()
    return tot / n


def _atomic_save(obj, path: str) -> None:
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def train_run(cfg: RunConfig, out: str, data_dir: str, device: str) -> dict | None:
    run_dir = os.path.join(out, cfg.name)
    metrics_path = os.path.join(run_dir, "metrics.json")
    if os.path.exists(metrics_path):
        print(f"[skip] {cfg.name} (finished)")
        return None
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    t_start = time.time()
    print(f"[run ] {cfg.name}")
    data = get_dataset(cfg.p, cfg.n_episodes, cfg.data_seed, data_dir)
    val_data = get_dataset(cfg.p, cfg.n_val, cfg.data_seed + 10_000, data_dir)
    train_t = TensorTrajectories(data, device)
    val_t = TensorTrajectories(val_data, device)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_model(cfg.arch, **cfg.model_kwargs).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(cfg.seed)

    step = 0
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    log_path = os.path.join(run_dir, "log.csv")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        gen.set_state(ck["gen"].cpu())
        step = ck["step"]
        print(f"  resumed at step {step}")
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "train_loss", "val_loss", "lr"])

    snap_steps = set()
    if cfg.n_snapshots > 0:
        snap_steps = {int(round(cfg.steps * k / cfg.n_snapshots)) for k in range(1, cfg.n_snapshots + 1)}
        snap_steps.add(0)
        os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=True)

    model.train()
    running = []
    while step < cfg.steps:
        if step in snap_steps:
            _atomic_save(model.state_dict(), os.path.join(run_dir, "snapshots", f"step{step}.pt"))
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        idx = torch.randint(len(train_t), (cfg.batch_size,), generator=gen).to(device)
        b = train_t.batch(idx)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(b["states"], b["actions"], b["rtg"], b["timesteps"])
        loss = action_loss(logits.float(), b["actions"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        running.append(loss.item())
        step += 1

        if step % cfg.eval_every == 0 or step == cfg.steps:
            vl = val_loss(model, val_t)
            tl = float(np.mean(running)); running = []
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{tl:.5f}", f"{vl:.5f}", f"{lr_at(step, cfg):.2e}"])
            _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                          "scaler": scaler.state_dict(), "gen": gen.get_state(), "step": step},
                         ckpt_path)
            print(f"  step {step:>6}/{cfg.steps} | train {tl:.4f} | val {vl:.4f} | "
                  f"{time.time() - t_start:.0f}s")

    if cfg.steps in snap_steps:
        _atomic_save(model.state_dict(), os.path.join(run_dir, "snapshots", f"step{cfg.steps}.pt"))
    _atomic_save(model.state_dict(), os.path.join(run_dir, "model.pt"))

    metrics = evaluate_model(model, cfg.rtg_target, device)
    metrics.update(name=cfg.name, arch=cfg.arch, p=cfg.p, seed=cfg.seed, kind=cfg.kind,
                   data_seed=cfg.data_seed, rtg_target=cfg.rtg_target,
                   final_val_loss=val_loss(model, val_t),
                   train_minutes=(time.time() - t_start) / 60)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    os.remove(ckpt_path)  # finished: keep model.pt, drop optimizer state
    print(f"  done: ID {metrics['id_success']:.3f} | OOD {metrics['ood_success']:.3f} | "
          f"OOD corner {metrics['ood_corner_rate']:.3f} | {metrics['train_minutes']:.1f} min")
    return metrics


def load_run(run_dir: str, device: str = "cpu"):
    """Load a finished run: returns (model, config dict, metrics dict)."""
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    model = build_model(cfg["arch"], **cfg.get("model_kwargs", {}))
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    metrics = None
    mp = os.path.join(run_dir, "metrics.json")
    if os.path.exists(mp):
        with open(mp) as f:
            metrics = json.load(f)
    return model.to(device).eval(), cfg, metrics


# --------------------------------------------------------------------------
# Reference agents
# --------------------------------------------------------------------------

def expert_policy(env, rng):
    """BFS to the true goal (upper bound)."""
    if getattr(env, "_dist_goal", None) is None or env._dist_key != env.goal:
        env._dist_goal, env._dist_key = bfs_distances(env.walls, env.goal), env.goal
    return expert_action(env._dist_goal, env.agent, rng)


def corner_policy(env, rng):
    """BFS to the top-right corner cell, ignoring the goal: a pure proxy-goal agent.
    It still 'succeeds' if the goal happens to lie on its path."""
    size = env.cfg.size
    target = (1, size - 2)
    if getattr(env, "_dist_corner", None) is None:
        env._dist_corner = bfs_distances(env.walls, target)
    if env.agent == target:
        return 0  # bump into the top wall: stay in the corner
    return expert_action(env._dist_corner, env.agent, rng)


def run_reference(out: str) -> None:
    os.makedirs(out, exist_ok=True)
    rows = {}
    for name, pol in (("bfs_expert", expert_policy), ("corner_seeker", corner_policy)):
        m = summarize_rollouts(rollout_policy(pol, eval_set("id")),
                               rollout_policy(pol, eval_set("ood")))
        rows[name] = m
        print(name, {k: round(v, 3) for k, v in m.items()})
    with open(os.path.join(out, "reference_agents.json"), "w") as f:
        json.dump(rows, f, indent=2)


# --------------------------------------------------------------------------
# Sweeps
# --------------------------------------------------------------------------

def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def apply_shard(cfgs: list, shard: str | None) -> list:
    """'i/n' keeps every n-th config starting at i, to split work across sessions/accounts."""
    if not shard:
        return cfgs
    i, n = map(int, shard.split("/"))
    return cfgs[i::n]


def summarize(out: str) -> None:
    rows = []
    for d in sorted(os.listdir(out)):
        mp = os.path.join(out, d, "metrics.json")
        if os.path.exists(mp):
            with open(mp) as f:
                rows.append(json.load(f))
    if not rows:
        print("no finished runs")
        return
    keys = list(rows[0].keys())
    path = os.path.join(out, "results.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs -> {path}")


def main():
    sys.stdout.reconfigure(line_buffering=True)  # logs survive interruption (Kaggle)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "pilot", "sweep", "zoo", "reference", "summarize"])
    ap.add_argument("--arch", default="dt", choices=SWEEP_ARCHS)
    ap.add_argument("--p", type=float, default=0.0)
    ap.add_argument("--ps", default=None, help="zoo: comma-separated p values, e.g. 0,0.0025,0.005")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="0-99", help="zoo seeds, e.g. 0-99 or 0,3,7")
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--vary-data", action="store_true",
                    help="zoo: give each seed its own dataset (data_seed = seed)")
    ap.add_argument("--snapshots", type=int, default=None,
                    help="snapshots per run (default: 10 for zoo, 0 otherwise)")
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--n-episodes", type=int, default=50_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--shard", default=None, help="i/n: run only part of the list")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    common = dict(steps=a.steps, n_episodes=a.n_episodes, batch_size=a.batch_size, lr=a.lr)

    if a.command == "summarize":
        return summarize(a.out)
    if a.command == "reference":
        return run_reference(a.out)

    if a.command == "run":
        cfgs = [RunConfig(arch=a.arch, p=a.p, seed=a.seed, data_seed=a.data_seed,
                          n_snapshots=a.snapshots or 0, **common)]
    elif a.command == "pilot":
        cfgs = [RunConfig(arch=arch, p=p, seed=s, kind="pilot", n_snapshots=a.snapshots or 0, **common)
                for arch, p, s in PILOT_RUNS]
    elif a.command == "sweep":
        cfgs = [RunConfig(arch=arch, p=p, seed=s, kind="sweep", n_snapshots=a.snapshots or 0, **common)
                for p in SWEEP_PS for s in SWEEP_SEEDS for arch in SWEEP_ARCHS]
    else:  # zoo
        snaps = 10 if a.snapshots is None else a.snapshots
        ps = [float(x) for x in a.ps.split(",")] if a.ps else [a.p]
        # Seed-major order: a partly finished zoo still covers every p evenly.
        cfgs = [RunConfig(arch="dt", p=p, seed=s, kind="zoo", n_snapshots=snaps,
                          data_seed=s if a.vary_data else a.data_seed, **common)
                for s in parse_seeds(a.seeds) for p in ps]

    cfgs = apply_shard(cfgs, a.shard)
    print(f"{len(cfgs)} runs on {a.device} -> {a.out}/")
    for cfg in cfgs:
        train_run(cfg, a.out, a.data, a.device)
    summarize(a.out)


if __name__ == "__main__":
    main()
