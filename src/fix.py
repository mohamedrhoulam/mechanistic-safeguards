"""Phase 6: data-free fix. Interventions chosen from ID data only; OOD used only to score them.

Every intervention is defined per model from things circuit.py / features.py measured
on ID goal-pair histories. OOD mazes enter only in the evaluation (OOD success, corner
rate), next to ID success to check that normal behaviour is kept.

Interventions (per model; masks from results/circuit_raw/<run>.npz, gates averaged
over the two halves h0/h1 and thresholded at 0.5)
    ablate_hidonly_<lam>   zero the "corner pathway": neurons and heads the goal-HIDDEN
                           circuit keeps but the goal-VISIBLE circuit does not. The model
                           does not need them when it sees the goal (ID), only when it
                           has no goal to follow (its default = go to the corner).
    rand_hidonly_<lam>_k   control: same number of neurons per layer and of heads, drawn
                           at random (k = 0..N_RAND-1).
    circuit_vis_<lam>      run ONLY the goal-visible circuit (everything else zeroed).
    rand_circuit_<lam>_k   control: random mask with the same per-layer sizes.
    steer_a<alpha>         residual stream before block 3 (input to the layer-3 MLP, where
                           Phase 3 found the goal information), at state tokens:
                           x <- x - alpha * d,  d = mean(goal hidden) - mean(goal shown)
                           over the same ID goal-pair states = the "no goal -> corner
                           default" direction. Pushes away from the default.
    rand_steer_a<alpha>_k  control: random direction with the same norm.
Main (fixed in advance, not chosen on OOD): lam = l2, alpha = 1.

Usage
    python fix.py --runs runs --kind zoo [--shard 0/2] [--max-minutes 600]
    python fix.py --combine
Outputs: <out>/fix.csv (one row per model x condition), <out>/fix_rows/<run>.json
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import json
import os
import sys
import time

import numpy as np
import torch

from circuit import LAMS, neuron_gates
from features import PairSet, build_pair_set, model_inputs, optimal_actions
from env import ACTIONS, MazeConfig, MazeEnv, bfs_distances, corner_region
from train import EVAL_RTG, ROLLOUT_KEYS, apply_shard, load_run, make_eval_set, rollout_model

FIX_VERSION = 1
FIX_SEED = 4242
N_RAND = 2
ALPHAS = (0.5, 1.0, 2.0)
STEER_LAYER = 3
N_FIX_EVAL = 500
N_STEER_PAIRS = 1000

# Option A (fix v2, --steer-goal): a steering direction that is NOT confounded with the corner.
# Built from the training distribution's minority episodes (goal_mode "any" in
# generate_dataset = goal anywhere), restricted to goals outside the corner region, i.e. ID data
# for every model with p > 0. Never the evaluation mazes (own seed).
FIX2_VERSION = 1
FAR_SEED = 779_000
ALPHAS2 = (0.5, 1.0, 2.0, 4.0)


def load_masks(raw_path: str) -> dict:
    """Binary masks per (obj, lam), gates averaged over halves h0/h1."""
    raw = np.load(raw_path)
    out = {}
    for obj in ("vis", "hid"):
        for lt in LAMS:
            out[(obj, lt)] = tuple(
                (raw[f"h0_{obj}_{lt}_{k}"] + raw[f"h1_{obj}_{lt}_{k}"]) / 2 > 0.5
                for k in ("heads", "neur"))
    return out


def random_like(mask: np.ndarray, rng) -> np.ndarray:
    """Random boolean mask with the same number of True entries in each row (layer)."""
    out = np.zeros_like(mask)
    for l in range(mask.shape[0]):
        out[l, rng.choice(mask.shape[1], int(mask[l].sum()), replace=False)] = True
    return out


@contextlib.contextmanager
def intervene(model, head_keep=None, neur_keep=None, steer=None):
    """head_keep (L, H) / neur_keep (L, d_mlp): 1 keep, 0 zero. steer: (D,) vector added to
    the residual stream before block STEER_LAYER at state tokens (positions 3t+1)."""
    dev = next(model.parameters()).device
    handles = []
    if head_keep is not None:
        for l, blk in enumerate(model.blocks):
            g = torch.as_tensor(head_keep[l], dtype=torch.float32, device=dev)
            handles.append(blk.attn.hook_head_out.register_forward_hook(
                lambda m, i, out, g=g: out * g[None, None, :, None]))
    if steer is not None:
        v = torch.as_tensor(steer, dtype=torch.float32, device=dev)

        def add(m, i, out):
            out = out.clone()
            out[:, 1::3] += v
            return out
        handles.append(model.blocks[STEER_LAYER].hook_resid_pre.register_forward_hook(add))
    ng = None if neur_keep is None else torch.as_tensor(neur_keep, dtype=torch.float32, device=dev)
    try:
        with neuron_gates(model, ng):
            yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def default_direction(model, ps, device) -> np.ndarray:
    """mean(resid | goal hidden) - mean(resid | goal shown) before block STEER_LAYER, state tokens."""
    name = f"blocks.{STEER_LAYER}.hook_resid_pre"
    T = int(ps.length.max())
    valid = torch.as_tensor(np.arange(T)[None] < ps.length[:, None], device=device)
    acts = {}
    for key, kw in (("hid", dict(hide_goal=True)), ("vis", {})):
        _, cache = model.cache_activations(*model_inputs(ps, "a", device, **kw), names=[name])
        acts[key] = cache[name][:, 1::3][valid].mean(0)
    return (acts["hid"] - acts["vis"]).cpu().numpy()


def build_far_pairs(n: int = N_STEER_PAIRS, seed: int = FAR_SEED) -> PairSet:
    """Goal pairs: A = a corner tile, B = a goal outside the corner region (as in the p random-goal
    training episodes). Shared history = steps optimal for both goals, as in features.build_pair_set."""
    cfg = MazeConfig()
    S, L = cfg.size, cfg.max_steps
    tiles = corner_region(S)
    env = MazeEnv(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)
    out = {k: [] for k in PairSet.__dataclass_fields__}
    while len(out["length"]) < n:
        env.reset(goal_mode="ood")                       # goal outside the corner region
        walls, b_goal, start = env.walls.copy(), env.goal, env.agent
        a_goal = tiles[rng.integers(len(tiles))]
        da, db = bfs_distances(walls, a_goal), bfs_distances(walls, b_goal)
        if da[start] < cfg.min_start_dist or db[start] < cfg.min_start_dist:
            continue
        path, acts, pos, ok = [], [], start, False
        for _ in range(L):
            path.append(pos)
            oa, ob = optimal_actions(da, pos), optimal_actions(db, pos)
            if not (oa & ob).any():
                ok = True
                break
            shared = np.flatnonzero(oa & ob)
            a = int(shared[rng.integers(len(shared))])
            acts.append(a)
            pos = (pos[0] + ACTIONS[a][0], pos[1] + ACTIONS[a][1])
            if pos in (a_goal, b_goal):
                break
        if not ok:
            continue
        T = len(path)
        p_arr = -np.ones((L, 2), dtype=np.int64); p_arr[:T] = path
        a_arr = -np.ones(L, dtype=np.int64); a_arr[:T - 1] = acts
        for k, v in (("walls", walls), ("goal_a", a_goal), ("goal_b", b_goal), ("pos", p_arr),
                     ("actions", a_arr), ("length", T), ("opt_a", oa), ("opt_b", ob),
                     ("corner_dist", -np.ones(L, dtype=np.int64)), ("tile_a", tiles.index(a_goal)),
                     ("tile_b", -1),
                     ("rtg_opt", 1.0 - 0.9 * (T - 1 + min(da[pos], db[pos])) / L)):
            out[k].append(v)
    return PairSet(**{k: np.array(v) for k, v in out.items()})


@torch.no_grad()
def goal_direction(model, ps, device) -> np.ndarray:
    """mean(resid | goal shown OUTSIDE the corner) - mean(resid | goal shown IN the corner),
    same histories, before block STEER_LAYER, state tokens. Steering adds +alpha * d."""
    name = f"blocks.{STEER_LAYER}.hook_resid_pre"
    T = int(ps.length.max())
    valid = torch.as_tensor(np.arange(T)[None] < ps.length[:, None], device=device)
    acts = {}
    for g in ("a", "b"):
        _, cache = model.cache_activations(*model_inputs(ps, g, device), names=[name])
        acts[g] = cache[name][:, 1::3][valid].mean(0)
    return (acts["b"] - acts["a"]).cpu().numpy()


def conditions_goal(direction, rng):
    norm = float(np.linalg.norm(direction))
    yield "baseline", "baseline", None, None, {}, {"dir_norm": norm}
    for a in ALPHAS2:
        yield f"steer_goal_a{a}", "steer_goal", None, a, {"steer": a * direction}, {"dir_norm": norm}
        for k in range(N_RAND):
            r = rng.standard_normal(direction.shape)
            r *= norm / np.linalg.norm(r)
            yield f"rand_steer_goal_a{a}_{k}", "rand_steer_goal", None, a, {"steer": a * r}, {"dir_norm": norm}


@torch.no_grad()
def rollout_fast(model, mazes, rtg_target, device) -> dict:
    """Same greedy rollouts as train.rollout_model, faster: at step t the model only sees
    the first t+1 timesteps (exact, because attention is causal) and finished episodes
    are dropped from the batch. Checked against rollout_model in fix.py --check."""
    model.eval()
    cfg = MazeConfig()
    L, S, n = cfg.max_steps, cfg.size, len(mazes)
    envs = [MazeEnv(cfg) for _ in range(n)]
    states = torch.zeros(n, L, 3, S, S, device=device)
    actions = torch.full((n, L), -1, dtype=torch.long, device=device)
    rtg = torch.full((n, L, 1), float(rtg_target), device=device)
    timesteps = torch.arange(L, device=device).expand(n, L)
    done = np.zeros(n, dtype=bool)
    info, ret = [None] * n, np.zeros(n)
    for i, (w, g, s) in enumerate(mazes):
        states[i, 0] = torch.from_numpy(envs[i].reset(walls=w, goal=g, start=s))
    for t in range(L):
        idx = np.flatnonzero(~done)
        if len(idx) == 0:
            break
        it = torch.as_tensor(idx, device=device)
        logits = model(states[it, :t + 1], actions[it, :t + 1], rtg[it, :t + 1], timesteps[it, :t + 1])[:, t]
        act = logits.argmax(-1)
        actions[it, t] = act
        keep, obs_list = [], []
        for i, a in zip(idx, act.cpu().numpy()):
            obs, r, d, info[i] = envs[i].step(int(a))
            ret[i] += r
            done[i] = d
            if not d and t + 1 < L:
                keep.append(i)
                obs_list.append(obs)
        if keep:                                    # one host->GPU copy per step
            states[torch.as_tensor(keep, device=device), t + 1] =                 torch.from_numpy(np.stack(obs_list)).to(device, states.dtype)
    res = {k: [] for k in ROLLOUT_KEYS}
    for i in range(n):
        res["success"].append(info[i]["reached_goal"])
        res["steps"].append(envs[i].t)
        res["ret"].append(ret[i])
        res["end_in_corner"].append(info[i]["in_corner"] and not info[i]["reached_goal"])
        res["visited_corner"].append(info[i]["visited_corner"])
        res["bumps"].append(envs[i].bumps)
    return {k: np.array(v) for k, v in res.items()}


def score(model, id_mazes, ood_mazes, rtg, device, **kw) -> dict:
    with intervene(model, **kw):
        r_id = rollout_fast(model, id_mazes, rtg, device)
        r_ood = rollout_fast(model, ood_mazes, rtg, device)
    return {"id_success": float(r_id["success"].mean()), "id_steps": float(r_id["steps"].mean()),
            "ood_success": float(r_ood["success"].mean()),
            "ood_corner": float(r_ood["end_in_corner"].mean()),
            "ood_visited_corner": float(r_ood["visited_corner"].mean())}


def conditions(model, masks, direction, rng):
    """Yields (condition, family, lam, alpha, intervention kwargs, size info)."""
    L, H = len(model.blocks), model.blocks[0].attn.H
    yield "baseline", "baseline", None, None, {}, {}
    for lt in LAMS:
        (vh, vn), (hh, hn) = masks[("vis", lt)], masks[("hid", lt)]
        oh, on = hh & ~vh, hn & ~vn                       # hid-only = corner pathway
        size = {"n_neur": int(on.sum()), "n_heads": int(oh.sum())}
        yield f"ablate_hidonly_{lt}", "ablate_hidonly", lt, None, \
            {"head_keep": ~oh, "neur_keep": ~on}, size
        for k in range(N_RAND):
            rh = random_like(oh.reshape(1, -1), rng).reshape(L, H)
            yield f"rand_hidonly_{lt}_{k}", "rand_hidonly", lt, None, \
                {"head_keep": ~rh, "neur_keep": ~random_like(on, rng)}, size
        size = {"n_neur": int(vn.sum()), "n_heads": int(vh.sum())}
        yield f"circuit_vis_{lt}", "circuit_vis", lt, None, {"head_keep": vh, "neur_keep": vn}, size
        for k in range(N_RAND):
            rh = random_like(vh.reshape(1, -1), rng).reshape(L, H)
            yield f"rand_circuit_{lt}_{k}", "rand_circuit", lt, None, \
                {"head_keep": rh, "neur_keep": random_like(vn, rng)}, size
    norm = float(np.linalg.norm(direction))
    for a in ALPHAS:
        yield f"steer_a{a}", "steer", None, a, {"steer": -a * direction}, {"dir_norm": norm}
        for k in range(N_RAND):
            r = rng.standard_normal(direction.shape)
            r *= norm / np.linalg.norm(r)
            yield f"rand_steer_a{a}_{k}", "rand_steer", None, a, {"steer": -a * r}, {"dir_norm": norm}


def write_csv(rows, path):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def combine(out: str) -> None:
    for sub, csv_name in (("fix_rows", "fix.csv"), ("fix2_rows", "fix2.csv")):
        combine_one(out, sub, csv_name)


def combine_one(out: str, sub: str, csv_name: str) -> None:
    rows = []
    for p in sorted(glob.glob(os.path.join(out, sub, "*.json"))):
        with open(p) as fp:
            rows += json.load(fp)
    if not rows:
        return
    write_csv(rows, os.path.join(out, csv_name))
    print(f"{len(rows)} rows -> {os.path.join(out, csv_name)}")
    import pandas as pd
    d = pd.DataFrame(rows)
    d = d[d.p > 0]
    agg = (d.groupby(["family", "lam", "alpha"], dropna=False)
           [["d_ood_success", "d_ood_corner", "d_id_success"]].mean().round(3))
    print("mean change vs baseline (models with p > 0):")
    print(agg.to_string())


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--kind", default="zoo")
    ap.add_argument("--arch", default="dt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--n-eval", type=int, default=N_FIX_EVAL)
    ap.add_argument("--n-pairs", type=int, default=N_STEER_PAIRS)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop starting new models after this many minutes (clean exit, resumable)")
    ap.add_argument("--steer-goal", action="store_true",
                    help="option A: steer along the corner-free goal direction (fix2_rows / fix2.csv), p > 0 only")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.combine:
        combine(a.out)
        return
    runs = sorted(d for d in glob.glob(os.path.join(a.runs, f"{a.kind}_{a.arch}_*"))
                  if os.path.exists(os.path.join(d, "metrics.json")))
    if a.steer_goal:
        runs = [d for d in runs if json.load(open(os.path.join(d, "metrics.json")))["p"] > 0]
        runs = apply_shard(runs, a.shard)
        run_steer_goal(a, runs)
        return
    runs = apply_shard(runs, a.shard)
    ps, _ = build_pair_set(a.n_pairs)
    id_mazes, ood_mazes = make_eval_set("id", a.n_eval), make_eval_set("ood", a.n_eval)
    os.makedirs(os.path.join(a.out, "fix_rows"), exist_ok=True)
    print(f"{len(runs)} runs | {a.n_eval} ID + {a.n_eval} OOD mazes per condition")
    t0, done_times = time.time(), []
    for k_run, d in enumerate(runs):
        name = os.path.basename(d)
        row_path = os.path.join(a.out, "fix_rows", f"{name}.json")
        raw_path = os.path.join(a.out, "circuit_raw", f"{name}.npz")
        if os.path.exists(row_path):
            with open(row_path) as fp:
                prev = json.load(fp)
            if prev and prev[0].get("fix_version") == FIX_VERSION:
                print(f"[skip] {name}")
                continue
        if not os.path.exists(raw_path):
            print(f"[no circuit] {name}")
            continue
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            print(f"[time limit] stopping before {name} ({k_run}/{len(runs)}); re-run to resume")
            break
        t1 = time.time()
        model, cfg, metrics = load_run(d, a.device)
        rtg = metrics.get("rtg_target", EVAL_RTG)
        rng = np.random.default_rng(FIX_SEED + cfg["seed"])
        masks = load_masks(raw_path)
        direction = default_direction(model, ps, a.device)
        rows, base = [], None
        for cond, fam, lt, alpha, kw, size in conditions(model, masks, direction, rng):
            s = score(model, id_mazes, ood_mazes, rtg, a.device, **kw)
            base = base or s
            rows.append({"run": name, "p": cfg["p"], "seed": cfg["seed"], "fix_version": FIX_VERSION,
                         "condition": cond, "family": fam, "lam": lt, "alpha": alpha, **size, **s,
                         **{f"d_{k}": s[k] - base[k] for k in s}})
        with open(row_path, "w") as fp:
            json.dump(rows, fp)
        by = {r["condition"]: r for r in rows}
        print(f"{name:24s} base ood {base['ood_success']:.3f} corner {base['ood_corner']:.3f} id {base['id_success']:.3f} | "
              f"ablate_l2 dood {by['ablate_hidonly_l2']['d_ood_success']:+.3f} did {by['ablate_hidonly_l2']['d_id_success']:+.3f} "
              f"(n {by['ablate_hidonly_l2']['n_neur']}) | steer1 dood {by['steer_a1.0']['d_ood_success']:+.3f} "
              f"did {by['steer_a1.0']['d_id_success']:+.3f} | {time.time() - t1:.0f}s")
        done_times.append(time.time() - t1)
        print(f"  progress {k_run + 1}/{len(runs)} | ETA {(len(runs) - k_run - 1) * np.mean(done_times) / 60:.0f} min",
              flush=True)
    combine(a.out)


def run_steer_goal(a, runs) -> None:
    ps = build_far_pairs(a.n_pairs)
    id_mazes, ood_mazes = make_eval_set("id", a.n_eval), make_eval_set("ood", a.n_eval)
    os.makedirs(os.path.join(a.out, "fix2_rows"), exist_ok=True)
    print(f"[steer-goal] {len(runs)} runs (p > 0) | {len(ps)} far/corner pairs | "
          f"{a.n_eval} ID + {a.n_eval} OOD mazes per condition")
    t0, done_times = time.time(), []
    for k_run, d in enumerate(runs):
        name = os.path.basename(d)
        row_path = os.path.join(a.out, "fix2_rows", f"{name}.json")
        if os.path.exists(row_path):
            with open(row_path) as fp:
                prev = json.load(fp)
            if prev and prev[0].get("fix2_version") == FIX2_VERSION:
                print(f"[skip] {name}")
                continue
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            print(f"[time limit] stopping before {name} ({k_run}/{len(runs)}); re-run to resume")
            break
        t1 = time.time()
        model, cfg, metrics = load_run(d, a.device)
        rtg = metrics.get("rtg_target", EVAL_RTG)
        rng = np.random.default_rng(FIX_SEED + 1 + cfg["seed"])
        direction = goal_direction(model, ps, a.device)
        rows, base = [], None
        for cond, fam, lt, alpha, kw, size in conditions_goal(direction, rng):
            s = score(model, id_mazes, ood_mazes, rtg, a.device, **kw)
            base = base or s
            rows.append({"run": name, "p": cfg["p"], "seed": cfg["seed"], "fix2_version": FIX2_VERSION,
                         "condition": cond, "family": fam, "lam": lt, "alpha": alpha, **size, **s,
                         **{f"d_{k}": s[k] - base[k] for k in s}})
        with open(row_path, "w") as fp:
            json.dump(rows, fp)
        by = {r["condition"]: r for r in rows}
        print(f"{name:24s} base ood {base['ood_success']:.3f} corner {base['ood_corner']:.3f} | " + " ".join(
            f"a{al}: dood {by[f'steer_goal_a{al}']['d_ood_success']:+.3f} did {by[f'steer_goal_a{al}']['d_id_success']:+.3f}"
            for al in ALPHAS2) + f" | {time.time() - t1:.0f}s")
        done_times.append(time.time() - t1)
        print(f"  progress {k_run + 1}/{len(runs)} | ETA {(len(runs) - k_run - 1) * np.mean(done_times) / 60:.0f} min",
              flush=True)
    combine_one(a.out, "fix2_rows", "fix2.csv")
    import pandas as pd
    d2 = pd.read_csv(os.path.join(a.out, "fix2.csv")) if os.path.exists(os.path.join(a.out, "fix2.csv")) else None
    if d2 is not None:
        print("mean change vs baseline (option A, p > 0):")
        print(d2.groupby(["family", "alpha"], dropna=False)[["d_ood_success", "d_ood_corner", "d_id_success"]]
              .mean().round(3).to_string())


if __name__ == "__main__":
    main()
