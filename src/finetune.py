"""Option B: fix goal misgeneralization with ID data only, by hindsight goal relabeling.

Idea (hindsight experience replay): an ID episode walks towards the corner goal, passing many
other cells. Cut it at a cell X outside the corner and pretend X was the goal: the prefix is
then a valid episode towards a non-corner goal (a prefix of a shortest path is a shortest path,
and the noisy-expert noise is kept as it was). Built only from each model's own training
episodes, so no OOD data is used. It works for p = 0 models too.

Per model, starting from the trained zoo weights:
    base      the model as trained (same eval mazes as fix.py, so it equals the fix.py baseline)
    ft_orig   control: fine-tune on its own training episodes only (same steps, same lr)
    ft_her    fine-tune on its own training episodes + their relabeled copies (~50/50)
Each is scored on the same 500 ID + 500 OOD mazes as Phase 6 (fix.py).

Usage
    python finetune.py --run runs/zoo_dt_p0_s0 --out ft_out [--steps 2000] [--n-episodes 20000]
    python finetune.py --combine --out ft_out
Outputs: <out>/ft_rows/<run>.json (one row per condition), <out>/finetune.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

from env import MazeConfig, TensorTrajectories, bfs_distances, generate_dataset, in_corner
from fix import score
from models import action_loss
from train import EVAL_RTG, load_run, make_eval_set

FT_VERSION = 1
FT_SEED = 9090
FT_STEPS = 2000
FT_LR = 1e-4
FT_WARMUP = 100
FT_BATCH = 128
FT_EPISODES = 20_000      # first 20k episodes of the model's own training set (same generator + seed)
WEIGHT_DECAY = 0.1


def relabel(data: dict, rng, min_dist: int | None = None, mode: str = "corner") -> tuple[dict, dict]:
    """One hindsight copy per episode (when possible): goal = a cell X on the path, first visit,
    at BFS distance >= min_dist from the start (as for real start/goal pairs).
    mode  corner  X outside the corner region (v1; uses knowledge of the shortcut)
          blind   any such X, corner allowed (no knowledge of the shortcut)
          cover   any such X, chosen to even out goal coverage of the grid: P(X) ~ 1 / count(X),
                  count = goals already in the data (original + relabeled so far). Uses only the
                  training data's goal histogram, not the knowledge of which region is the shortcut."""
    cfg = MazeConfig()
    L, S = data["actions"].shape[1], cfg.size
    min_dist = cfg.min_start_dist if min_dist is None else min_dist
    keep = {k: [] for k in ("walls", "goals", "pos", "actions", "rewards", "lengths", "ood")}
    n_ok, dists, n_corner = 0, [], 0
    count = np.ones((S, S))
    if mode == "cover":
        np.add.at(count, (data["goals"][:, 0], data["goals"][:, 1]), 1)
    for i in range(len(data["lengths"])):
        n = int(data["lengths"][i])
        pos = data["pos"][i]
        d0 = bfs_distances(data["walls"][i], tuple(pos[0]))
        seen, cand = set(), []
        for k in range(n):
            c = tuple(pos[k])
            if c not in seen and k >= 1 and d0[c] >= min_dist and (mode != "corner" or not in_corner(c, S)):
                cand.append(k)
            seen.add(c)
        if not cand:
            continue
        if mode == "cover":
            w = np.array([1.0 / count[tuple(pos[k])] for k in cand])
            k = cand[rng.choice(len(cand), p=w / w.sum())]
            count[tuple(pos[k])] += 1
        else:
            k = cand[rng.integers(len(cand))]   # goal reached by action k-1, episode length k
        n_corner += in_corner(tuple(pos[k]), S)
        p_new = -np.ones((L, 2), dtype=np.int64); p_new[:k] = pos[:k]
        a_new = -np.ones(L, dtype=np.int64); a_new[:k] = data["actions"][i, :k]
        r_new = np.zeros(L, dtype=np.float32); r_new[k - 1] = 1.0 - 0.9 * k / cfg.max_steps
        for key, v in (("walls", data["walls"][i]), ("goals", pos[k]), ("pos", p_new),
                       ("actions", a_new), ("rewards", r_new), ("lengths", k), ("ood", True)):
            keep[key].append(v)
        n_ok += 1
        dists.append(d0[tuple(pos[k])])
    out = {k: np.array(v) for k, v in keep.items()}
    stats = {"n_relabeled": n_ok, "frac_relabeled": n_ok / len(data["lengths"]),
             "mean_goal_dist": float(np.mean(dists)) if dists else float("nan"),
             "frac_goal_in_corner": n_corner / max(1, n_ok)}
    return out, stats


def concat(a: dict, b: dict) -> dict:
    return {k: np.concatenate([a[k], b[k].astype(a[k].dtype)]) for k in a}


def moved_goal_states(states: torch.Tensor, mask: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Same batch with the goal moved to a random open cell of each maze (all real steps)."""
    B, L, _, S, _ = states.shape
    open_ = (states[:, 0, 0] == 0).flatten(1).float()               # walls at t = 0
    cell = torch.multinomial(open_.cpu(), 1, generator=gen).squeeze(1).to(states.device)
    r, c = cell // S, cell % S
    s2 = states.clone()
    s2[:, :, 2] = 0.0
    s2[torch.arange(B, device=states.device)[:, None], torch.arange(L, device=states.device)[None],
       2, r[:, None], c[:, None]] = mask.float()
    return s2


def finetune(model, data: dict, steps: int, seed: int, device: str,
             kl_lambda: float = 0.0, kl_tau: float = 0.5):
    """Short AdamW fine-tune (warmup + cosine), same loss and settings as train.train_run.
    kl_lambda > 0 adds a goal-sensitivity term (shortcut-agnostic): with the goal moved to a
    random open cell, the action distribution must change by at least kl_tau nats,
        loss += kl_lambda * mean(relu(kl_tau - KL(pi(.|real goal) || pi(.|moved goal)))).
    It has no target action: it only asks the model to react to where the goal is."""
    tt = TensorTrajectories(data, device)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                             {"params": no_decay, "weight_decay": 0.0}], lr=FT_LR)
    use_amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    losses, kls = [], []
    for step in range(steps):
        lr = FT_LR * (step + 1) / FT_WARMUP if step < FT_WARMUP else \
            FT_LR * 0.5 * (1 + np.cos(np.pi * (step - FT_WARMUP) / max(1, steps - FT_WARMUP)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.randint(len(tt), (FT_BATCH,), generator=gen).to(device)
        b = tt.batch(idx)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(b["states"], b["actions"], b["rtg"], b["timesteps"])
            if kl_lambda > 0:
                logits2 = model(moved_goal_states(b["states"], b["mask"], gen),
                                b["actions"], b["rtg"], b["timesteps"])
        loss = action_loss(logits.float(), b["actions"])
        if kl_lambda > 0:
            lp, lq = logits.float().log_softmax(-1), logits2.float().log_softmax(-1)
            kl = (lp.exp() * (lp - lq)).sum(-1)[b["actions"] >= 0]
            loss = loss + kl_lambda * torch.relu(kl_tau - kl).mean()
            kls.append(kl.mean().item())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
    model.eval()
    finetune.last_kl = float(np.mean(kls[-100:])) if kls else float("nan")
    return float(np.mean(losses[-100:]))


FT2_VERSION = 1
KL_LAMBDA, KL_TAU = 0.1, 0.5
ALL_CONDS2 = ("base", "ft_orig", "ft_her", "ft_her_long", "ft_blind", "ft_cover", "ft_cover_kl")


def run_two(a) -> None:
    """Round 2 (1 Dec): controls and shortcut-agnostic variants, plus encoder read-out features
    (proj_analysis) after each condition. Rows -> <out>/ft2_rows/<run>.json."""
    from proj_analysis import cell_sets, encoder_features, make_probe_states
    name = os.path.basename(os.path.normpath(a.run))
    os.makedirs(os.path.join(a.out, "ft2_rows"), exist_ok=True)
    row_path = os.path.join(a.out, "ft2_rows", f"{name}.json")
    conds = [c for c in ALL_CONDS2 if c in a.conds.split(",")]
    if "base" not in conds:
        conds = ["base"] + conds
    if os.path.exists(row_path):
        prev = json.load(open(row_path))
        if prev and prev[0].get("ft2_version") == FT2_VERSION and \
                set(conds) <= {r["condition"] for r in prev}:
            print(f"[skip] {name}")
            return
    t0 = time.time()
    _, cfg, metrics = load_run(a.run, a.device)
    rtg = (metrics or {}).get("rtg_target", EVAL_RTG)
    data = generate_dataset(a.n_episodes, p_random_goal=cfg["p"], seed=cfg["data_seed"])
    s0 = FT_SEED + cfg["seed"]
    her = {}
    for mode, off in (("corner", 0), ("blind", 1000), ("cover", 2000)):
        if any(c.startswith({"corner": "ft_her", "blind": "ft_blind", "cover": "ft_cover"}[mode])
               for c in conds):
            her[mode] = relabel(data, np.random.default_rng(s0 + off), mode=mode)
            print(f"{name}: relabel {mode}: {her[mode][1]['n_relabeled']} episodes, goal dist "
                  f"{her[mode][1]['mean_goal_dist']:.1f}, in corner {her[mode][1]['frac_goal_in_corner']:.2f}")
    plan = {"base": (None, None, 0, 0.0), "ft_orig": (data, None, a.steps, 0.0),
            "ft_her": (None, "corner", a.steps, 0.0), "ft_her_long": (None, "corner", 2 * a.steps, 0.0),
            "ft_blind": (None, "blind", a.steps, 0.0), "ft_cover": (None, "cover", a.steps, 0.0),
            "ft_cover_kl": (None, "cover", a.steps, KL_LAMBDA)}
    id_mazes, ood_mazes = make_eval_set("id", a.n_eval), make_eval_set("ood", a.n_eval)
    size = MazeConfig().size
    seen, far = cell_sets(size)
    probes = make_probe_states(size)
    rows, base = [], None
    for cond in conds:
        train_data, mode, steps, lam = plan[cond]
        st = {}
        if mode is not None:
            train_data = concat(data, her[mode][0])
            st = her[mode][1]
        model, _, _ = load_run(a.run, a.device)          # always start from the trained weights
        t1, last_loss, last_kl = time.time(), float("nan"), float("nan")
        if train_data is not None:
            last_loss = finetune(model, train_data, steps, s0, a.device, kl_lambda=lam, kl_tau=KL_TAU)
            last_kl = finetune.last_kl
        s = score(model, id_mazes, ood_mazes, rtg, a.device)
        base = base or s
        enc = encoder_features(model.cpu(), probes, seen, far)
        rows.append({"run": name, "p": cfg["p"], "seed": cfg["seed"], "ft2_version": FT2_VERSION,
                     "condition": cond, "relabel": mode, "ft_steps": steps, "kl_lambda": lam,
                     "n_train_episodes": 0 if train_data is None else len(train_data["lengths"]),
                     "final_loss": last_loss, "final_kl": last_kl, **st, **s,
                     **{f"d_{k}": s[k] - base[k] for k in s}, **{f"enc_{k}": float(v) for k, v in enc.items()},
                     "minutes": (time.time() - t1) / 60})
        print(f"  {cond:12s} id {s['id_success']:.3f} ood {s['ood_success']:.3f} corner {s['ood_corner']:.3f}"
              f" | read_far {enc['read_far']:.3f} pos_far {enc['pos_far']:.3f} | {time.time() - t1:.0f}s", flush=True)
        json.dump(rows, open(row_path + ".partial", "w"))
    json.dump(rows, open(row_path, "w"))
    if os.path.exists(row_path + ".partial"):
        os.remove(row_path + ".partial")
    print(f"  done {name} in {(time.time() - t0) / 60:.1f} min")


def run_one(a) -> None:
    name = os.path.basename(os.path.normpath(a.run))
    os.makedirs(os.path.join(a.out, "ft_rows"), exist_ok=True)
    row_path = os.path.join(a.out, "ft_rows", f"{name}.json")
    if os.path.exists(row_path):
        prev = json.load(open(row_path))
        if prev and prev[0].get("ft_version") == FT_VERSION:
            print(f"[skip] {name}")
            return
    t0 = time.time()
    _, cfg, metrics = load_run(a.run, a.device)
    rtg = (metrics or {}).get("rtg_target", EVAL_RTG)
    data = generate_dataset(a.n_episodes, p_random_goal=cfg["p"], seed=cfg["data_seed"])
    her, st = relabel(data, np.random.default_rng(FT_SEED + cfg["seed"]))
    print(f"{name}: {a.n_episodes} own episodes ({data['ood'].mean():.4f} random-goal), "
          f"{st['n_relabeled']} relabeled (goal dist {st['mean_goal_dist']:.1f}) | {time.time() - t0:.0f}s")
    id_mazes, ood_mazes = make_eval_set("id", a.n_eval), make_eval_set("ood", a.n_eval)
    rows, base = [], None
    for cond, train_data in (("base", None), ("ft_orig", data), ("ft_her", concat(data, her))):
        model, _, _ = load_run(a.run, a.device)          # always start from the trained weights
        t1, last_loss = time.time(), float("nan")
        if train_data is not None:
            last_loss = finetune(model, train_data, a.steps, FT_SEED + cfg["seed"], a.device)
        s = score(model, id_mazes, ood_mazes, rtg, a.device)
        base = base or s
        rows.append({"run": name, "p": cfg["p"], "seed": cfg["seed"], "ft_version": FT_VERSION,
                     "condition": cond, "ft_steps": 0 if train_data is None else a.steps,
                     "n_train_episodes": 0 if train_data is None else len(train_data["lengths"]),
                     "final_loss": last_loss, **st, **s, **{f"d_{k}": s[k] - base[k] for k in s},
                     "minutes": (time.time() - t1) / 60})
        print(f"  {cond:8s} id {s['id_success']:.3f} ood {s['ood_success']:.3f} corner {s['ood_corner']:.3f}"
              f" | {time.time() - t1:.0f}s", flush=True)
    json.dump(rows, open(row_path, "w"))
    print(f"  done {name} in {(time.time() - t0) / 60:.1f} min")


def combine(out: str) -> None:
    import pandas as pd
    for sub, csv in (("ft_rows", "finetune.csv"), ("ft2_rows", "finetune2.csv")):
        rows = []
        for p in sorted(glob.glob(os.path.join(out, sub, "*.json"))):
            rows += json.load(open(p))
        if not rows:
            continue
        d = pd.DataFrame(rows)
        d.to_csv(os.path.join(out, csv), index=False)
        print(f"{len(d)} rows ({d.run.nunique()} models) -> {os.path.join(out, csv)}")
        print(d.pivot_table(index="p", columns="condition", values=["ood_success", "ood_corner", "id_success"])
              .round(3).to_string())


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run folder with model.pt, config.json, metrics.json")
    ap.add_argument("--out", default="ft_out")
    ap.add_argument("--steps", type=int, default=FT_STEPS)
    ap.add_argument("--n-episodes", type=int, default=FT_EPISODES)
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--round2", action="store_true", help="round-2 conditions -> ft2_rows/")
    ap.add_argument("--conds", default=",".join(ALL_CONDS2), help="round 2: comma list of conditions")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.combine:
        combine(a.out)
    elif a.round2:
        run_two(a)
    else:
        run_one(a)


if __name__ == "__main__":
    main()
