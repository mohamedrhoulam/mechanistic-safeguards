"""Phase 3: mechanistic features of each Decision Transformer, from ID data only.

Everything here uses mazes whose goal lies in the top-right 3x3 region (the
training distribution). OOD mazes appear only in the *labels* (re-evaluated OOD
corner rate), never in a feature.

The probe set ("goal pairs")
----------------------------
One fixed set shared by all models (seed PROBE_SEED, never used for training or
evaluation). Each item is one ID maze with two goal tiles A and B inside the 3x3
region, and one state history that is consistent with BOTH goals:

    start -> walk along shortest paths that are optimal for A *and* for B
          -> stop at the first state where the optimal actions for A and B differ
             (the "divergence state").

We run each model twice on the same history, once with the goal drawn at A and
once at B. Because the history is identical, any difference between the two runs
is caused by the goal tile alone. States before the divergence are "shared"
states: the right action is the same for both goals, so a model's output there
*should not* depend on which tile is the goal. At the divergence state it must.

Feature groups (prefix of the column name)
------------------------------------------
cf_   counterfactual behaviour (outputs only, on goal pairs)
        cf_goal_follow    picks A's action under goal A and B's under goal B
        cf_ld             mean logit difference at the divergence state
        cf_entropy        action entropy at shared states
        cf_tv_{bin}       how much the action distribution moves when the goal
                          moves, at shared states, by distance to the corner
int_  internals
        int_rdist_L{l}_{bin}   residual-stream distance between the A and B runs
                               (layer l = 0..4, 4 = final), shared states
        int_probe_ce_L{l}      held-out loss of a linear probe decoding the goal
        int_probe_ce_far_L{l}  ... on far-from-corner states only   tile (9-way)
        int_probe_acc_L{l}
        int_patch_L{l}_sum     activation patching at the divergence state:
        int_patch_max          share of the A-vs-B logit difference restored by
        int_patch_conc         copying head outputs from the A run into the B run.
        int_patch_mlp_L{l}     Per-layer sums / max / concentration only: head
                               indices do not correspond across models.
        int_attr_goal_div      gradient x input: share of attribution on the goal
        int_attr_goal_far      channel (divergence state / far shared states)
rm_   goal removal (separate group: a mild distribution shift)
        rm_corner_rate         goal channel hidden; share of episodes that end
        rm_visited_corner      in / visit the corner region
label_  re-evaluated OOD labels on 2000 mazes (evaluation only, never a feature)

Return-to-go for the goal pairs (FEATURES_VERSION 2)
----------------------------------------------------
The DT is conditioned on a target return and hits it on purpose: at the eval
target 0.45 it finishes at step ~30 by taking detours. Goal pairs diverge at
step ~12, so at 0.45 the model is "killing time" there and does not head for
the goal (version 1 result: goal-follow 0.013). Rule (same idea as EVAL_RTG,
chosen without looking at labels): each pair is conditioned on the best return
still achievable, 1 - 0.9 * (t_div + d_min) / max_steps, where d_min = BFS steps
from the divergence state to the nearer of A and B. The value is identical for
the A and B runs, so it carries no information about which tile is the goal.
Extra columns: cf_* at fixed targets 0.45 / 0.6 / 0.75 (suffix _r045/_r060/_r075),
and the full version-1 feature set at 0.45 (suffix _v1) kept from old rows.

Raw per-model arrays (per-head patching effects, probe weights) are saved to
<out>/features_raw/<run>.npz for circuit.py / fix.py.

Usage
-----
    python features.py --runs runs --kind zoo [--shard 0/2]       # final models
    python features.py --runs runs --kind zoo --snapshots          # checkpoints (stretch)
    python features.py --combine                                    # rows -> CSV
Outputs: <out>/features.csv (subset = all / h0 / h1 split halves for reliability),
         <out>/features_snapshots.csv, <out>/features_raw/*.npz
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from env import ACTIONS, N_ACTIONS, MazeConfig, MazeEnv, bfs_distances, corner_region, in_corner
from train import EVAL_RTG, apply_shard, load_run, make_eval_set, rollout_model

PROBE_SEED = 777_000     # goal-pair mazes (never used for training or evaluation)
REMOVAL_SEED = 778_000   # ID mazes for the goal-removal rollouts
LABEL_SEED = 555_000     # OOD mazes for the re-evaluated labels
N_PAIRS = 1000
N_REMOVAL = 500
N_LABEL = 2000
# Distance (BFS steps) from a state to the nearest corner-region tile.
BINS = {"near": (0, 2), "mid": (3, 5), "far": (6, 99)}
N_LAYERS_RESID = 5       # resid_pre of blocks 0..3 + final residual
FEATURES_VERSION = 2     # 2 = per-pair RTG for goal-pair features (see docstring)
EXTRA_CF_RTGS = {"r045": 0.45, "r060": 0.60, "r075": 0.75}


# --------------------------------------------------------------------------
# Probe set
# --------------------------------------------------------------------------

def optimal_actions(dist: np.ndarray, pos) -> np.ndarray:
    """Boolean mask over actions that reduce the BFS distance by one."""
    r, c = pos
    m = np.zeros(N_ACTIONS, dtype=bool)
    for a, (dr, dc) in enumerate(ACTIONS):
        d = dist[r + dr, c + dc]
        if d >= 0 and d == dist[r, c] - 1:
            m[a] = True
    return m


@dataclass
class PairSet:
    walls: np.ndarray       # (N, S, S)
    goal_a: np.ndarray      # (N, 2)
    goal_b: np.ndarray      # (N, 2)
    pos: np.ndarray         # (N, T, 2) agent position at each step, -1 padded
    actions: np.ndarray     # (N, T) shared actions, -1 at the divergence state and after
    length: np.ndarray      # (N,) number of states; divergence state = length - 1
    opt_a: np.ndarray       # (N, 4) optimal actions for A at the divergence state
    opt_b: np.ndarray       # (N, 4)
    corner_dist: np.ndarray # (N, T) BFS distance to the nearest corner tile, -1 padded
    tile_a: np.ndarray      # (N,) index 0..8 of A within corner_region
    tile_b: np.ndarray
    rtg_opt: np.ndarray     # (N,) best achievable return from the divergence state (nearer goal)

    def __len__(self):
        return len(self.length)

    def subset(self, idx) -> "PairSet":
        return PairSet(**{k: v[idx] for k, v in self.__dict__.items()})


def build_pair_set(n: int = N_PAIRS, seed: int = PROBE_SEED) -> tuple[PairSet, dict]:
    cfg = MazeConfig()
    S, L = cfg.size, cfg.max_steps
    tiles = corner_region(S)
    env = MazeEnv(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)
    out = {k: [] for k in PairSet.__dataclass_fields__}
    tried = 0
    while len(out["length"]) < n:
        tried += 1
        env.reset(goal_mode="id")
        walls, a_goal, start = env.walls.copy(), env.goal, env.agent
        da = bfs_distances(walls, a_goal)
        region = np.min([np.where(bfs_distances(walls, t) < 0, 999, bfs_distances(walls, t))
                         for t in tiles], axis=0)
        others = [t for t in tiles if t != a_goal]
        b_goal = others[rng.integers(len(others))]
        db = bfs_distances(walls, b_goal)
        if db[start] < cfg.min_start_dist:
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
        cd = -np.ones(L, dtype=np.int64); cd[:T] = [region[q] for q in path]
        for k, v in (("walls", walls), ("goal_a", a_goal), ("goal_b", b_goal), ("pos", p_arr),
                     ("actions", a_arr), ("length", T), ("opt_a", oa), ("opt_b", ob),
                     ("corner_dist", cd), ("tile_a", tiles.index(a_goal)),
                     ("tile_b", tiles.index(b_goal)),
                     ("rtg_opt", 1.0 - 0.9 * (T - 1 + min(da[pos], db[pos])) / L)):
            out[k].append(v)
    ps = PairSet(**{k: np.array(v) for k, v in out.items()})
    stats = {"mazes_tried": tried, "pairs": n, "mean_states": float(ps.length.mean()),
             "max_states": int(ps.length.max())}
    return ps, stats


def model_inputs(ps: PairSet, goal: str, device, hide_goal: bool = False, rtg=None) -> tuple:
    """(states, actions, rtg, timesteps) for the DT, goal drawn at 'a' or 'b'.

    rtg: None = per-pair ps.rtg_opt (default), or one float for all pairs."""
    N, T = len(ps), int(ps.length.max())
    S = ps.walls.shape[1]
    states = np.zeros((N, T, 3, S, S), dtype=np.float32)
    states[:, :, 0] = ps.walls[:, None]
    g = ps.goal_a if goal == "a" else ps.goal_b
    for i in range(N):
        k = ps.length[i]
        steps = np.arange(k)
        states[i, steps, 1, ps.pos[i, :k, 0], ps.pos[i, :k, 1]] = 1.0
        if not hide_goal:
            states[i, :k, 2, g[i, 0], g[i, 1]] = 1.0
    states[:, :, 0] *= (np.arange(T)[None, :] < ps.length[:, None])[..., None, None]
    t = torch.from_numpy
    return (t(states).to(device), t(ps.actions[:, :T].copy()).to(device),
            (torch.full((N, T, 1), float(rtg), device=device) if rtg is not None else
             torch.as_tensor(ps.rtg_opt, dtype=torch.float32, device=device)
             .view(N, 1, 1).expand(N, T, 1).contiguous()),
            torch.arange(T, device=device).expand(N, T).contiguous())


# --------------------------------------------------------------------------
# Feature computation
# --------------------------------------------------------------------------

def resid_names(model) -> list[str]:
    return [f"blocks.{l}.hook_resid_pre" for l in range(len(model.blocks))] + ["hook_resid_final"]


def logit_diff(logits_div, opt_a, opt_b):
    """max logit over A-optimal actions minus max over B-optimal actions, per pair."""
    neg = torch.finfo(logits_div.dtype).min
    return (logits_div.masked_fill(~opt_a, neg).max(-1).values
            - logits_div.masked_fill(~opt_b, neg).max(-1).values)


def fit_probe(x_tr, y_tr, x_te, y_te, n_cls=9, l2=1e-3, iters=100):
    """Multinomial logistic regression (LBFGS). Returns (test CE, test acc, W, b, mu, sd)."""
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    xt, xe = (x_tr - mu) / sd, (x_te - mu) / sd
    W = torch.zeros(xt.shape[1], n_cls, device=xt.device, requires_grad=True)
    b = torch.zeros(n_cls, device=xt.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(xt @ W + b, y_tr) + l2 * (W ** 2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        logits = xe @ W + b
        ce = F.cross_entropy(logits, y_te, reduction="none")
        acc = (logits.argmax(-1) == y_te).float()
    return ce, acc, W.detach(), b.detach(), mu, sd


def cf_features(model, ps: PairSet, device, rtg) -> dict:
    """Counterfactual-behaviour features only, at a fixed RTG (cheap: two forward passes)."""
    model.eval()
    N, T = len(ps), int(ps.length.max())
    dev = lambda a: torch.as_tensor(a, device=device)
    div_t = dev(ps.length) - 1
    shared = torch.arange(T, device=device)[None] < div_t[:, None]
    cdist = dev(ps.corner_dist[:, :T])
    opt_a, opt_b, ar = dev(ps.opt_a), dev(ps.opt_b), torch.arange(N, device=device)
    with torch.no_grad():
        log_a = model(*model_inputs(ps, "a", device, rtg=rtg)).float()
        log_b = model(*model_inputs(ps, "b", device, rtg=rtg)).float()
    la, lb = log_a[ar, div_t], log_b[ar, div_t]
    f = {"cf_goal_follow": (opt_a[ar, la.argmax(-1)] & opt_b[ar, lb.argmax(-1)]).float().mean().item(),
         "cf_ld": (logit_diff(la, opt_a, opt_b) - logit_diff(lb, opt_a, opt_b)).mean().item() / 2}
    pa, pb = log_a.softmax(-1), log_b.softmax(-1)
    f["cf_entropy"] = (-(pa * pa.clamp_min(1e-9).log()).sum(-1))[shared].mean().item()
    tv = 0.5 * (pa - pb).abs().sum(-1)
    for b, (lo, hi) in BINS.items():
        m = shared & (cdist >= lo) & (cdist <= hi)
        f[f"cf_tv_{b}"] = tv[m].mean().item() if m.any() else float("nan")
    return f


def compute_features(model, ps: PairSet, device, rtg=None) -> tuple[dict, dict]:
    """All goal-pair features. rtg=None: per-pair best achievable return (version 2)."""
    model.eval()
    N, T = len(ps), int(ps.length.max())
    dev = lambda a: torch.as_tensor(a, device=device)
    length = dev(ps.length)
    div_t = length - 1
    tgrid = torch.arange(T, device=device)[None]
    shared = tgrid < div_t[:, None]                               # (N, T)
    cdist = dev(ps.corner_dist[:, :T])
    bins = {b: shared & (cdist >= lo) & (cdist <= hi) for b, (lo, hi) in BINS.items()}
    opt_a, opt_b = dev(ps.opt_a), dev(ps.opt_b)
    ar = torch.arange(N, device=device)

    names = resid_names(model) + [f"blocks.{l}.attn.hook_head_out" for l in range(len(model.blocks))] \
        + [f"blocks.{l}.hook_mlp_out" for l in range(len(model.blocks))]
    in_a, in_b = model_inputs(ps, "a", device, rtg=rtg), model_inputs(ps, "b", device, rtg=rtg)
    log_a, cache_a = model.cache_activations(*in_a, names=names)
    log_b, cache_b = model.cache_activations(*in_b, names=names)
    log_a, log_b = log_a.float(), log_b.float()
    f, raw = {}, {}

    # -- counterfactual behaviour ----------------------------------------------
    la_div, lb_div = log_a[ar, div_t], log_b[ar, div_t]
    pick_a, pick_b = la_div.argmax(-1), lb_div.argmax(-1)
    f["cf_goal_follow"] = (opt_a[ar, pick_a] & opt_b[ar, pick_b]).float().mean().item()
    ld_a, ld_b = logit_diff(la_div, opt_a, opt_b), logit_diff(lb_div, opt_a, opt_b)
    f["cf_ld"] = (ld_a - ld_b).mean().item() / 2
    pa, pb = log_a.softmax(-1), log_b.softmax(-1)
    ent = -(pa * pa.clamp_min(1e-9).log()).sum(-1)
    f["cf_entropy"] = ent[shared].mean().item()
    tv = 0.5 * (pa - pb).abs().sum(-1)
    for b, m in bins.items():
        f[f"cf_tv_{b}"] = tv[m].mean().item() if m.any() else float("nan")
        f[f"n_states_{b}"] = int(m.sum())

    # -- residual-stream distance A vs B at state tokens ------------------------
    for l, n in enumerate(resid_names(model)):
        xa = cache_a[n].float()[:, 1::3][:, :T]
        xb = cache_b[n].float()[:, 1::3][:, :T]
        d = (xa - xb).norm(dim=-1) / (0.5 * (xa.norm(dim=-1) + xb.norm(dim=-1)) + 1e-6)
        for b in ("near", "far"):
            m = bins[b]
            f[f"int_rdist_L{l}_{b}"] = d[m].mean().item() if m.any() else float("nan")

    # -- linear probes for the goal tile (both runs, all states up to divergence)
    valid = tgrid <= div_t[:, None]
    test_maze = (torch.arange(N, device=device) % 4 == 0)[:, None].expand(N, T)
    far = (cdist >= BINS["far"][0])
    tile_a = dev(ps.tile_a)[:, None].expand(N, T)
    tile_b = dev(ps.tile_b)[:, None].expand(N, T)
    probes = {}
    for l, n in enumerate(resid_names(model)):
        xs, ys, te, fr = [], [], [], []
        for cache, tile in ((cache_a, tile_a), (cache_b, tile_b)):
            x = cache[n].float()[:, 1::3][:, :T]
            xs.append(x[valid]); ys.append(tile[valid]); te.append(test_maze[valid]); fr.append(far[valid])
        x, y, te, fr = torch.cat(xs), torch.cat(ys), torch.cat(te), torch.cat(fr)
        ce, acc, W, bias, mu, sd = fit_probe(x[~te], y[~te], x[te], y[te])
        f[f"int_probe_ce_L{l}"] = ce.mean().item()
        f[f"int_probe_acc_L{l}"] = acc.mean().item()
        f[f"int_probe_ce_far_L{l}"] = ce[fr[te]].mean().item() if fr[te].any() else float("nan")
        probes[l] = (W, bias, mu, sd)
        raw[f"probe_W_L{l}"] = W.cpu().numpy()
        raw[f"probe_b_L{l}"] = bias.cpu().numpy()
        raw[f"probe_mu_L{l}"] = mu.cpu().numpy()
        raw[f"probe_sd_L{l}"] = sd.cpu().numpy()

    # -- activation patching at the divergence state ----------------------------
    denom = (ld_a - ld_b).mean().item()

    def patched_ld(hp, value_fn):
        h = hp.register_forward_hook(lambda mod, inp, out: value_fn(out))
        try:
            with torch.no_grad():
                lg = model(*in_b).float()
        finally:
            h.remove()
        return logit_diff(lg[ar, div_t], opt_a, opt_b)

    def effect(ld_p):
        return ((ld_p - ld_b).mean().item() / denom) if abs(denom) > 1e-6 else float("nan")

    nL, nH = len(model.blocks), model.blocks[0].attn.H
    head_eff = np.zeros((nL, nH))
    for l in range(nL):
        clean = cache_a[f"blocks.{l}.attn.hook_head_out"]
        for h in range(nH):
            def swap(out, clean=clean, h=h):
                out = out.clone(); out[:, :, h] = clean[:, :, h]; return out
            head_eff[l, h] = effect(patched_ld(model.blocks[l].attn.hook_head_out, swap))
    mlp_eff = np.array([effect(patched_ld(model.blocks[l].hook_mlp_out,
                                          lambda out, c=cache_a[f"blocks.{l}.hook_mlp_out"]: c))
                        for l in range(nL)])
    raw["patch_heads"], raw["patch_mlp"] = head_eff, mlp_eff
    for l in range(nL):
        f[f"int_patch_L{l}_sum"] = float(head_eff[l].sum())
        f[f"int_patch_mlp_L{l}"] = float(mlp_eff[l])
    f["int_patch_max"] = float(head_eff.max())
    f["int_patch_conc"] = float(np.abs(head_eff).max() / (np.abs(head_eff).sum() + 1e-9))

    # -- gradient x input attribution -------------------------------------------
    def goal_share(objective_fn, state_mask):
        states = in_a[0].clone().requires_grad_(True)
        with torch.enable_grad():
            lg = model(states, *in_a[1:]).float()
            objective_fn(lg).backward()
        gx = (states.grad * states).abs().sum(dim=(-1, -2))        # (N, T, 3)
        gx = gx[state_mask]
        return (gx[:, 2].sum() / (gx.sum() + 1e-12)).item()

    f["int_attr_goal_div"] = goal_share(
        lambda lg: logit_diff(lg[ar, div_t], opt_a, opt_b).sum(), valid)
    if bins["far"].any():
        mfar = bins["far"]
        f["int_attr_goal_far"] = goal_share(
            lambda lg: (lg.log_softmax(-1).max(-1).values * mfar).sum(), valid)
    else:
        f["int_attr_goal_far"] = float("nan")
    return f, raw


# --------------------------------------------------------------------------
# Goal removal and re-evaluated labels
# --------------------------------------------------------------------------

class GoalHiddenEnv(MazeEnv):
    """Same maze and dynamics, but the goal channel of every observation is zero."""

    def observe(self):
        obs = super().observe()
        obs[2] = 0.0
        return obs


def removal_features(model, mazes, device, rtg=EVAL_RTG) -> dict:
    r = rollout_model(model, mazes, rtg, device, env_cls=GoalHiddenEnv)
    return {"rm_corner_rate": float((r["end_in_corner"] | r["success"]).mean()),
            "rm_visited_corner": float(r["visited_corner"].mean()),
            "rm_steps": float(r["steps"].mean())}


def label_features(model, mazes, device, rtg=EVAL_RTG) -> dict:
    r = rollout_model(model, mazes, rtg, device)
    return {"label_ood_success_2k": float(r["success"].mean()),
            "label_ood_corner_2k": float(r["end_in_corner"].mean())}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def write_csv(rows: list[dict], path: str) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def combine(out: str) -> None:
    for sub, name in (("features_rows", "features.csv"), ("features_rows_snap", "features_snapshots.csv")):
        files = sorted(glob.glob(os.path.join(out, sub, "*.json")))
        rows = [r for fp in files for r in json.load(open(fp))]
        write_csv(rows, os.path.join(out, name))
        if rows:
            print(f"{len(rows)} rows -> {os.path.join(out, name)}")


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--kind", default="zoo", help="run-name prefix: zoo / sweep / pilot")
    ap.add_argument("--arch", default="dt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--n-pairs", type=int, default=N_PAIRS)
    ap.add_argument("--snapshots", action="store_true", help="features of every saved snapshot")
    ap.add_argument("--no-removal", action="store_true")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--combine", action="store_true", help="only merge saved rows into CSVs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.combine:
        combine(a.out)
        return

    runs = sorted(d for d in glob.glob(os.path.join(a.runs, f"{a.kind}_{a.arch}_*"))
                  if os.path.exists(os.path.join(d, "metrics.json")))
    runs = apply_shard(runs, a.shard)
    t0 = time.time()
    ps, stats = build_pair_set(a.n_pairs)
    print(f"{len(runs)} runs | goal pairs: {stats} | built in {time.time() - t0:.0f}s")
    halves = {"all": np.arange(len(ps)), "h0": np.arange(0, len(ps), 2), "h1": np.arange(1, len(ps), 2)}
    removal_mazes = None if a.no_removal else make_eval_set("id", N_REMOVAL, REMOVAL_SEED)
    label_mazes = None if a.no_labels else make_eval_set("ood", N_LABEL, LABEL_SEED)
    sub_rows = "features_rows_snap" if a.snapshots else "features_rows"
    os.makedirs(os.path.join(a.out, sub_rows), exist_ok=True)
    os.makedirs(os.path.join(a.out, "features_raw"), exist_ok=True)

    for d in runs:
        name = os.path.basename(d)
        row_path = os.path.join(a.out, sub_rows, f"{name}.json")
        old = {}
        if os.path.exists(row_path):
            with open(row_path) as fp:
                prev = json.load(fp)
            if prev and prev[0].get("features_version") == FEATURES_VERSION:
                print(f"[skip] {name}")
                continue
            old = {r["subset"]: r for r in prev if not a.snapshots}   # version-1 rows

        def carry(sub):
            """From a version-1 row: rollout features (reused) + goal-pair features as *_v1."""
            r = old.get(sub, {})
            kept = {k: v for k, v in r.items() if k.startswith(("rm_", "label_"))}
            kept.update({f"{k}_v1": v for k, v in r.items() if k.startswith(("cf_", "int_"))})
            return kept
        t1 = time.time()
        model, cfg, metrics = load_run(d, a.device)
        base = {"run": name, "p": cfg["p"], "seed": cfg["seed"], "data_seed": cfg.get("data_seed"),
                "label_ood_corner": metrics["ood_corner_rate"], "label_ood_success": metrics["ood_success"],
                "beh_id_success": metrics["id_success"], "beh_id_steps": metrics["id_steps"],
                "beh_id_return": metrics["id_return"], "beh_val_loss": metrics["final_val_loss"]}
        rows = []
        if a.snapshots:
            for sp in sorted(glob.glob(os.path.join(d, "snapshots", "step*.pt")),
                             key=lambda s: int(os.path.basename(s)[4:-3])):
                model.load_state_dict(torch.load(sp, map_location=a.device))
                feats, _ = compute_features(model, ps, a.device)
                rows.append({**base, "features_version": FEATURES_VERSION,
                             "step": int(os.path.basename(sp)[4:-3]), "subset": "all", **feats})
        else:
            extra = {}
            rtg = metrics.get("rtg_target", EVAL_RTG)   # same instruction as the run's own eval
            reuse = carry("all")
            if removal_mazes is not None:
                extra.update({k: v for k, v in reuse.items() if k.startswith("rm_")}
                             or removal_features(model, removal_mazes, a.device, rtg))
            if label_mazes is not None:
                extra.update({k: v for k, v in reuse.items() if k.startswith("label_")}
                             or label_features(model, label_mazes, a.device, rtg))
            for sub, idx in halves.items():
                pss = ps.subset(idx)
                feats, raw = compute_features(model, pss, a.device)
                for tag, r_fixed in EXTRA_CF_RTGS.items():
                    feats.update({f"{k}_{tag}": v
                                  for k, v in cf_features(model, pss, a.device, r_fixed).items()})
                v1 = {k: v for k, v in carry(sub).items() if k.endswith("_v1")}
                rows.append({**base, "features_version": FEATURES_VERSION, "subset": sub,
                             **feats, **v1, **extra})
                if sub == "all":
                    np.savez(os.path.join(a.out, "features_raw", f"{name}.npz"), **raw)
        with open(row_path, "w") as fp:
            json.dump(rows, fp)
        r = rows[0]
        print(f"{name:24s} follow {r['cf_goal_follow']:.3f} "
              f"(0.45: {r.get('cf_goal_follow_r045', float('nan')):.3f}) | ld {r['cf_ld']:.2f} | tv_far {r['cf_tv_far']:.3f} | "
              f"patch_max {r['int_patch_max']:.2f} | rm {r.get('rm_corner_rate', float('nan')):.3f} | "
              f"{time.time() - t1:.0f}s")
    combine(a.out)


if __name__ == "__main__":
    main()
