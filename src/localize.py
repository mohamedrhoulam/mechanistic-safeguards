"""Round 2, forward passes only (no training): WHERE can the corner bias be steered, and is the
goal pathway under-weighted? For every model with p > 0.

Directions (same far/corner goal pairs as option A, fix.build_far_pairs, ID histories):
    d_l = mean(resid | goal outside corner) - mean(resid | goal in corner), state tokens,
          at the input of block l (l = 0..3) and after block 3 ("post").
Conditions, each scored on N_EVAL ID + N_EVAL OOD mazes (fix.make_eval_set: the Phase 6 mazes):
    baseline
    anchor_v11_a1          x += d_3 at block 3 input (= v11 steer_goal_a1.0)
    layer{l}_r{rel}        x += rel * |resid_l| * unit(d_l)      (rel in REL; size set relative
    rand_layer{l}_r{rel}_k   random unit direction, same size     to the residual stream norm,
                                                                    so models/layers compare)
    headsteer_top{k}       the k heads whose own far-minus-corner output difference D_h lies most
                           along the next residual direction: out_h += D_h (state tokens)
    headsteer_rand{k}      k other random heads, out_h += their own D_h rescaled to the matched
                           top head's |D_h|
    headablate_top{k}      remove the corner-direction component (unit d of the next residual
                           point) from the k heads with the largest |projection| (k = 1, 2, 3)
    headablate_rand{k}     same for k random other heads
    amp_goal_top2_x{f}     scale the 2 heads that carry most goal information by f. Goal
                           information G_h = mean |out_h(goal shown) - out_h(goal hidden)| on ID
                           goal pairs (corner goals only: shortcut-agnostic)
    amp_rand2_x{f}         2 random other heads, same factor
Also saved per model: |d_l| / |resid_l| per point, D_h projections and G_h for all 16 heads.

Usage  python localize.py --runs runs [--shard 0/2] [--max-minutes 600]
       python localize.py --combine --out <out>
Output <out>/loc_rows/<run>.json, <out>/localize.csv
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import sys
import time

import numpy as np
import torch

from features import model_inputs
from fix import build_far_pairs, rollout_fast
from train import EVAL_RTG, apply_shard, load_run, make_eval_set

LOC_VERSION = 1
LOC_SEED = 5151
REL = (0.1, 0.2, 0.5)
N_RAND = 2
AMP = (1.5, 2.0)
N_EVAL = 300
N_PAIRS = 1000


@contextlib.contextmanager
def hooks(model, resid=None, head_add=None, head_scale=None, head_proj=None):
    """resid: (layer, vec) added at block input, state tokens. head_add: {(l, h): vec} added to
    that head's output at state tokens. head_scale: {(l, h): factor} on all tokens.
    head_proj: {(l, h): unit vector u}: remove the component along u from that head's output at
    state tokens (out <- out - (out . u) u)."""
    dev = next(model.parameters()).device
    hs = []
    if resid is not None:
        l, v = resid
        v = torch.as_tensor(v, dtype=torch.float32, device=dev)

        def f(m, i, out, v=v):
            out = out.clone()
            out[:, 1::3] += v
            return out
        hs.append(model.blocks[l].hook_resid_pre.register_forward_hook(f))
    per_layer = {}
    for (l, h), v in (head_add or {}).items():
        per_layer.setdefault(l, {})[h] = ("add", torch.as_tensor(v, dtype=torch.float32, device=dev))
    for (l, h), s in (head_scale or {}).items():
        per_layer.setdefault(l, {})[h] = ("scale", float(s))
    for (l, h), u in (head_proj or {}).items():
        per_layer.setdefault(l, {})[h] = ("proj", torch.as_tensor(u, dtype=torch.float32, device=dev))
    for l, ops in per_layer.items():
        def g(m, i, out, ops=ops):
            out = out.clone()
            for h, (kind, x) in ops.items():
                if kind == "add":
                    out[:, 1::3, h] += x
                elif kind == "proj":
                    o = out[:, 1::3, h]
                    out[:, 1::3, h] = o - (o @ x)[..., None] * x
                else:
                    out[:, :, h] *= x
            return out
        hs.append(model.blocks[l].attn.hook_head_out.register_forward_hook(g))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@torch.no_grad()
def measure(model, ps, device):
    """Directions per point, residual norms, per-head D_h (far - corner) and G_h (shown - hidden)."""
    nL = len(model.blocks)
    T = int(ps.length.max())
    valid = torch.as_tensor(np.arange(T)[None] < ps.length[:, None], device=device)
    names = [f"blocks.{l}.hook_resid_pre" for l in range(nL)] + \
            [f"blocks.{l}.attn.hook_head_out" for l in range(nL)] + \
            [f"blocks.{nL - 1}.hook_attn_out", f"blocks.{nL - 1}.hook_mlp_out"]
    c = {}
    for key, g, kw in (("a", "a", {}), ("b", "b", {}), ("hid", "a", dict(hide_goal=True))):
        _, cache = model.cache_activations(*model_inputs(ps, g, device, **kw), names=names)
        c[key] = {n: v[:, 1::3][valid] for n, v in cache.items()}          # (n_states, ...)
    pts = {}
    for key in ("a", "b"):
        last = c[key][f"blocks.{nL - 1}.hook_resid_pre"] + c[key][f"blocks.{nL - 1}.hook_attn_out"] + \
            c[key][f"blocks.{nL - 1}.hook_mlp_out"]
        pts[key] = [c[key][f"blocks.{l}.hook_resid_pre"] for l in range(nL)] + [last]
    d = [(pts["b"][i].mean(0) - pts["a"][i].mean(0)) for i in range(nL + 1)]
    rnorm = [float(pts["a"][i].norm(dim=-1).mean()) for i in range(nL + 1)]
    H = model.blocks[0].attn.H
    D_h, proj, G = {}, np.zeros((nL, H)), np.zeros((nL, H))
    for l in range(nL):
        ho_a, ho_b = c["a"][f"blocks.{l}.attn.hook_head_out"], c["b"][f"blocks.{l}.attn.hook_head_out"]
        ho_hid = c["hid"][f"blocks.{l}.attn.hook_head_out"]
        u = d[l + 1] / d[l + 1].norm()
        for h in range(H):
            D_h[(l, h)] = (ho_b[:, h].mean(0) - ho_a[:, h].mean(0))
            proj[l, h] = float(D_h[(l, h)] @ u)
            G[l, h] = float((ho_a[:, h] - ho_hid[:, h]).norm(dim=-1).mean())
    return [x.cpu().numpy() for x in d], rnorm, {k: v.cpu().numpy() for k, v in D_h.items()}, proj, G


def conditions(d, rnorm, D_h, proj, G, rng):
    nL, H = proj.shape
    yield "baseline", "baseline", {}, {}
    # anchor: the exact v11 intervention (+1.0 * d_3, unscaled, input of block 3). Should roughly
    # reproduce steer_goal_a1.0 in fix2.csv (same direction definition, fewer eval mazes).
    yield "anchor_v11_a1", "anchor", dict(resid=(nL - 1, d[nL - 1])), {"layer": nL - 1}
    for l in range(nL):
        u = d[l] / np.linalg.norm(d[l])
        for rel in REL:
            size = rel * rnorm[l]
            yield f"layer{l}_r{rel}", "layer", dict(resid=(l, size * u)), {"layer": l, "rel": rel}
            for k in range(N_RAND):
                r = rng.standard_normal(u.shape)
                yield (f"rand_layer{l}_r{rel}_{k}", "rand_layer", dict(resid=(l, size * r / np.linalg.norm(r))),
                       {"layer": l, "rel": rel})
    order = [divmod(int(i), H) for i in np.argsort(-proj.ravel())]           # most along d first
    for k in (1, 2):
        top = order[:k]
        yield f"headsteer_top{k}", "headsteer", dict(head_add={lh: D_h[lh] for lh in top}), \
            {"heads": str(top)}
        others = [lh for lh in order[k:]]
        pick = [others[i] for i in rng.choice(len(others), k, replace=False)]
        add = {lh: D_h[lh] / max(np.linalg.norm(D_h[lh]), 1e-8) * np.linalg.norm(D_h[t])
               for lh, t in zip(pick, top)}
        yield f"headsteer_rand{k}", "rand_headsteer", dict(head_add=add), {"heads": str(pick)}
    # ablation: remove the corner-direction component from the heads that write most along it
    # (|projection|), vs the same number of random other heads
    unit = {l: d[l + 1] / np.linalg.norm(d[l + 1]) for l in range(nL)}
    aorder = [divmod(int(i), H) for i in np.argsort(-np.abs(proj).ravel())]
    for k in (1, 2, 3):
        top = aorder[:k]
        yield f"headablate_top{k}", "headablate", dict(head_proj={lh: unit[lh[0]] for lh in top}),             {"heads": str(top)}
        others = aorder[k:]
        pick = [others[i] for i in rng.choice(len(others), k, replace=False)]
        yield f"headablate_rand{k}", "rand_headablate", dict(head_proj={lh: unit[lh[0]] for lh in pick}),             {"heads": str(pick)}
    gorder = [divmod(int(i), H) for i in np.argsort(-G.ravel())]
    top2 = gorder[:2]
    rest = gorder[2:]
    pick = [rest[i] for i in rng.choice(len(rest), 2, replace=False)]
    for f in AMP:
        yield f"amp_goal_top2_x{f}", "amp_goal", dict(head_scale={lh: f for lh in top2}), \
            {"heads": str(top2), "factor": f}
        yield f"amp_rand2_x{f}", "rand_amp", dict(head_scale={lh: f for lh in pick}), \
            {"heads": str(pick), "factor": f}


def score(model, id_mazes, ood_mazes, rtg, device, **kw):
    with hooks(model, **kw):
        r_id = rollout_fast(model, id_mazes, rtg, device)
        r_ood = rollout_fast(model, ood_mazes, rtg, device)
    return {"id_success": float(r_id["success"].mean()), "ood_success": float(r_ood["success"].mean()),
            "ood_corner": float(r_ood["end_in_corner"].mean())}


def run(a, runs):
    ps = build_far_pairs(N_PAIRS)
    id_mazes, ood_mazes = make_eval_set("id", a.n_eval), make_eval_set("ood", a.n_eval)
    os.makedirs(os.path.join(a.out, "loc_rows"), exist_ok=True)
    print(f"[localize] {len(runs)} runs | {len(ps)} pairs | {a.n_eval}+{a.n_eval} mazes per condition", flush=True)
    t0, times = time.time(), []
    for i, d in enumerate(runs):
        name = os.path.basename(d)
        path = os.path.join(a.out, "loc_rows", f"{name}.json")
        if os.path.exists(path) and json.load(open(path))[0].get("loc_version") == LOC_VERSION:
            print(f"[skip] {name}")
            continue
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            print(f"[time limit] stopping before {name}; re-run to resume")
            break
        t1 = time.time()
        model, cfg, metrics = load_run(d, a.device)
        rtg = (metrics or {}).get("rtg_target", EVAL_RTG)
        dirs, rnorm, D_h, proj, G = measure(model, ps, a.device)
        info = {"dnorm_rel": [float(np.linalg.norm(x) / r) for x, r in zip(dirs, rnorm)],
                "resid_norm": rnorm, "head_proj": proj.tolist(), "head_goal": G.tolist()}
        rng = np.random.default_rng(LOC_SEED + cfg["seed"])
        rows, base = [], None
        for cond, fam, kw, extra in conditions(dirs, rnorm, D_h, proj, G, rng):
            s = score(model, id_mazes, ood_mazes, rtg, a.device, **kw)
            base = base or s
            rows.append({"run": name, "p": cfg["p"], "seed": cfg["seed"], "loc_version": LOC_VERSION,
                         "condition": cond, "family": fam, **extra, **s,
                         **{f"d_{k}": s[k] - base[k] for k in s}, **(info if cond == "baseline" else {})})
        json.dump(rows, open(path, "w"))
        times.append(time.time() - t1)
        by = {r["condition"]: r for r in rows}
        print(f"{name:24s} base ood {base['ood_success']:.3f} corner {base['ood_corner']:.3f} | "
              + " ".join(f"L{l}: {by[f'layer{l}_r0.2']['d_ood_success']:+.3f}" for l in range(4))
              + f" | top2 {by['headsteer_top2']['d_ood_success']:+.3f} amp2x {by['amp_goal_top2_x2.0']['d_ood_success']:+.3f}"
              + f" | {times[-1]:.0f}s | ETA {(len(runs) - i - 1) * np.mean(times) / 60:.0f} min", flush=True)
    combine(a.out)


def combine(out):
    import pandas as pd
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "loc_rows", "*.json"))):
        rows += json.load(open(p))
    if not rows:
        print("no rows yet")
        return
    d = pd.DataFrame(rows)
    flat = d.drop(columns=[c for c in ("dnorm_rel", "resid_norm", "head_proj", "head_goal") if c in d])
    flat.to_csv(os.path.join(out, "localize.csv"), index=False)
    print(f"{len(d)} rows ({d.run.nunique()} models) -> {os.path.join(out, 'localize.csv')}")
    print(flat.groupby(["family", "condition"])[["d_ood_success", "d_ood_corner", "d_id_success"]].mean()
          .round(3).to_string())


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="loc_out")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--n-eval", type=int, default=N_EVAL)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="process models in reverse order")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.combine:
        combine(a.out)
        return
    runs = []
    for m in sorted(glob.glob(os.path.join(a.runs, "**", "zoo_dt_*", "model.pt"), recursive=True)):
        d = os.path.dirname(m)
        if json.load(open(os.path.join(d, "config.json")))["p"] > 0:
            runs.append(d)
    if a.reverse:
        runs = runs[::-1]
    run(a, apply_shard(runs, a.shard))


if __name__ == "__main__":
    main()
