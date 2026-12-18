"""Phase 4: learned circuits of each Decision Transformer, from ID data only.

A circuit is the smallest part of the network that still reproduces the full
model's behaviour. We find it with a learned mask (weights frozen):

    gate = sigmoid(logit)          one gate per attention head (4 x 4 = 16)
                                   and one per MLP neuron   (4 x 512 = 2048)
    loss = KL(full model || masked model)  +  lam * (mean head gate + mean neuron gate)

Heads are gated through the DT's own `head_mask` argument; neurons through a
forward hook on each block's GELU output (out * gate). After training, gates are
thresholded at 0.5 and the *binary* mask is evaluated on the other half of the
probe set (held-out faithfulness), so size and faithfulness belong together.

Why heads AND neurons (PLAN.md asked for heads): Phase 3 patching showed goal
information moves mostly through the layer-3 MLP (~0.89) and barely through heads
(<= 0.08 summed), so a head-only mask would likely miss the mechanism.

Two masks per model (both on ID goal-pair histories, per-pair RTG as in features.py):
    vis   goal visible  (A and B runs): the circuit that follows the goal
    hid   goal hidden   (goal channel blank): what the model does without a goal,
          i.e. the corner-seeking default. Components kept only in `hid` are the
          candidate "corner pathway" that fix.py ablates.
Each at three sparsity weights LAMS (the zoo weights live on Kaggle, so lambda
cannot be tuned locally; all three are stored).

Reliability: masks are trained on half h0 and evaluated on h1, and vice versa.
Rows subset=h0 / h1 hold each direction; subset=all is their mean.

Features (circ_<obj>_<lam>_...): heads / neur (kept fraction), neur_L{l} (kept
fraction per layer), l3share (share of kept neurons in layer 3), kl / agree
(held-out faithfulness of the binary mask), follow / ldret (vis only: goal-follow
and kept share of the A-vs-B logit difference under the mask). Plus overlap of the
vis and hid neuron sets (circ_<lam>_jacc, circ_<lam>_hidonly). No feature uses a
head or neuron index: those do not correspond across models.

Usage
    python circuit.py --runs runs --kind zoo [--shard 0/2] [--n-pairs 300 --steps 200] [--max-minutes 600]
    python circuit.py --combine
Outputs: <out>/circuit.csv, <out>/circuit_rows/<run>.json, <out>/circuit_raw/<run>.npz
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
import torch.nn.functional as F

from features import N_PAIRS, PairSet, build_pair_set, logit_diff, model_inputs
from train import apply_shard, load_run

CIRCUIT_VERSION = 1
LAMS = {"l1": 0.01, "l2": 0.03, "l3": 0.1}
STEPS = 300
LR = 0.05
INIT_LOGIT = 3.0          # sigmoid(3) = 0.95: start from (almost) the full model


@contextlib.contextmanager
def neuron_gates(model, gates):
    """gates: (n_layers, d_mlp) tensor or None. Multiplies each block's GELU output."""
    handles = []
    if gates is not None:
        for l, blk in enumerate(model.blocks):
            handles.append(blk.mlp[1].register_forward_hook(
                lambda m, i, out, g=gates[l]: out * g))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def masked_logits(model, inputs, head_gates, neur_gates):
    with neuron_gates(model, neur_gates):
        return model(*inputs, head_mask=head_gates)


def build_batch(ps: PairSet, obj: str, device):
    """Inputs and the valid-state mask for one objective. vis = A runs then B runs."""
    T = int(ps.length.max())
    valid = torch.as_tensor(np.arange(T)[None] < ps.length[:, None], device=device)
    if obj == "hid":
        return model_inputs(ps, "a", device, hide_goal=True), valid
    ia, ib = model_inputs(ps, "a", device), model_inputs(ps, "b", device)
    return tuple(torch.cat([x, y]) for x, y in zip(ia, ib)), torch.cat([valid, valid])


def kl_valid(logp_full, logits_mask, valid):
    """Mean over valid states of KL(full || masked)."""
    kl = (logp_full.exp() * (logp_full - logits_mask.log_softmax(-1))).sum(-1)
    return kl[valid].mean()


def train_mask(model, inputs, valid, lam, steps=STEPS, seed=0):
    L, H = len(model.blocks), model.blocks[0].attn.H
    d_mlp = model.blocks[0].mlp[0].out_features
    dev = valid.device
    torch.manual_seed(seed)
    lh = torch.full((L, H), INIT_LOGIT, device=dev, requires_grad=True)
    ln = torch.full((L, d_mlp), INIT_LOGIT, device=dev, requires_grad=True)
    opt = torch.optim.Adam([lh, ln], lr=LR)
    with torch.no_grad():
        logp_full = model(*inputs).float().log_softmax(-1)
    for _ in range(steps):
        gh, gn = lh.sigmoid(), ln.sigmoid()
        loss = kl_valid(logp_full, masked_logits(model, inputs, gh, gn).float(), valid) \
            + lam * (gh.mean() + gn.mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lh.detach().sigmoid(), ln.detach().sigmoid()


@torch.no_grad()
def evaluate(model, ps: PairSet, obj: str, gh, gn, device) -> dict:
    """Held-out faithfulness of a binary mask (gates thresholded at 0.5)."""
    bh, bn = (gh > 0.5).float(), (gn > 0.5).float()
    inputs, valid = build_batch(ps, obj, device)
    full = model(*inputs).float()
    masked = masked_logits(model, inputs, bh, bn).float()
    f = {"kl": kl_valid(full.log_softmax(-1), masked, valid).item(),
         "agree": (full.argmax(-1) == masked.argmax(-1))[valid].float().mean().item()}
    if obj == "vis":
        N = len(ps)
        ar = torch.arange(N, device=device)
        div = torch.as_tensor(ps.length - 1, device=device)
        oa, ob = torch.as_tensor(ps.opt_a, device=device), torch.as_tensor(ps.opt_b, device=device)

        def follow_ld(lg):
            la, lb = lg[:N][ar, div], lg[N:][ar, div]
            fol = (oa[ar, la.argmax(-1)] & ob[ar, lb.argmax(-1)]).float().mean().item()
            ld = ((logit_diff(la, oa, ob) - logit_diff(lb, oa, ob)) / 2).mean().item()
            return fol, ld
        fol_m, ld_m = follow_ld(masked)
        _, ld_f = follow_ld(full)
        f.update({"follow": fol_m, "ldret": ld_m / ld_f if abs(ld_f) > 1e-6 else float("nan")})
    return f


def size_features(gh, gn) -> dict:
    bh, bn = gh > 0.5, gn > 0.5
    f = {"heads": bh.float().mean().item(), "neur": bn.float().mean().item()}
    for l in range(bn.shape[0]):
        f[f"neur_L{l}"] = bn[l].float().mean().item()
    f["l3share"] = (bn[3].sum() / bn.sum().clamp_min(1)).item() if bn.shape[0] > 3 else float("nan")
    return f


def circuit_features(model, ps: PairSet, device, steps=STEPS) -> tuple[list[dict], dict]:
    """Rows for h0 (train h0, eval h1), h1 (train h1, eval h0), all (mean), + raw gates."""
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    halves = {"h0": np.arange(0, len(ps), 2), "h1": np.arange(1, len(ps), 2)}
    other = {"h0": "h1", "h1": "h0"}
    rows, raw = {}, {}
    for h, idx in halves.items():
        tr, te = ps.subset(idx), ps.subset(halves[other[h]])
        f, bins = {}, {}
        for obj in ("vis", "hid"):
            inputs, valid = build_batch(tr, obj, device)
            for lt, lam in LAMS.items():
                gh, gn = train_mask(model, inputs, valid, lam, steps)
                raw[f"{h}_{obj}_{lt}_heads"] = gh.cpu().numpy()
                raw[f"{h}_{obj}_{lt}_neur"] = gn.cpu().numpy()
                bins[(obj, lt)] = (gn > 0.5)
                for k, v in {**size_features(gh, gn), **evaluate(model, te, obj, gh, gn, device)}.items():
                    f[f"circ_{obj}_{lt}_{k}"] = v
        for lt in LAMS:
            v, hd = bins[("vis", lt)], bins[("hid", lt)]
            f[f"circ_{lt}_jacc"] = ((v & hd).sum() / (v | hd).sum().clamp_min(1)).item()
            f[f"circ_{lt}_hidonly"] = ((hd & ~v).sum() / hd.sum().clamp_min(1)).item()
        rows[h] = f
    rows["all"] = {k: float(np.nanmean([rows["h0"][k], rows["h1"][k]])) for k in rows["h0"]}
    return [{"subset": s, **rows[s]} for s in ("all", "h0", "h1")], raw


def benchmark(model, ps: PairSet, device, steps=STEPS, n=5) -> float:
    """Estimated seconds per model: time n mask-training steps per objective, scale up."""
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    tr = ps.subset(np.arange(0, len(ps), 2))
    per_step = 0.0
    for obj in ("vis", "hid"):
        inputs, valid = build_batch(tr, obj, device)
        train_mask(model, inputs, valid, 0.03, 2)              # warm-up
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t = time.time()
        train_mask(model, inputs, valid, 0.03, n)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        per_step += (time.time() - t) / n
    return 2 * len(LAMS) * steps * per_step * 1.05           # 2 halves x 3 lambdas, +5% for evaluation


def write_csv(rows: list[dict], path: str) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def combine(out: str) -> None:
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "circuit_rows", "*.json"))):
        with open(p) as fp:
            rows += json.load(fp)
    if rows:
        write_csv(rows, os.path.join(out, "circuit.csv"))
        print(f"{len(rows)} rows -> {os.path.join(out, 'circuit.csv')}")
        # split-half reliability of each feature (Spearman across models, h0 vs h1)
        import pandas as pd
        d = pd.DataFrame(rows)
        h0 = d[d.subset == "h0"].set_index("run")
        h1 = d[d.subset == "h1"].set_index("run").reindex(h0.index)
        rel = {c: h0[c].rank().corr(h1[c].rank()) for c in h0.columns
               if c.startswith("circ_") and h0[c].std() > 1e-12}
        pd.Series(rel, name="split_half_spearman").to_csv(os.path.join(out, "circuit_reliability.csv"))
        print("split-half reliability (median over features):", round(float(np.nanmedian(list(rel.values()))), 3))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--kind", default="zoo")
    ap.add_argument("--arch", default="dt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--n-pairs", type=int, default=N_PAIRS)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--benchmark", action="store_true", help="time both configs on the first run, then exit")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop starting new models after this many minutes (clean exit, resumable)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.combine:
        combine(a.out)
        return
    runs = sorted(d for d in glob.glob(os.path.join(a.runs, f"{a.kind}_{a.arch}_*"))
                  if os.path.exists(os.path.join(d, "metrics.json")))
    if a.benchmark:
        model, _, _ = load_run(runs[0], a.device)
        for n_pairs, steps in ((N_PAIRS, STEPS), (300, 200)):
            sec = benchmark(model, build_pair_set(n_pairs)[0], a.device, steps)
            print(f"BENCH n_pairs={n_pairs} steps={steps}: {sec / 60:.1f} min/model, "
                  f"{sec * len(runs) / 3600:.1f} h for {len(runs)} models on one GPU")
        return
    runs = apply_shard(runs, a.shard)
    t0 = time.time()
    ps, stats = build_pair_set(a.n_pairs)
    print(f"{len(runs)} runs | goal pairs: {stats} | built in {time.time() - t0:.0f}s")
    for sub in ("circuit_rows", "circuit_raw"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    done_times = []
    for i, d in enumerate(runs):
        name = os.path.basename(d)
        row_path = os.path.join(a.out, "circuit_rows", f"{name}.json")
        if os.path.exists(row_path):
            with open(row_path) as fp:
                prev = json.load(fp)
            if prev and prev[0].get("circuit_version") == CIRCUIT_VERSION                     and prev[0].get("n_pairs", N_PAIRS) == a.n_pairs and prev[0].get("steps", STEPS) == a.steps:
                print(f"[skip] {name}")
                continue
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            print(f"[time limit] stopping before {name} ({i}/{len(runs)}); re-run to resume")
            break
        t1 = time.time()
        model, cfg, metrics = load_run(d, a.device)
        rows, raw = circuit_features(model, ps, a.device, a.steps)
        base = {"run": name, "p": cfg["p"], "seed": cfg["seed"], "circuit_version": CIRCUIT_VERSION,
                "n_pairs": a.n_pairs, "steps": a.steps}
        rows = [{**base, **r} for r in rows]
        np.savez(os.path.join(a.out, "circuit_raw", f"{name}.npz"), **raw)
        with open(row_path, "w") as fp:
            json.dump(rows, fp)
        r = rows[0]
        print(f"{name:24s} " + " | ".join(
            f"{lt}: vis h{r[f'circ_vis_{lt}_heads']:.2f} n{r[f'circ_vis_{lt}_neur']:.3f} "
            f"kl{r[f'circ_vis_{lt}_kl']:.3f} fol{r[f'circ_vis_{lt}_follow']:.2f} "
            f"hid n{r[f'circ_hid_{lt}_neur']:.3f}" for lt in LAMS) + f" | {time.time() - t1:.0f}s")
        done_times.append(time.time() - t1)
        left = len(runs) - i - 1
        print(f"  progress {i + 1}/{len(runs)} | ETA {left * np.mean(done_times) / 60:.0f} min", flush=True)
    combine(a.out)


if __name__ == "__main__":
    main()
