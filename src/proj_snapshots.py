"""When during training is far-goal information removed from the input layer?

proj read-out (proj_analysis.encoder_features: conv + proj only, synthetic probe grids, no
transformer, no rollouts, no training) on every saved checkpoint of the 100 zoo models
(steps 0, 1000, ..., 10000), read from ms_snapshots_package.zip in memory (no unzip).

Pre-registered test (stated before looking): at step 2000, within-p Spearman (p > 0, mean over
the 4 levels) of read_far, read_seen and pos_far with the FINAL OOD success, permutation with
seeds shuffled jointly across p. The other steps are reported as description only.

Usage: python proj_snapshots.py --zip friend_snapshots/ms_snapshots_package.zip
Output: results/proj_snapshots.csv, results/proj_snapshots_summary.md, figures/proj_snapshots.png
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from models import StateEncoder
from proj_analysis import N_PERM, cell_sets, encoder_features, make_probe_states, within_p

HERE = os.path.dirname(os.path.abspath(__file__))
PRE_STEP = 2000
FEATS = ["read_far", "read_seen", "pos_far", "pos_seen", "read_far5", "pos_far5"]


class Enc(torch.nn.Module):
    """Just the input encoder, so encoder_features(model.embed_state ...) works."""
    def __init__(self, d_model):
        super().__init__()
        self.embed_state = StateEncoder(d_model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    a = ap.parse_args()
    size = 11
    seen, far = cell_sets(size)
    probes = make_probe_states(size)
    z = zipfile.ZipFile(a.zip)
    names = z.namelist()
    runs = sorted({n.split("/")[1] for n in names if n.startswith("runs/zoo_dt_")})
    rows, t0 = [], time.time()
    for i, r in enumerate(runs):
        cfg = json.loads(z.read(f"runs/{r}/config.json"))
        d_model = cfg.get("model_kwargs", {}).get("d_model", 128)
        snaps = sorted((int(re.search(r"step(\d+)\.pt", n).group(1)), n) for n in names
                       if n.startswith(f"runs/{r}/snapshots/step"))
        for step, n in snaps:
            sd = torch.load(io.BytesIO(z.read(n)), map_location="cpu")
            enc = Enc(d_model)
            enc.embed_state.load_state_dict({k[len("embed_state."):]: v for k, v in sd.items()
                                             if k.startswith("embed_state.")})
            rows.append({"run": r, "p": cfg["p"], "seed": cfg["seed"], "step": step,
                         **encoder_features(enc.eval(), probes, seen, far)})
        if i % 10 == 9:
            print(f"{i + 1}/{len(runs)} models | {time.time() - t0:.0f}s", flush=True)
    f = pd.DataFrame(rows)
    lab = pd.read_csv(os.path.join(HERE, "results", "features.csv"))
    lab = lab[lab.subset == "all"][["run", "label_ood_corner", "label_ood_success"]]
    f = f.merge(lab, on="run")
    f.to_csv(os.path.join(HERE, "results", "proj_snapshots.csv"), index=False)

    # consistency with the final-model analysis
    fin = pd.read_csv(os.path.join(HERE, "results", "proj_features.csv"))
    m = f[f.step == f.step.max()].merge(fin, on="run", suffixes=("", "_final"))
    cons = {c: float(np.abs(m[c] - m[c + "_final"]).max()) for c in ("read_far", "pos_far")}

    out = [f"# proj read-out over training ({f.run.nunique()} models x {f.step.nunique()} checkpoints)\n",
           f"Step {f.step.max()} vs final-model analysis, max abs difference: {cons}\n"]
    for c in ("pos_far", "read_far", "read_seen", "pos_seen"):
        out += [f"## Mean {c} by step (rows) and p (columns)\n",
                f.pivot_table(index="step", columns="p", values=c).round(3).to_markdown(), ""]
    pos = f[f.p > 0]
    rng = np.random.default_rng(0)
    seeds = np.sort(pos.seed.unique())
    pre = []
    g = pos[pos.step == PRE_STEP]
    for c in ("read_far", "read_seen", "pos_far"):
        r = within_p(g, c, "label_ood_success")
        null = np.array([within_p(g, c, "label_ood_success", dict(zip(seeds, rng.permutation(seeds))))
                         for _ in range(N_PERM)])
        pre.append({"feature": c, "step": PRE_STEP, "within_p_rho": r,
                    "p_perm_joint": float((np.abs(null) >= abs(r)).mean()),
                    **{f"rho_p{p:g}": v for p, v in within_p(g, c, "label_ood_success", per_p=True).items()}})
    out += [f"## Pre-registered: step {PRE_STEP}, within p, Spearman with FINAL OOD success "
            f"(3 tests, Bonferroni .05 -> .017)\n", pd.DataFrame(pre).round(3).to_markdown(index=False), ""]
    desc = pd.DataFrame([{"step": s, **{c: within_p(pos[pos.step == s], c, "label_ood_success") for c in FEATS}}
                         for s in sorted(pos.step.unique())])
    out += ["## Description only: within-p Spearman with FINAL OOD success at every step\n",
            desc.round(3).to_markdown(index=False), ""]
    text = "\n".join(out)
    open(os.path.join(HERE, "results", "proj_snapshots_summary.md"), "w", encoding="utf-8").write(text)
    print(text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for c, axi in (("pos_far", ax[0]), ("read_far", ax[1])):
        piv = f.pivot_table(index="step", columns="p", values=c)
        for p in piv.columns:
            axi.plot(piv.index, piv[p], marker="o", ms=3, label=f"p={p:g}")
        axi.set_xlabel("training step")
        axi.set_ylabel(c)
    ax[0].set_title("far-goal position info in the input layer")
    ax[1].set_title("far-goal signal strength in the input layer")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "proj_snapshots.png"), dpi=150)


if __name__ == "__main__":
    main()
