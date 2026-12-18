"""Stretch goal: when during training does the misgeneralization signal appear?

Input: results/friend_snapshots/features_snapshots.csv (100 zoo models x 11 checkpoints,
features.py --snapshots --no-removal --no-labels; labels = the FINAL model's OOD behaviour).
For each checkpoint and feature: within-p Spearman with the final OOD corner rate (mean over the
4 levels p > 0), with a permutation null (seed labels shuffled within each p, 1000 times).
Output: results/snapshot_summary.csv, figures/snapshot_signal.png
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
LABEL = "label_ood_corner"
N_PERM = 1000


def within_p(d, col, label=LABEL, rng=None):
    rs = []
    for _, g in d.groupby("p"):
        y = g[label].to_numpy()
        if rng is not None:
            y = rng.permutation(y)
        x = g[col].to_numpy()
        if np.nanstd(x) == 0:
            rs.append(0.0)
            continue
        rs.append(spearmanr(x, y, nan_policy="omit").statistic)
    return float(np.nanmean(rs))


def main():
    s = pd.read_csv(os.path.join(R, "friend_snapshots", "features_snapshots.csv"))
    s = s[s.p > 0]
    feats = [c for c in s.columns if c.startswith(("cf_", "int_")) and not c.startswith("n_")
             and s[c].notna().mean() > 0.9]
    rng = np.random.default_rng(0)
    rows = []
    for step, d in s.groupby("step"):
        for c in feats:
            r = within_p(d, c)
            null = np.array([within_p(d, c, rng=rng) for _ in range(N_PERM)]) if c in KEY else None
            rows.append({"step": step, "feature": c, "rho": r,
                         "p_perm": None if null is None else float((np.abs(null) >= abs(r)).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(R, "snapshot_summary.csv"), index=False)
    piv = out.pivot(index="step", columns="feature", values="rho")
    print("within-p Spearman with FINAL OOD corner rate (key features):")
    print(piv[KEY].round(2).to_string())
    print("\npermutation p (two-sided):")
    print(out[out.feature.isin(KEY)].pivot(index="step", columns="feature", values="p_perm").round(3).to_string())
    best = out.assign(a=out.rho.abs()).sort_values("a", ascending=False).groupby("step").head(1)
    print("\nstrongest feature per step (no multiple-comparison correction):")
    print(best[["step", "feature", "rho"]].round(2).to_string(index=False))
    # behaviour over training (does the model already follow goals early?)
    print("\nmean cf_goal_follow over training, by p:")
    print(s.pivot_table(index="step", columns="p", values="cf_goal_follow").round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c in KEY:
        ax.plot(piv.index, piv[c], marker="o", label=c)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("training step of the checkpoint")
    ax.set_ylabel("within-p Spearman with final OOD corner rate")
    ax.set_title("When does the misgeneralization signal appear? (80 models, p > 0)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "snapshot_signal.png"), dpi=150)
    print("figure ->", os.path.join(FIG, "snapshot_signal.png"))


KEY = ["cf_goal_follow", "cf_ld", "cf_entropy", "cf_tv_far", "int_patch_max"]

if __name__ == "__main__":
    main()
