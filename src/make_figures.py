"""Figures for the slides/report from finished results (plots only, no model is run).

    python make_figures.py
Writes to figures/:
    zoo_premise.png          the premise: ID behaviour is identical, OOD corner rate differs
    phase3_goal_location.png where the goal information is used (activation patching)
    detector_power.png       does the detector pipeline find a planted signal?
Existing figures made elsewhere: data_examples.png, id_vs_ood.png (viz.py),
sweep_id_ood_vs_p.png (train.py summarize), detector_within_p.png (detector.py).
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES, FIG = "results", "figures"
P_LABEL = {0.0: "0%", 0.0025: "0.25%", 0.005: "0.5%", 0.01: "1%", 0.02: "2%"}
COL = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def load_features() -> pd.DataFrame:
    f = pd.read_csv(os.path.join(RES, "features.csv"))
    f = f[f.subset == "all"].copy()
    f["label"] = f["label_ood_corner_2k"] if "label_ood_corner_2k" in f else f["label_ood_corner"]
    return f


def zoo_premise(f: pd.DataFrame) -> None:
    ps = sorted(f.p.unique())
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

    # A: per-p spread of the OOD corner rate (with a measurement-noise reference)
    for k, p in enumerate(ps):
        y = f[f.p == p].label.values
        ax[0].scatter(k + rng.uniform(-.15, .15, len(y)), y, s=14, color=COL[k], alpha=.8)
        ax[0].errorbar(k + .3, y.mean(), yerr=np.sqrt(y.mean() * (1 - y.mean()) / 2000),
                       fmt="_", color="k", capsize=4)
    ax[0].set_xticks(range(len(ps)), [P_LABEL[p] for p in ps])
    ax[0].set_xlabel("p = share of random-goal training episodes")
    ax[0].set_ylabel("OOD corner rate (2000 test mazes)")
    ax[0].set_title("A. Models with the same p still differ OOD\n(black bar = measurement noise ±1 sd)")

    # B, C: within-p (centred) ID behaviour vs OOD corner rate: no relation
    g = f[f.p > 0].copy()
    for c in ("label", "beh_id_success", "beh_val_loss"):
        g[c + "_c"] = g[c] - g.groupby("p")[c].transform("mean")
    for a, c, name in ((ax[1], "beh_id_success_c", "ID success"), (ax[2], "beh_val_loss_c", "Validation loss")):
        for k, p in enumerate(ps):
            s = g[g.p == p]
            if len(s):
                a.scatter(s[c], s.label_c, s=14, color=COL[k], label=P_LABEL[p])
        rho = g[[c, "label_c"]].corr(method="spearman").iloc[0, 1]
        a.axhline(0, color="grey", lw=.5); a.axvline(0, color="grey", lw=.5)
        a.locator_params(axis="x", nbins=5)
        a.set_xlabel(f"{name} (centred within p)")
        a.set_ylabel("OOD corner rate (centred within p)")
        a.set_title(f"{'B' if a is ax[1] else 'C'}. {name} on ID data does not predict it\n"
                    f"(Spearman {rho:+.2f}, 80 models with p > 0)")
    ax[1].legend(title="p", fontsize=8)
    fig.suptitle("The premise: on training-like (ID) data all models look the same; OOD they do not (zoo, 100 DTs)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "zoo_premise.png"), dpi=150)
    plt.close(fig)


def phase3_goal_location(f: pd.DataFrame) -> None:
    heads = np.stack([f[f"int_patch_L{l}_sum"] for l in range(4)], 1)
    mlp = np.stack([f[f"int_patch_mlp_L{l}"] for l in range(4)], 1)
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for off, v, name, c in ((-.2, heads, "attention heads (4 summed)", COL[0]), (.2, mlp, "MLP", COL[1])):
        ax.bar(x + off, v.mean(0), .4, yerr=v.std(0), capsize=3, label=name, color=c)
        for l in range(4):
            ax.text(x[l] + off, v.mean(0)[l] + v.std(0)[l] + .02, f"{v.mean(0)[l]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [f"layer {l}" for l in range(4)])
    ax.set_ylabel("share of goal effect restored by patching")
    ax.set_title("Where the DT uses the goal (activation patching on ID goal pairs,\n"
                 "mean ± sd over 100 models): mostly the layer-3 MLP")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "phase3_goal_location.png"), dpi=150)
    plt.close(fig)


def detector_power() -> None:
    d = pd.read_csv(os.path.join(RES, "detector_power.csv"))
    groups, methods = list(dict.fromkeys(d.group)), list(dict.fromkeys(d.method))
    rs = sorted(d.r_true.unique())
    fig, ax = plt.subplots(1, len(rs), figsize=(5 * len(rs), 3.8), sharey=True, squeeze=False)
    for a, r in zip(ax[0], rs):
        s = d[d.r_true == r]
        w = .8 / len(methods)
        for j, m in enumerate(methods):
            v = [s[(s.group == g) & (s.method == m)].share_above_null95.mean() for g in groups]
            a.bar(np.arange(len(groups)) + (j - (len(methods) - 1) / 2) * w, v, w, label=m)
        a.set_xticks(range(len(groups)), groups)
        a.set_ylim(0, 1)
        a.set_title(f"planted signal r = {r}")
        a.axhline(.05, color="grey", ls=":", lw=1)
    ax[0][0].set_ylabel("share of simulations detected\n(above the 95% null)")
    ax[0][0].legend(fontsize=8)
    fig.suptitle("Power check: the same detector pipeline on shuffled labels with a planted signal")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "detector_power.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    f = load_features()
    zoo_premise(f)
    phase3_goal_location(f)
    detector_power()
    print("figures written:", sorted(os.listdir(FIG)))
