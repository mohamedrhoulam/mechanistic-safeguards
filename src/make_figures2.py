"""Figures for the slides and report, part 2 (plots only, from files in results/; no model runs).

python make_figures2.py            -> figures/*.png (see FIGS at the bottom)

Style: one blue for "our intervention", gray for random controls, a light-to-dark blue
ramp for the p levels (magnitude), orange only for the corner/shortcut. No dual axes.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R, F = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(F, exist_ok=True)

BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a96", "#0b0b0b", "#52514e"
VIOLET = "#6250d6"
P_LEVELS = [0.0, 0.0025, 0.005, 0.01, 0.02]
P_COLORS = dict(zip(P_LEVELS, ["#b9d3f2", "#86b2e6", "#4f8fdb", "#2a6fc4", "#174a8a"]))
P_NAME = {0.0: "0 %", 0.0025: "0.25 %", 0.005: "0.5 %", 0.01: "1 %", 0.02: "2 %"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ae",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": .6,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, name):
    fig.savefig(os.path.join(F, name))
    plt.close(fig)
    print("->", name)


def zero(ax):
    ax.axhline(0, color="#7d7c77", lw=.8, zorder=1)


# ---------------------------------------------------------------------------
def fix_phase6():
    """Phase 6: each intervention vs its random control (change vs baseline, mean over 80 models)."""
    f = pd.read_csv(os.path.join(R, "fix.csv"))
    f = f[f.p > 0]
    pairs = [("ablate\ncorner path", ("ablate_hidonly", "l2", None), ("rand_hidonly", "l2", None)),
             ("goal circuit\nonly", ("circuit_vis", "l2", None), ("rand_circuit", "l2", None)),
             ("steering\nv10 (α 1)", ("steer", None, 1.0), ("rand_steer", None, 1.0))]

    def sel(fam, lam, alpha):
        g = f[f.family == fam]
        if lam:
            g = g[g.lam == lam]
        if alpha:
            g = g[g.alpha == alpha]
        return g.groupby("run")[["d_ood_success", "d_ood_corner", "d_id_success"]].mean()

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
    for ax, (k, title) in zip(axes, (("d_ood_success", "Δ OOD success"), ("d_ood_corner", "Δ OOD corner rate"),
                                     ("d_id_success", "Δ ID success"))):
        x = np.arange(len(pairs))
        for i, (_, a, b) in enumerate(pairs):
            s, r = sel(*a)[k], sel(*b)[k]
            ax.bar(i - .2, s.mean(), .38, color=BLUE, label="intervention" if i == 0 else None)
            ax.bar(i + .2, r.mean(), .38, color=GRAY, label="random control, same size" if i == 0 else None)
        zero(ax)
        ax.set_xticks(x, [p[0] for p in pairs], fontsize=8.5)
        ax.set_title(title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8.5,
               bbox_to_anchor=(.5, 1.0))
    fig.subplots_adjust(wspace=.35)
    fig.suptitle("Phase 6: no intervention inside the network fixes OOD behaviour (80 models, p > 0)",
                 fontsize=11.5, y=1.08)
    save(fig, "fix_phase6.png")


def option_a():
    """Option A per p: corner-free steering vs random, by α."""
    d = pd.read_csv(os.path.join(R, "fix2.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, k, title in ((axes[0], "d_ood_corner", "Δ OOD corner rate (steer − random)"),
                         (axes[1], "d_ood_success", "Δ OOD success (steer − random)")):
        for p in P_LEVELS[1:]:
            g = d[d.p == p]
            ys = []
            for a in (0.5, 1.0, 2.0, 4.0):
                s = g[(g.family == "steer_goal") & (g.alpha == a)].set_index("run")[k]
                r = g[(g.family == "rand_steer_goal") & (g.alpha == a)].groupby("run")[k].mean().loc[s.index]
                ys.append((s - r).mean())
            ax.plot([0.5, 1, 2, 4], ys, marker="o", ms=5, color=P_COLORS[p], label=f"p = {P_NAME[p]}")
        zero(ax)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        ax.set_xlabel("steering strength α")
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    fig.suptitle("Option A: the corner bias is a steerable direction, but removing it does not add goal-reaching",
                 fontsize=11.5, y=1.03)
    save(fig, "optionA_steering.png")


def option_b():
    """Option B (round 1): OOD success per model for base / ft_orig / ft_her."""
    d = pd.read_csv(os.path.join(R, "finetune.csv"))
    conds = [("base", "as trained", GRAY), ("ft_orig", "fine-tune, own data (control)", "#c3c2b7"),
             ("ft_her", "fine-tune + relabeled goals (HER)", BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, k, title in ((axes[0], "ood_success", "OOD success"), (axes[1], "ood_corner", "OOD corner rate")):
        for j, p in enumerate((0.0, 0.0025, 0.01)):
            g = d[d.p == p]
            for i, (c, lab, col) in enumerate(conds):
                v = g[g.condition == c].sort_values("seed")[k].to_numpy()
                x = j * 4 + i
                ax.bar(x, v.mean(), .8, color=col, label=lab if j == 0 else None)
                ax.scatter(np.full(len(v), x) + np.linspace(-.18, .18, len(v)), v, s=10, color=INK, zorder=3)
        ax.set_xticks([1, 5, 9], [f"p = {P_NAME[p]}" for p in (0.0, 0.0025, 0.01)])
        ax.set_title(title)
    for ref, lab in ((.263, "p = 0.5 % model"), (.541, "p = 2 % model")):
        axes[0].axhline(ref, color=MUTED, ls=":", lw=1)
        axes[0].text(-.6, ref + .008, lab, fontsize=7.5, color=MUTED, va="bottom", ha="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8.5,
               bbox_to_anchor=(.5, -.1))
    fig.suptitle("Option B: fine-tuning on relabeled ID episodes doubles OOD success at low p "
                 "(dots = 5 seeds; 10/10 improve, p = .002)", fontsize=11, y=1.03)
    save(fig, "optionB_finetune.png")


def localization():
    d = pd.read_csv(os.path.join(R, "friend_localize", "unzipped", "localize.csv"))
    K = ["d_ood_success", "d_ood_corner", "d_id_success"]

    def diff(sc, rc_prefix):
        s = d[d.condition == sc].set_index("run")[K]
        r = d[d.condition.str.startswith(rc_prefix)].groupby("run")[K].mean().loc[s.index]
        x = s - r
        return x.mean(), x.std() / np.sqrt(len(x))

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    fig.subplots_adjust(wspace=.6)
    for ax, k, title in ((axes[0], "d_ood_success", "Δ OOD success\n(steer − random)"),
                         (axes[1], "d_ood_corner", "Δ OOD corner rate\n(steer − random)")):
        for rel, col in ((0.1, "#86b2e6"), (0.2, BLUE), (0.5, "#174a8a")):
            m, e = zip(*[diff(f"layer{l}_r{rel}", f"rand_layer{l}_r{rel}_") for l in range(4)])
            ax.errorbar(np.arange(4) + {0.1: -.12, 0.2: 0, 0.5: .12}[rel], [x[k] for x in m],
                        yerr=[x[k] for x in e], fmt="o-", ms=5, color=col, capsize=2,
                        label=f"size {rel} × residual norm")
        zero(ax)
        ax.set_xticks(range(4), ["block 0\n(input side)", "block 1", "block 2", "block 3\n(v11)"])
        ax.set_title(title)
    axes[0].legend(fontsize=7.5)
    heads = [("headsteer_top1", "headsteer_rand1", "push top-1 head"), ("headsteer_top2", "headsteer_rand2", "push top-2 heads"),
             ("headablate_top1", "headablate_rand1", "ablate corner dir., 1 head"),
             ("headablate_top3", "headablate_rand3", "ablate corner dir., 3 heads"),
             ("amp_goal_top2_x1.5", "amp_rand2_x1.5", "amplify goal heads ×1.5"),
             ("amp_goal_top2_x2.0", "amp_rand2_x2.0", "amplify goal heads ×2")]
    ax = axes[2]
    for i, (sc, rc, lab) in enumerate(heads):
        m, e = diff(sc, rc)
        ax.barh(i, m["d_ood_success"], .6, xerr=e["d_ood_success"], color=VIOLET, capsize=2)
    ax.axvline(0, color="#7d7c77", lw=.8)
    ax.set_xticks([-.01, 0, .01])
    ax.set_yticks(range(len(heads)), [h[2] for h in heads], fontsize=8)
    ax.invert_yaxis()
    ax.set_title("Heads: Δ OOD success\n(vs random heads)")
    fig.suptitle("Localization (20 models): steering helps a little only near the input; no head-level effect "
                 "(error bars = SE)", fontsize=11.5, y=1.08)
    save(fig, "localization.png")


def fragility():
    f = pd.read_csv(os.path.join(R, "fix.csv"))
    f = f[f.p > 0]
    base = f[f.family == "baseline"].groupby("p")[["ood_success", "id_success"]].mean()
    g = f[f.family == "rand_circuit"].groupby(["p", "lam"])[["d_ood_success", "d_id_success"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for lam, col, lab in (("l1", "#86b2e6", "λ .01 (~640 neurons)"), ("l2", BLUE, "λ .03"), ("l3", "#174a8a", "λ .1")):
        h = g[g.lam == lam]
        axes[0].plot(h.p * 100, 100 * h.d_id_success / base.loc[h.p, "id_success"].to_numpy(), "o-", color=col, label=lab)
        axes[1].plot(h.p * 100, 100 * h.d_ood_success / base.loc[h.p, "ood_success"].to_numpy(), "o-", color=col, label=lab)
    for ax, t in zip(axes, ("ID success lost (% of baseline)", "OOD success lost (% of baseline)")):
        zero(ax)
        ax.set_xlabel("p (% random-goal episodes)")
        ax.set_title(t)
        ax.set_ylim(-55, 5)
    axes[0].legend(fontsize=8, title="random ablation, same size\nat every p", title_fontsize=8)
    fig.suptitle("Same-size random damage: ID loss is flat in p, OOD loss grows with p (the goal skill is fragile)",
                 fontsize=11.5, y=1.03)
    save(fig, "fragility.png")


def proj_mechanism():
    f = pd.read_csv(os.path.join(R, "proj_features.csv"))
    m = f.groupby("p")[["pos_far", "pos_seen", "label_ood_success"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    fig.subplots_adjust(wspace=.35)
    ax = axes[0]
    x = np.arange(len(m))
    ax.axhspan(.77, .86, color="#e6e5e0", zorder=0)
    ax.text(-.2, .875, "untrained networks (band)", fontsize=7.5, color=MUTED, va="center")
    ax.plot(x, m.pos_seen, "o-", color=ORANGE, label="goal in the corner region (training goals)")
    ax.plot(x, m.pos_far, "o-", color=BLUE, label="goal far from the corner")
    for i, (a, b) in enumerate(zip(m.pos_far, m.label_ood_success)):
        ax.text(i, a - .045, f"OOD {b:.2f}", ha="center" if i < 4 else "right", fontsize=7.5, color=MUTED)
    ax.set_xticks(x, [P_NAME[p] for p in m.index])
    ax.set_xlabel("p (% random-goal episodes)")
    ax.set_ylabel("goal-position information\nin the input layer")
    ax.set_ylim(.3, .95)
    ax.set_title("Where is the goal? (input layer)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax = axes[1]
    g = f[f.p > 0].copy()
    for c in ("read_far", "label_ood_success"):
        g[c + "_c"] = g[c] - g.groupby("p")[c].transform("mean")
    for p in P_LEVELS[1:]:
        h = g[g.p == p]
        ax.scatter(h.read_far_c * 1000, h.label_ood_success_c, s=18, color=P_COLORS[p], label=f"p = {P_NAME[p]}")
    b = np.polyfit(g.read_far_c * 1000, g.label_ood_success_c, 1)
    xs = np.linspace(g.read_far_c.min() * 1000, g.read_far_c.max() * 1000, 10)
    ax.plot(xs, np.polyval(b, xs), color=INK, lw=1.2)
    zero(ax)
    ax.set_xlabel("far-goal signal strength (centred within p, ×10⁻³)")
    ax.set_ylabel("final OOD success (centred within p)")
    ax.set_title("Detector: within-p ρ = .38 (p = .006)")
    ax.legend(fontsize=7.5)
    fig.suptitle("The mechanism sits at the input: low-p encoders lose where a far goal is", fontsize=11.5, y=1.03)
    save(fig, "proj_mechanism.png")


def proj_training():
    f = pd.read_csv(os.path.join(R, "proj_snapshots.csv"))
    piv = f.pivot_table(index="step", columns="p", values="pos_far")
    fig, ax = plt.subplots(figsize=(7, 3.9))
    for p in P_LEVELS:
        ax.plot(piv.index / 1000, piv[p], marker="o", ms=3.5, color=P_COLORS[p], label=f"p = {P_NAME[p]}")
    ax.axvspan(0, 1, color="#fbe3d8", zorder=0)
    ax.text(.5, .43, "1. shared\ncollapse", ha="center", fontsize=8, color=ORANGE)
    ax.text(7, .545, "2. rebuilt in proportion to p", ha="center", fontsize=8, color=BLUE)
    ax.set_xlabel("training step (thousands)")
    ax.set_ylabel("far-goal position information")
    ax.legend(fontsize=8, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Far-goal information over training (100 models × 11 checkpoints)")
    save(fig, "proj_training.png")


def detector_groups():
    d = pd.read_csv(os.path.join(R, "detector_results.csv"))
    d = d[(d["eval"] == "within_p") & (d["method"] == "top1")]
    order = [("behavior", "ID behaviour"), ("weights", "weight statistics"), ("internals", "generic internals"),
             ("circuit", "circuit masks"), ("cf", "goal-pair probes"), ("removal", "goal hidden")]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for i, (g, lab) in enumerate(order):
        r = d[d.group == g].iloc[0]
        col = BLUE if r.perm_p < .05 else GRAY
        ax.barh(i, r.spearman, .6, color=col)
        ax.plot([r.null_q95, r.null_q95], [i - .35, i + .35], color=INK, lw=1)
        ax.text(max(r.spearman, 0) + .02, i, f"p {r.perm_p:.3f}", va="center", fontsize=7.5, color=MUTED)
    ax.barh(len(order), .218, .6, color=AQUA)
    ax.text(.238, len(order), "sign flipped (less signal → more corner); p .13\n"
            "with OOD success instead: ρ .38, p .006", va="center", fontsize=7.5, color=MUTED)
    ax.axvline(0, color="#7d7c77", lw=.8)
    ax.set_yticks(range(len(order) + 1), [o[1] for o in order] + ["input-layer read-out\n(mechanism-derived)"])
    ax.invert_yaxis()
    ax.set_xlabel("within-p Spearman with OOD corner rate (out-of-fold, top-1 feature)")
    ax.set_title("What detects goal misgeneralization from ID data? (80 models; tick = null 95th pct.)")
    ax.set_xlim(-.3, .75)
    save(fig, "detector_groups.png")


def relabel_illustration():
    from env import MazeConfig, bfs_distances, generate_dataset, in_corner
    import finetune as FT
    cfg = MazeConfig()
    S = cfg.size
    d = generate_dataset(400, p_random_goal=0.0, seed=7)
    her, _ = FT.relabel(d, np.random.default_rng(1))
    # pick an episode with a long path and a relabeled copy
    goals_h = {tuple(map(tuple, [w])): None for w in []}
    i = int(np.argmax(d["lengths"][:60]))
    walls, pos, n = d["walls"][i], d["pos"][i], int(d["lengths"][i])
    j = [k for k in range(len(her["lengths"])) if np.array_equal(her["walls"][k], walls)][0]
    k_new = int(her["lengths"][j])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (title, upto, goal, gcol) in zip(axes[:2], (("Original ID episode", n, tuple(d["goals"][i]), ORANGE),
                                                       ("Relabeled copy (hindsight)", k_new, tuple(her["goals"][j]), BLUE))):
        ax.imshow(walls, cmap=matplotlib.colors.ListedColormap(["#fcfcfb", "#3d3d3a"]))
        for (r, c) in [(r, c) for r in range(S) for c in range(S) if in_corner((r, c), S)]:
            ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color=ORANGE, alpha=.12, lw=0))
        pth = pos[:upto + 1] if upto < n else pos[:n]
        ax.plot(pth[:, 1], pth[:, 0], color=BLUE if gcol == BLUE else MUTED, lw=2.2)
        ax.scatter(pos[0, 1], pos[0, 0], s=70, color=INK, zorder=3, label="start")
        ax.scatter(goal[1], goal[0], s=150, marker="*", color=gcol, zorder=4, label="goal")
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    axes[0].legend(fontsize=7.5, loc="lower left")
    # coverage: corner filter vs even coverage (data only)
    dd = generate_dataset(5000, p_random_goal=0.0, seed=0)
    h_cov, _ = FT.relabel(dd, np.random.default_rng(11), mode="cover")
    cov = np.zeros((S, S))
    np.add.at(cov, (h_cov["goals"][:, 0], h_cov["goals"][:, 1]), 1)
    cov[cov == 0] = np.nan
    im = axes[2].imshow(cov, cmap="Blues")
    axes[2].set_title("Where relabeled goals land\n(even-coverage mode, 5k episodes)")
    axes[2].set_xticks([]); axes[2].set_yticks([]); axes[2].grid(False)
    fig.colorbar(im, ax=axes[2], fraction=.046, label="relabeled goals per cell")
    fig.suptitle("Option B: an ID path to the corner is also a valid path to every cell it passes", fontsize=11.5, y=1.02)
    save(fig, "relabel_illustration.png")


def fixes_overview():
    """One picture of every fix attempt at low p (0.25 % and 0.5 %): Δ OOD success vs its control."""
    items = []
    f = pd.read_csv(os.path.join(R, "fix.csv"))
    f = f[f.p.isin([0.0025, 0.005])]

    def pdiff(df, a_mask, b_mask):
        s = df[a_mask].groupby("run").d_ood_success.mean()
        r = df[b_mask].groupby("run").d_ood_success.mean().loc[s.index]
        x = s - r
        return x.mean(), x.std() / np.sqrt(len(x))
    items.append(("Phase 6: ablate corner pathway", *pdiff(f, (f.family == "ablate_hidonly") & (f.lam == "l2"),
                                                           (f.family == "rand_hidonly") & (f.lam == "l2"))))
    items.append(("Phase 6: steering (confounded)", *pdiff(f, (f.family == "steer") & (f.alpha == 1),
                                                          (f.family == "rand_steer") & (f.alpha == 1))))
    a = pd.read_csv(os.path.join(R, "fix2.csv"))
    a = a[a.p.isin([0.0025, 0.005])]
    items.append(("Option A: corner-free steering (α .5)", *pdiff(a, (a.family == "steer_goal") & (a.alpha == .5),
                                                                 (a.family == "rand_steer_goal") & (a.alpha == .5))))
    l = pd.read_csv(os.path.join(R, "friend_localize", "unzipped", "localize.csv"))
    l = l[l.p.isin([0.0025, 0.005])]
    items.append(("Steering at block 1 (size .2)", *pdiff(l, l.condition == "layer1_r0.2",
                                                         l.condition.str.startswith("rand_layer1_r0.2_"))))
    b = pd.read_csv(os.path.join(R, "finetune.csv"))
    b = b[b.p == 0.0025]
    w = b.pivot_table(index="run", columns="condition", values="ood_success")
    x = w.ft_her - w.ft_orig
    items.append(("Option B: relabeled fine-tune (p .25 %)", x.mean(), x.std() / np.sqrt(len(x))))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (lab, m, e) in enumerate(items):
        ax.barh(i, m, .6, xerr=e, capsize=2, color=AQUA if m > .05 else (BLUE if m > 0 else GRAY))
        ax.text(max(m, 0) + e + .005, i, f"{m:+.3f}", va="center", fontsize=8, color=INK)
    ax.axvline(0, color="#7d7c77", lw=.8)
    ax.set_yticks(range(len(items)), [it[0] for it in items])
    ax.invert_yaxis()
    ax.set_xlabel("Δ OOD success vs its control (low-p models; error bar = SE)")
    ax.set_title("Every fix attempt, side by side: only training on relabeled goals helps clearly")
    save(fig, "fixes_overview.png")


def finetune_round2():
    """Round-2 fine-tune: each relabeling variant minus ft_orig, by p; and the input-layer read-out."""
    path = os.path.join(R, "finetune2_combined.csv")  # written by finetune2_analysis.py
    if not os.path.exists(path):
        print("(run finetune2_analysis.py first: finetune2 figure skipped)")
        return
    d = pd.read_csv(path)
    conds = [("ft_blind", "relabel: any reached cell (blind)", "#9cc3ee"),
             ("ft_cover", "relabel: rarely-seen cells (cover)", AQUA),
             ("ft_her", "relabel: non-corner cells (HER)", BLUE),
             ("ft_her_long", "HER, 2× steps", "#174a8a"),
             ("ft_cover_kl", "cover + goal-sensitivity term", VIOLET)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    x = np.arange(len(P_LEVELS))
    for ax, k, t in ((axes[0], "ood_success", "OOD success vs fine-tune control"),
                     (axes[1], "ood_corner", "OOD corner rate vs fine-tune control")):
        w = d.pivot_table(index=["run", "p"], columns="condition", values=k).reset_index()
        for c, lab, col in conds:
            m = (w[c] - w["ft_orig"]).groupby(w.p).mean().reindex(P_LEVELS)
            ax.plot(x, m.values, "o-", ms=5, color=col, label=lab)
        zero(ax)
        ax.set_xticks(x, [P_NAME[p] for p in P_LEVELS])
        ax.set_xlabel("p (random-goal share in training)")
        ax.set_title(t)
    axes[0].set_ylabel("change vs ft_orig (mean over 5 models)")
    # mechanism: condition means of the read-out gain vs the OOD gain, low p vs high p
    ax = axes[2]
    wo = d.pivot_table(index=["run", "p"], columns="condition", values="ood_success").reset_index()
    we = d.pivot_table(index=["run", "p"], columns="condition", values="enc_pos_far").reset_index()
    for grp, sub, mk in (("p ≤ 0.25 %", wo.p <= .0025, "o"), ("p ≥ 1 %", wo.p >= .01, "s")):
        for c, lab, col in conds:
            if we.loc[sub, c].isna().all():
                continue
            ax.scatter((we[c] - we["ft_orig"])[sub].mean(), (wo[c] - wo["ft_orig"])[sub].mean(), s=70,
                       marker=mk, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.scatter([], [], marker=mk, color=MUTED, label=grp)
    zero(ax)
    ax.set_xlabel("gain in far-goal position info (input layer)")
    ax.set_ylabel("gain in OOD success")
    ax.set_title("Input-layer info rises with every fix…\n…but only pays off at low p")
    ax.legend(loc="upper left", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=8.5, bbox_to_anchor=(.5, 1.06))
    fig.text(.5, -.04, "25 models (p ∈ {0, .25, .5, 1, 2} % × 5 seeds). ft_orig = same fine-tune on the original "
             "labels. HER at p 0 / .25 / 1 % from round 1 (no read-out there).", ha="center", fontsize=8,
             color=MUTED)
    fig.tight_layout()
    save(fig, "finetune_round2.png")


FIGS = [fix_phase6, option_a, option_b, localization, fragility, proj_mechanism, proj_training,
        detector_groups, relabel_illustration, fixes_overview, finetune_round2]

if __name__ == "__main__":
    for fn in FIGS:
        fn()
