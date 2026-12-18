"""Data-size check: does goal misgeneralization depend on the FRACTION p of random-goal episodes
or on their absolute COUNT p*N?

12 DTs trained by the friend (Kaggle): p in {0.5, 1}% x N in {25k, 50k, 100k} episodes x seeds {0, 1},
10k steps for every N (as in the zoo). Analysis only (no training).

- Count-matched pairs: (p=1%, N) vs (p=0.5%, 2N) have the same number of random-goal episodes.
  Count hypothesis -> equal OOD success; fraction hypothesis -> the p=1% model is better.
- OLS: ood = a + b*log2(p) + c*log2(N). Count only -> b = c; fraction only -> c = 0.
- Reproduction: the N=50k runs repeat zoo_dt_p0.005/0.01_s0/s1.

Usage: python datasize_analysis.py
Output: results/datasize_summary.md, figures/datasize.png
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "results", "friend_datasize", "unzipped", "datasize_results.csv")
BLUE, LIGHT, GRAY, ORANGE = "#2a78d6", "#8fb8ea", "#8a8a8a", "#e8833a"


def main():
    d = pd.read_csv(SRC)
    d["count"] = d.n_random_goal_episodes
    out = ["# Data-size check: fraction vs count of random-goal episodes\n",
           f"{len(d)} models: p in {[float(x) for x in sorted(d.p.unique())]}, N in {[int(x) for x in sorted(d.n_episodes.unique())]}, "
           f"seeds {sorted(d.seed.unique())}; 10k steps for every N.\n"]

    m = d.groupby(["p", "n_episodes"])[["id_success", "ood_success", "ood_corner_rate", "count"]].mean()
    out += ["## Mean over the 2 seeds\n", m.round(3).to_markdown(), ""]

    # count-matched pairs
    rows = []
    for n in sorted(d.n_episodes.unique()):
        hi = d[(d.p == 0.01) & (d.n_episodes == n)].set_index("seed")
        lo = d[(d.p == 0.005) & (d.n_episodes == 2 * n)].set_index("seed")
        if len(hi) and len(lo):
            for s in hi.index:
                rows.append({"count": int(hi.loc[s, "count"]), "seed": s,
                             "ood_p1%_N": hi.loc[s, "ood_success"], "ood_p0.5%_2N": lo.loc[s, "ood_success"],
                             "diff_ood": hi.loc[s, "ood_success"] - lo.loc[s, "ood_success"],
                             "corner_p1%_N": hi.loc[s, "ood_corner_rate"],
                             "corner_p0.5%_2N": lo.loc[s, "ood_corner_rate"]})
    pr = pd.DataFrame(rows)
    out += ["## Same number of random-goal episodes, different fraction\n",
            "Count hypothesis predicts diff_ood = 0.\n", pr.round(3).to_markdown(index=False),
            f"\nMean diff_ood = {pr.diff_ood.mean():+.3f} ({(pr.diff_ood > 0).sum()}/{len(pr)} pairs > 0)\n"]

    # effect of doubling p vs doubling N
    X = np.column_stack([np.ones(len(d)), np.log2(d.p), np.log2(d.n_episodes)])
    coef = {}
    for y in ("ood_success", "ood_corner_rate"):
        b, *_ = np.linalg.lstsq(X, d[y].values, rcond=None)
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(2000):  # resample seeds within each (p, N) cell
            idx = d.groupby(["p", "n_episodes"]).sample(frac=1, replace=True, random_state=rng.integers(1e9)).index
            boot.append(np.linalg.lstsq(X[idx], d.loc[idx, y].values, rcond=None)[0])
        boot = np.array(boot)
        coef[y] = b
        out.append(f"- **{y}**: per doubling of p {b[1]:+.3f} [95% boot {np.percentile(boot[:, 1], 2.5):+.3f}, "
                   f"{np.percentile(boot[:, 1], 97.5):+.3f}]; per doubling of N {b[2]:+.3f} "
                   f"[{np.percentile(boot[:, 2], 2.5):+.3f}, {np.percentile(boot[:, 2], 97.5):+.3f}]; "
                   f"b_p - b_N {b[1] - b[2]:+.3f} [{np.percentile(boot[:, 1] - boot[:, 2], 2.5):+.3f}, "
                   f"{np.percentile(boot[:, 1] - boot[:, 2], 97.5):+.3f}]")
    out.insert(-2, "## OLS: ood = a + b_p*log2(p) + b_N*log2(N) (count only -> b_p = b_N; fraction only -> b_N = 0)\n")

    # reproduction of the zoo at N = 50k
    z = pd.read_csv(os.path.join(HERE, "results", "zoo_results.csv"))
    r = d[d.n_episodes == 50000].copy()
    r["zoo_name"] = r.name.str.replace("run_", "zoo_")
    r = r.merge(z[["name", "ood_success", "ood_corner_rate"]], left_on="zoo_name", right_on="name",
                suffixes=("", "_zoo"))
    sd = z.groupby("p").ood_success.std()
    r["diff_in_zoo_sd"] = (r.ood_success - r.ood_success_zoo) / r.p.map(sd)
    out += ["\n## Reproduction: N=50k vs the same zoo model (same p, seed, data seed)\n",
            r[["zoo_name", "ood_success", "ood_success_zoo", "ood_corner_rate", "ood_corner_rate_zoo",
               "diff_in_zoo_sd"]].round(3).to_markdown(index=False), ""]
    text = "\n".join(out)
    open(os.path.join(HERE, "results", "datasize_summary.md"), "w", encoding="utf-8").write(text)
    print(text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for p, c in ((0.005, LIGHT), (0.01, BLUE)):
        g = d[d.p == p]
        mm = g.groupby("count")[["ood_success", "ood_corner_rate"]].mean()
        for axi, y in ((ax[0], "ood_success"), (ax[1], "ood_corner_rate")):
            axi.scatter(g["count"], g[y], color=c, s=22, alpha=.6, zorder=3)
            axi.plot(mm.index, mm[y], color=c, lw=2, marker="o", ms=8, label=f"p = {p * 100:g}%", zorder=4)
            for n, cnt in g.groupby("n_episodes")["count"].first().items():
                axi.annotate(f"{n // 1000}k", (cnt, mm.loc[cnt, y]), textcoords="offset points",
                             xytext=(0, 9), ha="center", fontsize=8, color="#444")
    for axi in ax:
        axi.set_xscale("log", base=2)
        axi.set_xticks([125, 250, 500, 1000])
        axi.set_xticklabels(["125", "250", "500", "1000"])
        axi.set_xlabel("number of random-goal episodes (p × N)")
        for cnt in (250, 500):
            axi.axvline(cnt, color=GRAY, lw=.8, ls=":", zorder=1)
    ax[0].set_ylabel("OOD success")
    ax[1].set_ylabel("OOD corner rate")
    ax[0].set_title("Same count, different fraction → different OOD success")
    ax[1].set_title("…and different corner rate")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(.5, 1.0))
    fig.text(.5, -.02, "Labels = dataset size N. Dotted lines: equal counts. 2 seeds per point (small dots), "
             "10k training steps for every N.", ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(os.path.join(HERE, "figures", "datasize.png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
