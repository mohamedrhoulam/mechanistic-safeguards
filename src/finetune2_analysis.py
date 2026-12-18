"""Round-2 fine-tune analysis (friend's run, 25 models: p in {0, .25, .5, 1, 2}% x seeds 0-4). Analysis only.

Conditions (finetune.py run_two): base, ft_orig (fine-tune on own data, control), ft_her (relabel to the
reached cell, non-corner), ft_her_long (same, 2x steps), ft_blind (relabel to any reached cell, no corner
knowledge), ft_cover (relabel toward rarely-seen goal cells, no corner knowledge), ft_cover_kl (ft_cover +
goal-sensitivity hinge term). ft_her was not rerun for the 15 round-1 models (p 0, .25, 1 %): taken from
results/finetune.csv (same base models; base OOD identical, ft_orig within +-.03).

Questions:
 Q1 does a relabeling that does NOT know the shortcut (blind, cover) still fix? -> each vs ft_orig
 Q2 more relabeled training: ft_her_long vs ft_her
 Q3 the goal-sensitivity term: ft_cover_kl vs ft_cover
 Q4 mechanism: does the input-layer far-goal read-out (enc_pos_far) rise with the fix, and do the
    per-model gains in pos_far track the gains in OOD success (within p)?
Paired per model; exact two-sided Wilcoxon signed-rank; low p = p <= .25 % (as round 1).

Usage: python finetune2_analysis.py
Output: results/finetune2_combined.csv, results/finetune2_summary.md
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
CONDS = ["base", "ft_orig", "ft_her", "ft_her_long", "ft_blind", "ft_cover", "ft_cover_kl"]


def load():
    d = pd.read_csv(os.path.join(R, "friend_finetune2", "unzipped", "finetune2.csv"))
    r1 = pd.read_csv(os.path.join(R, "finetune.csv"))
    h = r1[(r1.condition == "ft_her") & ~r1.run.isin(d[d.condition == "ft_her"].run)]
    h = h[[c for c in h.columns if c in d.columns]].assign(source="round1")
    d = pd.concat([d.assign(source="round2"), h], ignore_index=True)
    d.to_csv(os.path.join(R, "finetune2_combined.csv"), index=False)
    return d


def paired(w, a, b, sub):
    x = (w[a] - w[b])[sub].dropna()
    if len(x) == 0:
        return None
    pv = wilcoxon(x).pvalue if (x != 0).any() else 1.0
    return {"mean_diff": x.mean(), "n_pos": f"{(x > 0).sum()}/{len(x)}", "wilcoxon_p": pv}


def main():
    d = load()
    out = [f"# Round-2 fine-tune ({d.run.nunique()} models, friend's run)\n",
           "ft_her for p 0 / .25 / 1 % taken from round 1 (not rerun). Paired per model, exact Wilcoxon.\n"]
    for k in ("ood_success", "ood_corner", "id_success", "enc_pos_far", "enc_read_far", "enc_pos_seen"):
        piv = d.pivot_table(index="p", columns="condition", values=k)
        out += [f"## Mean {k} by p\n", piv[[c for c in CONDS if c in piv]].round(3).to_markdown(), ""]

    rows = []
    for k in ("ood_success", "ood_corner", "id_success", "enc_pos_far"):
        w = d.pivot_table(index=["run", "p"], columns="condition", values=k).reset_index()
        groups = {"low p (0, .25%)": w.p <= .0025, "p .5%": w.p == .005, "p 1%": w.p == .01,
                  "p 2%": w.p == .02, "all": w.p >= 0}
        comps = [("ft_her", "ft_orig"), ("ft_blind", "ft_orig"), ("ft_cover", "ft_orig"),
                 ("ft_her_long", "ft_orig"), ("ft_cover_kl", "ft_orig"), ("ft_her_long", "ft_her"),
                 ("ft_cover", "ft_her"), ("ft_blind", "ft_her"), ("ft_cover_kl", "ft_cover")]
        for a, b in comps:
            for g, sub in groups.items():
                res = paired(w, a, b, sub)
                if res:
                    rows.append({"metric": k, "comparison": f"{a} - {b}", "group": g, **res})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(R, "finetune2_tests.csv"), index=False)
    for k in ("ood_success", "ood_corner", "id_success", "enc_pos_far"):
        piv = t[t.metric == k].pivot_table(index="comparison", columns="group", values="mean_diff", sort=False)
        pp = t[t.metric == k].pivot_table(index="comparison", columns="group", values="wilcoxon_p", sort=False)
        cols = ["low p (0, .25%)", "p .5%", "p 1%", "p 2%", "all"]
        cell = piv[cols].round(3).astype(str) + " (p " + pp[cols].map(lambda v: f"{v:.3f}") + ")"
        out += [f"## Paired differences: {k} (mean, Wilcoxon p; n = 10 low p, 5 per other p, 25 all)\n",
                cell.to_markdown(), ""]

    # Q4 mechanism: per-model gain in pos_far vs gain in OOD success (each relabel condition vs ft_orig)
    w_o = d.pivot_table(index=["run", "p"], columns="condition", values="ood_success")
    w_e = d.pivot_table(index=["run", "p"], columns="condition", values="enc_pos_far")
    g = []
    for c in ("ft_her", "ft_her_long", "ft_blind", "ft_cover", "ft_cover_kl"):
        x = pd.DataFrame({"d_ood": w_o[c] - w_o["ft_orig"], "d_pos_far": w_e[c] - w_e["ft_orig"]}).dropna()
        g.append(x.assign(condition=c).reset_index())
    g = pd.concat(g)
    mech = []
    for c, gg in [("all conditions", g)] + list(g.groupby("condition")):
        rho_all = spearmanr(gg.d_pos_far, gg.d_ood).statistic
        within = [spearmanr(x.d_pos_far, x.d_ood).statistic for _, x in gg.groupby("p") if len(x) >= 4]
        mech.append({"set": c, "n": len(gg), "rho_pooled": rho_all, "rho_within_p_mean": np.nanmean(within)})
    lowp = g[g.p <= .0025]
    mech.append({"set": "all conditions, low p", "n": len(lowp),
                 "rho_pooled": spearmanr(lowp.d_pos_far, lowp.d_ood).statistic, "rho_within_p_mean": np.nan})
    hip = g[g.p >= .01]
    mech.append({"set": "all conditions, p >= 1%", "n": len(hip),
                 "rho_pooled": spearmanr(hip.d_pos_far, hip.d_ood).statistic, "rho_within_p_mean": np.nan})
    out += ["## Q4 mechanism: per-model gain in enc_pos_far vs gain in OOD success (vs ft_orig)\n",
            "Descriptive (conditions share models, so pooled rho is not independent).\n",
            pd.DataFrame(mech).round(3).to_markdown(index=False), ""]
    g.to_csv(os.path.join(R, "finetune2_mech.csv"), index=False)
    text = "\n".join(out)
    open(os.path.join(R, "finetune2_summary.md"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
