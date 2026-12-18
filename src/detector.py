"""Phase 5: can ID-only features predict how strongly a model misgeneralizes?

Target: label_ood_corner_2k = share of 2000 OOD mazes where the model ends in the
corner region instead of reaching the goal (evaluation only, never a feature).

Feature groups (columns of results/features.csv, subset "all")
--------------------------------------------------------------
behavior     ID success, ID episode length, ID return, validation loss
             (what you can see from normal ID testing: the baseline to beat)
weights      weight statistics (norms, spectral norm, stable rank per matrix),
             from results/weight_stats.csv (`python detector.py weights`)
cf           counterfactual behaviour on goal pairs (outputs only), incl. fixed-RTG variants
internals    residual distances, probes, patching, attribution (int_*, version 2)
removal      goal channel hidden (rm_*): a mild distribution shift, reported separately
cf+internals the main "mechanistic, ID-only" detector
all          everything above

Evaluation
----------
1. Within p (main result). p explains most of the corner rate across levels, so a
   detector could just read off p. We therefore remove p: features and labels are
   centred within each p level (means from the training folds only), and models at
   p = 0 are excluded (no real variation there, see zoo_summary.md). 80 models.
2. Pooled (secondary): all 100 models, raw labels; groups alone and with p as a covariate,
   compared with "p only".
Cross-validation holds out whole seeds: seed s at every p level is in the same fold
(5 folds x 4 seeds), repeated with 10 random fold assignments; out-of-fold predictions
are averaged over repeats. Model: ridge regression on standardized features, penalty
chosen inside each training fold by exact leave-one-out error.
Metrics: Spearman(out-of-fold prediction, label) — within p: mean over the 4 levels;
AUROC for "corner rate above the median of its p level" (within) / "of the zoo" (pooled).
Permutation null: labels shuffled within p, the whole pipeline re-run (200x) ->
p-value for each group's within-p Spearman.

Usage
-----
    python detector.py weights --runs runs        # weight statistics -> results/weight_stats.csv
    python detector.py                            # detector -> results/detector_*.csv/.md, figures/
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LABEL = "label_ood_corner_2k"
N_FOLDS, N_REPEATS, N_PERM = 5, 10, 500
ALPHAS = np.logspace(-2, 4, 25)


# --------------------------------------------------------------------------
# Weight statistics (baseline)
# --------------------------------------------------------------------------

def weight_stats(state_dict) -> dict:
    """Frobenius norm, spectral norm and stable rank of every weight matrix (biases skipped)."""
    import torch
    out = {}
    for name, w in state_dict.items():
        if w.dim() < 2 or not name.endswith(("weight", "W_O")):
            continue
        m = w.float().reshape(w.shape[0], -1) if not name.endswith("W_O") else w.float().reshape(-1, w.shape[-1])
        fro = m.norm().item()
        spec = torch.linalg.matrix_norm(m, ord=2).item()
        key = "w_" + name.replace(".weight", "").replace(".", "_")
        out[f"{key}_fro"] = fro
        out[f"{key}_spec"] = spec
        out[f"{key}_srank"] = fro ** 2 / (spec ** 2 + 1e-12)
    return out


def weights_main(runs: str, out: str) -> None:
    import torch
    rows = []
    for d in sorted(glob.glob(os.path.join(runs, "zoo_dt_*"))):
        mp = os.path.join(d, "model.pt")
        if os.path.exists(mp):
            rows.append({"run": os.path.basename(d), **weight_stats(torch.load(mp, map_location="cpu"))})
    pd.DataFrame(rows).to_csv(os.path.join(out, "weight_stats.csv"), index=False)
    print(f"{len(rows)} runs -> {os.path.join(out, 'weight_stats.csv')}")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load(out: str) -> tuple[pd.DataFrame, dict]:
    f = pd.read_csv(os.path.join(out, "features.csv"))
    f = f[f.subset == "all"].reset_index(drop=True)
    wp = os.path.join(out, "weight_stats.csv")
    if os.path.exists(wp):
        f = f.merge(pd.read_csv(wp), on="run", how="left")
    cp = os.path.join(out, "circuit.csv")   # Phase 4 learned-circuit features
    if os.path.exists(cp):
        c = pd.read_csv(cp)
        c = c[c.subset == "all"][["run"] + [k for k in c.columns if k.startswith("circ_")]]
        f = f.merge(c, on="run", how="left")
    usable = [c for c in f.columns if pd.api.types.is_numeric_dtype(f[c])
              and f[c].notna().all() and f[c].std() > 1e-12]
    pick = lambda pred: [c for c in usable if pred(c)]
    groups = {
        "behavior": pick(lambda c: c in ("beh_id_success", "beh_id_steps", "beh_id_return", "beh_val_loss")),
        "weights": pick(lambda c: c.startswith("w_")),
        "cf": pick(lambda c: c.startswith("cf_") and not c.endswith("_v1")),
        "internals": pick(lambda c: c.startswith("int_") and not c.endswith("_v1")),
        "removal": pick(lambda c: c.startswith("rm_")),
        "circuit": pick(lambda c: c.startswith("circ_")),
    }
    groups["cf+internals"] = groups["cf"] + groups["internals"]
    groups["cf+removal+weights"] = groups["cf"] + groups["removal"] + groups["weights"]
    groups["all"] = [c for g in ("behavior", "weights", "cf", "internals", "removal", "circuit")
                     for c in groups[g]]
    return f, {k: v for k, v in groups.items() if v}


# --------------------------------------------------------------------------
# Models: ridge (exact leave-one-out penalty) and top-k feature selection
# --------------------------------------------------------------------------

ALPHA_LOG: list[float] = []


def ridge_fit_predict(Xtr, ytr, Xte, alphas=ALPHAS):
    """Standardize on train, pick alpha by exact LOO error, return test predictions."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    yc = ytr - ym
    U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
    Uy = U.T @ yc
    shrink = s[None] ** 2 / (s[None] ** 2 + alphas[:, None])            # (A, r)
    fit = (shrink * Uy[None]) @ U.T                                      # (A, n)
    h = shrink @ (U ** 2).T + 1.0 / len(ytr)                             # (A, n) hat diagonal
    err = (((yc[None] - fit) / (1 - h)) ** 2).mean(1)
    best = alphas[int(np.argmin(err))]
    ALPHA_LOG.append(best)
    coef = Vt.T @ ((s / (s ** 2 + best)) * Uy)
    return Xte @ coef + ym


def within_rank_corr(X, y, p):
    """|Spearman| of each column with y, computed within p levels and pooled."""
    Xr, yr = np.empty_like(X), np.empty_like(y)
    for pv in np.unique(p):
        m = p == pv
        Xr[m] = X[m].argsort(0).argsort(0); Xr[m] -= Xr[m].mean(0)
        yr[m] = y[m].argsort().argsort(); yr[m] -= yr[m].mean()
    num = Xr.T @ yr
    return np.abs(num / (np.sqrt((Xr ** 2).sum(0) * (yr ** 2).sum()) + 1e-12))


def fit_predict(method, Xtr, ytr, ptr, Xte):
    if method == "ridge":
        return ridge_fit_predict(Xtr, ytr, Xte)
    k = int(method[3:])                     # "top1", "top3"
    keep = np.argsort(-within_rank_corr(Xtr, ytr, ptr))[:k]
    return ridge_fit_predict(Xtr[:, keep], ytr, Xte[:, keep])


def seed_folds(seeds, rng):
    u = np.unique(seeds)
    perm = rng.permutation(u)
    fold_of = {s: i % N_FOLDS for i, s in enumerate(perm)}
    return np.array([fold_of[s] for s in seeds])


def centre_within(X, p):
    """Subtract each p level's mean (label-free, so it may use all models)."""
    X = X.copy()
    for pv in np.unique(p):
        X[p == pv] -= X[p == pv].mean(0)
    return X


def oof_predictions(X, y, p, seeds, within: bool, method: str, rng, repeats=N_REPEATS):
    """Out-of-fold predictions averaged over repeated seed-grouped folds.

    within=True: X must already be centred within p; training labels are centred within p
    (training-fold means) and the label mean is not added back — only the ranking inside
    each level is evaluated, and adding a per-fold mean would anti-correlate with the
    held-out labels (a fold with high test labels has a low training mean)."""
    preds = np.zeros((repeats, len(y)))
    for r in range(repeats):
        folds = seed_folds(seeds, rng)
        for k in range(N_FOLDS):
            te, tr = folds == k, folds != k
            ytr = y[tr].copy()
            if within:
                for pv in np.unique(p):
                    m = p[tr] == pv
                    ytr[m] -= ytr[m].mean()
            preds[r, te] = fit_predict(method, X[tr], ytr, p[tr], X[te])
    return preds.mean(0)


# --------------------------------------------------------------------------
# Metrics and null
# --------------------------------------------------------------------------

def auroc(score, positive):
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def within_metrics(pred, y, p):
    rs = [spearmanr(pred[p == pv], y[p == pv])[0] for pv in np.unique(p)]
    pos = np.zeros(len(y), bool)
    centred = np.zeros(len(y))
    for pv in np.unique(p):
        m = p == pv
        pos[m] = y[m] > np.median(y[m])
        centred[m] = pred[m] - pred[m].mean()
    return {"spearman": float(np.mean(rs)), "spearman_per_p": rs, "auroc": float(auroc(centred, pos))}


def roc_curve(score, positive):
    order = np.argsort(-score)
    tp = np.cumsum(positive[order]) / positive.sum()
    fp = np.cumsum(~positive[order]) / (~positive).sum()
    return np.r_[0, fp], np.r_[0, tp]


def shuffle_seeds(y, p, seeds, rng):
    """Permute seed labels jointly across p levels.

    Labels of the same seed are correlated across p (same data seed and init seed),
    so permuting each level independently would break that structure; one shared
    permutation of the seeds keeps it and only breaks the feature-label link."""
    u = np.unique(seeds)
    mapping = dict(zip(u, rng.permutation(u)))
    idx = {(pv, s): i for i, (pv, s) in enumerate(zip(p, seeds))}
    return np.array([y[idx[(pv, mapping[s])]] for pv, s in zip(p, seeds)])


def zscore_within(v, p):
    v = v.astype(float).copy()
    for pv in np.unique(p):
        m = p == pv
        v[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-12)
    return v


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

METHODS = ("ridge", "top1", "top3")


def detector_main(out: str, figs: str, n_perm: int, n_power: int) -> None:
    f, groups = load(out)
    print({g: len(c) for g, c in groups.items()})
    rows, oof_within = [], {}

    # 1. within p (p > 0)
    w = f[f.p > 0].reset_index(drop=True)
    y, p, seeds = w[LABEL].to_numpy(), w.p.to_numpy(), w.seed.to_numpy()
    lab = pd.DataFrame({"seed": seeds, "p": p, "y": y}).pivot(index="seed", columns="p", values="y")
    cc = lab.corr(method="spearman").to_numpy()
    print(f"labels of the same seed across p: mean Spearman {cc[np.triu_indices(len(cc), 1)].mean():.2f} "
          "-> null permutes seeds jointly")
    for g, cols in groups.items():
        X = centre_within(w[cols].to_numpy(float), p)
        for method in METHODS:
            if method != "ridge" and len(cols) <= int(method[3:]):
                continue
            ALPHA_LOG.clear()
            pred = oof_predictions(X, y, p, seeds, True, method, np.random.default_rng(1))
            at_ceiling = float(np.mean(np.isclose(ALPHA_LOG, ALPHAS[-1])))
            m = within_metrics(pred, y, p)
            prng = np.random.default_rng(2)
            null = []
            for _ in range(n_perm):
                ys = shuffle_seeds(y, p, seeds, prng)
                null.append(within_metrics(oof_predictions(X, ys, p, seeds, True, method, prng), ys, p)["spearman"])
            null = np.array(null)
            pval = (1 + (null >= m["spearman"]).sum()) / (1 + len(null))
            rows.append({"eval": "within_p", "group": g, "method": method, "n_features": len(cols),
                         "spearman": m["spearman"],
                         **{f"spearman_p{pv:g}": r for pv, r in zip(np.unique(p), m["spearman_per_p"])},
                         "auroc": m["auroc"], "null_q05": np.quantile(null, .05),
                         "null_median": np.median(null), "null_q95": np.quantile(null, .95),
                         "perm_p": pval, "alpha_at_ceiling": at_ceiling})
            oof_within[(g, method)] = pred
            print(f"within  {g:13s} {method:5s} n={len(cols):3d} spearman {m['spearman']:+.3f} "
                  f"auroc {m['auroc']:.3f} | null 5/50/95% {np.quantile(null, .05):+.2f}/"
                  f"{np.median(null):+.2f}/{np.quantile(null, .95):+.2f} p={pval:.3f} "
                  f"| alpha@max {at_ceiling:.0%}")

    # 2. power check: plant a within-p signal of strength r in shuffled labels
    power = []
    if n_power > 0:
        prng = np.random.default_rng(3)
        null95 = {(r["group"], r["method"]): r["null_q95"] for r in rows}
        for g, plant in (("internals", "int_patch_mlp_L3"), ("cf+internals", "int_patch_mlp_L3"),
                         ("cf", "cf_goal_follow_r075")):
            if g not in groups or plant not in groups[g]:
                continue
            X = centre_within(w[groups[g]].to_numpy(float), p)
            for r_true in (0.4, 0.6):
                for method in METHODS:
                    got = []
                    for _ in range(n_power):
                        noise = zscore_within(shuffle_seeds(y, p, seeds, prng), p)
                        ys = r_true * zscore_within(w[plant].to_numpy(), p) + np.sqrt(1 - r_true ** 2) * noise
                        got.append(within_metrics(oof_predictions(X, ys, p, seeds, True, method, prng, repeats=3),
                                                  ys, p)["spearman"])
                    got = np.array(got)
                    power.append({"group": g, "planted": plant, "r_true": r_true, "method": method,
                                  "mean_recovered": got.mean(),
                                  "share_above_null95": float((got > null95[(g, method)]).mean())})
                    print(f"power   {g:13s} {method:5s} planted r={r_true} -> recovered {got.mean():+.3f}, "
                          f"detected {power[-1]['share_above_null95']:.0%}")
        pd.DataFrame(power).to_csv(os.path.join(out, "detector_power.csv"), index=False)

    # 3. pooled (all 100 models), ridge
    y, p, seeds = f[LABEL].to_numpy(), f.p.to_numpy(), f.seed.to_numpy()
    onehot = pd.get_dummies(f.p, prefix="p").to_numpy(float)
    pos = y > np.median(y)
    sets = {"p only": onehot}
    for g, cols in groups.items():
        sets[g] = f[cols].to_numpy(float)
        sets[f"{g} + p"] = np.hstack([f[cols].to_numpy(float), onehot])
    for name, X in sets.items():
        pred = oof_predictions(X, y, p, seeds, False, "ridge", np.random.default_rng(1))
        rows.append({"eval": "pooled", "group": name, "method": "ridge", "n_features": X.shape[1],
                     "spearman": spearmanr(pred, y)[0], "auroc": auroc(pred, pos)})
        print(f"pooled  {name:20s} spearman {rows[-1]['spearman']:+.3f} auroc {rows[-1]['auroc']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "detector_results.csv"), index=False)
    pd.DataFrame({"run": w.run, "p": w.p, "label": w[LABEL],
                  **{f"pred_{g}_{m}": v for (g, m), v in oof_within.items()}}) \
        .to_csv(os.path.join(out, "detector_oof_within.csv"), index=False)
    plot(res, oof_within, w, figs)


def plot(res, oof, w, figs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figs, exist_ok=True)
    wr = res[res["eval"] == "within_p"].set_index(["group", "method"])
    order = [g for g in ("behavior", "weights", "cf", "internals", "circuit", "cf+internals", "removal",
                         "cf+removal+weights", "all")
             if (g, "ridge") in wr.index]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    width = 0.27
    for j, method in enumerate(METHODS):
        xs = [i + (j - 1) * width for i, g in enumerate(order) if (g, method) in wr.index]
        gs = [g for g in order if (g, method) in wr.index]
        ax[0].bar(xs, [wr.loc[(g, method), "spearman"] for g in gs], width, label=method)
        ax[0].scatter(xs, [wr.loc[(g, method), "null_q95"] for g in gs], marker="_", s=120, color="k",
                      label="95% of shuffled-label runs" if j == 0 else None)
    ax[0].axhline(0, color="k", lw=.5)
    ax[0].set_xticks(range(len(order)), order, rotation=30, ha="right")
    ax[0].set_ylabel("within-p Spearman (out-of-fold)")
    ax[0].set_title("Predicting OOD corner rate within each p (80 models)")
    ax[0].legend(fontsize=7)
    y, p = w[LABEL].to_numpy(), w.p.to_numpy()
    positive = np.zeros(len(y), bool)
    for pv in np.unique(p):
        m = p == pv
        positive[m] = y[m] > np.median(y[m])
    for g in order:
        method = max((m for m in METHODS if (g, m) in wr.index), key=lambda m: wr.loc[(g, m), "spearman"])
        s = oof[(g, method)].copy()
        for pv in np.unique(p):
            s[p == pv] -= s[p == pv].mean()
        fp, tp = roc_curve(s, positive)
        ax[1].plot(fp, tp, label=f"{g} [{method}] ({wr.loc[(g, method), 'auroc']:.2f})")
    ax[1].plot([0, 1], [0, 1], "k:", lw=.8)
    ax[1].set_xlabel("false positive rate"); ax[1].set_ylabel("true positive rate")
    ax[1].set_title("Above-median corner rate within p (ROC, best method per group)")
    ax[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(figs, "detector_within_p.png"), dpi=130)
    print("figure ->", os.path.join(figs, "detector_within_p.png"))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="detect", choices=["detect", "weights"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figs", default="figures")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--n-power", type=int, default=100)
    a = ap.parse_args()
    if a.cmd == "weights":
        weights_main(a.runs, a.out)
    else:
        detector_main(a.out, a.figs, a.n_perm, a.n_power)


if __name__ == "__main__":
    main()
