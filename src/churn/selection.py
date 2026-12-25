"""Step 3: feature selection (filter, embedded, wrapper) and dimensionality reduction (PCA, t-SNE)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFECV, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline

from .features import build_preprocessor, split_columns
from .viz import CHURNED, RETAINED, TEXT2, save


def transformed(X_train, y_train):
    """Fit the preprocessor on train only and return (matrix, feature names, fitted preprocessor)."""
    nums, cats = split_columns(X_train)
    prep = build_preprocessor(nums, cats).fit(X_train, y_train)
    return prep.transform(X_train), list(prep.get_feature_names_out()), prep


def mutual_information(Xt, y, names, seed, fig_dir: Path, top: int = 20):
    """Filter method: mutual information between each feature and churn."""
    mi = pd.Series(mutual_info_classif(Xt, y, random_state=seed), index=names).sort_values()
    show = mi.tail(top)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(show.index, show.values, color=RETAINED, height=0.6)
    ax.set_xlabel("Mutual information with Churn (nats)")
    ax.set_title(f"Filter method: top {top} features by mutual information")
    save(fig, "08_mutual_information", fig_dir)
    return mi.sort_values(ascending=False)


def l1_embedded(Xt, y, names, seed, fig_dir: Path, folds: int = 5, groups=None):
    """Embedded method: L1-regularized logistic regression drives weak coefficients to zero.

    C is chosen with the one-standard-error rule: the strongest penalty whose CV
    PR-AUC is within one standard error of the best, i.e. the sparsest model that
    is statistically as good as the best one.
    """
    cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    Cs = np.logspace(-3.5, 0, 15)
    res = []
    for C in Cs:
        lr = LogisticRegression(penalty="l1", C=C, solver="liblinear", class_weight="balanced",
                                random_state=seed, max_iter=3000)
        sc = cross_val_score(lr, Xt, y, cv=cv, scoring="average_precision", groups=groups)
        nz = int((lr.fit(Xt, y).coef_ != 0).sum())
        res.append((C, sc.mean(), sc.std() / np.sqrt(folds), nz))
    res = pd.DataFrame(res, columns=["C", "cv_pr_auc", "se", "n_nonzero"])
    best = res.loc[res.cv_pr_auc.idxmax()]
    C_1se = res.loc[res.cv_pr_auc >= best.cv_pr_auc - best.se, "C"].min()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.errorbar(res.C, res.cv_pr_auc, yerr=res.se, color=RETAINED, marker="o", markersize=4, capsize=2)
    ax.set_xscale("log")
    ax.axvline(C_1se, color=CHURNED, linestyle="--", linewidth=1)
    n_sel = int(res.loc[res.C == C_1se, "n_nonzero"].iloc[0])
    ax.annotate(f"1-SE choice: C={C_1se:.4f}, {n_sel} features", (C_1se, best.cv_pr_auc),
                xytext=(8, -40), textcoords="offset points", fontsize=9, color=TEXT2)
    ax.set_xlabel("C (inverse regularization strength, log scale)")
    ax.set_ylabel("CV PR-AUC")
    ax.set_title("Embedded method: L1 logistic regression path")
    save(fig, "09b_l1_path", fig_dir)
    lr = LogisticRegression(penalty="l1", C=C_1se, solver="liblinear", class_weight="balanced",
                            random_state=seed, max_iter=3000).fit(Xt, y)
    coef = pd.Series(lr.coef_[0], index=names)
    return coef[coef.abs().sort_values(ascending=False).index], float(C_1se), res


def rfecv_wrapper(Xt, y, names, seed, fig_dir: Path, folds: int = 5, groups=None):
    """Wrapper method: recursive feature elimination with CV (logistic regression)."""
    cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    est = LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=3000, random_state=seed)
    rfe = RFECV(est, step=1, cv=cv, scoring="average_precision", min_features_to_select=3, n_jobs=-1).fit(Xt, y, groups=groups)
    scores = rfe.cv_results_["mean_test_score"]
    n_feats = np.arange(3, 3 + len(scores))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(n_feats, scores, color=RETAINED)
    ax.axvline(rfe.n_features_, color=CHURNED, linestyle="--", linewidth=1)
    ax.annotate(f"best: {rfe.n_features_} features", (rfe.n_features_, scores.max()),
                xytext=(8, -14), textcoords="offset points", color=TEXT2, fontsize=9)
    ax.set_xlabel("Number of features kept")
    ax.set_ylabel("CV PR-AUC")
    ax.set_title("Wrapper method: RFECV with logistic regression")
    save(fig, "09_rfecv", fig_dir)
    return [n for n, keep in zip(names, rfe.support_) if keep]


def pca_analysis(Xt, y, names, fig_dir: Path, var_target: float = 0.90):
    pca = PCA().fit(Xt)
    cum = np.cumsum(pca.explained_variance_ratio_)
    k = int(np.searchsorted(cum, var_target) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    ax.bar(range(1, len(cum) + 1), pca.explained_variance_ratio_ * 100, color=RETAINED, width=0.7, label="per component")
    ax.plot(range(1, len(cum) + 1), cum * 100, color=CHURNED, marker="o", markersize=3, label="cumulative")
    ax.axhline(var_target * 100, color=TEXT2, linestyle="--", linewidth=1)
    ax.axvline(k, color=TEXT2, linestyle=":", linewidth=1)
    ax.annotate(f"{k} components explain {var_target:.0%}", (k, var_target * 100), xytext=(6, -16),
                textcoords="offset points", fontsize=9, color=TEXT2)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("% variance explained")
    ax.set_title("PCA scree plot")
    ax.legend(loc="center right")
    Z = pca.transform(Xt)[:, :2]
    ax = axes[1]
    yv = np.asarray(y)
    for lab, color, name in [(0, RETAINED, "Retained"), (1, CHURNED, "Churned")]:
        ax.scatter(Z[yv == lab, 0], Z[yv == lab, 1], s=9, alpha=0.45, color=color, label=name,
                   edgecolors="white", linewidths=0.2)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title("Customers projected on the first two components")
    ax.legend(markerscale=2)
    fig.tight_layout()
    save(fig, "10_pca", fig_dir)
    loadings = pd.DataFrame(pca.components_[:3].T, index=names, columns=["PC1", "PC2", "PC3"])
    return k, cum, loadings


def tsne_plot(Xt, y, seed, fig_dir: Path, n: int = 3000):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Xt), min(n, len(Xt)), replace=False)
    Z = TSNE(n_components=2, perplexity=35, init="pca", random_state=seed).fit_transform(Xt[idx])
    yv = np.asarray(y)[idx]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for lab, color, name in [(0, RETAINED, "Retained"), (1, CHURNED, "Churned")]:
        ax.scatter(Z[yv == lab, 0], Z[yv == lab, 1], s=8, alpha=0.5, color=color, label=name,
                   edgecolors="white", linewidths=0.2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("t-SNE map: churners form local pockets rather than one cluster")
    ax.legend(markerscale=2)
    save(fig, "11_tsne", fig_dir)


def compare_feature_sets(X_train, y_train, sets: dict[str, list[str] | None], k_pca: int, seed: int, folds: int = 5, groups=None):
    """CV PR-AUC of the same logistic model on each feature set and on PCA components."""
    from sklearn.compose import ColumnTransformer
    nums, cats = split_columns(X_train)
    cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    lr = LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=3000, random_state=seed)
    rows = []
    for label, keep in sets.items():
        steps = [("prep", build_preprocessor(nums, cats))]
        if keep is not None:
            steps.append(("select", ColumnTransformer([("k", "passthrough", keep)], verbose_feature_names_out=False)))
        steps.append(("m", lr))
        pipe = Pipeline(steps).set_output(transform="pandas")
        s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision", groups=groups)
        rows.append({"feature set": label, "n_features": len(keep) if keep else None,
                     "cv_pr_auc": s.mean(), "cv_std": s.std()})
    pipe = Pipeline([("prep", build_preprocessor(nums, cats)), ("pca", PCA(n_components=k_pca)), ("m", lr)])
    s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision", groups=groups)
    rows.append({"feature set": f"PCA ({k_pca} components)", "n_features": k_pca, "cv_pr_auc": s.mean(), "cv_std": s.std()})
    return pd.DataFrame(rows).set_index("feature set")
