"""Step 3: applied exploratory data analysis. Every function saves a figure and returns a table."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .viz import CHURNED, DIV_CMAP, RETAINED, TEXT2, save

PALETTE = {0: RETAINED, 1: CHURNED}


def target_balance(df, target, fig_dir: Path):
    counts = df[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(["Retained (0)", "Churned (1)"], counts.values, color=[RETAINED, CHURNED], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / counts.sum():.1%})",
                ha="center", va="bottom", color=TEXT2, fontsize=9)
    ax.set_ylabel("Customers")
    ax.set_ylim(0, counts.max() * 1.25)
    ax.set_title("Class balance: about 1 in 6 customers churn")
    save(fig, "01_class_balance", fig_dir)
    return counts.to_frame("customers").assign(share=lambda d: d.customers / d.customers.sum())


def missing_plot(df, fig_dir: Path):
    miss = df.isna().mean().sort_values()
    miss = miss[miss > 0] * 100
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(miss.index, miss.values, color=RETAINED, height=0.6)
    for i, v in enumerate(miss.values):
        ax.text(v + 0.1, i, f"{v:.1f}%", va="center", color=TEXT2, fontsize=9)
    ax.set_xlabel("% of rows missing")
    ax.set_title("Missing values by feature")
    save(fig, "02_missing_values", fig_dir)


def numeric_distributions(df, target, cols, fig_dir: Path):
    n = len(cols)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.8 * nrows))
    for ax, col in zip(axes.flat, cols):
        for k, color in PALETTE.items():
            sns.histplot(df.loc[df[target] == k, col].dropna(), ax=ax, color=color, stat="density",
                         element="step", fill=True, alpha=0.25, common_norm=False, bins=25,
                         label="Churned" if k else "Retained")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Numeric feature distributions by churn status", fontweight="bold")
    fig.tight_layout()
    save(fig, "03_numeric_distributions", fig_dir)


def outlier_boxplots(df, cols, fig_dir: Path):
    z = (df[cols] - df[cols].median()) / (df[cols].quantile(0.75) - df[cols].quantile(0.25)).replace(0, 1)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot([z[c].dropna() for c in cols], tick_labels=cols, vert=True, widths=0.5,
               flierprops=dict(marker="o", markersize=3, markerfacecolor=CHURNED, markeredgecolor="none", alpha=0.6),
               medianprops=dict(color=RETAINED, linewidth=2))
    ax.set_ylabel("Robust z-score (value - median) / IQR")
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.set_title("Outliers: points beyond the whiskers are capped at the IQR fences in the pipeline")
    save(fig, "04_outliers_boxplot", fig_dir)


def churn_rate_by_category(df, target, cols, fig_dir: Path):
    n = len(cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows))
    overall = df[target].mean()
    rows = []
    for ax, col in zip(axes.flat, cols):
        g = df.groupby(col)[target].agg(["mean", "size"]).sort_values("mean")
        ax.barh(g.index.astype(str), g["mean"] * 100, color=CHURNED, height=0.6)
        ax.axvline(overall * 100, color=TEXT2, linestyle="--", linewidth=1)
        for i, (m, s) in enumerate(zip(g["mean"], g["size"])):
            ax.text(m * 100 + 0.5, i, f"{m:.0%} (n={s:,})", va="center", fontsize=8, color=TEXT2)
        ax.set_xlim(0, max(g["mean"].max() * 100 * 1.45, 5))
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("Churn rate %")
        # Chi-square test of independence
        chi2, p, *_ = stats.chi2_contingency(pd.crosstab(df[col], df[target]))
        rows.append({"feature": col, "chi2": chi2, "p_value": p,
                     "max_rate": g["mean"].max(), "min_rate": g["mean"].min()})
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"Churn rate by category (dashed line = overall {overall:.1%})", fontweight="bold")
    fig.tight_layout()
    save(fig, "05_churn_rate_by_category", fig_dir)
    return pd.DataFrame(rows).set_index("feature").sort_values("chi2", ascending=False)


def correlation_heatmap(df, cols, fig_dir: Path):
    corr = df[cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, mask=mask, cmap=DIV_CMAP, center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 7}, linewidths=0.5, linecolor="white", cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title("Spearman correlation (numeric features + Churn)")
    save(fig, "06_correlation_heatmap", fig_dir)
    return corr


def tenure_churn_curve(df, target, fig_dir: Path):
    g = df.dropna(subset=["Tenure"]).groupby("Tenure")[target].agg(["mean", "size"])
    g = g[g["size"] >= 20]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(g.index, g["mean"] * 100, color=CHURNED, marker="o", markersize=4)
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Churn rate %")
    ax.set_title("Churn is concentrated in the first months of tenure")
    save(fig, "07_churn_by_tenure", fig_dir)
    return g


def numeric_tests(df, target, cols):
    """Mann-Whitney U test + effect size (rank-biserial) per numeric feature."""
    rows = []
    for c in cols:
        a = df.loc[df[target] == 1, c].dropna()
        b = df.loc[df[target] == 0, c].dropna()
        u, p = stats.mannwhitneyu(a, b)
        rows.append({"feature": c, "median_churned": a.median(), "median_retained": b.median(),
                     "rank_biserial": 1 - 2 * u / (len(a) * len(b)), "p_value": p})
    return pd.DataFrame(rows).set_index("feature").sort_values("rank_biserial", key=np.abs, ascending=False)


def hopkins(X: np.ndarray, m: int | None = None, seed: int = 0) -> float:
    """Hopkins statistic for clustering tendency (~0.5 random, ->1 clustered)."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    n, d = X.shape
    m = m or max(int(0.1 * n), 10)
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    idx = rng.choice(n, m, replace=False)
    w = nn.kneighbors(X[idx], 2)[0][:, 1]
    U = rng.uniform(X.min(0), X.max(0), (m, d))
    u = nn.kneighbors(U, 1)[0][:, 0]
    return float(u.sum() / (u.sum() + w.sum()))
