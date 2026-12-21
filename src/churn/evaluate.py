"""Step 4 figures: model comparison, ROC/PR curves, confusion matrix, value curve, learning curve."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, learning_curve

from .viz import CHURNED, RETAINED, SERIES, TEXT2, save


def comparison_plot(table: pd.DataFrame, cv_col: str, fig_dir: Path):
    t = table.sort_values(cv_col)
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(t))
    ax.barh(y + 0.18, t[cv_col], height=0.34, color=RETAINED, xerr=t["cv_std"],
            error_kw={"ecolor": TEXT2, "elinewidth": 0.8}, label="CV PR-AUC (train, 5-fold)")
    ax.barh(y - 0.18, t["test_pr_auc"], height=0.34, color=CHURNED, label="Test PR-AUC (held out)")
    ax.set_yticks(y, t.index)
    ax.set_xlim(0, 1.08)
    for i, v in enumerate(t["test_pr_auc"]):
        ax.text(v + 0.01, i - 0.18, f"{v:.3f}", va="center", fontsize=8, color=TEXT2)
    ax.set_xlabel("PR-AUC (higher is better; baseline = churn rate)")
    ax.set_title("Model comparison")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "19_model_comparison", fig_dir)


def roc_pr_curves(fitted: dict, X_test, y_test, fig_dir: Path, names: list[str]):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for i, name in enumerate(names):
        p = fitted[name].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, p)
        prec, rec, _ = precision_recall_curve(y_test, p)
        c = SERIES[i % len(SERIES)]
        axes[0].plot(fpr, tpr, color=c, label=name, linewidth=1.8)
        axes[1].plot(rec, prec, color=c, label=name, linewidth=1.8)
    axes[0].plot([0, 1], [0, 1], color=TEXT2, linestyle="--", linewidth=1)
    axes[1].axhline(np.mean(y_test), color=TEXT2, linestyle="--", linewidth=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curves (test)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test)")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "20_roc_pr_curves", fig_dir)


def confusion(y_test, pred, fig_dir: Path, title: str):
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Retained", "Churned"],
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.grid(False)
    ax.set_title(title, fontsize=10)
    save(fig, "21_confusion_matrix", fig_dir)


def value_curve_plot(curve: pd.DataFrame, best_t: float, fig_dir: Path, per: str = "net_value_per_1000_customers",
                     currency: str = ""):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(curve.threshold, curve[per], color=RETAINED)
    ax.axvline(best_t, color=CHURNED, linestyle="--", linewidth=1)
    ax.axvline(0.5, color=TEXT2, linestyle=":", linewidth=1)
    ax.axhline(0, color=TEXT2, linewidth=0.8)
    best = curve.loc[(curve.threshold - best_t).abs().idxmin(), per]
    ax.annotate(f"chosen threshold {best_t:.2f}\n{currency} {best:,.0f} per 1,000 customers".replace("  ", " "), (best_t, best),
                xytext=(0.32, 0.35), textcoords="axes fraction", fontsize=9, color=TEXT2,
                arrowprops={"arrowstyle": "-", "color": TEXT2, "linewidth": 0.8})
    ax.set_xlabel("Decision threshold (contact customer if churn score >= threshold)")
    ax.set_ylabel(f"Net campaign value per 1,000 customers ({currency})" if currency else "Net campaign value per 1,000 customers")
    ax.set_title("Business value of the retention campaign vs threshold (test set)")
    save(fig, "22_value_curve", fig_dir)


def learning_curve_plot(pipe, X, y, seed: int, fig_dir: Path, groups=None):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    sizes, tr, te = learning_curve(pipe, X, y, cv=cv, scoring="average_precision",
                                   train_sizes=np.linspace(0.1, 1.0, 7), n_jobs=-1, random_state=seed, shuffle=True, groups=groups)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for scores, color, lab in [(tr, RETAINED, "training score"), (te, CHURNED, "cross-validation score")]:
        m, s = scores.mean(1), scores.std(1)
        ax.plot(sizes, m, color=color, marker="o", markersize=4, label=lab)
        ax.fill_between(sizes, m - s, m + s, color=color, alpha=0.15, linewidth=0)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("PR-AUC")
    ax.set_title("Learning curve of the final model (overfitting check)")
    ax.legend(loc="lower right")
    save(fig, "23_learning_curve", fig_dir)
    return pd.DataFrame({"train_size": sizes, "train": tr.mean(1), "cv": te.mean(1)})
