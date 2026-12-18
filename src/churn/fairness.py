"""Step 5: bias audit across sensitive groups and mitigation experiments."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.base import clone
from sklearn.metrics import precision_score, roc_auc_score

from .viz import SERIES, save


def _auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan


def group_report(y, proba, threshold, sensitive: pd.Series) -> pd.DataFrame:
    pred = (np.asarray(proba) >= threshold).astype(int)
    mf = MetricFrame(
        metrics={"selection_rate": selection_rate, "TPR (recall)": true_positive_rate,
                 "FPR": false_positive_rate, "FNR": false_negative_rate,
                 "precision": lambda a, b: precision_score(a, b, zero_division=0)},
        y_true=y, y_pred=pred, sensitive_features=sensitive)
    tab = mf.by_group.copy()
    tab["AUC"] = [_auc(np.asarray(y)[sensitive.values == g], np.asarray(proba)[sensitive.values == g])
                  for g in tab.index]
    tab["n"] = sensitive.value_counts().reindex(tab.index).values
    tab["base_churn_rate"] = pd.Series(np.asarray(y)).groupby(sensitive.values).mean().reindex(tab.index).values
    return tab


def fairness_summary(y, proba, threshold, S: pd.DataFrame, di_min: float = 0.8) -> pd.DataFrame:
    """One row per sensitive attribute with the three headline fairness metrics."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    rows = []
    for col in S.columns:
        s = S[col].astype(str)
        dpd = demographic_parity_difference(y, pred, sensitive_features=s)
        di = demographic_parity_ratio(y, pred, sensitive_features=s)
        eod = equalized_odds_difference(y, pred, sensitive_features=s)
        eo_lo, eo_hi = bootstrap_ci(y, pred, s, equalized_odds_difference)
        di_lo, di_hi = bootstrap_ci(y, pred, s, demographic_parity_ratio)
        rows.append({"attribute": col, "demographic_parity_diff": dpd, "disparate_impact_ratio": di,
                     "DI 95% CI": f"{di_lo:.2f}-{di_hi:.2f}", "equalized_odds_diff": eod,
                     "EO 95% CI": f"{eo_lo:.2f}-{eo_hi:.2f}", "smallest_group_n": int(s.value_counts().min()),
                     "passes_4/5_rule": bool(di >= di_min), "eod_below_0.1": bool(eod < 0.1)})
    return pd.DataFrame(rows).set_index("attribute")


def group_plot(reports: dict[str, pd.DataFrame], fig_dir: Path, name="18_fairness_by_group"):
    fig, axes = plt.subplots(1, len(reports), figsize=(3.6 * len(reports), 3.4), sharey=True)
    metrics = ["selection_rate", "TPR (recall)", "FPR"]
    for ax, (attr, tab) in zip(np.atleast_1d(axes), reports.items()):
        x = np.arange(len(tab))
        w = 0.26
        for i, m in enumerate(metrics):
            ax.bar(x + (i - 1) * w, tab[m], width=w - 0.02, color=SERIES[i], label=m)
        ax.set_xticks(x, [f"{g}\n(n={n})" for g, n in zip(tab.index.astype(str), tab["n"])])
        ax.set_title(attr, fontsize=10)
        ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("Rate")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Model behaviour by sensitive group (test set, business threshold)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, name, fig_dir)


class _ScoreAsProba:
    """Tiny prefit 'estimator' whose input is already a churn score.

    Lets fairlearn's ThresholdOptimizer learn group-specific thresholds from
    out-of-fold TRAIN scores, without refitting (or overfitting) the real model.
    """

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        p = np.asarray(X, dtype=float).reshape(-1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (np.asarray(X, dtype=float).reshape(-1) >= 0.5).astype(int)


def fit_threshold_optimizer(p_oof, y_oof, s_train: pd.Series, constraint: str = "equalized_odds", seed: int = 0):
    """Post-processing mitigation (Hardt et al. 2016) via fairlearn.ThresholdOptimizer."""
    from fairlearn.postprocessing import ThresholdOptimizer
    to = ThresholdOptimizer(estimator=_ScoreAsProba(), constraints=constraint, objective="balanced_accuracy_score",
                            prefit=True, predict_method="predict_proba")
    to.fit(pd.DataFrame({"score": p_oof}), np.asarray(y_oof), sensitive_features=s_train.values)
    return to


def predict_threshold_optimizer(to, proba, s: pd.Series, seed: int = 0):
    return np.asarray(to.predict(pd.DataFrame({"score": proba}), sensitive_features=s.values, random_state=seed)).astype(int)


def bootstrap_ci(y, pred, s: pd.Series, fn, n: int = 500, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of a fairness metric; small groups give wide intervals."""
    rng = np.random.default_rng(seed)
    y, pred, sv = np.asarray(y), np.asarray(pred), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        try:
            vals.append(fn(y[i], pred[i], sensitive_features=sv[i]))
        except Exception:
            continue
    return tuple(np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def reweight(y: pd.Series, s: pd.Series) -> np.ndarray:
    """Pre-processing mitigation (Kamiran & Calders): weight = P(group)P(label)/P(group,label)."""
    df = pd.DataFrame({"y": y.values, "s": s.values})
    pg = df.s.value_counts(normalize=True)
    py = df.y.value_counts(normalize=True)
    pgy = df.groupby(["s", "y"]).size() / len(df)
    return df.apply(lambda r: pg[r.s] * py[r.y] / pgy[(r.s, r.y)], axis=1).values


def fit_reweighted(pipe, X, y, s, seed):
    p = clone(pipe)
    p.fit(X, y, m__sample_weight=reweight(y, s))
    return p


def metrics_at(y, pred, s: pd.Series, proba=None) -> dict:
    y = np.asarray(y)
    out = {
        "recall": true_positive_rate(y, pred), "precision": precision_score(y, pred, zero_division=0),
        "DP diff": demographic_parity_difference(y, pred, sensitive_features=s),
        "DI ratio": demographic_parity_ratio(y, pred, sensitive_features=s),
        "EO diff": equalized_odds_difference(y, pred, sensitive_features=s),
    }
    if proba is not None:
        out["roc_auc"] = roc_auc_score(y, proba)
    return out
