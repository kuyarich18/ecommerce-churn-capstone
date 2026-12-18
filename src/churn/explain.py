"""Step 5: explain the final model with SHAP (global + local), PDP/ICE and LIME."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

from .viz import CHURNED, RETAINED, TEXT2, save


def _prep_and_model(pipe):
    return pipe.named_steps["prep"], pipe.named_steps["m"]


def shap_values(pipe, X: pd.DataFrame, seed: int, n: int = 1000):
    prep, model = _prep_and_model(pipe)
    Xs = X.sample(min(n, len(X)), random_state=seed)
    Xt = pd.DataFrame(prep.transform(Xs), columns=prep.get_feature_names_out(), index=Xs.index)
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer(Xt)
    except Exception:  # non-tree model fallback
        bg = shap.sample(Xt, 100, random_state=seed)
        explainer = shap.Explainer(lambda a: model.predict_proba(a)[:, 1], bg)
        sv = explainer(Xt)
    if sv.values.ndim == 3:  # some explainers return both classes
        sv = sv[:, :, 1]
    return sv, Xt


def shap_plots(sv, fig_dir: Path, top: int = 15):
    plt.figure()
    shap.plots.beeswarm(sv, max_display=top, show=False, plot_size=(8, 6))
    plt.title("SHAP summary: how each feature pushes churn risk", fontweight="bold")
    save(plt.gcf(), "12_shap_beeswarm", fig_dir)
    plt.figure()
    shap.plots.bar(sv, max_display=top, show=False)
    plt.gcf().set_size_inches(8, 6)
    plt.title("Mean |SHAP|: global feature importance", fontweight="bold")
    save(plt.gcf(), "13_shap_importance", fig_dir)
    imp = pd.Series(np.abs(sv.values).mean(0), index=sv.feature_names).sort_values(ascending=False)
    return imp


def shap_dependence(sv, features: list[str], fig_dir: Path):
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 3.8))
    for ax, f in zip(np.atleast_1d(axes), features):
        shap.plots.scatter(sv[:, f], ax=ax, show=False, color=RETAINED, dot_size=8, alpha=0.5)
        ax.axhline(0, color=TEXT2, linewidth=0.8)
        ax.set_title(f, fontsize=10)
    fig.suptitle("SHAP dependence: effect of a feature's value on churn log-odds", fontweight="bold")
    fig.tight_layout()
    save(fig, "14_shap_dependence", fig_dir)


def shap_waterfall(sv, idx: int, fig_dir: Path, name: str = "15_shap_waterfall_customer"):
    plt.figure()
    shap.plots.waterfall(sv[idx], max_display=12, show=False)
    plt.gcf().set_size_inches(8, 5.5)
    plt.title("Why this customer was flagged (local SHAP explanation)", fontweight="bold")
    save(plt.gcf(), name, fig_dir)


def pdp_ice(pipe, X: pd.DataFrame, features: list[str], seed: int, fig_dir: Path):
    Xs = X.sample(min(800, len(X)), random_state=seed)
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 3.8))
    PartialDependenceDisplay.from_estimator(
        pipe, Xs, features, kind="both", subsample=80, random_state=seed, ax=axes,
        ice_lines_kw={"color": RETAINED, "alpha": 0.12, "linewidth": 0.6},
        pd_line_kw={"color": CHURNED, "linewidth": 2.5})
    fig.suptitle("Partial dependence (orange) with individual ICE curves (blue)", fontweight="bold")
    fig.tight_layout()
    save(fig, "16_pdp_ice", fig_dir)


def permutation(pipe, X, y, seed, scoring="average_precision"):
    r = permutation_importance(pipe, X, y, n_repeats=10, random_state=seed, scoring=scoring, n_jobs=-1)
    return pd.DataFrame({"mean": r.importances_mean, "std": r.importances_std},
                        index=X.columns).sort_values("mean", ascending=False)


def lime_explanation(pipe, X_train: pd.DataFrame, row: pd.DataFrame, seed: int, fig_dir: Path):
    """LIME on the raw (pre-pipeline) feature space so explanations use business units."""
    from lime.lime_tabular import LimeTabularExplainer

    from .features import split_columns
    nums, cats = split_columns(X_train)
    cols = list(X_train.columns)
    enc = {c: {v: i for i, v in enumerate(sorted(X_train[c].dropna().unique()))} for c in cats}
    dec = {c: {i: v for v, i in m.items()} for c, m in enc.items()}

    def to_num(df):
        d = df.copy()
        for c in cats:
            d[c] = d[c].map(enc[c])
        return d.astype(float)

    def from_num(arr):
        d = pd.DataFrame(arr, columns=cols)
        for c in cats:
            d[c] = d[c].round().clip(0, len(dec[c]) - 1).astype(int).map(dec[c])
        return d

    train_num = to_num(X_train)
    train_num = train_num.fillna(train_num.median())
    explainer = LimeTabularExplainer(
        train_num.values, feature_names=cols, class_names=["Retained", "Churned"],
        categorical_features=[cols.index(c) for c in cats],
        categorical_names={cols.index(c): list(enc[c]) for c in cats},
        discretize_continuous=True, random_state=seed)
    r = to_num(row).fillna(train_num.median()).values[0]
    exp = explainer.explain_instance(r, lambda a: pipe.predict_proba(from_num(a)), num_features=10)
    fig = exp.as_pyplot_figure(label=1)
    for patch in fig.axes[0].patches:
        patch.set_color(CHURNED if patch.get_width() > 0 else RETAINED)
    fig.set_size_inches(8, 4.5)
    fig.axes[0].set_title("LIME: local drivers for the same customer (orange = raises churn risk)", fontweight="bold")
    save(fig, "17_lime_customer", fig_dir)
    return exp.as_list(label=1)
