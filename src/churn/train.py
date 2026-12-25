"""Step 4: train, tune and compare several classifiers with a leak-free pipeline."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .features import build_preprocessor, split_columns


def candidate_models(seed: int, pos_weight: float) -> dict:
    """Model zoo with hyper-parameter search spaces (prefix m__ = model step)."""
    return {
        "Baseline (majority)": (DummyClassifier(strategy="prior"), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced", solver="liblinear", random_state=seed),
            {"m__C": loguniform(1e-3, 1e2), "m__penalty": ["l1", "l2"]}),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=seed),
            {"m__max_depth": randint(3, 20), "m__min_samples_leaf": randint(1, 30),
             "m__criterion": ["gini", "entropy"]}),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced_subsample", n_jobs=1, random_state=seed),
            {"m__n_estimators": randint(200, 600), "m__max_depth": [None, 8, 12, 16, 24],
             "m__min_samples_leaf": randint(1, 8), "m__max_features": ["sqrt", 0.3, 0.5]}),
        "SVM (RBF)": (
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=seed),
            {"m__C": loguniform(1e-1, 1e2), "m__gamma": loguniform(1e-3, 1e0)}),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", scale_pos_weight=pos_weight, n_jobs=1,
                          random_state=seed, tree_method="hist"),
            {"m__n_estimators": randint(200, 800), "m__max_depth": randint(3, 10),
             "m__learning_rate": loguniform(0.01, 0.3), "m__subsample": uniform(0.6, 0.4),
             "m__colsample_bytree": uniform(0.5, 0.5), "m__min_child_weight": randint(1, 8),
             "m__reg_lambda": loguniform(1e-2, 10)}),
        "LightGBM": (
            LGBMClassifier(class_weight="balanced", random_state=seed, n_jobs=1, verbose=-1),
            {"m__n_estimators": randint(200, 800), "m__num_leaves": randint(15, 127),
             "m__learning_rate": loguniform(0.01, 0.3), "m__subsample": uniform(0.6, 0.4),
             "m__subsample_freq": [1], "m__colsample_bytree": uniform(0.5, 0.5),
             "m__min_child_samples": randint(5, 50)}),
    }


def cv_splitter(cfg: dict, grouped: bool = True):
    """Stratified CV that keeps near-duplicate customers in the same fold (see data.near_duplicate_groups)."""
    k, seed = cfg["model_selection"]["cv_folds"], cfg["seed"]
    return StratifiedGroupKFold(k, shuffle=True, random_state=seed) if grouped else StratifiedKFold(k, shuffle=True, random_state=seed)


def make_pipeline(X: pd.DataFrame, model) -> Pipeline:
    nums, cats = split_columns(X)
    return Pipeline([("prep", build_preprocessor(nums, cats)), ("m", model)])


def test_metrics(y, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
        "f1": f1_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0), "accuracy": accuracy_score(y, pred),
        "brier": brier_score_loss(y, proba),
    }


def tune_all(X_train, y_train, X_test, y_test, cfg: dict, out_dir: Path, groups=None, models: dict | None = None):
    """Randomized search with stratified CV for every model; save each best pipeline.

    Returns (comparison table, dict of fitted best pipelines).
    """
    seed, ms = cfg["seed"], cfg["model_selection"]
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    models = models or candidate_models(seed, pos_weight)
    cv = cv_splitter(cfg, grouped=groups is not None)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, fitted = [], {}
    for name, (est, space) in models.items():
        t0 = time.time()
        pipe = make_pipeline(X_train, est)
        if space:
            search = RandomizedSearchCV(pipe, space, n_iter=ms["n_iter"], scoring=ms["scoring"],
                                        cv=cv, random_state=seed, n_jobs=-1, refit=True)
            search.fit(X_train, y_train, groups=groups)
            best, cv_score, params = search.best_estimator_, search.best_score_, search.best_params_
            cv_std = float(search.cv_results_["std_test_score"][search.best_index_])
        else:
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=ms["scoring"], groups=groups)
            best, cv_score, cv_std, params = pipe.fit(X_train, y_train), scores.mean(), scores.std(), {}
        proba = best.predict_proba(X_test)[:, 1]
        row = {"model": name, f"cv_{ms['scoring']}": cv_score, "cv_std": cv_std,
               **{f"test_{k}": v for k, v in test_metrics(y_test, proba).items()},
               "fit_seconds": round(time.time() - t0, 1)}
        rows.append(row)
        fitted[name] = best
        slug = name.lower().split(" (")[0].replace(" ", "_")
        joblib.dump(best, out_dir / f"{slug}.joblib")
        with open(out_dir / f"{slug}_params.json", "w") as f:
            json.dump({k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}, f, indent=2)
        print(f"  {name:22s} CV {ms['scoring']}={cv_score:.4f}  test ROC-AUC={row['test_roc_auc']:.4f}  ({row['fit_seconds']}s)")
    table = pd.DataFrame(rows).set_index("model").sort_values(f"cv_{ms['scoring']}", ascending=False)
    return table, fitted


def oof_proba(pipe, X, y, cfg, groups=None) -> np.ndarray:
    """Out-of-fold probabilities on the training set (used to pick the threshold)."""
    cv = cv_splitter(cfg, grouped=groups is not None)
    return cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=-1, groups=groups)[:, 1]


def leakage_effect(pipe, X, y, groups, cfg) -> pd.DataFrame:
    """Same model, two CV schemes: random folds vs near-duplicate-aware group folds."""
    rows = {}
    for label, grouped in [("Random stratified K-fold (naive)", False), ("Stratified GROUP K-fold (leak-aware)", True)]:
        cv = cv_splitter(cfg, grouped)
        out = {}
        for metric in ["roc_auc", "average_precision", "f1"]:
            s = cross_val_score(pipe, X, y, cv=cv, scoring=metric, groups=groups if grouped else None, n_jobs=-1)
            out[metric] = s.mean()
            out[f"{metric}_std"] = s.std()
        rows[label] = out
    return pd.DataFrame(rows).T


def write_model_card(path: Path, name: str, threshold: float, metrics: dict, cfg: dict, features: list[str]):
    import lightgbm
    import xgboost
    card = {
        "model": name, "decision_threshold": threshold, "test_metrics": metrics,
        "features": features, "config": cfg,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(path, "w") as f:
        json.dump(card, f, indent=2, default=float)
