"""Run the whole capstone end to end: python -m churn.run_pipeline [--config path] [--fast]

Writes processed data, figures (reports/figures), tables (reports/tables),
trained models + configs (models/) and a machine-readable reports/results.json.
"""
from __future__ import annotations

import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import business, data, eda, evaluate, explain, fairness, selection, tracking, train
from .config import load_config, project_path
from .features import ENGINEERED, model_frame

warnings.filterwarnings("ignore")


def _tables_dir(cfg):
    d = project_path(cfg["paths"]["reports_dir"]) / "tables"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save(df: pd.DataFrame, name: str, cfg):
    df.to_csv(_tables_dir(cfg) / f"{name}.csv")
    return df


def _json_safe(o):
    """Make results strict JSON: numpy scalars -> Python, NaN/inf -> null."""
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


def main(config: str | None = None, fast: bool = False, raw_df: pd.DataFrame | None = None) -> dict:
    cfg = load_config(config)
    if fast:
        cfg["model_selection"]["n_iter"] = 3
        cfg["model_selection"]["cv_folds"] = 3
    seed, target = cfg["seed"], cfg["data"]["target"]
    np.random.seed(seed)
    fig_dir = project_path(cfg["paths"]["figures_dir"])
    models_dir = project_path(cfg["paths"]["models_dir"])
    R: dict = {}

    # ---------------- Step 2: data understanding ----------------
    print("[1/8] Loading and profiling data")
    raw = raw_df if raw_df is not None else data.load_raw(cfg)
    R["raw_shape"] = list(raw.shape)
    _save(data.data_dictionary(raw), "data_dictionary", cfg)
    _save(data.missing_report(raw), "missing_raw", cfg)
    _save(raw.describe().T, "describe_raw", cfg)
    df, clean_log = data.clean(raw, cfg["data"]["id_col"], target)
    R["cleaning"] = clean_log
    _save(data.outlier_report(df.drop(columns=[cfg["data"]["id_col"], target])), "outliers", cfg)
    out = project_path(cfg["data"]["processed_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    # ---------------- Step 3: EDA ----------------
    print("[2/8] EDA figures")
    num_cols = [c for c in df.select_dtypes(include=np.number).columns
                if c not in (target, cfg["data"]["id_col"]) and df[c].nunique() > 5]
    cat_cols = data.CATEGORICAL + ["CityTier", "SatisfactionScore", "Complain", "NumberOfDeviceRegistered"]
    eda.target_balance(df, target, fig_dir)
    eda.missing_plot(raw, fig_dir)
    eda.numeric_distributions(df, target, num_cols, fig_dir)
    eda.outlier_boxplots(df, num_cols, fig_dir)
    _save(eda.churn_rate_by_category(df, target, cat_cols, fig_dir), "chi2_categorical", cfg)
    heat_cols = list(dict.fromkeys(num_cols + ["CityTier", "SatisfactionScore", "Complain", "NumberOfDeviceRegistered", target]))
    corr = eda.correlation_heatmap(df, heat_cols, fig_dir)
    R["corr_with_churn"] = corr[target].drop(target).sort_values(key=np.abs, ascending=False).round(3).to_dict()
    eda.tenure_churn_curve(df, target, fig_dir)
    _save(eda.numeric_tests(df, target, num_cols), "mannwhitney_numeric", cfg)

    # ---------------- Leak-aware split ----------------
    X, y, S = model_frame(df, cfg)
    feat_cols = [c for c in df.columns if c not in (target, cfg["data"]["id_col"])]
    groups = data.near_duplicate_groups(df, feat_cols, cfg["data"]["near_dup_max_diff"])
    gs = pd.Series(groups).value_counts()
    R["near_duplicates"] = {"customers": len(df), "groups": len(gs), "largest_group": int(gs.max()),
                            "customers_in_multi_row_groups": int(gs[gs > 1].sum()),
                            "mixed_label_groups": int(df.groupby(groups)[target].nunique().gt(1).sum())}
    n_test_folds = int(round(1 / cfg["data"]["test_size"]))
    tr_idx, te_idx = next(StratifiedGroupKFold(n_test_folds, shuffle=True, random_state=seed).split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    S_tr, S_te, g_tr = S.iloc[tr_idx], S.iloc[te_idx], groups[tr_idx]
    R["split"] = {"train": len(X_tr), "test": len(X_te), "train_churn": float(y_tr.mean()),
                  "test_churn": float(y_te.mean()), "n_features_raw": X.shape[1], "engineered": ENGINEERED}

    # ---------------- Step 3: selection + dimensionality reduction ----------------
    print("[3/8] Feature selection and PCA")
    Xt, names, _ = selection.transformed(X_tr, y_tr)
    R["n_features_transformed"] = len(names)
    R["hopkins"] = eda.hopkins(Xt, seed=seed)
    mi = _save(selection.mutual_information(Xt, y_tr, names, seed, fig_dir).to_frame("mutual_info"), "mutual_information", cfg)
    l1, l1_C, l1_path = selection.l1_embedded(Xt, y_tr, names, seed, fig_dir, cfg["model_selection"]["cv_folds"], g_tr)
    _save(l1.to_frame("l1_coef"), "l1_coefficients", cfg)
    _save(l1_path, "l1_path", cfg)
    rfe_keep = selection.rfecv_wrapper(Xt, y_tr, names, seed, fig_dir, cfg["model_selection"]["cv_folds"], g_tr)
    k_pca, cum, loadings = selection.pca_analysis(Xt, y_tr, names, fig_dir)
    _save(loadings, "pca_loadings", cfg)
    selection.tsne_plot(Xt, y_tr, seed, fig_dir, n=1500 if fast else 3000)
    mi_top = list(mi.index[: max(10, len(names) // 2)])
    l1_keep = list(l1[l1.abs() > 1e-6].index)
    fs = selection.compare_feature_sets(X_tr, y_tr, {
        "All features": None, f"MI filter (top {len(mi_top)})": mi_top,
        f"L1 embedded ({len(l1_keep)})": l1_keep, f"RFECV wrapper ({len(rfe_keep)})": rfe_keep,
    }, k_pca, seed, cfg["model_selection"]["cv_folds"], g_tr)
    fs.loc["All features", "n_features"] = len(names)
    _save(fs, "feature_set_comparison", cfg)
    R["selection"] = {"l1_C": l1_C, "rfecv_kept": rfe_keep, "l1_kept": l1_keep, "l1_dropped": [n for n in names if n not in l1_keep],
                      "pca_components_90pct": k_pca, "comparison": fs.round(4).reset_index().to_dict("records")}

    # ---------------- Step 4: models ----------------
    print("[4/8] Training and tuning models")
    table, fitted = train.tune_all(X_tr, y_tr, X_te, y_te, cfg, models_dir, groups=g_tr)
    cv_col = f"cv_{cfg['model_selection']['scoring']}"
    _save(table.round(4), "model_comparison", cfg)
    evaluate.comparison_plot(table, cv_col, fig_dir)
    ranked = [m for m in table.index if not m.startswith("Baseline")]
    final_name = ranked[0]   # chosen on CV score, never on the test set
    final = fitted[final_name]
    evaluate.roc_pr_curves(fitted, X_te, y_te, fig_dir, ranked)
    R["models"] = table.round(4).reset_index().to_dict("records")
    R["final_model"] = final_name
    # Significance: is the winner really better than the next two models? (paired, group-aware bootstrap on test)
    sig = evaluate.paired_bootstrap(fitted, X_te, y_te, final_name, ranked[1:3], groups=groups[te_idx],
                                    n_boot=200 if fast else 2000, seed=seed)
    _save(sig.round(4).set_index("comparison"), "model_significance", cfg)
    R["model_significance"] = sig.round(4).to_dict("records")

    # ---------------- Threshold + business value ----------------
    print("[5/8] Threshold and business value")
    biz = cfg["business"]
    p_oof = train.oof_proba(final, X_tr, y_tr, cfg, g_tr)
    t_star = business.best_threshold(y_tr, p_oof, biz)
    p_te = final.predict_proba(X_te)[:, 1]
    pred = (p_te >= t_star).astype(int)
    m_default = train.test_metrics(y_te, p_te, 0.5)
    m_biz = train.test_metrics(y_te, p_te, t_star)
    evaluate.confusion(y_te, pred, fig_dir, f"{final_name} @ threshold {t_star:.2f}")
    curve = business.value_curve(y_te, p_te, biz)
    evaluate.value_curve_plot(curve, t_star, fig_dir, currency=biz.get("currency", ""))
    val = business.campaign_value(y_te, p_te, t_star, biz)
    base = business.baseline_strategies(y_te, biz)
    _save(base, "business_baselines", cfg)
    scale = biz["customers_per_year"] / len(y_te)
    R["threshold"] = t_star
    R["test_metrics_at_0.5"] = m_default
    R["test_metrics_at_threshold"] = m_biz
    R["business"] = {"test": val, "baselines": base.to_dict("index"),
                     "annual_net_value_estimate": val["net_value"] * scale,
                     "annual_contact_everyone": base.loc["contact everyone", "net_value"] * scale,
                     "assumptions": biz}
    lc = evaluate.learning_curve_plot(final, X_tr, y_tr, seed, fig_dir, g_tr)
    R["learning_curve_final"] = lc.round(4).to_dict("records")
    tr_auc = train.test_metrics(y_tr, final.predict_proba(X_tr)[:, 1])["pr_auc"]
    R["overfit_check"] = {"train_pr_auc": tr_auc, "cv_pr_auc": float(table.loc[final_name, cv_col]),
                          "test_pr_auc": m_default["pr_auc"]}

    # Leakage check: how much would a naive random split have flattered the model?
    leak = _save(train.leakage_effect(final, X, y, groups, cfg), "leakage_effect", cfg)
    R["leakage_effect"] = leak.round(4).reset_index().to_dict("records")

    # Save the deployable model + its card
    joblib.dump(final, models_dir / "final_model.joblib")
    train.write_model_card(models_dir / "model_card.json", final_name, t_star, m_biz, cfg, list(X.columns))

    # ---------------- Step 5: explainability ----------------
    print("[6/8] Explainability (SHAP, PDP/ICE, LIME, permutation)")
    sv, Xt_s = explain.shap_values(final, X_te, seed, n=600 if fast else 1000)
    shap_imp = _save(explain.shap_plots(sv, fig_dir).to_frame("mean_abs_shap"), "shap_importance", cfg)
    top_num = [f for f in shap_imp.index if f in X.columns and X[f].nunique() > 5][:3]
    explain.shap_dependence(sv, top_num, fig_dir)
    # Explain the highest-risk true churner in the SHAP sample
    risk = final.predict_proba(X_te.loc[Xt_s.index])[:, 1]
    yi = y_te.loc[Xt_s.index].values
    cand = np.where(yi == 1)[0]
    i_local = int(cand[np.argmax(risk[cand])]) if len(cand) else int(np.argmax(risk))
    explain.shap_waterfall(sv, i_local, fig_dir)
    explain.pdp_ice(final, X_te, top_num, seed, fig_dir)
    _save(explain.permutation(final, X_te, y_te, seed), "permutation_importance", cfg)
    cust = X_te.loc[[Xt_s.index[i_local]]]
    R["local_example"] = {"customer_row": cust.iloc[0].to_dict(), "risk": float(risk[i_local])}
    try:
        R["lime"] = explain.lime_explanation(final, X_tr, cust, seed, fig_dir)
    except Exception as e:  # LIME is optional
        R["lime_error"] = str(e)
    R["shap_top"] = shap_imp.head(10)["mean_abs_shap"].round(4).to_dict()

    # ---------------- Step 5: fairness ----------------
    print("[7/8] Fairness audit and mitigation")
    di_min = cfg["fairness"]["disparate_impact_min"]
    S_te_s, S_tr_s = S_te.astype(str), S_tr.astype(str)
    summ = _save(fairness.fairness_summary(y_te, p_te, t_star, S_te_s, di_min), "fairness_summary", cfg)
    reports = {}
    for col in S_te_s.columns:
        reports[col] = _save(fairness.group_report(y_te, p_te, t_star, S_te_s[col]), f"fairness_{col}", cfg)
    fairness.group_plot(reports, fig_dir)
    R["fairness"] = {"summary": summ.round(4).reset_index().to_dict("records"),
                     "by_group": {k: v.round(4).reset_index().to_dict("records") for k, v in reports.items()}}
    # Mitigation experiments for every attribute that fails a check
    R["fairness"]["mitigation"] = {}
    failing = summ.index[(~summ["passes_4/5_rule"]) | (~summ["eod_below_0.1"])].tolist() or [summ["equalized_odds_diff"].idxmax()]
    for attr in failing:
        s_te, s_tr = S_te_s[attr], S_tr_s[attr]
        rows = {"Original (single threshold)": fairness.metrics_at(y_te, pred, s_te, p_te)}
        for constraint in ["equalized_odds", "demographic_parity"]:
            to = fairness.fit_threshold_optimizer(p_oof, y_tr, s_tr, constraint, seed)
            rows[f"Post-processing: ThresholdOptimizer ({constraint})"] = fairness.metrics_at(
                y_te, fairness.predict_threshold_optimizer(to, p_te, s_te, seed), s_te)
        rw = fairness.fit_reweighted(final, X_tr, y_tr, s_tr, seed)
        p_rw = rw.predict_proba(X_te)[:, 1]
        rows["Pre-processing: reweighing"] = fairness.metrics_at(y_te, (p_rw >= t_star).astype(int), s_te, p_rw)
        if attr == "Gender":
            # The reweighed model is saved as the recommended pilot model (same features and threshold)
            joblib.dump(rw, models_dir / "final_model_gender_reweighed.joblib")
            R["fairness"]["pilot_model"] = {
                "file": "models/final_model_gender_reweighed.joblib", "mitigation": "reweighing on Gender",
                "threshold": t_star, "test_metrics": train.test_metrics(y_te, p_rw, t_star),
                "business": business.campaign_value(y_te, p_rw, t_star, biz)}
        mit = _save(pd.DataFrame(rows).T, f"fairness_mitigation_{attr}", cfg)
        R["fairness"]["mitigation"][attr] = mit.round(4).reset_index().to_dict("records")
    # "Fairness through unawareness" check: what if Gender/MaritalStatus were model inputs?
    excl = list(cfg["fairness"]["exclude_from_model"])
    aware_X_tr, aware_X_te = X_tr.join(S_tr[excl]), X_te.join(S_te[excl])
    aware = train.make_pipeline(aware_X_tr, final.named_steps["m"]).fit(aware_X_tr, y_tr)
    p_aw = aware.predict_proba(aware_X_te)[:, 1]
    aw = _save(fairness.fairness_summary(y_te, p_aw, t_star, S_te_s, di_min), "fairness_summary_aware_model", cfg)
    R["fairness"]["aware_model"] = {"roc_auc": float(train.test_metrics(y_te, p_aw)["roc_auc"]),
                                    "summary": aw.round(4).reset_index().to_dict("records")}

    # ---------------- Save ----------------
    print("[8/8] Writing results")
    res_path = project_path(cfg["paths"]["reports_dir"]) / "results.json"
    with open(res_path, "w") as f:
        json.dump(_json_safe(R), f, indent=2)
    tables = project_path(cfg["paths"]["reports_dir"]) / "tables"
    run = tracking.log_run(R, cfg, models_dir, [res_path, models_dir / "model_card.json",
                                                tables / "model_comparison.csv"])
    print(f"Logged run (MLflow id: {run['mlflow_run_id'] or 'MLflow not installed'}) to reports/experiment_log.csv")
    print(f"Done. Final model: {final_name}. Results in {res_path}")
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--fast", action="store_true", help="few search iterations, for smoke tests")
    a = ap.parse_args()
    main(a.config, a.fast)
