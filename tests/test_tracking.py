"""Experiment tracking writes one CSV row per run (MLflow is optional)."""
from churn import tracking


def fake_results():
    return {"final_model": "LightGBM", "threshold": 0.13,
            "test_metrics_at_threshold": {"roc_auc": 0.95, "pr_auc": 0.8, "recall": 0.8, "precision": 0.7},
            "business": {"test": {"net_value_per_1000_customers": 109.3}}, "models": []}


CFG = {"seed": 42, "model_selection": {"n_iter": 25, "cv_folds": 5}}


def test_summary_and_csv(tmp_path):
    s = tracking.run_summary(fake_results(), CFG)
    assert s["final_model"] == "LightGBM" and s["threshold"] == 0.13
    path = tmp_path / "log.csv"
    tracking.append_csv(s, path)
    tracking.append_csv(s, path)
    assert len(path.read_text().strip().splitlines()) == 3   # header + 2 runs


def test_flat_keeps_scalars_only():
    flat = tracking._flat({"a": 1, "b": {"c": 2.5, "d": [1, 2]}, "e": "x"})
    assert flat == {"a": 1, "b.c": 2.5, "e": "x"}
