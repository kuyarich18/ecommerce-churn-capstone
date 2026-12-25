"""Experiment tracking (Step 8): every pipeline run is logged to MLflow and to a CSV run log.

* MLflow (``mlflow-skinny`` + SQLite): one parent run per pipeline run with the config, the chosen threshold, the
  test metrics and the business value, plus one child run per model with its tuned parameters and scores.
  Browse with ``mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`` (needs the full ``mlflow`` package).
* ``reports/experiment_log.csv``: one row per run, committed, so the run history is visible without MLflow.

If MLflow isn't installed, only the CSV log is written.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import project_path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        elif isinstance(v, (int, float, str, bool)) and v is not None:
            out[key] = v
    return out


def run_summary(R: dict, cfg: dict) -> dict:
    """The headline numbers of one run, as a flat dict."""
    m = R["test_metrics_at_threshold"]
    b = R["business"]
    return {
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "seed": cfg["seed"],
        "final_model": R["final_model"], "threshold": R["threshold"],
        "test_roc_auc": round(m["roc_auc"], 4), "test_pr_auc": round(m["pr_auc"], 4),
        "recall": round(m["recall"], 4), "precision": round(m["precision"], 4),
        "net_value_per_1000_usd": round(b["test"]["net_value_per_1000_customers"], 2),
        "n_iter": cfg["model_selection"]["n_iter"], "cv_folds": cfg["model_selection"]["cv_folds"],
    }


def append_csv(summary: dict, path: Path) -> None:
    row = pd.DataFrame([summary])
    if path.exists():
        row = pd.concat([pd.read_csv(path), row], ignore_index=True)
    row.to_csv(path, index=False)


def log_mlflow(R: dict, cfg: dict, models_dir: Path, artifacts: list[Path]) -> str | None:
    try:
        import mlflow
    except ImportError:
        return None
    tcfg = cfg.get("tracking", {})
    store = project_path(tcfg.get("dir", "mlruns"))
    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    name = tcfg.get("experiment", "marketplace-churn")
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(store / "artifacts").as_uri())
    mlflow.set_experiment(name)
    summary = run_summary(R, cfg)
    with mlflow.start_run(run_name=f"pipeline-{summary['run_at']}") as parent:
        mlflow.log_params({k: v for k, v in _flat({k: cfg[k] for k in ["seed", "model_selection", "business"]}).items()})
        mlflow.log_params({"final_model": R["final_model"], "threshold": R["threshold"]})
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in R["test_metrics_at_threshold"].items()})
        mlflow.log_metric("net_value_per_1000_usd", float(R["business"]["test"]["net_value_per_1000_customers"]))
        for row in R["models"]:
            model = row.get("model") or row.get("index")
            slug = str(model).lower().replace(" ", "_").replace("(", "").replace(")", "")
            with mlflow.start_run(run_name=str(model), nested=True):
                pfile = models_dir / f"{slug.replace('_rbf', '').replace('baseline_majority', 'baseline')}_params.json"
                if pfile.exists():
                    params = json.loads(pfile.read_text())
                    mlflow.log_params({k.replace("m__", ""): str(v)[:250] for k, v in params.items()})
                mlflow.log_metrics({k: float(v) for k, v in row.items() if isinstance(v, (int, float)) and k != "fit_seconds"})
        for a in artifacts:
            if a.exists():
                mlflow.log_artifact(str(a))
        return parent.info.run_id


def log_run(R: dict, cfg: dict, models_dir: Path, artifacts: list[Path]) -> dict:
    summary = run_summary(R, cfg)
    run_id = log_mlflow(R, cfg, models_dir, artifacts)
    summary["mlflow_run_id"] = run_id or ""
    append_csv(summary, project_path("reports") / "experiment_log.csv")
    return summary
