"""External relevance check on real Shopee users (Shopee Code League 2020, Marketing Analytics).

The main churn data is a stand-in from an anonymous retailer. This module asks a narrower question on real Shopee
data from 7 Southeast Asian markets: do the same kinds of behaviour signals (how recently and how often a shopper
checks out and logs in) also predict whether a Shopee user engages with a marketing email?

It is supporting evidence only. The target (email opened) is not churn, so nothing here validates the churn model.

Data: Kaggle mirror ``ilosvigil/shopee-marketing-data`` of the competition files (licence: the competition rules).
The raw files are not committed; ``make shopee`` downloads them to ``data/external/shopee_marketing/``.

Run: ``python -m churn.external``
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import load_config, project_path
from .viz import CHURNED, RETAINED, TEXT2, save

KAGGLE_REF = "ilosvigil/shopee-marketing-data"
DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_REF}"
TARGET = "open_flag"

# Shopee field -> the closest field in the main (proxy) churn data
SIGNAL_MAP = {
    "last_checkout_day": "DaySinceLastOrder",
    "checkout_count_last_30_days": "OrderCount",
}
# Feature sets compared in the check
BEHAVIOUR = ["last_checkout_day", "last_login_day", "checkout_count_last_10_days", "checkout_count_last_30_days",
             "checkout_count_last_60_days", "login_count_last_10_days", "login_count_last_30_days",
             "login_count_last_60_days"]
EMAIL_HISTORY = ["last_open_day", "open_count_last_10_days", "open_count_last_30_days", "open_count_last_60_days"]
CONTEXT = ["country_code", "subject_line_length", "age", "domain", "attr_1", "attr_2", "attr_3"]
RECENCY_BANDS = [-1, 7, 30, 90, np.inf]
RECENCY_LABELS = ["0-7 days", "8-30 days", "31-90 days", "90+ days"]


def load(path: Path) -> pd.DataFrame:
    """Read the competition training file and add a date column."""
    df = pd.read_csv(path)
    df["grass_date"] = pd.to_datetime(df["grass_date"].str[:10])
    return df


def recency_band(days: pd.Series) -> pd.Series:
    band = pd.cut(days, RECENCY_BANDS, labels=RECENCY_LABELS).astype(object)
    return band.where(days.notna(), "none on record")


def open_rate_by_recency(df: pd.DataFrame) -> pd.DataFrame:
    """Email open rate by days since the user's last email open and since their last checkout."""
    order = RECENCY_LABELS + ["none on record"]
    parts = {}
    for col, label in [("last_open_day", "since_last_open"), ("last_checkout_day", "since_last_checkout")]:
        g = df.assign(band=recency_band(df[col])).groupby("band")[TARGET].agg(["size", "mean"]).reindex(order)
        parts[f"{label}_emails"], parts[f"{label}_open_rate"] = g["size"], g["mean"]
    out = pd.DataFrame(parts)
    out.index.name = "days_band"
    return out


def open_rate_by_frequency(df: pd.DataFrame) -> pd.Series:
    """Open rate by quartile of emails opened in the last 30 days."""
    q = pd.qcut(df["open_count_last_30_days"].rank(method="first"), 4, labels=["Q1 (fewest)", "Q2", "Q3", "Q4 (most)"])
    return df.groupby(q, observed=True)[TARGET].mean()


def time_split(df: pd.DataFrame, test_share: float = 0.2):
    """Train on the earlier send dates, test on the later ones (no shuffling across time)."""
    dates = np.sort(df["grass_date"].unique())
    cut = dates[int(len(dates) * (1 - test_share))]
    return df[df["grass_date"] < cut], df[df["grass_date"] >= cut], pd.Timestamp(cut)


def compare_feature_sets(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Fit the same LightGBM on three feature sets and score on the later send dates."""
    tr, te, cut = time_split(df)
    sets = {
        "Context only (country, age, subject line)": CONTEXT,
        "Shopping behaviour (checkout + login recency and frequency)": BEHAVIOUR,
        "Behaviour + context": BEHAVIOUR + CONTEXT,
        "All, incl. past email opens": BEHAVIOUR + CONTEXT + EMAIL_HISTORY,
    }
    rows, importance = [], None
    for name, cols in sets.items():
        model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=2,
                                   verbose=-1)
        model.fit(tr[cols], tr[TARGET])
        p = model.predict_proba(te[cols])[:, 1]
        rows.append({"feature_set": name, "n_features": len(cols),
                     "test_roc_auc": roc_auc_score(te[TARGET], p),
                     "test_pr_auc": average_precision_score(te[TARGET], p)})
        if cols == BEHAVIOUR + CONTEXT:
            gain = pd.Series(model.booster_.feature_importance("gain"), index=cols)
            importance = (gain / gain.sum()).sort_values(ascending=False)
    info = {"train_rows": len(tr), "test_rows": len(te), "test_from": str(cut.date()),
            "date_min": str(df["grass_date"].min().date()), "date_max": str(df["grass_date"].max().date()),
            "base_open_rate": float(df[TARGET].mean()), "test_open_rate": float(te[TARGET].mean())}
    return pd.DataFrame(rows), importance, info


def proxy_vs_shopee(shopee: pd.DataFrame, proxy: pd.DataFrame | None) -> pd.DataFrame:
    """Median of matched signals: does the stand-in data look like real Shopee behaviour?"""
    rows = []
    for s_col, p_col in SIGNAL_MAP.items():
        rows.append({"shopee_field": s_col, "proxy_field": p_col,
                     "shopee_median": float(shopee[s_col].median()),
                     "proxy_median": float(proxy[p_col].median()) if proxy is not None else np.nan})
    return pd.DataFrame(rows)


def plot_recency(tab: pd.DataFrame, fig_dir: Path):
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    x = np.arange(len(tab))
    w = 0.38
    for off, col, color, label in [(-w / 2, "since_last_open_open_rate", CHURNED, "Days since last email open"),
                                   (w / 2, "since_last_checkout_open_rate", RETAINED, "Days since last checkout")]:
        vals = tab[col].values * 100
        ax.bar(x + off, vals, width=w, color=color, label=label)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, color=TEXT2)
    ax.set_xticks(x, tab.index, fontsize=9)
    ax.set_ylabel("Emails opened (%)")
    ax.set_ylim(0, tab.filter(like="open_rate").max().max() * 100 * 1.2)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_title("Real Shopee users: recent behaviour predicts the next action")
    save(fig, "26_shopee_open_rate_by_recency", fig_dir)


def plot_feature_sets(res: pd.DataFrame, fig_dir: Path):
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    colors = [TEXT2, RETAINED, RETAINED, CHURNED]
    y = np.arange(len(res))[::-1]
    ax.barh(y, res["test_roc_auc"], color=colors, height=0.55)
    for yi, v in zip(y, res["test_roc_auc"]):
        ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=9, color=TEXT2)
    ax.set_yticks(y, [f.replace(" (", "\n(") for f in res["feature_set"]], fontsize=8.5)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC-AUC on later send dates (0.5 = guessing)")
    ax.set_title("Past behaviour of the same kind is the strongest signal")
    save(fig, "27_shopee_feature_sets", fig_dir)


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    ext = cfg.get("external", {})
    path = project_path(ext.get("shopee_path", "data/external/shopee_marketing/train_processed.csv"))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `make shopee` first (see data/README.md).")
    fig_dir, tab_dir = project_path("reports/figures"), project_path("reports/tables")
    df = load(path)
    proxy_path = project_path(cfg["data"]["processed_path"])
    proxy = pd.read_csv(proxy_path) if proxy_path.exists() else None

    rec = open_rate_by_recency(df)
    res, imp, info = compare_feature_sets(df, cfg.get("seed", 42))
    match = proxy_vs_shopee(df, proxy)
    by_country = df.groupby("country_code")[TARGET].agg(emails="size", open_rate="mean")
    freq = open_rate_by_frequency(df)

    rec.round(4).to_csv(tab_dir / "shopee_open_rate_by_recency.csv")
    res.round(4).to_csv(tab_dir / "shopee_feature_sets.csv", index=False)
    imp.round(4).rename("gain_share").to_csv(tab_dir / "shopee_feature_importance.csv")
    freq.round(4).rename("open_rate").to_csv(tab_dir / "shopee_open_rate_by_frequency.csv")
    match.to_csv(tab_dir / "shopee_vs_proxy_signals.csv", index=False)
    by_country.round(4).to_csv(tab_dir / "shopee_open_rate_by_country.csv")
    plot_recency(rec, fig_dir)
    plot_feature_sets(res, fig_dir)

    behaviour_share = float(imp[[c for c in imp.index if c in BEHAVIOUR]].sum())
    out = {"source": f"https://www.kaggle.com/datasets/{KAGGLE_REF}", "rows": len(df), "markets": int(df["country_code"].nunique()),
           **info, "open_rate_by_recency": rec.round(4).reset_index().to_dict("records"),
           "feature_sets": res.round(4).to_dict("records"),
           "open_rate_by_frequency": freq.round(4).to_dict(),
           "open_rate_by_country": by_country["open_rate"].round(4).to_dict(), "behaviour_gain_share": round(behaviour_share, 4),
           "top_features": imp.head(5).round(4).to_dict(), "proxy_vs_shopee": match.round(2).to_dict("records")}
    (project_path("reports") / "shopee_check.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
