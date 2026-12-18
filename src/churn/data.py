"""Step 2-3: load the raw Kaggle file, clean it and build the data dictionary."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config, project_path

# Data dictionary (from the dataset's "Data Dict" sheet, with units and ranges added).
DATA_DICTIONARY = {
    "CustomerID": ("Identifier", "Unique customer ID (dropped before modelling)"),
    "Churn": ("Binary target", "1 = customer churned, 0 = retained"),
    "Tenure": ("Numeric (months)", "Months the customer has been with the company"),
    "PreferredLoginDevice": ("Categorical", "Device used to log in (Mobile Phone, Computer)"),
    "CityTier": ("Ordinal (1-3)", "City tier of the customer's city; 1 = most developed"),
    "WarehouseToHome": ("Numeric (km)", "Distance between warehouse and customer's home"),
    "PreferredPaymentMode": ("Categorical", "Preferred payment method (Debit Card, Credit Card, UPI, E wallet, Cash on Delivery)"),
    "Gender": ("Categorical (sensitive)", "Customer gender (Male, Female)"),
    "HourSpendOnApp": ("Numeric (hours)", "Hours spent on the mobile app or website"),
    "NumberOfDeviceRegistered": ("Count", "Devices registered to the account"),
    "PreferedOrderCat": ("Categorical", "Preferred order category in the last month"),
    "SatisfactionScore": ("Ordinal (1-5)", "Customer satisfaction score with the service"),
    "MaritalStatus": ("Categorical (sensitive)", "Single, Married, Divorced"),
    "NumberOfAddress": ("Count", "Addresses saved on the account"),
    "Complain": ("Binary", "1 = raised a complaint in the last month"),
    "OrderAmountHikeFromlastYear": ("Numeric (%)", "Percentage increase in order value vs last year"),
    "CouponUsed": ("Count", "Coupons used in the last month"),
    "OrderCount": ("Count", "Orders placed in the last month"),
    "DaySinceLastOrder": ("Numeric (days)", "Days since the customer's last order"),
    "CashbackAmount": ("Numeric (currency)", "Average cashback received in the last month"),
}

# Inconsistent labels found in the raw file that mean the same thing.
CATEGORY_FIXES = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
}

CATEGORICAL = [
    "PreferredLoginDevice", "PreferredPaymentMode", "Gender",
    "PreferedOrderCat", "MaritalStatus",
]


def load_raw(cfg: dict | None = None, path: str | Path | None = None) -> pd.DataFrame:
    """Read the raw dataset (xlsx from Kaggle, or a csv export of it)."""
    cfg = cfg or load_config()
    path = project_path(path or cfg["data"]["raw_path"])
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Kaggle dataset 'E-commerce Customer Churn "
            "Analysis and Prediction' and place the .xlsx in data/raw/ (see data/README.md)."
        )
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=cfg["data"]["sheet_name"])
    return pd.read_csv(path)


def clean(df: pd.DataFrame, id_col: str = "CustomerID", target: str = "Churn") -> tuple[pd.DataFrame, dict]:
    """Fix labels, drop duplicates and impossible values. Returns (clean_df, log).

    Imputation and outlier capping are NOT done here: they are fitted inside the
    model pipeline on the training split only, so nothing leaks from the test set.
    """
    log: dict = {"rows_in": len(df)}
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    for col, mapping in CATEGORY_FIXES.items():
        if col in df:
            df[col] = df[col].astype(str).str.strip().replace(mapping)

    # Exact duplicate customers (ignoring the ID) add no information and inflate CV scores.
    feature_cols = [c for c in df.columns if c != id_col]
    dup_mask = df.duplicated(subset=feature_cols, keep="first")
    log["duplicates_removed"] = int(dup_mask.sum())
    df = df.loc[~dup_mask]

    # Negative values are impossible for these fields; treat as missing.
    nonneg = df.select_dtypes(include=np.number).columns.drop([target], errors="ignore")
    neg = (df[nonneg] < 0)
    log["negative_values_set_missing"] = int(neg.values.sum())
    df[nonneg] = df[nonneg].mask(neg)

    df[target] = df[target].astype(int)
    log["rows_out"] = len(df)
    log["churn_rate"] = float(df[target].mean())
    return df.reset_index(drop=True), log


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and share of missing values per column, largest first."""
    out = pd.DataFrame({"missing": df.isna().sum(), "pct": df.isna().mean() * 100})
    return out[out.missing > 0].sort_values("missing", ascending=False).round(2)


def outlier_report(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Tukey IQR outlier counts for every numeric column."""
    rows = []
    for col in df.select_dtypes(include=np.number).columns:
        s = df[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        n = int(((s < lo) | (s > hi)).sum())
        rows.append({"feature": col, "q1": q1, "q3": q3, "lower": lo, "upper": hi,
                     "outliers": n, "pct": round(100 * n / max(len(s), 1), 2)})
    return pd.DataFrame(rows).set_index("feature")


def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Data dictionary with type, unit, description and observed range/values."""
    rows = []
    for col in df.columns:
        kind, desc = DATA_DICTIONARY.get(col, ("", ""))
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            allowed = f"{s.min():g} to {s.max():g}"
        else:
            allowed = ", ".join(sorted(map(str, s.dropna().unique())))
        rows.append({"variable": col, "dtype": str(s.dtype), "type / unit": kind,
                     "description": desc, "observed range / values": allowed,
                     "missing %": round(s.isna().mean() * 100, 2)})
    return pd.DataFrame(rows)


def near_duplicate_groups(df: pd.DataFrame, feature_cols: list[str], max_diff: int = 2) -> np.ndarray:
    """Group customers whose records differ in at most `max_diff` columns.

    The raw file contains many near-copies of the same customer (same values except
    one or two fields blanked or changed). If copies land on both sides of a
    train/test split, the model is graded on customers it has already seen, so
    scores are inflated. Grouping lets us split by group (StratifiedGroupKFold).
    Missing values count as a value of their own. Uses union-find over all pairs.
    """
    codes = np.stack([pd.factorize(df[c].astype(str))[0] for c in feature_cols], 1).astype(np.int32)
    n, need = len(codes), len(feature_cols) - max_diff
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for start in range(0, n, 500):
        same = (codes[start:start + 500, None, :] == codes[None, :, :]).sum(2)
        for a, b in zip(*np.where(same >= need)):
            a += start
            if a < b:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    return np.array([find(i) for i in range(n)])
