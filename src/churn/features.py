"""Step 3: domain-driven feature engineering and the leak-free preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL


class DomainFeatures(BaseEstimator, TransformerMixin):
    """Add business-meaningful features. Stateless, so it is safe before the split.

    NaNs in the inputs propagate to the new columns and are imputed later.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        orders = X["OrderCount"].replace(0, np.nan)
        # Value the customer gets per order: low cashback per order -> weaker loyalty hook.
        X["CashbackPerOrder"] = X["CashbackAmount"] / orders
        # Promotion dependence: share of orders that used a coupon.
        X["CouponsPerOrder"] = X["CouponUsed"] / orders
        # New customers churn most: flag the first-month cohort.
        X["IsNewCustomer"] = (X["Tenure"] <= 1).astype(float).where(X["Tenure"].notna())
        # Address churn relative to tenure: many addresses in a short time = unstable account.
        X["AddressesPerTenureMonth"] = X["NumberOfAddress"] / (X["Tenure"].fillna(0) + 1)
        # Complaint from a recent customer is a strong churn trigger.
        X["NewAndComplained"] = X["IsNewCustomer"] * X["Complain"]
        # Tenure bins (months) as an ordinal lifecycle stage.
        X["TenureStage"] = pd.cut(X["Tenure"], bins=[-1, 1, 6, 12, 24, np.inf],
                                  labels=[0, 1, 2, 3, 4]).astype(float)
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else []
        return np.array(base + ENGINEERED)


ENGINEERED = ["CashbackPerOrder", "CouponsPerOrder", "IsNewCustomer",
              "AddressesPerTenureMonth", "NewAndComplained", "TenureStage"]


class Winsorizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Cap numeric values at the train-set IQR fences (Tukey k=1.5).

    Keeps every row (no customers dropped) while stopping extreme values
    such as WarehouseToHome=127 km from dominating linear models and SVMs.
    """

    def __init__(self, k: float = 1.5):
        self.k = k

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        iqr = q3 - q1
        self.lower_, self.upper_ = q1 - self.k * iqr, q3 + self.k * iqr
        # Leave binary flags and zero-IQR columns untouched (capping would erase them).
        binary = np.array([np.unique(c[~np.isnan(c)]).size <= 2 for c in X.T])
        skip = binary | (iqr == 0)
        self.lower_[skip], self.upper_[skip] = -np.inf, np.inf
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    cats = [c for c in CATEGORICAL if c in X.columns]
    nums = [c for c in X.columns if c not in cats]
    return nums, cats


def build_preprocessor(numeric: list[str], categorical: list[str], scale: bool = True) -> ColumnTransformer:
    """Median-impute, winsorize and scale numerics; one-hot categoricals.

    Missing-value indicator columns are added for raw features only: an engineered
    feature is missing exactly when its raw input is, so its indicator would be a duplicate.
    """
    def num_pipe(indicator: bool) -> Pipeline:
        steps = [("impute", SimpleImputer(strategy="median", add_indicator=indicator)), ("cap", Winsorizer(k=1.5))]
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    raw = [c for c in numeric if c not in ENGINEERED]
    eng = [c for c in numeric if c in ENGINEERED]
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])
    parts = [("num", num_pipe(True), raw), ("cat", cat_pipe, categorical)]
    if eng:
        parts.insert(1, ("eng", num_pipe(False), eng))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def model_frame(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Split a clean frame into features X, target y and the sensitive-attribute frame S."""
    target, id_col = cfg["data"]["target"], cfg["data"]["id_col"]
    S = df[cfg["fairness"]["sensitive_features"]].copy()
    drop = [target, id_col] + list(cfg["fairness"]["exclude_from_model"])
    X = df.drop(columns=[c for c in drop if c in df.columns])
    X = DomainFeatures().transform(X)
    return X, df[target].astype(int), S
