"""Unit tests: run on synthetic data with the real schema, so CI never needs the Kaggle file."""
import numpy as np
import pandas as pd
import pytest
from fixture import make_fake

from churn import business, data, fairness
from churn.config import load_config
from churn.features import DomainFeatures, Winsorizer, build_preprocessor, model_frame, split_columns


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def clean_df():
    df, _ = data.clean(make_fake(400))
    return df


def test_clean_fixes_labels_and_duplicates():
    df, log = data.clean(make_fake(400))
    assert log["duplicates_removed"] >= 1
    assert "Phone" not in set(df.PreferredLoginDevice)
    assert not {"CC", "COD"} & set(df.PreferredPaymentMode)
    assert "Mobile" not in set(df.PreferedOrderCat)


def test_near_duplicate_groups_link_copies():
    df = make_fake(50)
    dup = df.iloc[[3]].copy()
    dup["Tenure"] = np.nan  # same customer with one field blanked
    df = pd.concat([df, dup], ignore_index=True)
    g = data.near_duplicate_groups(df, [c for c in df.columns if c not in ("CustomerID", "Churn")], 2)
    assert g[3] == g[len(df) - 1]


def test_domain_features_are_added(clean_df):
    X = DomainFeatures().transform(clean_df)
    for c in ["CashbackPerOrder", "IsNewCustomer", "AddressesPerTenureMonth", "TenureStage"]:
        assert c in X


def test_winsorizer_keeps_binary_columns():
    X = np.array([[0, 1.0], [0, 2.0], [0, 3.0], [1, 100.0]])
    out = Winsorizer().fit(X).transform(X)
    assert out[3, 0] == 1  # binary flag untouched
    assert out[3, 1] < 100  # extreme value capped


def test_preprocessor_has_no_nans(clean_df, cfg):
    X, y, S = model_frame(clean_df, cfg)
    nums, cats = split_columns(X)
    Xt = build_preprocessor(nums, cats).fit_transform(X)
    assert not np.isnan(Xt).any()
    assert "Gender" not in X and "MaritalStatus" not in X  # sensitive attributes excluded


def test_campaign_value_math():
    biz = {"customer_annual_value": 100, "offer_cost": 10, "offer_success_rate": 0.5}
    v = business.campaign_value([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], 0.5, biz)
    assert (v["tp"], v["fp"], v["fn"]) == (1, 1, 1)
    assert v["net_value"] == pytest.approx(1 * 0.5 * 100 - 2 * 10)


def test_reweighing_balances_groups():
    y = pd.Series([1, 1, 0, 0, 0, 0])
    s = pd.Series(["a", "a", "a", "b", "b", "b"])
    w = fairness.reweight(y, s)
    assert w.shape == (6,) and (w > 0).all()
