"""External Shopee check: logic tested on synthetic rows with the competition's columns."""
import numpy as np
import pandas as pd

from churn import external as ext


def fake_shopee(n=2000, seed=0):
    r = np.random.default_rng(seed)
    opens30 = r.poisson(2, n)
    last_open = np.where(r.random(n) < 0.1, np.nan, r.integers(0, 120, n))
    p = 1 / (1 + np.exp(-(-2 + 0.4 * opens30 - 0.02 * np.nan_to_num(last_open, nan=200))))
    dates = pd.date_range("2019-07-16", periods=40).strftime("%Y-%m-%d 00:00:00+08:00")
    df = pd.DataFrame({
        "country_code": r.integers(1, 8, n), "grass_date": r.choice(dates, n),
        "subject_line_length": r.integers(10, 75, n), "last_open_day": last_open,
        "last_login_day": r.integers(0, 60, n).astype(float),
        "last_checkout_day": np.where(r.random(n) < 0.2, np.nan, r.integers(0, 200, n)),
        "open_count_last_10_days": r.poisson(1, n), "open_count_last_30_days": opens30,
        "open_count_last_60_days": opens30 + r.poisson(2, n),
        "login_count_last_10_days": r.poisson(8, n), "login_count_last_30_days": r.poisson(25, n),
        "login_count_last_60_days": r.poisson(50, n), "checkout_count_last_10_days": r.poisson(1, n),
        "checkout_count_last_30_days": r.poisson(3, n), "checkout_count_last_60_days": r.poisson(5, n),
        "open_flag": (r.random(n) < p).astype(int), "attr_1": 1.0, "attr_2": 1.0,
        "attr_3": r.integers(0, 5, n).astype(float), "age": r.integers(18, 60, n).astype(float),
        "domain": r.integers(0, 11, n).astype(float),
    })
    df["grass_date"] = pd.to_datetime(df["grass_date"].str[:10])
    return df


def test_recency_bands_cover_every_row():
    df = fake_shopee()
    tab = ext.open_rate_by_recency(df)
    assert tab["since_last_open_emails"].sum() == len(df)
    assert tab["since_last_checkout_emails"].sum() == len(df)
    assert "none on record" in tab.index


def test_time_split_has_no_overlap():
    df = fake_shopee()
    tr, te, cut = ext.time_split(df)
    assert tr["grass_date"].max() < cut <= te["grass_date"].min()
    assert len(tr) + len(te) == len(df)


def test_feature_sets_and_history_signal():
    res, imp, info = ext.compare_feature_sets(fake_shopee(3000))
    assert len(res) == 4 and abs(imp.sum() - 1) < 1e-6
    scores = res.set_index("feature_set")["test_roc_auc"]
    assert scores.iloc[-1] > scores.iloc[1]   # email history is built into the fake target
