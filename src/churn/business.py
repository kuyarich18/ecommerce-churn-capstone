"""Turn model scores into money: expected value of a retention campaign."""
from __future__ import annotations

import numpy as np
import pandas as pd


def campaign_value(y_true, proba, threshold: float, biz: dict) -> dict:
    """Net value of contacting every customer with score >= threshold.

    value = retained churners * customer value - offers sent * offer cost
    retained churners = true positives * offer success rate

    Timing assumption: customers are scored every month, but each one gets at most one voucher in
    12 months (a cool-down). A save is worth one year of commission, so this is the value of one
    voucher per flagged customer per year. A second voucher to the same customer inside the year
    would add cost with no extra saves in this model.
    """
    y_true = np.asarray(y_true)
    flag = np.asarray(proba) >= threshold
    tp = int((flag & (y_true == 1)).sum())
    fp = int((flag & (y_true == 0)).sum())
    fn = int((~flag & (y_true == 1)).sum())
    contacted = tp + fp
    saved = tp * biz["offer_success_rate"]
    revenue = saved * biz["customer_annual_value"]
    cost = contacted * biz["offer_cost"]
    n = len(y_true)
    return {
        "threshold": float(threshold), "contacted": contacted, "tp": tp, "fp": fp, "fn": fn,
        "contact_rate": contacted / n, "customers_saved": saved,
        "revenue_saved": revenue, "campaign_cost": cost, "net_value": revenue - cost,
        "net_value_per_1000_customers": (revenue - cost) / n * 1000,
    }


def value_curve(y_true, proba, biz: dict, grid=None) -> pd.DataFrame:
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2) if grid is None else grid
    return pd.DataFrame([campaign_value(y_true, proba, t, biz) for t in grid])


def best_threshold(y_true, proba, biz: dict) -> float:
    """Threshold that maximizes net campaign value (chosen on out-of-fold train scores)."""
    curve = value_curve(y_true, proba, biz)
    return float(curve.loc[curve.net_value.idxmax(), "threshold"])


def baseline_strategies(y_true, biz: dict) -> pd.DataFrame:
    """Compare against 'do nothing' and 'send the offer to everyone'."""
    y = np.asarray(y_true)
    everyone = campaign_value(y, np.ones_like(y, dtype=float), 0.5, biz)
    nobody = campaign_value(y, np.zeros_like(y, dtype=float), 0.5, biz)
    return pd.DataFrame({"contact everyone": everyone, "do nothing": nobody}).T
