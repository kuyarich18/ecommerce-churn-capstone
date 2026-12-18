"""Synthetic data with the same schema as the Kaggle file, used only by unit tests."""
import numpy as np
import pandas as pd


def make_fake(n: int = 600, seed: int = 0) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    tenure = r.integers(0, 40, n).astype(float)
    complain = r.integers(0, 2, n)
    logit = -1.5 - 0.12 * tenure + 1.2 * complain + r.normal(0, 1, n)
    churn = (1 / (1 + np.exp(-logit)) > r.random(n)).astype(int)
    df = pd.DataFrame({
        "CustomerID": np.arange(50001, 50001 + n),
        "Churn": churn,
        "Tenure": tenure,
        "PreferredLoginDevice": r.choice(["Mobile Phone", "Phone", "Computer"], n),
        "CityTier": r.choice([1, 2, 3], n),
        "WarehouseToHome": r.integers(5, 40, n).astype(float),
        "PreferredPaymentMode": r.choice(["Debit Card", "CC", "Credit Card", "UPI", "COD", "E wallet"], n),
        "Gender": r.choice(["Male", "Female"], n),
        "HourSpendOnApp": r.integers(0, 5, n).astype(float),
        "NumberOfDeviceRegistered": r.integers(1, 6, n),
        "PreferedOrderCat": r.choice(["Laptop & Accessory", "Mobile", "Mobile Phone", "Fashion", "Grocery", "Others"], n),
        "SatisfactionScore": r.integers(1, 6, n),
        "MaritalStatus": r.choice(["Single", "Married", "Divorced"], n),
        "NumberOfAddress": r.integers(1, 10, n),
        "Complain": complain,
        "OrderAmountHikeFromlastYear": r.integers(11, 26, n).astype(float),
        "CouponUsed": r.integers(0, 5, n).astype(float),
        "OrderCount": r.integers(1, 10, n).astype(float),
        "DaySinceLastOrder": r.integers(0, 15, n).astype(float),
        "CashbackAmount": r.normal(180, 40, n).round(2),
    })
    for col in ["Tenure", "WarehouseToHome", "HourSpendOnApp", "CouponUsed", "OrderCount", "DaySinceLastOrder"]:
        df.loc[r.random(n) < 0.05, col] = np.nan
    df.loc[0, "WarehouseToHome"] = 127.0  # outlier
    df = pd.concat([df, df.iloc[[5]].assign(CustomerID=99999)], ignore_index=True)  # duplicate
    return df
