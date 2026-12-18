"""Optional Step 8: serve the final churn model with FastAPI.

Run:  uvicorn app.main:app --port 8000   then open http://localhost:8000/docs
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from churn.features import DomainFeatures

ROOT = Path(__file__).resolve().parents[1]
MODEL = joblib.load(ROOT / "models" / "final_model.joblib")
CARD = json.loads((ROOT / "models" / "model_card.json").read_text())
THRESHOLD = float(CARD["decision_threshold"])

app = FastAPI(title="E-commerce churn risk API", version="1.0.0",
              description=f"Model: {CARD['model']}. Contact threshold: {THRESHOLD:.2f}.")


class Customer(BaseModel):
    Tenure: float | None = Field(None, ge=0, description="months with the company")
    PreferredLoginDevice: Literal["Mobile Phone", "Computer"] = "Mobile Phone"
    CityTier: int = Field(1, ge=1, le=3)
    WarehouseToHome: float | None = Field(None, ge=0, description="km")
    PreferredPaymentMode: Literal["Debit Card", "Credit Card", "E wallet", "UPI", "Cash on Delivery"] = "Debit Card"
    HourSpendOnApp: float | None = Field(None, ge=0)
    NumberOfDeviceRegistered: int = Field(3, ge=1)
    PreferedOrderCat: Literal["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"] = "Laptop & Accessory"
    SatisfactionScore: int = Field(3, ge=1, le=5)
    NumberOfAddress: int = Field(2, ge=1)
    Complain: int = Field(0, ge=0, le=1)
    OrderAmountHikeFromlastYear: float | None = Field(None, ge=0, description="%")
    CouponUsed: float | None = Field(None, ge=0)
    OrderCount: float | None = Field(None, ge=0)
    DaySinceLastOrder: float | None = Field(None, ge=0)
    CashbackAmount: float = Field(150.0, ge=0)


class Prediction(BaseModel):
    churn_probability: float
    contact_for_retention: bool
    threshold: float
    top_risk_drivers: list[str]


def _frame(c: Customer) -> pd.DataFrame:
    X = pd.DataFrame([c.model_dump()]).astype({k: float for k in c.model_dump() if k not in
                                                ("PreferredLoginDevice", "PreferredPaymentMode", "PreferedOrderCat")})
    return DomainFeatures().transform(X)[CARD["features"]]


def _drivers(X: pd.DataFrame, k: int = 3) -> list[str]:
    try:
        import shap
        prep, m = MODEL.named_steps["prep"], MODEL.named_steps["m"]
        Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
        sv = shap.TreeExplainer(m)(Xt).values[0]
        order = np.argsort(-sv)[:k]
        return [f"{Xt.columns[i]} (+{sv[i]:.2f})" for i in order if sv[i] > 0]
    except Exception:
        return []


@app.get("/health")
def health():
    return {"status": "ok", "model": CARD["model"], "trained_at": CARD["trained_at"]}


@app.post("/predict", response_model=Prediction)
def predict(c: Customer):
    X = _frame(c)
    p = float(MODEL.predict_proba(X)[:, 1][0])
    return Prediction(churn_probability=round(p, 4), contact_for_retention=p >= THRESHOLD,
                      threshold=THRESHOLD, top_risk_drivers=_drivers(X))
