from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "final_model.joblib").exists(), reason="model not trained")


def test_predict_endpoint():
    from fastapi.testclient import TestClient

    from app.main import app
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/predict", json={"Tenure": 1, "Complain": 1, "NumberOfAddress": 9, "CityTier": 3})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    r2 = client.post("/predict", json={"Tenure": 30, "Complain": 0, "NumberOfAddress": 2})
    assert r2.json()["churn_probability"] < body["churn_probability"]
