import json
from pathlib import Path

import pytest

from churn import genai

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("CHURN_GENAI_OFFLINE", "1")


def test_unsupported_numbers_flags_invented_figures():
    facts = "Churn risk score: 0.70\nVoucher cut-off: 0.13\nCustomer details: WarehouseToHome=30.0"
    assert genai.unsupported_numbers("Score 0.70 (70%), cut-off 0.13, 30 km away.", facts) == []
    assert genai.unsupported_numbers("Score 0.70 and churn will cost $45.", facts) == ["45"]


def test_template_fallback_without_llm():
    r = genai.explain_risk(0.9, 0.13, [("Complain", 3.0), ("WarehouseToHome", 1.0)])
    assert r.source in ("template",) or r.source.startswith("saved:")
    assert "complaint" in r.text.lower()
    low = genai.explain_risk(0.02, 0.13, [("OrderCount", 0.1)])
    assert "No voucher" in low.text


def test_saved_examples_match_their_prompts():
    files = sorted((ROOT / "docs" / "genai" / "examples").glob("*.json"))
    assert files, "committed GenAI examples are missing"
    for f in files:
        ex = json.loads(f.read_text(encoding="utf-8"))
        assert ex["key"] == genai.prompt_key(ex["system"], ex["prompt"])
        assert genai.unsupported_numbers(ex["output"], ex["prompt"]) == []


@pytest.mark.skipif(not (ROOT / "models" / "final_model.joblib").exists(), reason="model not trained")
def test_explain_endpoint():
    from fastapi.testclient import TestClient

    from app.main import app
    client = TestClient(app)
    r = client.post("/explain", json={"Tenure": 1, "Complain": 1, "NumberOfAddress": 6, "CityTier": 3,
                                      "WarehouseToHome": 29, "OrderCount": 2, "CashbackAmount": 146,
                                      "DaySinceLastOrder": 2, "PreferedOrderCat": "Mobile Phone"})
    assert r.status_code == 200
    body = r.json()
    assert body["contact_for_retention"] is True
    assert body["explanation"] and body["unsupported_numbers"] == []
    assert body["explanation_source"] in ("template",) or body["explanation_source"].startswith("saved:")
    assert client.get("/").status_code == 200
