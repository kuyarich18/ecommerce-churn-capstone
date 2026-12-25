# Deployment guide (Step 8)

By John Richell Rodriguez. This is how to run the churn model as a small web service on your own machine, with or
without Docker, and how I'd look after it once it's live.

**Demo:** [24-second video](demo.mp4) ([direct download](https://github.com/kuyarich18/ecommerce-churn-capstone/raw/main/docs/demo.mp4)) · GIF in the [README](../README.md#for-assessors).

## What you get
A FastAPI app (`app/main.py`) that loads the saved LightGBM pipeline (`models/final_model.joblib`) and the cut-off
from the model card (`models/model_card.json`, threshold 0.13).

| Endpoint | What it does |
|---|---|
| `GET /` | Demo page for the retention team: pick a sample shopper or type values, see the score, the voucher decision, the top reasons and a plain-English note |
| `GET /health` | Returns `{"status": "ok", ...}` with the model name and training time. Use it for uptime checks |
| `POST /predict` | Churn probability, voucher yes/no, and the top 3 SHAP reasons |
| `POST /explain` | Same as `/predict`, plus the Claude-written note, where it came from, and the number check (see [GENAI.md](GENAI.md)) |
| `GET /docs` | Interactive Swagger page for every endpoint |

## Option A: run it locally (about 2 minutes)
```bash
git clone https://github.com/kuyarich18/ecommerce-churn-capstone.git
cd ecommerce-churn-capstone
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
make app                                               # or: uvicorn app.main:app --port 8000
```
Open <http://localhost:8000> for the demo page, or <http://localhost:8000/docs> for the API.
The saved model is in the repo, so you don't need the Kaggle file or a retrain to serve it.

## Option B: Docker
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api                      # or: make docker
# with live Claude notes:
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... churn-api
```

## Try it
```bash
curl localhost:8000/health
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"Tenure": 1, "Complain": 1, "NumberOfAddress": 6, "CityTier": 3, "WarehouseToHome": 29}'
curl -X POST localhost:8000/explain -H "Content-Type: application/json" \
     -d '{"Tenure": 1, "Complain": 1, "NumberOfAddress": 6, "CityTier": 3, "WarehouseToHome": 29}'
```
Fields you leave out are filled with typical values, the same way the training pipeline imputes them.

## Settings (environment variables)
| Variable | Default | Effect |
|---|---|---|
| `ANTHROPIC_API_KEY` | not set | Lets `/explain` call Claude live. Without it the app uses a saved answer for the same prompt, then a template. Locally you can also run `ant auth login` instead of setting a key |
| `CHURN_LLM_MODEL` | `claude-opus-5-5` | Which Claude model writes the notes |
| `CHURN_GENAI_OFFLINE` | not set | Set to `1` to never call the API (used in CI and the demo recording) |

The voucher decision never depends on the LLM. Only the wording of the note does.

## Updating the model
1. Put the Kaggle file in `data/raw/` and run `make run` (about 6 minutes). This retrains every model, rewrites
   `models/final_model.joblib`, the model card (config, library versions, timestamp) and `reports/results.json`.
2. Run `make test`. CI (`.github/workflows/ci.yml`) runs `ruff` and `pytest` on every push.
3. Restart the app or rebuild the image.

## Experiment tracking
Every `make run` is logged to MLflow (`src/churn/tracking.py`): one parent run with the config, threshold, test metrics
and dollar value, plus one child run per model with its tuned settings. The store is local SQLite in `mlruns/`
(not committed). To browse it, install the full MLflow package and run:
```bash
pip install mlflow
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```
The headline numbers of every run are also appended to `reports/experiment_log.csv`, which is committed.

## Looking after it in production
* **Drift:** weekly PSI on the score and the top 5 features. Above 0.2 means someone reviews it. Check again right after
  9.9, 11.11 and 12.12, because mega campaigns change shopping behavior.
* **Performance:** each month, compare predicted vs actual churn on newly labeled customers (PR-AUC).
* **Fairness:** rerun the group tables (`src/churn/fairness.py`) monthly. Gender and marital status are not model inputs.
* **Rollback:** keep the previous `final_model.joblib` and model card. If live PR-AUC drops more than 0.05 below the
  validation figure, put the old files back and restart.
* **Voucher cool-down:** score everyone monthly, but skip anyone who got a voucher in the last 12 months. The dollar
  figures assume one voucher per flagged customer per year.
* **Cost guardrail:** the threshold comes from the money assumptions in `config/config.yaml`. If voucher cost or
  customer value changes, rerun the pipeline so the cut-off moves with it.
