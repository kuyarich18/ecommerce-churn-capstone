# E-commerce Customer Churn Prediction for a Southeast Asian Marketplace

[![CI](https://github.com/kuyarich18/ecommerce-churn-capstone/actions/workflows/ci.yml/badge.svg)](https://github.com/kuyarich18/ecommerce-churn-capstone/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/kuyarich18/ecommerce-churn-capstone)](https://github.com/kuyarich18/ecommerce-churn-capstone/releases)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Data license: CC BY-NC-SA 4.0](https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-lightgrey)](data/raw/LICENSE.md)
![Test ROC-AUC](https://img.shields.io/badge/test%20ROC--AUC-0.956-0E7C86)

By **John Richell Rodriguez** · AIM Capstone, Pillar 5

In this project I predict which customers of an online marketplace are about to leave, explain why, check the model
for bias, and turn the scores into a retention voucher campaign that makes money. I framed it around a Philippine /
Southeast Asian marketplace like Shopee or Lazada, where the top three platforms hold almost 99% of the market and
shoppers can switch apps in seconds.

**Where I'm coming from.** I've spent 10+ years in BPO operations and 5 in US healthcare L&D and process excellence,
so I judged this model with the same three questions I ask about any change: **Does it move the numbers we already
track?** (churn, voucher spend, cost to keep a customer) **Will people actually use it?** (every flag comes with
its reasons) **What happens if it gets it wrong?** (threshold set on dollar costs, plus a fairness audit).

| | |
|---|---|
| **Task** | Binary classification (churn yes/no), 16.6% churners |
| **Data** | [Kaggle: E-commerce Customer Churn](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction), 5,630 customers x 20 columns. There is no public Shopee/Lazada customer data, so I use this as a proxy and map each feature to the PH context (see the report, Section 2) |
| **Final model** | LightGBM in a leak-free scikit-learn pipeline |
| **Test results** | ROC-AUC **0.956** · PR-AUC **0.802** · recall **0.80** at precision **0.70** (threshold 0.13) |
| **Business value** | about **+US$109 per 1,000 customers a year** (≈ US$10.9k a year per 100k customers) vs −US$505 per 1,000 for "voucher for everyone". Customers are scored monthly, but each flagged customer gets at most one voucher a year (12-month cool-down) |
| **Money assumptions (USD)** | 11 orders/yr × US$5.38 AOV × 11.4% take rate = US$6.74 a year per customer (Cube Asia 2026, Sea Ltd FY2025); US$0.85 voucher; 30% success rate. Peso figures converted at ₱58.79 per US$ (end-2025 close). All in `config/config.yaml` |
| **Report** | [`reports/final_report.md`](reports/final_report.md) (also [PDF](reports/final_report.pdf)) |
| **Decks** | Technical: [`presentations/technical_deck.slides.html`](presentations/technical_deck.slides.html) (also [PDF](presentations/technical_deck.pdf)) · Business: [`presentations/business_deck.pptx`](presentations/business_deck.pptx) |

## For assessors

**Start here:** the [final report (PDF)](reports/final_report.pdf) holds all written answers. Every rubric step maps to:

| Rubric step | Where to look |
|---|---|
| 1. Problem understanding and framing | Report §1 · [`notebooks/01_problem_framing_and_data.ipynb`](notebooks/01_problem_framing_and_data.ipynb) |
| 2. Data collection and understanding | Report §2 (incl. Shopee/Lazada field mapping, datasheet, data-quality scorecard, check on real Shopee users) · [`notebooks/06_external_shopee_check.ipynb`](notebooks/06_external_shopee_check.ipynb) · [`notebooks/01_...`](notebooks/01_problem_framing_and_data.ipynb) · [`reports/tables/data_dictionary.csv`](reports/tables/data_dictionary.csv) · [`data/README.md`](data/README.md) |
| 3. Preprocessing, EDA, feature engineering | Report §3 EDA + Feature Engineering Report · [`notebooks/02_eda_feature_engineering.ipynb`](notebooks/02_eda_feature_engineering.ipynb) · [`src/churn/features.py`](src/churn/features.py) · [`src/churn/selection.py`](src/churn/selection.py) |
| 4. Model implementation and comparison | Report §4 · [`notebooks/03_modeling_and_evaluation.ipynb`](notebooks/03_modeling_and_evaluation.ipynb) · [`src/churn/train.py`](src/churn/train.py) · [`models/`](models/) · [significance test](reports/tables/model_significance.csv) |
| 5. Critical thinking, ethical AI, bias audit | Report §5.3 Bias & Fairness Analysis · [`notebooks/04_explainability_and_fairness.ipynb`](notebooks/04_explainability_and_fairness.ipynb) · [`src/churn/explain.py`](src/churn/explain.py) · [`src/churn/fairness.py`](src/churn/fairness.py) |
| 6. Presentations | [Technical deck (PDF)](presentations/technical_deck.pdf) · [Business deck (PPTX)](presentations/business_deck.pptx) |
| 7. GitHub repository | This repo: `src/`, `notebooks/`, `data/`, `models/`, `requirements.txt`, tests and CI (green) |
| 8. Deployment and MLOps (optional) | **[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)** · [`app/main.py`](app/main.py) (FastAPI + demo page) · [`Dockerfile`](Dockerfile) · [CI](.github/workflows/ci.yml) · MLflow tracking ([`src/churn/tracking.py`](src/churn/tracking.py), run log [`reports/experiment_log.csv`](reports/experiment_log.csv)) · report §8 (monitoring plan) |
| 9. Generative AI (optional) | **[`docs/GENAI.md`](docs/GENAI.md)** · [`src/churn/genai.py`](src/churn/genai.py) · prompts and outputs in [`docs/genai/examples/`](docs/genai/examples/) · [`tests/test_genai.py`](tests/test_genai.py) · **[demo video](docs/demo.mp4)** |

**Demo** ([MP4, 24 s](docs/demo.mp4)): the model scores a shopper, SHAP gives the reasons, and Claude writes a note for the retention team.

![Demo: churn score, SHAP reasons and a Claude-written note](docs/demo.gif)

**Quick check in 3 commands** (Python 3.11+; the trained models are committed, so no retraining is needed):

```bash
pip install -r requirements.txt && pip install -e .
pytest -q                 # 17 tests, including the GenAI number check
make app                  # open http://localhost:8000, click a preset, then "Score this customer"
```

Full rebuild (~6 min, no download needed because the Kaggle file is in `data/raw/`): `make run`. The GenAI note works without an API key
(it uses saved Claude answers); set `ANTHROPIC_API_KEY` or run `ant auth login` to call Claude live.

## Highlights

* **I found and fixed a data-leakage trap.** 75% of rows are near-copies of another customer. A random split reports
  ROC-AUC 0.99; a leak-aware group split (`StratifiedGroupKFold` on near-duplicate groups) gives the honest 0.94.
* **Domain features that matter.** The engineered `AddressesPerTenureMonth` is the top driver in SHAP and
  permutation importance, and third by mutual information.
* **Threshold based on money, not 0.5.** I chose it on out-of-fold training scores to get the highest net campaign value.
* **Marketplace playbook.** The SHAP reasons map to actions a Shopee or Lazada team already has: free-shipping vouchers,
  Coins cashback, fixing complaints first, and timing offers before 9.9 / 11.11 / 12.12 and payday sales.
* **Checked on real Shopee users.** No public Shopee churn data exists, so I tested the core idea on 73,539 Shopee
  marketing emails from 7 markets: recent behavior predicts the next action (35% vs 4% open rate). See notebook 06.
* **Explainability.** SHAP (global and per customer), PDP/ICE, LIME and permutation importance.
* **Fairness audit with confidence intervals.** Demographic parity, disparate impact and equalized odds for gender,
  marital status and city tier, plus reweighing and `ThresholdOptimizer` mitigation.
* **Deployable.** FastAPI service returning risk, decision and top reasons; Dockerfile; CI with ruff and pytest.

## Repository layout

```
├── config/config.yaml        # every setting: paths, seed, CV, search budget, business and fairness parameters
├── data/
│   ├── README.md             # source, license and download instructions
│   ├── raw/                  # Kaggle file, committed (CC BY-NC-SA 4.0, see raw/LICENSE.md)
│   ├── external/             # Shopee Code League files (`make shopee`, not committed)
│   └── processed/            # cleaned, de-duplicated data (generated)
├── src/churn/                # the package: one module per lifecycle step
│   ├── data.py               #   load, clean, data dictionary, near-duplicate grouping
│   ├── features.py           #   domain features, winsorizer, preprocessing pipeline
│   ├── eda.py                #   EDA figures and statistical tests
│   ├── selection.py          #   mutual information, L1, RFECV, PCA, t-SNE
│   ├── train.py              #   model zoo, randomized search, group CV, model card
│   ├── business.py           #   campaign value (USD) and threshold choice
│   ├── evaluate.py           #   comparison, ROC/PR, confusion, value and learning curves
│   ├── explain.py            #   SHAP, PDP/ICE, LIME, permutation importance
│   ├── fairness.py           #   fairness metrics, bootstrap CIs, mitigation
│   ├── external.py           #   relevance check on real Shopee users
│   ├── genai.py              #   Claude-written retention note + number check
│   ├── tracking.py           #   MLflow experiment tracking + CSV run log
│   └── run_pipeline.py       #   runs everything end to end
├── notebooks/
│   ├── 01_problem_framing_and_data.ipynb      # Steps 1-2
│   ├── 02_eda_feature_engineering.ipynb       # Step 3
│   ├── 03_modeling_and_evaluation.ipynb       # Step 4
│   ├── 04_explainability_and_fairness.ipynb   # Step 5
│   ├── 05_technical_slides.ipynb              # Step 6 technical deck source
│   └── 06_external_shopee_check.ipynb         # Step 2 extra: check on real Shopee users
├── models/                   # every tuned pipeline (.joblib), best params (.json), final model + model card
├── reports/
│   ├── final_report.md       # the written report
│   ├── results.json          # every number in the report, machine-readable
│   ├── figures/              # 27 figures
│   └── tables/               # every table as CSV
├── presentations/            # technical deck (HTML + PDF), business deck (PPTX) and its build script
├── app/                      # FastAPI service + demo page (optional Step 8); /explain uses GenAI (Step 9)
├── docs/                     # DEPLOYMENT.md, GENAI.md, GenAI prompt/output examples, demo video (MP4 + GIF)
├── tests/                    # unit tests on synthetic data with the real schema
├── scripts/                  # helper scripts (offline slides, report HTML/PDF)
├── Dockerfile · Makefile · requirements.txt · pyproject.toml · .github/workflows/ci.yml
├── CHANGELOG.md · CONTRIBUTING.md · CITATION.cff · LICENSE
```

## Quick start

Python 3.11+ (tested on 3.13).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
# the Kaggle file is already in data/raw/, so no download is needed
make run             # full pipeline, about 6 minutes on 4 cores
make test            # unit tests
make shopee external # optional: check on real Shopee users (downloads ~4 MB)
```

`make run` regenerates `data/processed/`, `models/`, `reports/figures/`, `reports/tables/` and `reports/results.json`.
Then open the notebooks (`jupyter lab notebooks/`) or rebuild the decks (`make slides`, `make deck`).

## Serve the model (optional Step 8)

```bash
make app             # demo page: http://localhost:8000  ·  API docs: http://localhost:8000/docs
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"Tenure": 1, "Complain": 1, "NumberOfAddress": 6, "CityTier": 3, "WarehouseToHome": 29}'
# {"churn_probability": 0.99..., "contact_for_retention": true, "threshold": 0.13, "top_risk_drivers": [...]}
make docker          # same API in a container
```

Full guide (local, Docker, settings, monitoring, rollback): [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). Also Section 8 of the [report](reports/final_report.md#8-optional-deployment-and-mlops).

## Results at a glance

| Model | CV PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| **LightGBM** | **0.790** | **0.956** | **0.802** |
| XGBoost | 0.787 | 0.941 | 0.770 |
| Random Forest | 0.773 | 0.929 | 0.697 |
| Logistic Regression | 0.726 | 0.881 | 0.671 |
| SVM (RBF) | 0.724 | 0.888 | 0.691 |
| Decision Tree | 0.644 | 0.874 | 0.601 |
| Majority baseline | 0.165 | 0.500 | 0.171 |

LightGBM vs XGBoost on the test set (paired bootstrap over near-duplicate groups, 2,000 resamples): ROC-AUC +0.015 (95% CI 0.004 to 0.027, p = 0.004), PR-AUC +0.032 (0.008 to 0.057, p = 0.007). LightGBM vs Random Forest: p < 0.001 on both.

![SHAP summary](reports/figures/12_shap_beeswarm.png)

## Use of generative AI (optional Step 9)

Two uses: Claude as my pair programmer while building the project, and Claude inside the app, writing a plain-English
note for the retention team (`POST /explain`). Each note gets a check that flags any number that wasn't in the facts we
sent. Everything is in [`docs/GENAI.md`](docs/GENAI.md): prompts, real outputs, risks and how I verified them.

## License

Code: MIT ([`LICENSE`](LICENSE)). Data: the Kaggle file in `data/raw/` is redistributed unchanged under its CC BY-NC-SA 4.0 license, with credit to the author (Verma, 2021); see [`data/raw/LICENSE.md`](data/raw/LICENSE.md). The Shopee Code League files are not redistributed (`make shopee` downloads them).
