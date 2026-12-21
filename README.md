# E-commerce Customer Churn Prediction for a Southeast Asian Marketplace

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
| **Business value** | about **+US$109 per 1,000 customers** (≈ US$10.9k a year per 100k customers) vs −US$505 per 1,000 for "voucher for everyone" |
| **Money assumptions (USD)** | 11 orders/yr × US$5.38 AOV × 11.4% take rate = US$6.74 a year per customer (Cube Asia 2026, Sea Ltd FY2025); US$0.85 voucher; 30% success rate. Peso figures converted at ₱58.79 per US$ (end-2025 close). All in `config/config.yaml` |
| **Report** | [`reports/final_report.md`](reports/final_report.md) (also [PDF](reports/final_report.pdf)) |
| **Decks** | Technical: [`presentations/technical_deck.slides.html`](presentations/technical_deck.slides.html) (also [PDF](presentations/technical_deck.pdf)) · Business: [`presentations/business_deck.pptx`](presentations/business_deck.pptx) |

## Highlights

* **I found and fixed a data-leakage trap.** 75% of rows are near-copies of another customer. A random split reports
  ROC-AUC 0.99; a leak-aware group split (`StratifiedGroupKFold` on near-duplicate groups) gives the honest 0.94.
* **Domain features that matter.** The engineered `AddressesPerTenureMonth` is the top driver in both mutual
  information and SHAP.
* **Threshold based on money, not 0.5.** I chose it on out-of-fold training scores to get the highest net campaign value.
* **Marketplace playbook.** The SHAP reasons map to actions a Shopee or Lazada team already has: free-shipping vouchers,
  Coins cashback, fixing complaints first, and timing offers before 9.9 / 11.11 / 12.12 and payday sales.
* **Explainability.** SHAP (global and per customer), PDP/ICE, LIME and permutation importance.
* **Fairness audit with confidence intervals.** Demographic parity, disparate impact and equalised odds for gender,
  marital status and city tier, plus reweighing and `ThresholdOptimizer` mitigation.
* **Deployable.** FastAPI service returning risk, decision and top reasons; Dockerfile; CI with ruff and pytest.

## Repository layout

```
├── config/config.yaml        # every setting: paths, seed, CV, search budget, business and fairness parameters
├── data/
│   ├── README.md             # source, licence and download instructions
│   ├── raw/                  # Kaggle file goes here (git-ignored)
│   └── processed/            # cleaned, de-duplicated data (generated)
├── src/churn/                # the package: one module per lifecycle step
│   ├── data.py               #   load, clean, data dictionary, near-duplicate grouping
│   ├── features.py           #   domain features, winsorizer, preprocessing pipeline
│   ├── eda.py                #   EDA figures and statistical tests
│   ├── selection.py          #   mutual information, L1, RFECV, PCA, t-SNE
│   ├── train.py              #   model zoo, randomised search, group CV, model card
│   ├── business.py           #   campaign value (USD) and threshold choice
│   ├── evaluate.py           #   comparison, ROC/PR, confusion, value and learning curves
│   ├── explain.py            #   SHAP, PDP/ICE, LIME, permutation importance
│   ├── fairness.py           #   fairness metrics, bootstrap CIs, mitigation
│   └── run_pipeline.py       #   runs everything end to end
├── notebooks/
│   ├── 01_problem_framing_and_data.ipynb      # Steps 1-2
│   ├── 02_eda_feature_engineering.ipynb       # Step 3
│   ├── 03_modelling_and_evaluation.ipynb      # Step 4
│   ├── 04_explainability_and_fairness.ipynb   # Step 5
│   └── 05_technical_slides.ipynb              # Step 6 technical deck source
├── models/                   # every tuned pipeline (.joblib), best params (.json), final model + model card
├── reports/
│   ├── final_report.md       # the written report
│   ├── results.json          # every number in the report, machine-readable
│   ├── figures/              # 24 figures
│   └── tables/               # every table as CSV
├── presentations/            # technical deck (HTML + PDF), business deck (PPTX) and its build script
├── app/main.py               # FastAPI service (optional Step 8)
├── tests/                    # unit tests on synthetic data with the real schema
├── scripts/                  # helper scripts (offline slides, report HTML/PDF)
├── Dockerfile · Makefile · requirements.txt · pyproject.toml · .github/workflows/ci.yml
```

## Quick start

Python 3.11+ (tested on 3.13).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
make data            # or download the Kaggle file into data/raw/ by hand (see data/README.md)
make run             # full pipeline, about 6 minutes on 4 cores
make test            # unit tests
```

`make run` regenerates `data/processed/`, `models/`, `reports/figures/`, `reports/tables/` and `reports/results.json`.
Then open the notebooks (`jupyter lab notebooks/`) or rebuild the decks (`make slides`, `make deck`).

## Serve the model (optional Step 8)

```bash
make app             # http://localhost:8000/docs
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"Tenure": 1, "Complain": 1, "NumberOfAddress": 6, "CityTier": 3, "WarehouseToHome": 29}'
# {"churn_probability": 0.99..., "contact_for_retention": true, "threshold": 0.13, "top_risk_drivers": [...]}
make docker          # same API in a container
```

Monitoring, versioning and rollback plan: see Section 8 of the [report](reports/final_report.md#8-optional-deployment-and-mlops).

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

![SHAP summary](reports/figures/12_shap_beeswarm.png)

## Use of generative AI (optional Step 9)

I used an AI assistant (Claude) as a pair programmer to set up the repository, draft code, notebooks and
documentation, look up Southeast Asian market figures, review my analysis, and edit the write-up to match my own style. All numbers come from code in this
repository, and I reviewed the results and conclusions myself. Details are in Section 9 of the report.

## Licence

Code: MIT. Data: see the Kaggle dataset page; it is not redistributed in this repository.
