# E-commerce Customer Churn Prediction

**End-to-end machine learning capstone (AIM, Pillar 5):** predict which customers of an online retailer are about to
leave, explain why, check the model for bias, and turn the scores into a profitable retention campaign.

| | |
|---|---|
| **Task** | Binary classification (churn yes/no), 16.6% positive class |
| **Data** | [Kaggle: E-commerce Customer Churn](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction), 5,630 customers x 20 columns |
| **Final model** | LightGBM in a leak-free scikit-learn pipeline |
| **Test results** | ROC-AUC **0.956** · PR-AUC **0.802** · recall **0.81** at precision **0.70** |
| **Business value** | about **+6,400 per 1,000 customers** vs -7,200 for "offer to everyone" (stated assumptions) |
| **Report** | [`reports/final_report.md`](reports/final_report.md) (also [PDF](reports/final_report.pdf)) |
| **Decks** | Technical: [`presentations/technical_deck.slides.html`](presentations/technical_deck.slides.html) (also [PDF](presentations/technical_deck.pdf)) · Business: [`presentations/business_deck.pptx`](presentations/business_deck.pptx) |

## Highlights

* **Found and fixed a data-leakage trap.** 75% of rows are near-copies of another customer. A random split reports
  ROC-AUC 0.99; a leak-aware group split (`StratifiedGroupKFold` on near-duplicate groups) gives the honest 0.94.
* **Domain features that matter.** The engineered `AddressesPerTenureMonth` is the top driver in both mutual
  information and SHAP.
* **Business-driven threshold.** Chosen on out-of-fold training scores to maximise net campaign value.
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
│   ├── business.py           #   campaign value and threshold choice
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
├── scripts/                  # helper scripts (offline slides)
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
# {"churn_probability": 0.99..., "contact_for_retention": true, "threshold": 0.11, "top_risk_drivers": [...]}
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

An AI assistant (Claude) was used as a pair programmer to scaffold the repository, draft code, notebooks and
documentation, and review the analysis. All numbers come from code in this repository; the author reviewed the
results and conclusions. Details in Section 9 of the report.

## Licence

Code: MIT. Data: see the Kaggle dataset page; it is not redistributed in this repository.
