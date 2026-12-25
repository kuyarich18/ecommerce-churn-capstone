# Changelog

All notable changes to this project. Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-21
First submitted version for AIM Pillar 5 (Capstone).

### Added
- External relevance check on 73,539 real Shopee marketing emails from 7 markets (Shopee Code League 2020):
  `src/churn/external.py`, `notebooks/06_external_shopee_check.ipynb`, figures 26-27, `make shopee` / `make external`.
- Report Section 2: Shopee/Lazada field mapping, datasheet and data-quality scorecard.
- Paired bootstrap significance test between the top models (`evaluate.paired_bootstrap`).
- `docs/DEPLOYMENT.md`, a per-step deliverables map in the report and README.
- Step 9: Claude-written retention note (`/explain`, `src/churn/genai.py`), saved prompt/output examples, number
  check, `docs/GENAI.md`, demo video and GIF.
- CHANGELOG, CONTRIBUTING, CITATION.cff, badges.
- MLflow experiment tracking (`src/churn/tracking.py`) and a committed run log (`reports/experiment_log.csv`).
- Gender-reweighed model saved as the recommended pilot model (`models/final_model_gender_reweighed.joblib`).
- Report Section 3.7 (feature importance), APA 7 references with in-text citations.

### Changed
- The Kaggle data file is now committed (CC BY-NC-SA 4.0 allows it), so the repo rebuilds with no download.
- Both decks redone with one message and one large chart per slide (12 slides each).
- Framing moved to a Southeast Asian marketplace (Shopee / Lazada); all money in US dollars (PHP 58.79 per US$).
- Write-up in the author's own voice, in American English.
- The money figures now state the campaign rule: scored monthly, at most one voucher per flagged customer a year.
- Notebook 03 renamed to `03_modeling_and_evaluation.ipynb`.

## [0.1.0] - 2026-12-18
### Added
- End-to-end pipeline: cleaning, near-duplicate grouping, EDA, domain features, feature selection, PCA/t-SNE,
  seven tuned models with group-aware CV, money-based threshold, SHAP/PDP/ICE/LIME, fairness audit and mitigation.
- Notebooks 01-05, final report, technical and business decks, FastAPI app, Dockerfile, CI.

[1.0.0]: https://github.com/kuyarich18/ecommerce-churn-capstone/releases/tag/v1.0.0
[0.1.0]: https://github.com/kuyarich18/ecommerce-churn-capstone/commit/3752e13
