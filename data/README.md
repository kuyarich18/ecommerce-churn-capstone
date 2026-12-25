# Data

## Main dataset (committed)

| | |
|---|---|
| **Dataset** | E-commerce Customer Churn Analysis and Prediction |
| **Source** | Kaggle, uploaded by Ankit Verma: https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction |
| **File** | `data/raw/E Commerce Dataset.xlsx` (sheets: `Data Dict`, `E Comm`) |
| **Size** | 5,630 customers x 20 columns, 16.8% churn |
| **License** | CC BY-NC-SA 4.0, see [`raw/LICENSE.md`](raw/LICENSE.md). Committed unchanged so the repo rebuilds with no download |

If you want a fresh copy anyway: `make data` (no Kaggle account needed for this public dataset).

`data/processed/churn_clean.csv` (cleaned, de-duplicated) is produced by `python -m churn.run_pipeline`. It is an adapted copy of the Kaggle file, shared under the same CC BY-NC-SA 4.0 license.
The full data dictionary is in `reports/tables/data_dictionary.csv` and in the final report (Section 2),
together with a datasheet and a data-quality scorecard.

