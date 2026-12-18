# Data

| | |
|---|---|
| **Dataset** | E-commerce Customer Churn Analysis and Prediction |
| **Source** | Kaggle, uploaded by Ankit Verma: https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction |
| **File** | `E Commerce Dataset.xlsx` (sheets: `Data Dict`, `E Comm`) |
| **Size** | 5,630 customers x 20 columns, 16.8% churn |
| **Licence** | As listed on the Kaggle page; used here for non-commercial education |

## How to get it

Option A (no account needed for this public dataset):

```bash
curl -L -o data/raw/churn.zip \
  https://www.kaggle.com/api/v1/datasets/download/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction
unzip data/raw/churn.zip -d data/raw/
```

Option B: download it from the Kaggle page and put `E Commerce Dataset.xlsx` in `data/raw/`.

`data/raw/` is git-ignored. `data/processed/churn_clean.csv` (cleaned, de-duplicated)
is produced by `python -m churn.run_pipeline` and is committed so readers can see the clean data.

The full data dictionary is in `reports/tables/data_dictionary.csv` and in the final report.
