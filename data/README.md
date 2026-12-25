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

## External check: real Shopee users (downloaded, not committed)

| | |
|---|---|
| **Dataset** | Shopee Code League 2020, Marketing Analytics (will a user open a marketing email?) |
| **Source** | Kaggle mirror of the competition files: https://www.kaggle.com/datasets/ilosvigil/shopee-marketing-data |
| **Size used** | `train_processed.csv`: 73,539 emails, 7 Shopee markets, sent 16 Jul to 2 Sep 2019 |
| **License** | The mirror points to the original competition rules on Kaggle. I use it only for this non-commercial coursework check and don't redistribute it |

```bash
make shopee      # downloads to data/external/shopee_marketing/
make external    # python -m churn.external -> reports/shopee_check.json, figures 26-27
```
