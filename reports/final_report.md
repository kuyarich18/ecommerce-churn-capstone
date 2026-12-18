# Predicting Customer Churn for an E-commerce Retailer

**AIM Capstone, Pillar 5** · End-to-end machine learning lifecycle · Author: Rich

All numbers in this report are produced by `python -m churn.run_pipeline` (seed 42) and stored in
`reports/results.json` and `reports/tables/`. Figures are in `reports/figures/`.

---

## Executive summary

* **Problem.** About 1 in 6 customers of an online retailer churn. Acquiring a new customer costs several times
  more than keeping one, so the business wants to know *who is about to leave* early enough to send a retention offer.
* **Approach.** Binary classification on 5,073 de-duplicated customer records with 19 behavioural features.
  Seven models (from a majority-class baseline to XGBoost and LightGBM) were tuned with randomised search and
  5-fold cross-validation.
* **A data-leakage trap was found and fixed.** 75% of rows are near-copies of another customer (same record with
  one or two fields blanked or changed). A naive random split lets the model "see" test customers during training
  and reports **ROC-AUC 0.991**. With a leak-aware *group* split the honest figure is **ROC-AUC 0.94**. All results below use the honest split.
* **Final model: LightGBM.** On held-out customers: ROC-AUC **0.956**, PR-AUC **0.802** (4.7x the 0.17 baseline),
  and at the business threshold of 0.11 it catches **81% of churners** with **70% precision**.
* **Business value.** Contacting the 20% of customers the model flags is worth about **6,400 per 1,000 customers**
  under the stated assumptions (about **641k a year for 100k customers**), whereas sending the offer to everyone *loses* about 720k.
* **Top churn drivers** (SHAP): adding delivery addresses quickly relative to tenure, short tenure
  (first 1-2 months), a recent complaint, longer warehouse distances and tier-3 cities.
* **Fairness.** Gender passes the four-fifths rule (DI 0.89) but the model misses more male churners. Marital status and
  city tier fail it, partly because their *true* churn rates differ (single 30% vs married 11%). Reweighing brings the
  gender equalised-odds gap under 0.1 with no loss of precision; fairlearn's `ThresholdOptimizer` closes the
  marital-status gap (0.13 to 0.02) at a precision cost.

---

## 1. Problem understanding and framing

### Business context
The client is an online retailer (marketplace selling laptops, phones, fashion and groceries). The retention team
can send a targeted offer (cashback voucher, free delivery, priority support) to customers at risk. Offers cost money,
so sending one to everyone is wasteful; sending none loses customers. The question is **which customers to contact this month**.

### Data-science framing
| | |
|---|---|
| **Task type** | Supervised **binary classification** (`Churn` = 1/0). We need a ranked risk score per customer, then a yes/no contact decision, which is exactly what a probabilistic classifier gives. Regression does not apply (no continuous target), and clustering would not use the known churn labels. |
| **Unit of prediction** | One customer, using last-month behaviour |
| **Class balance** | 16.6% positive: imbalanced, so accuracy alone is misleading (predicting "nobody churns" is 83% accurate) |

### Success metrics
| Type | Metric | Why | Target | Achieved |
|---|---|---|---|---|
| Primary technical | **PR-AUC** (average precision) | Focuses on the minority churn class; used for model selection | > 0.70 | **0.802** |
| Technical | ROC-AUC | Standard ranking quality, threshold-free | > 0.90 | **0.956** |
| Technical | Recall at the chosen threshold | Share of real churners we reach | >= 0.80 | **0.81** |
| Technical | Precision at the chosen threshold | Share of offers that go to real churners | >= 0.60 | **0.70** |
| Business KPI | Net campaign value per 1,000 customers | Money saved minus offer cost | > 0 and > "contact everyone" | **+6,412** vs -7,201 |
| Business KPI | Contact rate | Load on the retention team | <= 25% | **20.0%** |
| Responsible AI | Disparate impact >= 0.8 and equalised-odds gap < 0.1 per sensitive group | Fair treatment | see Section 5 | met for gender after mitigation |

**Value model** (config `business:` block, placeholder figures to be replaced with real company numbers):
a retained churner is worth 250 a year; an offer costs 20; 30% of contacted churners stay.
Net value = (true positives x 0.30 x 250) - (customers contacted x 20).

---

## 2. Data collection and understanding

**Source:** *E-commerce Customer Churn Analysis and Prediction*, Kaggle (Ankit Verma),
<https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction>.
One Excel file with a `Data Dict` sheet and the `E Comm` data sheet: **5,630 customers x 20 columns**.

### Overview
* **Feature types:** 1 ID, 1 binary target, 13 numeric (continuous, counts and ordinal scores), 5 categorical.
* **Missing values:** 7 numeric columns have 4.5-5.5% missing (`DaySinceLastOrder` 5.5%, `OrderAmountHikeFromlastYear` 4.7%,
  `Tenure` 4.7%, `OrderCount` 4.6%, `CouponUsed` 4.5%, `HourSpendOnApp` 4.5%, `WarehouseToHome` 4.5%). No column is missing in a way that blocks use.
* **Inconsistent labels:** `Phone` vs `Mobile Phone` (login device), `CC` vs `Credit Card` and `COD` vs `Cash on Delivery`
  (payment), `Mobile` vs `Mobile Phone` (order category).
* **Outliers (Tukey 1.5 x IQR):** heavy right tails in `OrderCount` (13.9% of rows), `CouponUsed` (12.5%),
  `CashbackAmount` (7.5%); isolated extremes such as `WarehouseToHome` = 127 km (next highest 36) and `NumberOfAddress` = 22.
* **Duplicates:** 557 exact duplicate customers (identical except ID), plus many near-duplicates (Section 3.2).

![class balance](figures/01_class_balance.png) ![missing](figures/02_missing_values.png)

### Data dictionary
| Variable | Type / unit | Description | Range / values | Missing |
|---|---|---|---|---|
| CustomerID | Identifier | Unique customer ID (dropped before modelling) | 50001-55630 | 0% |
| **Churn** | Binary target | 1 = churned, 0 = retained | 0, 1 | 0% |
| Tenure | Numeric, months | Time with the company | 0-61 | 4.7% |
| PreferredLoginDevice | Categorical | Login device | Mobile Phone, Computer | 0% |
| CityTier | Ordinal 1-3 | City development tier (1 = most developed) | 1, 2, 3 | 0% |
| WarehouseToHome | Numeric, km | Warehouse-to-home distance | 5-127 | 4.5% |
| PreferredPaymentMode | Categorical | Preferred payment method | Debit Card, Credit Card, E wallet, UPI, Cash on Delivery | 0% |
| Gender | Categorical, **sensitive** | Customer gender | Male, Female | 0% |
| HourSpendOnApp | Numeric, hours | Time on app/website | 0-5 | 4.5% |
| NumberOfDeviceRegistered | Count | Registered devices | 1-6 | 0% |
| PreferedOrderCat | Categorical | Preferred category last month | Laptop & Accessory, Mobile Phone, Fashion, Grocery, Others | 0% |
| SatisfactionScore | Ordinal 1-5 | Service satisfaction | 1-5 | 0% |
| MaritalStatus | Categorical, **sensitive** | Marital status | Single, Married, Divorced | 0% |
| NumberOfAddress | Count | Saved delivery addresses | 1-22 | 0% |
| Complain | Binary | Complaint raised last month | 0, 1 | 0% |
| OrderAmountHikeFromlastYear | Numeric, % | Growth in order value vs last year | 11-26 | 4.7% |
| CouponUsed | Count | Coupons used last month | 0-16 | 4.5% |
| OrderCount | Count | Orders last month | 1-16 | 4.6% |
| DaySinceLastOrder | Numeric, days | Recency of last order | 0-46 | 5.5% |
| CashbackAmount | Numeric, currency | Average cashback last month | 0-325 | 0% |

---

## 3. Preprocessing, applied EDA and feature engineering

### 3.1 Cleaning (`src/churn/data.py`)
| Issue | Treatment | Why |
|---|---|---|
| Inconsistent category labels | Merged synonyms (`CC` -> `Credit Card`, etc.) | Avoids splitting one category's signal across two dummies |
| 557 exact duplicates | Dropped (5,630 -> 5,073 rows) | They add no information and inflate CV scores |
| Missing numeric values | Median imputation **plus a missing-indicator column**, fitted on the training fold only | Median is robust to skew; the indicator lets the model learn if "missing" itself is informative |
| Outliers | **Winsorised** to the training-set IQR fences (custom `Winsorizer`); binary flags left untouched | Keeps every customer (no data loss) while stopping extremes like 127 km from dominating linear models and SVMs |
| Scaling / encoding | `StandardScaler` for numerics, one-hot for categoricals | Needed by logistic regression, SVM and PCA; harmless for trees |

All imputation, capping, scaling and encoding live inside one scikit-learn `Pipeline`, so they are re-fitted inside
every CV fold and **nothing from validation or test data leaks into training**.

### 3.2 Near-duplicate leakage (critical finding)
After removing exact duplicates, 52% of test customers in a random split still had a training customer that
matched them on 17 of 19 fields, with the **same churn label 100% of the time**. The file appears to have been
augmented by copying customers and blanking or nudging one or two values.

`data.near_duplicate_groups()` links rows that differ in at most 2 fields (union-find): **3,830 of 5,073 rows sit in
multi-row groups** (3,157 groups in total, largest 4, none with mixed labels).
Most groups are pairs (1,913), and within a pair the field that differs is usually `CouponUsed` (1,307 pairs),
`MaritalStatus` (657) or `SatisfactionScore` (403). So the copies look like synthetic augmentation of the same customer,
and **marital status is partly unreliable**, which matters for the fairness audit (Section 5.3). Every split and CV in this project uses
`StratifiedGroupKFold`, so all copies of a customer stay on the same side.

| Same LightGBM pipeline, 5-fold CV on all data | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Random stratified K-fold (naive) | 0.991 | 0.958 | 0.909 |
| **Stratified group K-fold (leak-aware)** | **0.940** | **0.796** | **0.702** |

The naive scheme overstates PR-AUC by 16 points. Many public notebooks on this dataset report 0.97-0.99 accuracy
for this reason.

### 3.3 Applied EDA (`src/churn/eda.py`)
![numeric](figures/03_numeric_distributions.png)
![categories](figures/05_churn_rate_by_category.png)
![tenure](figures/07_churn_by_tenure.png)

Key observations (statistical tests in `reports/tables/chi2_categorical.csv` and `mannwhitney_numeric.csv`):
* **Tenure is the strongest single signal.** Median tenure is 1 month for churners vs 10 for stayers
  (Mann-Whitney rank-biserial 0.62). Churn is over 50% in months 0-1, then drops below 10%, and is zero after 22 months.
* **Complaints triple churn:** 31% vs 11% (chi-square 312, p < 1e-60).
* **Category matters:** mobile-phone buyers churn at 26%, grocery buyers at 4%.
* **Single customers churn at 27% vs 11% for married** (chi-square 172). This matters for the fairness audit.
* **Tier-3 cities** churn more (22%) than tier-1 (14%).
* **Counter-intuitive:** satisfaction score 5 has the *highest* churn (23%). The score may be collected at the moment
  of a support contact, or be unreliable; we keep it but flag it as a data-quality question for the business.
* **Correlations** (Spearman, `06_correlation_heatmap.png`): `CouponUsed` and `OrderCount` are strongly linked (0.72);
  `CashbackAmount` rises with tenure (0.45). No pair is so collinear that a feature must be dropped.
* **Clustering tendency:** Hopkins statistic 0.83 (0.5 = random), and the t-SNE map shows tight local pockets: the data is
  strongly clustered, which is consistent with the near-duplicate finding.

### 3.4 Domain-driven feature engineering (`src/churn/features.py::DomainFeatures`)
| New feature | Definition | Business rationale |
|---|---|---|
| `AddressesPerTenureMonth` | NumberOfAddress / (Tenure + 1) | Many addresses in a short time signals an unstable or exploratory account |
| `IsNewCustomer` | Tenure <= 1 | First-month cohort has 50%+ churn |
| `NewAndComplained` | IsNewCustomer x Complain | A complaint in the first month is a strong trigger |
| `TenureStage` | Tenure binned 0-1 / 2-6 / 7-12 / 13-24 / 25+ months | Lifecycle stage (binning) |
| `CashbackPerOrder` | CashbackAmount / OrderCount | Value the customer receives per order |
| `CouponsPerOrder` | CouponUsed / OrderCount | Promotion dependence |

`AddressesPerTenureMonth` became the **single most important feature** in both mutual information and SHAP,
ahead of every raw column, which validates the domain reasoning.

### 3.5 Feature selection: filter, embedded and wrapper (`src/churn/selection.py`)
After encoding there are 37 model inputs: 13 raw numeric, 6 engineered, 7 missing-value flags and 11 one-hot category columns.
Three selection methods were compared with the *same* logistic model under leak-aware 5-fold CV:

| Feature set | # features | CV PR-AUC |
|---|---|---|
| All features | 37 | 0.721 +/- 0.029 |
| Filter: top-18 by mutual information | 18 | 0.663 +/- 0.022 |
| **Embedded: L1 logistic regression (1-SE rule, C = 0.032)** | **20** | **0.731 +/- 0.022** |
| Wrapper: RFECV (logistic) | 30 | 0.726 +/- 0.029 |
| PCA, 19 components (90% variance) | 19 | 0.694 +/- 0.018 |

![mi](figures/08_mutual_information.png) ![l1](figures/09b_l1_path.png)

* The **L1 embedded method** gives the best linear model with about half the features: less noise and a simpler story.
* The **mutual-information filter** scores each feature on its own, so it misses features that only matter in combination
  (e.g. payment mode with tenure) and does worst. The **RFECV wrapper** drops 7 features at no cost.
* The final tree models use all 37 inputs, because gradient boosting does its own embedded selection (it only splits on
  useful features) and tuning showed no benefit from pre-selection.

### 3.6 Dimensionality reduction
![pca](figures/10_pca.png)
19 of 37 principal components explain 90% of variance. PC1 (15.9%) loads on tenure, tenure stage, addresses per
tenure month, the new-customer flag and cashback: a **"customer maturity" axis**, and churners sit clearly at its
low end in the 2-D projection. PC2 (10.4%) is an order-activity axis (orders, coupons, cashback per order).
A logistic model on the 19 components still scores *lower* (0.694) than on raw features, because PCA blends a few
decisive, interpretable features with noise. PCA is therefore used for **visualisation and diagnostics only**.
The t-SNE map (`11_tsne.png`) shows churners concentrated in several local pockets rather than one cluster,
which favours non-linear models.

---

## 4. Model implementation and comparison

### 4.1 Set-up (`src/churn/train.py`)
* **Split:** 80/20 stratified **group** split (4,071 train / 1,002 test; 16.5% and 17.1% churn).
* **Tuning:** `RandomizedSearchCV`, 25 candidates per model, 5-fold `StratifiedGroupKFold`, scored on PR-AUC.
* **Imbalance:** class weights (`class_weight="balanced"`, XGBoost `scale_pos_weight` = 5.1) rather than SMOTE, so no
  synthetic customers are created and probabilities stay closer to calibrated.
* **Reproducibility:** one config file (`config/config.yaml`), fixed seed, every tuned pipeline saved to
  `models/<name>.joblib` with its best hyper-parameters in `models/<name>_params.json`, plus `models/model_card.json`
  (threshold, metrics, features, package versions).

### 4.2 Results
| Model | CV PR-AUC (train) | Test ROC-AUC | Test PR-AUC | F1 @0.5 | Recall @0.5 | Precision @0.5 |
|---|---|---|---|---|---|---|
| **LightGBM** | **0.790 +/- 0.018** | **0.956** | **0.802** | 0.700 | 0.649 | **0.760** |
| XGBoost | 0.787 +/- 0.016 | 0.941 | 0.770 | **0.710** | 0.731 | 0.691 |
| Random Forest | 0.773 +/- 0.028 | 0.929 | 0.697 | 0.584 | 0.497 | 0.708 |
| Logistic Regression | 0.726 +/- 0.021 | 0.881 | 0.671 | 0.602 | 0.784 | 0.489 |
| SVM (RBF) | 0.724 +/- 0.031 | 0.888 | 0.691 | 0.641 | 0.585 | 0.709 |
| Decision Tree | 0.644 +/- 0.041 | 0.874 | 0.601 | 0.621 | 0.848 | 0.490 |
| Baseline (majority class) | 0.165 | 0.500 | 0.171 | 0.000 | 0.000 | 0.000 |

![comparison](figures/19_model_comparison.png)
![roc pr](figures/20_roc_pr_curves.png)

### 4.3 Choice of final model
**LightGBM** is selected because it has the **highest cross-validated PR-AUC** (the pre-registered selection metric,
computed on training folds only, never on the test set), and it also has the best test ROC-AUC and PR-AUC.
XGBoost is statistically tied on CV (difference 0.004, inside one standard deviation) and is the backup model.
F1 at 0.5 is not used to choose, because 0.5 is not the operating threshold (Section 4.4).
Gradient boosting beats linear models by about 0.06 PR-AUC because churn depends on interactions
(e.g. "new *and* complained") and thresholds (tenure <= 1) that trees capture naturally.
Tuned LightGBM: 366 trees, 32 leaves, learning rate 0.10, row/column subsampling 0.98/0.93 (`models/lightgbm_params.json`).

### 4.4 Decision threshold and business value
The default 0.5 threshold is not a business decision. Using **out-of-fold training predictions** (so the test set
stays untouched) the threshold that maximises net campaign value is **0.11**. It is low because a wasted offer (20)
is cheap compared with the expected value of reaching a churner (0.30 x 250 = 75), and because class weighting makes
LightGBM's scores conservative for the positive class.

| On 1,002 held-out customers | Value |
|---|---|
| Customers contacted | 200 (20.0%) |
| Churners caught | 139 of 171 (recall 0.81) |
| Wasted offers | 61 (precision 0.70) |
| Net value | **+6,425** (6,412 per 1,000 customers) |
| Contact everyone instead | -7,215 |
| Annualised for 100k customers | **about +641k** (vs about -720k for "contact everyone") |

![confusion](figures/21_confusion_matrix.png) ![value](figures/22_value_curve.png)

The value curve stays above 6,000 per 1,000 customers for thresholds from 0.05 to about 0.3 and above 5,000 up to 0.75,
so the result is robust to the exact threshold and to moderate errors in the cost assumptions.

---

## 5. Critical thinking: explainability, limitations, bias and fairness

### 5.1 Explainability (`src/churn/explain.py`)
**Global, SHAP (TreeExplainer on 1,000 test customers)**
![shap](figures/12_shap_beeswarm.png)
Top drivers by mean |SHAP|: `AddressesPerTenureMonth` (1.93), `Tenure` (1.43), `Complain` (1.12), `WarehouseToHome` (0.70),
`CityTier` (0.67), `SatisfactionScore` (0.62), preferring Laptop & Accessory (0.57, *protective*),
`CashbackPerOrder` (0.46) and `NumberOfDeviceRegistered` (0.46). Permutation importance on the test set gives the same top 3.

**Partial dependence and ICE**
![pdp](figures/16_pdp_ice.png)
Risk climbs steadily as addresses per tenure month rise, drops sharply after the first two months of tenure and again
after about 22 months, and rises gently with warehouse distance. The ICE curves fan out, which shows the effect is not the same for everyone (interactions),
another reason a linear model under-performs.

**Local explanation for one flagged customer (SHAP waterfall + LIME)**
A one-month customer who has already saved 6 addresses, complained, lives 29 km from the warehouse and buys mobile
phones scores 1.00. SHAP and LIME agree on the main reasons: many addresses for their tenure, the complaint, being new,
and the new-and-complained interaction.
![waterfall](figures/15_shap_waterfall_customer.png)
![lime](figures/17_lime_customer.png)

These per-customer reasons are also returned by the API (`top_risk_drivers`), so a retention agent can tailor the offer
(e.g. resolve the complaint first instead of sending a voucher).

### 5.2 Limitations
| Risk | Evidence | What we did / recommend |
|---|---|---|
| **Data leakage from near-duplicates** | 75% of rows in duplicate groups; naive CV overstates PR-AUC by 0.16 | Group-aware split and CV everywhere; report only honest scores |
| **Overfitting** | Train PR-AUC 1.00 vs CV 0.790 vs test 0.802 | Gap between train and CV is large, but CV and test agree, so generalisation is stable. The learning curve (`23_learning_curve.png`) is still rising: more data would help more than more tuning |
| **Class imbalance** | 16.6% churn | Class weights, PR-AUC as the selection metric, business-driven threshold |
| **Possible target leakage** | `DaySinceLastOrder`, `Complain` are measured "last month"; if recorded *after* the churn event they would leak | Confirm with the data owner that all features are captured before the churn label date |
| **Synthetic / augmented data** | Near-copies that differ mainly in coupons, marital status or satisfaction; odd satisfaction pattern; tight t-SNE pockets | Treat absolute scores as optimistic; validate on real recent data before launch |
| **Assumed business figures** | Value, cost and success rate are placeholders | Kept in config; value curve is flat near the optimum so conclusions hold for moderate changes; run an A/B test to measure the real offer success rate |
| **Small groups** | City tier 2 has only 34 test customers (5 churners) | Report bootstrap confidence intervals for fairness metrics |

### 5.3 Bias and fairness audit (`src/churn/fairness.py`, fairlearn 0.15)
**Sensitive attributes:** Gender, MaritalStatus (personal characteristics) and CityTier (a socio-economic / regional proxy).
Gender and MaritalStatus are **not model inputs** ("fairness through unawareness"); CityTier is kept because it carries
legitimate logistics information, but it is audited.

Metrics on the test set at the business threshold (95% bootstrap CIs, 500 resamples):

| Attribute | Demographic-parity diff | Disparate impact (DI) | DI 95% CI | Equalised-odds diff | EO 95% CI | Four-fifths rule | EO < 0.1 |
|---|---|---|---|---|---|---|---|
| Gender | 0.023 | **0.89** | 0.70-0.99 | 0.132 | 0.03-0.24 | pass | **fail** |
| MaritalStatus | 0.129 | 0.54 | 0.41-0.69 | 0.135 | 0.05-0.29 | **fail** | **fail** |
| CityTier | 0.122 | 0.55 | 0.13-0.73 | 0.250 | 0.18-0.34 | **fail** | **fail** |

![fairness](figures/18_fairness_by_group.png)

Interpretation:
* **Gender:** men and women are flagged at similar rates (DI 0.89), but the model catches 89% of female churners and
  only 76% of male churners, so male churners are more often missed (an equal-opportunity gap).
* **Marital status:** single customers are flagged far more often (28% vs 15% for married), so DI fails. But single
  customers *really do* churn more (30% vs 11%). The more relevant gap is in error rates: married churners are caught
  77% of the time vs 91% for divorced customers. For a retention offer (a benefit, not a penalty),
  **equalised odds is the more appropriate criterion** than demographic parity.
* **City tier:** tier-3 customers have a higher false-positive rate (12% vs 6% in tier 1). The tier-2 numbers rest on only
  5 churners, so the very wide CI (DI 0.13-0.73) means we cannot conclude much about that group.
* **Data caveat:** marital status differs between near-copies of the same customer in 657 pairs, so part of this
  attribute looks synthetic; marital-status fairness results should be re-checked on real data.
* **Unawareness check:** re-training *with* Gender and MaritalStatus as inputs narrows the gender gap (EO 0.13 -> 0.04)
  but makes marital status much worse (EO 0.135 -> 0.235, DI 0.54 -> 0.42) for no accuracy gain. Adding protected
  attributes is not a fix; keeping them out of the model and mitigating explicitly is safer.

### 5.4 Mitigation experiments
Each mitigation was fitted on out-of-fold **training** predictions (or training data) and evaluated on the untouched test set.

| Gender | Recall | Precision | DI | EO diff |
|---|---|---|---|---|
| Original (single threshold 0.11) | 0.81 | 0.70 | 0.89 | 0.132 |
| **Pre-processing: reweighing (Kamiran & Calders)** | 0.79 | **0.71** | **0.92** | **0.096** |
| Post-processing: ThresholdOptimizer (equalised odds) | 0.95 | 0.57 | 0.98 | 0.061 |

| MaritalStatus | Recall | Precision | DI | EO diff |
|---|---|---|---|---|
| Original | 0.81 | 0.70 | 0.54 | 0.135 |
| **ThresholdOptimizer (equalised odds)** | 0.92 | 0.59 | 0.64 | **0.025** |
| ThresholdOptimizer (demographic parity) | 0.94 | 0.50 | 0.97 | 0.155 |
| Reweighing | 0.81 | 0.69 | 0.57 | 0.119 |

| CityTier | Recall | Precision | DI | EO diff |
|---|---|---|---|---|
| Original | 0.81 | 0.70 | 0.55 | 0.250 |
| ThresholdOptimizer (equalised odds) | 0.95 | 0.58 | 0.81 | 0.166 |
| ThresholdOptimizer (demographic parity) | 0.94 | 0.55 | 0.97 | 0.069 |
| Reweighing | 0.81 | 0.68 | 0.54 | 0.241 |

Note the trade-off in the marital-status table: forcing demographic parity equalises *selection* rates but makes error
rates *less* equal (EO 0.155), which is why the two criteria cannot both be met when base rates differ.

**Recommendations**
1. **Gender: retrain with reweighing.** It brings the equalised-odds gap under 0.1 and DI up to 0.92 while keeping
   precision, and gender is only used as a training weight, never at decision time.
2. **Marital status: equalised-odds post-processing is effective** (gap 0.135 -> 0.025) and raises recall, but costs
   11 points of precision (more offers to non-churners). Because a wasted offer is cheap, this is affordable; it uses
   marital status at decision time, so it needs a legal/ethics review first. Do not force demographic parity.
3. **City tier:** investigate the cause before mitigating. Tier-3 customers live further from warehouses, and delivery
   distance is a legitimate, fixable driver (faster delivery may reduce churn itself).
4. **Monitor monthly:** recompute these tables on new data and alert if DI < 0.8 or EO > 0.1 with a CI that excludes the threshold.

---

## 6. Presentations
* Technical deck (peers): `presentations/technical_deck.slides.html` (Jupyter/reveal.js slides, open in any browser), source `notebooks/05_technical_slides.ipynb`.
* Business deck (executives): `presentations/business_deck.pptx`.

## 7. Repository and reproducibility
See `README.md`. One command (`make run` or `python -m churn.run_pipeline`) regenerates every figure, table, model
and this report's numbers in about 6 minutes on a 4-core laptop. Unit tests (`pytest`) run on synthetic data with
the same schema, so CI does not need the Kaggle file.

## 8. Optional: deployment and MLOps
* **Local API:** FastAPI app (`app/main.py`) with `/health` and `/predict`; returns probability, contact decision and the
  top 3 SHAP risk drivers. `make app`, then <http://localhost:8000/docs>.
* **Container:** `Dockerfile` (`make docker`).
* **CI:** GitHub Actions runs `ruff` and `pytest` on every push (`.github/workflows/ci.yml`).
* **Config-driven runs:** every parameter in `config/config.yaml`; the model card records config and library versions.
* **Monitoring plan:** weekly score-distribution drift (PSI > 0.2 on the score or top-5 features triggers review),
  monthly realised churn vs predicted (PR-AUC on newly labelled customers), monthly fairness tables.
* **Versioning and rollback:** models saved with timestamped model cards; keep the previous `final_model.joblib`
  and roll back by redeploying it if live PR-AUC drops more than 0.05 below the validation figure.

## 9. Use of generative AI
An AI assistant (Claude) was used as a pair programmer to scaffold the repository, draft code and documentation, and
review the analysis. Every number in this report comes from code that runs in the repository; the near-duplicate
leakage finding came from an explicit check of train/test overlap. All conclusions were reviewed by the author.

## References
* Kaggle dataset: ankitverma2010/ecommerce-customer-churn-analysis-and-prediction.
* Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions* (SHAP).
* Ribeiro, Singh & Guestrin (2016), *"Why Should I Trust You?"* (LIME).
* Hardt, Price & Srebro (2016), *Equality of Opportunity in Supervised Learning* (equalised odds post-processing).
* Kamiran & Calders (2012), *Data preprocessing techniques for classification without discrimination* (reweighing).
* Bird et al. (2020), *Fairlearn: A toolkit for assessing and improving fairness in AI*.
