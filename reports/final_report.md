# Predicting Customer Churn on a Southeast Asian E-commerce Marketplace

**AIM Capstone, Pillar 5** · End-to-end machine learning project · **John Richell Rodriguez**

GitHub repository: <https://github.com/kuyarich18/ecommerce-churn-capstone>

All results use a fixed random seed (42), so the full analysis can be reproduced exactly with one command (Section 7).

---

## Where I'm coming from

I've spent more than ten years in BPO operations and five in US healthcare, mostly in learning and development (L&D)
and process excellence. So when I look at a machine learning model, I don't start with the algorithm. I start with
the three questions I ask about every change I've helped roll out:

* **Does it move the numbers we already track?** For a marketplace that means churn rate, repeat orders, voucher
  spend and the cost to keep one customer. A model that scores well but doesn't change those is just a nice chart.
* **Will people actually use it, and use it well?** The CRM or voucher team needs a short list of who to contact and
  *why*, not a black-box score. If they don't trust it, it's just another screen on their desktop.
* **What happens to the customer if it gets something wrong?** A missed churner is a lost customer. A false alarm is a
  wasted 85-cent (₱50) voucher. And if the model keeps missing one group of people, that's a fairness problem, not just an error.

These questions matter a lot in Southeast Asia. Shopee, Lazada and TikTok Shop together hold 98.8% of platform
e-commerce in the region (Momentum Works, 2026), and they all sell almost the same products. A shopper who leaves
doesn't stop shopping online. They just open a different app. So the real question isn't "can I predict churn?"
but "can I put the right voucher in front of the right person, before they switch, without wasting money?"
That's the thread running through this report.

### Key terms used in this report
| Term | Plain meaning |
|---|---|
| Churn | A customer who stopped buying. Here, one who left during the period the data covers |
| GMV (gross merchandise value) | The total value of everything sold on the platform |
| Take rate | The share of GMV the platform keeps as commission and fees (about 11.4% for Shopee) |
| AOV (average order value) | The average amount of one order (here in US dollars) |
| Classification model | A model that sorts each customer into "likely to leave" or "likely to stay" |
| Threshold | The risk score cut-off. Above it, the customer gets a voucher |
| Recall | Out of all customers who really left, how many the model caught |
| Precision | Out of all customers the model flagged, how many really were leaving |
| ROC-AUC / PR-AUC | Scores from 0 to 1 for how well the model ranks leavers above stayers. PR-AUC focuses on the leavers |
| Data leakage | When the model gets to "see the answers" during training, so test scores look better than real life |
| SHAP | A method that shows which factors pushed one customer's risk score up or down |
| Disparate impact (DI) | Compares how often different groups get flagged. Below 0.8 is a warning sign |
| Equalized odds (EO) | Compares how often the model is *wrong* for different groups. Above 0.1 is a warning sign |

### How to check this submission
This PDF holds all my written answers. The code, notebooks, models, decks and demo video are in the GitHub repository:
<https://github.com/kuyarich18/ecommerce-churn-capstone> (also uploaded as `John_Richell_Rodriguez_Pillar_5_Capstone_Code.zip`).

| Step | Required deliverable | In this report | In the repository |
|---|---|---|---|
| 1. Problem framing | Problem statement, task type, target metric | Section 1 (problem statement, framing table, success metrics) | `notebooks/01_problem_framing_and_data.ipynb` |
| 2. Data | Dataset overview + data dictionary | Section 2 (source, Shopee/Lazada field mapping, overview, data dictionary, datasheet, data-quality scorecard, check on real Shopee users) | `data/raw/` (committed, CC BY-NC-SA), `reports/tables/data_dictionary.csv`, `notebooks/01_...`, `notebooks/06_external_shopee_check.ipynb`, `src/churn/external.py` |
| 3. Preprocessing, EDA, features | EDA + Feature Engineering Report, reproducible code, justifications | Section 3 (EDA + Feature Engineering Report: cleaning, scaling, encoding, binning, domain features, EDA, clustering tendency, feature importance, feature selection, PCA and t-SNE) | `notebooks/02_eda_feature_engineering.ipynb`, `src/churn/data.py`, `eda.py`, `features.py`, `selection.py` |
| 4. Models | Trained models, metrics, model comparison | Section 4 (comparison table, significance test, choice) | `models/` (saved models, params, model card), `reports/tables/model_comparison.csv`, `model_significance.csv`, `reports/experiment_log.csv` (MLflow), `notebooks/03_modeling_and_evaluation.ipynb` |
| 5. Ethics and bias | Bias & Fairness Analysis section in the final report | Section 5.1 (explainability), 5.2 (limitations), 5.3 (Bias & Fairness Analysis) and 5.4 (mitigation) | `notebooks/04_explainability_and_fairness.ipynb`, `src/churn/explain.py`, `fairness.py`, `models/final_model_gender_reweighed.joblib` |
| 6. Presentations | Technical deck + business deck | Section 6 | `presentations/` (uploaded as `..._Technical_Deck.pdf`, `..._Business_Deck.pptx`) |
| 7. GitHub | Repo link, final report, reproducible code | Section 7 (release v1.0.0) | [https://github.com/kuyarich18/ecommerce-churn-capstone](https://github.com/kuyarich18/ecommerce-churn-capstone), `README.md`, `requirements.txt`, `reports/final_report.pdf`, `data/raw/` (data committed), `CHANGELOG.md`, `CITATION.cff` |
| 8. Deployment (optional) | Running app, deployment guide, demo media | Section 8 (incl. MLflow tracking, CI, monitoring, rollback) | `app/`, `Dockerfile`, `src/churn/tracking.py`, [`docs/DEPLOYMENT.md`](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/docs/DEPLOYMENT.md), `docs/demo.gif` |
| 9. GenAI (optional) | GenAI documentation, code + examples, demo video | Section 9 | [`docs/GENAI.md`](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/docs/GENAI.md), `src/churn/genai.py`, `docs/genai/examples/`, [demo video](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/docs/demo.mp4) |

**Demo video (24 seconds):** the portal doesn't take video files, so watch it here:
<https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/docs/demo.mp4> (direct download: <https://github.com/kuyarich18/ecommerce-churn-capstone/raw/main/docs/demo.mp4>).

---

## Executive summary

* **The problem.** In the Philippines and the rest of Southeast Asia, online shopping is dominated by a few big
  marketplaces. Shopee, Lazada and TikTok Shop together hold almost 99% of platform GMV in the region. Shoppers can
  switch between these apps in seconds, so keeping customers is just as important as getting new ones. In my data about
  1 in 6 customers churn. I wanted to find these customers early so the platform can send them a voucher before they leave.
* **What I did.** I treated this as a binary classification problem on 5,073 customer records with 19 behavior
  features. I trained and tuned seven models, from a simple baseline up to XGBoost and LightGBM.
* **Is the stand-in data relevant to Shopee?** There's no public Shopee or Lazada churn data, so I mapped every field to
  its marketplace equivalent and ran a side check on **73,539 real Shopee marketing emails from 7 markets** (Shopee Code
  League 2020). The same idea holds there: how recently and how often a user did something predicts whether they do it
  again (35% vs 4% open rate). It also showed that at-risk users are harder to reach by email.
* **I found a data leakage problem and fixed it.** 75% of the rows are near-copies of another customer. If you split
  the data randomly, the model has already "seen" most of the test customers and you get a ROC-AUC of **0.991**.
  When I kept the copies together (group split), the honest score is **0.94**. Everything in this report uses the honest split.
* **Final model: LightGBM.** On customers it never saw: ROC-AUC **0.956** and PR-AUC **0.802** (the baseline is 0.17).
  At my chosen threshold of 0.13 it catches **80% of churners** and **70% of the people it flags really are churners**.
* **Business value (in US dollars).** I based the numbers on Shopee Philippines figures (11 orders a year, US$5.38
  average order, about 11.4% take rate) and a US$0.85 voucher, converted at ₱58.79 per US$. Customers are scored every
  month, but each flagged customer gets **at most one voucher a year** (a 12-month cool-down). Under that rule,
  sending vouchers only to the 20% of customers the model flags is worth about **US$109 per 1,000 customers a year**,
  or about **US$10.9k a year for 100,000 customers** (about US$109k per million). Sending the voucher to everyone
  instead would *lose* about US$50k.
* **Main reasons customers leave** (SHAP): adding many delivery addresses in a short time, being new (first 1 to 2
  months), filing a complaint, living far from the warehouse, and living outside the main cities. These map directly to
  things a marketplace can act on: free-shipping vouchers, faster complaint handling and better onboarding.
* **Fairness.** Men and women are flagged at similar rates (DI 0.87), but the model misses more male churners.
  Marital status and city tier fail the four-fifths rule, partly because their real churn rates are different
  (single 30% vs married 11%). I tested fixes on held-out customers. Reweighing brings the gender gap under 0.1
  (0.15 to 0.096) at the same or better value (US$111 vs US$109 per 1,000), so that version is saved as the
  **recommended pilot model**. The scored model in this report is still the original, which keeps the 0.15 gap.
  fairlearn's `ThresholdOptimizer` fixes the marital-status gap (0.13 to 0.02) but sends more vouchers to non-churners.

---

## 1. Problem understanding and framing

### Business context
I framed this project around a Philippine or Southeast Asian online marketplace, something like Shopee or Lazada.
I picked this because these platforms are what people around me actually use, and the market is big:

* Southeast Asian platform e-commerce reached **US$157.6B GMV in 2025** (up 22.8%). Shopee has about 53% of it, and
  the top three platforms together have **98.8%** (Momentum Works, 2026).
* In the Philippines, Shopee has about **55% of GMV**, TikTok Shop 29% and Lazada 16%. The average order value is
  **₱316 (about US$5.38) on Shopee**, ₱416 (US$7.08) on Lazada and ₱198 (US$3.37) on TikTok Shop, and a Shopee shopper
  made about **11 orders in 2025** (Cube Asia, 2026).
* Sea Limited (Shopee's parent) reported US$127.4B GMV and US$14.5B marketplace revenue for 2025, so Shopee earns
  roughly **11.4% of every dollar** that goes through it (Sea Limited, 2026).

Since all three apps sell almost the same products, it is very easy for a shopper to leave. When a customer stops
buying on one platform, most of the time they didn't stop shopping online. They just moved to the other app. That is
why retention matters so much in this market.

The retention team has a lot of tools to win customers back: **discount and free-shipping vouchers, Shopee Coins or
LazCoins cashback, and the big campaign days (9.9, 10.10, 11.11, 12.12 and payday sales)**. But vouchers cost
money. If you give them to everyone, you lose money, and if you give them to nobody, you lose customers. So the
question I am answering is: **which customers should get a retention voucher this month?**

### Problem statement
**Each month, predict which active customers are likely to stop buying on the marketplace, so the retention team can
send vouchers only to the ones worth saving, and make more money than sending vouchers to everyone or to no one.**

### Data-science framing
| | |
|---|---|
| **Task type** | Supervised **binary classification** (`Churn` = 1 or 0). I need a risk score for each customer and then a yes or no decision on whether to send a voucher, which is exactly what a classifier that outputs probabilities gives. Regression doesn't fit because there is no continuous target, and clustering would ignore the churn labels that I already have. |
| **Target metric** | **PR-AUC** for choosing the model, then **net campaign value per 1,000 customers** for choosing the cut-off (details below) |
| **What I predict for** | One customer, based on their last month of behavior |
| **Class balance** | 16.6% churn. This is imbalanced, so accuracy is misleading: a model that says "nobody churns" is already 83% accurate |

### Success metrics
| Type | Metric | Why I used it | Target | Result |
|---|---|---|---|---|
| Main technical metric | **PR-AUC** (average precision) | Focuses on the churners, the small class. I used it to pick the model | > 0.70 | **0.802** |
| Technical | ROC-AUC | Overall ranking quality, doesn't depend on a threshold | > 0.90 | **0.956** |
| Technical | Recall at my threshold | How many real churners get a voucher | >= 0.80 | **0.80** |
| Technical | Precision at my threshold | How many vouchers go to real churners | >= 0.60 | **0.70** |
| Business KPI | Net campaign value per 1,000 customers | Commission saved minus voucher cost | > US$0 and better than "voucher for everyone" | **+US$109** vs −US$505 |
| Business KPI | Contact rate | Share of customers who get a voucher (at most one each a year) | <= 25% | **19.7%** |
| Responsible AI | Disparate impact >= 0.8 and equalized-odds gap < 0.1 per group | Treating groups fairly | see Section 5 | Gender: DI met; EO gap 0.15 in the scored model, 0.096 in the reweighed pilot model. Marital status and city tier not met (Section 5.4) |

### My cost assumptions (US dollars)
These are set in the `business:` block of `config/config.yaml`, so they can be changed easily. The Philippine sources
report in pesos, so I converted at **₱58.79 per US$**, the peso's closing rate for 2025 (Philippine Daily Inquirer,
2025). The take rate comes from Sea Limited's own US-dollar figures, so it needs no conversion.

| Assumption | Value | Where it comes from |
|---|---|---|
| Orders per customer per year | 11 | Cube Asia (2026): Shopee PH shoppers averaged 11 orders in 2025 |
| Average order value | US$5.38 | Cube Asia (2026): Shopee PH average order value ₱316, FY2025, ÷ 58.79 |
| Platform take rate | 11.4% | Sea Limited (2026): US$14.5B marketplace revenue ÷ US$127.4B GMV |
| **Value of keeping one customer for a year** | **US$6.74** | 11 × US$5.38 × 11.4%. This is what the *platform* earns, not the GMV (the GMV would be about US$59) |
| Cost of one retention voucher | US$0.85 | My assumption: a ₱50-off or free-shipping voucher (US$0.85), about 16% of an average order |
| Share of contacted churners who stay | 30% | My assumption, to be checked with an A/B test |
| Vouchers per flagged customer per year | 1 | My campaign rule: scored monthly, with a 12-month cool-down after a voucher |
| Customers per year | 100,000 | Used only to scale the result to a yearly figure |

Net value = (churners reached × 30% × US$6.74) − (customers contacted × US$0.85).

So reaching one real churner is worth about US$2.02 on average, while a voucher costs US$0.85. That's why it makes sense to
send vouchers fairly widely, but not to everyone.

**How the timing works.** A saved customer is worth one year of commission (US$6.74), so the math only holds if each
flagged customer gets **one voucher a year**. The model scores everyone monthly, and a customer who got a voucher is
skipped for the next 12 months. Sending the same list a second voucher within the year would cost another US$0.85 each
with no extra customers saved in my numbers, so it would lose money. Every yearly figure in this report uses this rule.

---

## 2. Data collection and understanding

**Source:** *E-commerce Customer Churn Analysis and Prediction*, Kaggle (Verma, 2021),
<https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction>.
It is one Excel file with a `Data Dict` sheet and an `E Comm` data sheet: **5,630 customers × 20 columns**.

**About using this data for an APAC marketplace.** I searched for a public customer-level churn dataset from Shopee,
Lazada or any Southeast Asian platform, but I couldn't find one. These companies don't publish customer data. The
Kaggle data comes from an anonymous online retailer. Some features (UPI payments, city tiers) suggest it is from India,
which is also an Asian mobile-first market with cash on delivery, e-wallets and big sale events. So I use it as a
**proxy**. The features are things any Shopee or Lazada data team would also have, and I map each one to the Philippine
context below. Before using this model for real, it should be retrained on the platform's own data.

**Why this data fits a Shopee or Lazada setting.** Every field has a clear equivalent in a SEA marketplace's own data:

| Field in the data | Shopee / Lazada equivalent | How close |
|---|---|---|
| `Tenure` | Months since the account was created | Direct |
| `DaySinceLastOrder`, `OrderCount` | Days since last checkout, checkouts in the last month (both in Shopee's own data, Section 2, "Checking relevance") | Direct |
| `OrderAmountHikeFromlastYear` | Year-on-year change in the shopper's basket value | Direct |
| `CashbackAmount` | Shopee Coins or LazCoins earned | Close |
| `CouponUsed` | Platform, shop and campaign vouchers claimed (9.9, 11.11, 12.12, payday sales) | Close |
| `Complain` | Return or refund request, "order not received" dispute (Shopee Guarantee, LazMall returns) | Close |
| `SatisfactionScore` | In-app order rating or CSAT survey after a chat with support | Close |
| `WarehouseToHome` | Distance or lead time from the fulfillment hub; Visayas and Mindanao orders take longer | Close |
| `CityTier` | Metro Manila and big cities vs provincial areas | Close |
| `PreferredPaymentMode` | COD, e-wallets (GCash, Maya, ShopeePay, Lazada Wallet), cards. "UPI" plays the e-wallet role | Close |
| `PreferredLoginDevice`, `NumberOfDeviceRegistered` | App vs desktop logins, devices linked to the account | Direct |
| `HourSpendOnApp` | Session time in the app | Direct |
| `NumberOfAddress` | Saved delivery addresses | Direct |
| `PreferedOrderCat` | Top category bought (Shopee Mall / LazMall categories) | Close; the categories differ |
| `Gender`, `MaritalStatus` | Profile fields, often blank | Used only for the fairness audit, never as model inputs |
| `Churn` | No order in the next period | Definition not published; Section 5.2 |

What's missing that a real platform would have: browsing and add-to-cart events, campaign-day behavior, seller
ratings and delivery times per order. These would likely make a real model better, not worse.

### Overview

* **Feature types:** 1 ID, 1 binary target, 13 numeric (continuous, counts and scores), 5 categorical.
* **Missing values:** 7 numeric columns have 4.5% to 5.5% missing (`DaySinceLastOrder` 5.5%, `OrderAmountHikeFromlastYear` 4.7%,
  `Tenure` 4.7%, `OrderCount` 4.6%, `CouponUsed` 4.5%, `HourSpendOnApp` 4.5%, `WarehouseToHome` 4.5%). None of them is missing so much that I had to drop it.
* **Inconsistent labels:** `Phone` vs `Mobile Phone` (login device), `CC` vs `Credit Card` and `COD` vs `Cash on Delivery`
  (payment), `Mobile` vs `Mobile Phone` (order category).
* **Outliers (Tukey 1.5 × IQR):** long right tails in `OrderCount` (13.9% of rows), `CouponUsed` (12.5%) and
  `CashbackAmount` (7.5%), plus a few extreme values like `WarehouseToHome` = 127 km (the next highest is 36) and `NumberOfAddress` = 22.
* **Duplicates:** 557 exact duplicate customers (same except the ID), plus many near-duplicates (Section 3.2).

![class balance](figures/01_class_balance.png) ![missing](figures/02_missing_values.png)

### Data dictionary
| Variable | Type / unit | Description | Range / values | Missing |
|---|---|---|---|---|
| CustomerID | Identifier | Unique customer ID (dropped before modeling) | 50001-55630 | 0% |
| **Churn** | Binary target | 1 = churned, 0 = stayed | 0, 1 | 0% |
| Tenure | Numeric, months | How long the customer has been with the platform | 0-61 | 4.7% |
| PreferredLoginDevice | Categorical | Login device | Mobile Phone, Computer | 0% |
| CityTier | Ordinal 1-3 | City development tier (1 = most developed) | 1, 2, 3 | 0% |
| WarehouseToHome | Numeric, km | Distance from warehouse to home | 5-127 | 4.5% |
| PreferredPaymentMode | Categorical | Preferred payment method | Debit Card, Credit Card, E wallet, UPI, Cash on Delivery | 0% |
| Gender | Categorical, **sensitive** | Customer gender | Male, Female | 0% |
| HourSpendOnApp | Numeric, hours | Time spent on the app or website | 0-5 | 4.5% |
| NumberOfDeviceRegistered | Count | Registered devices | 1-6 | 0% |
| PreferedOrderCat | Categorical | Category ordered most last month | Laptop & Accessory, Mobile Phone, Fashion, Grocery, Others | 0% |
| SatisfactionScore | Ordinal 1-5 | Satisfaction with the service | 1-5 | 0% |
| MaritalStatus | Categorical, **sensitive** | Marital status | Single, Married, Divorced | 0% |
| NumberOfAddress | Count | Saved delivery addresses | 1-22 | 0% |
| Complain | Binary | Complaint raised last month | 0, 1 | 0% |
| OrderAmountHikeFromlastYear | Numeric, % | Growth in order value vs last year | 11-26 | 4.7% |
| CouponUsed | Count | Vouchers used last month | 0-16 | 4.5% |
| OrderCount | Count | Orders last month | 1-16 | 4.6% |
| DaySinceLastOrder | Numeric, days | Days since the last order | 0-46 | 5.5% |
| CashbackAmount | Numeric, currency | Average cashback last month (like Coins) | 0-325 | 0% |

### Datasheet
Following the "Datasheets for Datasets" idea (Gebru et al., 2021), this is what I know and don't know about the data.

| Question | Answer |
|---|---|
| Who made it and why? | Uploaded to Kaggle by Ankit Verma for churn analysis practice. The company behind it isn't named |
| When was it collected? | Not stated. The Kaggle page was last updated January 26, 2021, so the data is from 2020 or earlier |
| Where is it from? | Not stated. UPI payments and city tiers suggest an Indian online retailer |
| What is one row? | One customer, with last-month behavior and a churn flag |
| How was churn defined? | Not stated (Section 5.2 lists the risk this creates) |
| Known biases | Near-copies of the same customers (75% of rows sit in near-duplicate groups); the stand-in customers are much more active than the average Shopee user (see below); categories match an electronics-heavy retailer, not a marketplace |
| Personal data | No names or contact details. Gender and marital status are sensitive and only used to audit fairness |
| License | CC BY-NC-SA 4.0 (non-commercial, credit the author, share alike). I redistribute it unchanged in `data/raw/` for coursework |
| Maintenance | None. It's a static snapshot |

### Data-quality scorecard
| Dimension | Check | Result | Score |
|---|---|---|---|
| Completeness | Share of cells filled | 98.4% (7 columns with 4.5% to 5.5% missing) | Good |
| Uniqueness | Exact duplicate customers (ignoring the ID) | 557 rows (9.9%) once labels are merged | Poor, fixed by dropping them |
| Uniqueness | Near-duplicates (rows differing in 2 fields or fewer) | 75% of the cleaned rows are in a group | Poor, handled with group-aware splits |
| Consistency | Same value with two labels | 3 columns (`Phone`/`Mobile Phone`, `CC`/`Credit Card`, `COD`/`Cash on Delivery`) | Fair, fixed by mapping |
| Validity | Values outside sensible ranges | No negatives; extreme values such as 127 km and 22 addresses | Fair, capped inside the pipeline |
| Label quality | Near-duplicate groups with conflicting churn labels | 0 | Good |
| Timeliness | Age of the data | About 5 years old, before TikTok Shop's growth in SEA | Poor for live use |
| Relevance to SEA | Field mapping and the Shopee check below | All fields map; recency and frequency signals confirmed on Shopee users | Fair (stand-in, not Shopee data) |

### Checking relevance on real Shopee users (`src/churn/external.py`, `notebooks/06_external_shopee_check.ipynb`)
There's no public Shopee churn data, but Shopee did release data for its **Shopee Code League 2020 Marketing Analytics**
competition: **73,539 marketing emails** to users in **7 Shopee markets**, sent from July 16 to September 2, 2019, with
the user's recent logins, checkouts and email opens. The target is whether the user opened the email. That isn't churn,
so this is **supporting evidence, not a validation of my churn model**. I asked one question: on real Shopee users, do
recency and frequency of past behavior predict the next action, as they do in my churn model?

![shopee recency](figures/26_shopee_open_rate_by_recency.png)

* **Recency works on Shopee too.** Users who opened an email in the last 7 days opened the next one 35% of the time.
  After 31 to 90 days without opening, that falls to 4%. The users opening the most emails in the last 30 days (top
  quarter) opened 43%, compared with 4% for the bottom quarter.
* **The history of the same behavior is the strongest signal.** Trained on the earlier send dates and tested on the last
  20%, a LightGBM with only country, age and subject line gets ROC-AUC 0.660. Adding checkout and login activity
  gets 0.669. Adding the user's own email history lifts it to **0.884** (PR-AUC 0.647). For churn, the "same behavior"
  is buying, and tenure and order history are among my model's top SHAP drivers.
* **A caution for the campaign.** Users with no checkout on record open the fewest emails (14% vs 17% for recent buyers).
  The shoppers most at risk are the hardest to reach by email, so my 30% voucher success rate may be optimistic for email
  alone. In-app and push messages should be part of the plan.
* **The stand-in customers are more active than Shopee's.** Median days since the last order is 3 in the stand-in data
  vs 22 days since the last checkout on Shopee, and median orders last month is 2 vs 0. So a real Shopee base would
  likely have more dormant users and a higher churn rate, and the model and threshold would need retraining.

Data source: Kaggle mirror of the competition files (Khosasi, 2020). Its license points to the
competition rules, which need a Kaggle login to read. I use the data only for this non-commercial check and don't
redistribute it; `make shopee` downloads it.

---

## 3. EDA + Feature Engineering Report (preprocessing, EDA and feature engineering)

### 3.1 Cleaning (`src/churn/data.py`)
| Issue | What I did | Why |
|---|---|---|
| Inconsistent category labels | Merged the synonyms (`CC` → `Credit Card`, etc.) | Otherwise one category gets split into two columns |
| 557 exact duplicates | Dropped them (5,630 → 5,073 rows) | They add nothing and make CV scores look better than they are |
| Missing numeric values | Median imputation **plus a missing-value flag**, fitted on the training fold only | The median isn't affected by skew, and the flag lets the model learn if "missing" means something |
| Outliers | **Capped (winsorized)** at the training-set IQR fences with my own `Winsorizer`. Binary flags are left alone | I keep every customer, but a value like 127 km can't dominate the linear models and SVM |
| Scaling and encoding | `StandardScaler` for numbers, one-hot encoding for categories | Needed for logistic regression, SVM and PCA. Trees don't mind |

All of these steps are inside one scikit-learn `Pipeline`. This means they are re-fitted inside every CV fold, so
**no information from validation or test data leaks into training**.

### 3.2 Near-duplicate leakage (my most important finding)
Even after removing exact duplicates, 52% of the test customers in a random split had a training customer that matched
them on 17 of 19 fields, and these pairs had the **same churn label 100% of the time**. It looks like the dataset was
made bigger by copying customers and changing or blanking one or two values.

I wrote `data.near_duplicate_groups()` to link rows that differ in 2 fields or fewer (using union-find).
**3,830 of the 5,073 rows are in groups with more than one row** (3,157 groups, the largest has 4 rows, and no group
has mixed labels). Most groups are pairs (1,913). Inside a pair, the field that changes is usually `CouponUsed`
(1,307 pairs), `MaritalStatus` (657) or `SatisfactionScore` (403). So the copies look like synthetic versions of the same
customer, and **marital status is partly unreliable**, which matters for the fairness audit (Section 5.3).
Every split and CV in this project uses `StratifiedGroupKFold`, so all copies of a customer stay on the same side.

| Same LightGBM pipeline, 5-fold CV on all data | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Random stratified K-fold (naive) | 0.991 | 0.958 | 0.909 |
| **Stratified group K-fold (leak-aware)** | **0.940** | **0.796** | **0.702** |

The naive split makes PR-AUC look 16 points better than it really is. I think this is why many public notebooks on
this dataset report 97% to 99% accuracy.

### 3.3 EDA (`src/churn/eda.py`)
![numeric](figures/03_numeric_distributions.png)
![categories](figures/05_churn_rate_by_category.png)
![tenure](figures/07_churn_by_tenure.png)

What I found (chi-square tests for categories, Mann-Whitney tests for numbers):

* **Tenure is the strongest signal.** Churners have a median tenure of 1 month vs 10 months for customers who stay
  (Mann-Whitney rank-biserial 0.62; Mann & Whitney, 1947). Churn is above 50% in months 0 to 1, falls below 10% after that, and is zero after 22 months.
  For a marketplace this means **the first one or two months decide everything**: the welcome voucher and first delivery have to go well.
* **Complaints triple churn:** 31% vs 11% (chi-square 312, p < 1e-60). A bad return or refund experience pushes people to the other app.
* **Category matters:** mobile-phone buyers churn at 26%, grocery buyers at only 4%. Grocery is a repeat habit; a phone is a one-time purchase.
* **Single customers churn at 27% vs 11% for married ones** (chi-square 172). This comes back in the fairness audit.
* **Tier-3 cities** churn more (22%) than tier-1 (14%). In the Philippines this is like provincial buyers who wait longer and pay more for shipping.
* **Something odd:** satisfaction score 5 has the *highest* churn (23%). Maybe the score is collected right after a support
  ticket, or maybe it isn't reliable. I kept it but I flag it as a data-quality question.
* **Correlations** (Spearman, `06_correlation_heatmap.png`): `CouponUsed` and `OrderCount` move together (0.72), and
  `CashbackAmount` goes up with tenure (0.45). No pair is so correlated that I had to drop a feature.
* **Clustering tendency:** the Hopkins statistic (Hopkins & Skellam, 1954) is 0.83 (0.5 would be random) and the t-SNE map shows tight little
  pockets. This fits with the near-duplicate problem.

### 3.4 Feature engineering based on how marketplaces work (`src/churn/features.py::DomainFeatures`)
| New feature | Definition | Why I made it |
|---|---|---|
| `AddressesPerTenureMonth` | NumberOfAddress / (Tenure + 1) | Many addresses in a short time looks like a voucher-hunting or "trying it out" account |
| `IsNewCustomer` | Tenure <= 1 | The first-month group has 50%+ churn |
| `NewAndComplained` | IsNewCustomer × Complain | A complaint in the first month is a strong warning sign |
| `TenureStage` | Tenure binned into 0-1 / 2-6 / 7-12 / 13-24 / 25+ months | Where the customer is in their lifecycle |
| `CashbackPerOrder` | CashbackAmount / OrderCount | How much cashback (Coins) the customer gets per order |
| `CouponsPerOrder` | CouponUsed / OrderCount | How much the customer depends on vouchers |

`AddressesPerTenureMonth` ended up as the **most important feature** in SHAP and permutation importance, ahead of
every original column, and in the top three by mutual information. I was happy about this because it showed the business reasoning was right.

### 3.5 Feature selection: filter, embedded and wrapper (`src/churn/selection.py`)
After encoding there are 37 inputs: 13 raw numeric, 6 engineered, 7 missing-value flags and 11 one-hot columns.
I compared three selection methods using the *same* logistic regression and the same leak-aware 5-fold CV:

| Feature set | # features | CV PR-AUC |
|---|---|---|
| All features | 37 | 0.721 ± 0.029 |
| Filter: top 18 by mutual information | 18 | 0.663 ± 0.022 |
| **Embedded: L1 logistic regression (1-SE rule, C = 0.032)** | **20** | **0.731 ± 0.022** |
| Wrapper: RFECV (logistic) | 30 | 0.726 ± 0.029 |
| PCA, 19 components (90% variance) | 19 | 0.694 ± 0.018 |

![mi](figures/08_mutual_information.png) ![l1](figures/09b_l1_path.png)

* **L1 (embedded)** gave the best linear model with about half the features. Less noise and easier to explain.
* The **mutual-information filter** looks at each feature on its own, so it misses features that only matter together
  (like payment mode combined with tenure). It did the worst. The **RFECV wrapper** dropped 7 features with no loss.
* For the final tree models I kept all 37 inputs. Gradient boosting already picks useful features when it splits, and
  in tuning, pre-selecting features didn't help.

### 3.6 Dimensionality reduction
![pca](figures/10_pca.png)
19 of the 37 principal components explain 90% of the variance. PC1 (15.9%) is made of tenure, tenure stage, addresses
per tenure month, the new-customer flag and cashback, so I call it the **"how established is this customer" axis**.
Churners sit clearly at the low end. PC2 (10.4%) is about order activity (orders, vouchers, cashback per order).
A logistic model on the 19 components scored *lower* (0.694) than on the original features, because PCA mixes the few
strong, easy-to-explain features with noise. So I only used PCA for **visualization and checking**, not for the final model.
The t-SNE map (`11_tsne.png`) shows churners in several small pockets, not one cluster, which suggests a non-linear model will do better.

### 3.7 Feature importance and explainability (summary)
The brief asks for feature importance as part of feature engineering, so here is how the three methods compare on the
final LightGBM. The full explainability work (SHAP plots, PDP/ICE, LIME) is in Section 5.1.

| Rank | SHAP, mean absolute value (Lundberg & Lee, 2017) | Permutation importance (test set) | Mutual information (filter, Section 3.5) |
|---|---|---|---|
| 1 | `AddressesPerTenureMonth` (engineered), 1.93 | `AddressesPerTenureMonth`, 0.182 | `CashbackPerOrder` (engineered), 0.128 |
| 2 | `Tenure`, 1.43 | `Complain`, 0.100 | `Tenure`, 0.125 |
| 3 | `Complain`, 1.12 | `Tenure`, 0.072 | `AddressesPerTenureMonth`, 0.122 |

![shap importance](figures/13_shap_importance.png)

SHAP and permutation importance both put the engineered `AddressesPerTenureMonth` first, and in mutual information it
is third, almost tied with the top two. Engineered features take first place in all three methods. That's the evidence that the marketplace reasoning behind
the features added real signal. Scaling (`StandardScaler`), one-hot encoding and binning (`TenureStage`) are all part
of the same pipeline (Sections 3.1 and 3.4).

---

## 4. Model implementation and comparison

### 4.1 Set-up (`src/churn/train.py`)

* **Split:** 80/20 stratified **group** split (4,071 train and 1,002 test customers; 16.5% and 17.1% churn).
* **Tuning:** scikit-learn's (Pedregosa et al., 2011) `RandomizedSearchCV` with 25 candidates per model, 5-fold `StratifiedGroupKFold`, scored on PR-AUC.
* **Imbalance:** class weights (`class_weight="balanced"`, and `scale_pos_weight` = 5.1 for XGBoost) instead of SMOTE.
  I didn't want to create fake customers, especially since the data already has copies.
* **Reproducibility:** one config file (`config/config.yaml`), a fixed seed, every tuned pipeline saved in
  `models/<name>.joblib` with its best settings in `models/<name>_params.json`, and a `models/model_card.json`
  (threshold, metrics, features, library versions). Every run is also logged to MLflow (Section 8).

### 4.2 Results
| Model | CV PR-AUC (train) | Test ROC-AUC | Test PR-AUC | F1 @0.5 | Recall @0.5 | Precision @0.5 |
|---|---|---|---|---|---|---|
| **LightGBM** | **0.790 ± 0.018** | **0.956** | **0.802** | 0.700 | 0.649 | **0.760** |
| XGBoost | 0.787 ± 0.016 | 0.941 | 0.770 | **0.710** | 0.731 | 0.691 |
| Random Forest | 0.773 ± 0.028 | 0.929 | 0.697 | 0.584 | 0.497 | 0.708 |
| Logistic Regression | 0.726 ± 0.021 | 0.881 | 0.671 | 0.602 | 0.784 | 0.489 |
| SVM (RBF) | 0.724 ± 0.031 | 0.888 | 0.691 | 0.641 | 0.585 | 0.709 |
| Decision Tree | 0.644 ± 0.041 | 0.874 | 0.601 | 0.621 | 0.848 | 0.490 |
| Baseline (majority class) | 0.165 | 0.500 | 0.171 | 0.000 | 0.000 | 0.000 |

![comparison](figures/19_model_comparison.png)
![roc pr](figures/20_roc_pr_curves.png)

### 4.3 Why I chose LightGBM
I chose **LightGBM** (Ke et al., 2017) because it has the **highest cross-validated PR-AUC**. I decided before looking at the test set
that this would be the selection metric, and it is computed on the training folds only. LightGBM also had the best
test ROC-AUC and PR-AUC. XGBoost (Chen & Guestrin, 2016) is basically tied on CV (a 0.004 difference, inside one standard deviation), so it is my backup model.
I didn't use F1 at 0.5 to choose, because 0.5 isn't the threshold I actually use (Section 4.4).
The boosting models beat the linear ones by about 0.06 PR-AUC. I think this is because churn depends on combinations
(like "new *and* complained") and cut-offs (tenure <= 1) that trees pick up easily.

**Is LightGBM really better, or is it luck?** I checked with a paired bootstrap on the test set (2,000 resamples; Efron & Tibshirani, 1993).
I resampled whole near-duplicate groups, not single rows, so copies of the same shopper stay together. Each time I
scored both models on the same customers and took the difference (`evaluate.paired_bootstrap`, `reports/tables/model_significance.csv`).

| Comparison | Metric | Difference | 95% CI | p-value |
|---|---|---|---|---|
| LightGBM vs XGBoost | ROC-AUC | +0.015 | 0.004 to 0.027 | 0.004 |
| LightGBM vs XGBoost | PR-AUC | +0.032 | 0.008 to 0.057 | 0.007 |
| LightGBM vs Random Forest | ROC-AUC | +0.027 | 0.014 to 0.041 | < 0.001 |
| LightGBM vs Random Forest | PR-AUC | +0.105 | 0.049 to 0.154 | < 0.001 |

None of the intervals cross zero, so on held-out data LightGBM is better than both runners-up at the 5% level. On the
training CV, XGBoost is still within one standard deviation, so I keep it as the backup.

The tuned LightGBM has 366 trees, 32 leaves, learning rate 0.10 and row/column subsampling of 0.98/0.93 (`models/lightgbm_params.json`).

### 4.4 Choosing the threshold based on money
A threshold of 0.5 is just a default, not a business decision. I used **out-of-fold predictions on the training set**
(so the test set stays untouched) and picked the threshold that gives the highest net campaign value. That threshold is **0.13**.
It's low because a wasted US$0.85 voucher costs less than the US$2.02 I expect to save by reaching a real churner
(30% × US$6.74), and because class weighting makes LightGBM's scores a bit conservative.

| On 1,002 test customers | Result |
|---|---|
| Customers who get a voucher | 197 (19.7%) |
| Churners reached | 137 of 171 (recall 0.80) |
| Vouchers that go to non-churners | 60 (precision 0.70) |
| Net value | **+US$110** (US$109 per 1,000 customers) |
| Voucher for everyone instead | −US$506 |
| Scaled to 100,000 customers a year (one voucher each a year) | **about +US$10.9k** (vs about −US$50.5k for "voucher for everyone") |

![confusion](figures/21_confusion_matrix.png) ![value](figures/22_value_curve.png)

These dollar amounts look small because the platform only keeps about 11% of a US$5 order. At marketplace scale they
add up: about US$109k a year for every million shoppers.

The value curve stays between about US$97 and US$114 per 1,000 customers for any threshold from 0.05 to 0.75, so the
result doesn't depend much on the exact threshold or on small errors in my cost assumptions.

### 4.5 How a Shopee or Lazada team could use this
The model only says *who* to target. How and when to reach them matters just as much in this market:

* **Time it with the campaigns.** Send the voucher a few days before 9.9, 10.10, 11.11, 12.12 or a payday sale (15th and 30th),
  when people are already planning to buy. On the 2025 9.9 sale, Filipino sellers alone sold 11 million items on Shopee in one day (Manila Bulletin, 2025).
* **Match the voucher to the reason.** The SHAP drivers (Section 5.1) tell us why each person is at risk:
    * far from the warehouse or in a provincial area → **free-shipping voucher**
    * filed a complaint → **fix the complaint first** (fast refund or return), not a voucher
    * new customer → a **second-order welcome voucher** within the first month
    * low cashback per order → **bonus Coins** on the next order
* **Use cheap channels first.** In-app push, Shopee Live or affiliate content cost less than a voucher, so the high-risk
  but uncertain customers can get those instead.
* **Watch the voucher fees.** Since January 2026, Shopee PH charges sellers 4% (capped at ₱200, about US$3.40, per item) to join the
  Mega Discount Voucher program and 3.36% for Coins Cashback (BigSeller, 2025). The real cost of a voucher depends on who pays for it, the
  platform or the seller, so the US$0.85 should be replaced with the platform's actual number.

---

## 5. Critical thinking: explainability, limitations, bias and fairness

### 5.1 Explainability (`src/churn/explain.py`)
**Global: SHAP (TreeExplainer on 1,000 test customers; Lundberg & Lee, 2017)**
![shap](figures/12_shap_beeswarm.png)
Top drivers by mean |SHAP|: `AddressesPerTenureMonth` (1.93), `Tenure` (1.43), `Complain` (1.12), `WarehouseToHome` (0.70),
`CityTier` (0.67), `SatisfactionScore` (0.62), preferring Laptop & Accessory (0.57, this one *lowers* risk),
`CashbackPerOrder` (0.46) and `NumberOfDeviceRegistered` (0.46). Permutation importance on the test set gives the same top 3.

**Partial dependence and ICE**
![pdp](figures/16_pdp_ice.png)
Risk goes up steadily as addresses per tenure month go up. It drops sharply after the first two months and again after
about 22 months, and it rises slowly with warehouse distance. The ICE lines spread out, which means the effect is not
the same for every customer. That is another reason the linear model did worse.

**Explaining one flagged customer (SHAP waterfall + LIME; Ribeiro et al., 2016)**
One customer has been with the platform for 1 month, already saved 6 addresses, filed a complaint, lives 29 km from the
warehouse and buys mobile phones. The model gives them a score of 1.00. SHAP and LIME agree on the main reasons: too
many addresses for such a new account, the complaint, being new, and the new-and-complained combination.
![waterfall](figures/15_shap_waterfall_customer.png)
![lime](figures/17_lime_customer.png)

The API also returns these reasons for every customer (`top_risk_drivers`), so the retention team can choose the right
action. For this customer, fixing the complaint first makes more sense than just sending a voucher.

### 5.2 Limitations
| Risk | Evidence | What I did / what I recommend |
|---|---|---|
| **Data leakage from near-duplicates** | 75% of rows are in duplicate groups; naive CV makes PR-AUC look 0.16 better | Group-aware split and CV everywhere; I only report the honest scores |
| **Not real Shopee or Lazada data** | No public SEA platform churn data exists; the Kaggle data is from an anonymous (probably Indian) retailer | I used it as a proxy, mapped every field to its Shopee/Lazada equivalent, and checked on 73.5k real Shopee users that the same recency and frequency signals matter (Section 2). The model must be retrained on the platform's own data before use |
| **Overfitting** | Train PR-AUC 1.00 vs CV 0.790 vs test 0.802 | The gap between train and CV is big, but CV and test agree, so performance on new customers is stable. The learning curve (`23_learning_curve.png`) is still going up, so more data would help more than more tuning |
| **Class imbalance** | 16.6% churn | Class weights, PR-AUC to pick the model, and a threshold based on money |
| **Possible target leakage** | `DaySinceLastOrder` and `Complain` are "last month" values. If they were recorded *after* the customer churned, they would leak the answer | Check with the data owner that all features are recorded before the churn date |
| **Synthetic / copied data** | Near-copies that differ mostly in vouchers, marital status or satisfaction; the odd satisfaction pattern; tight t-SNE pockets | Treat the scores as optimistic and validate on real recent data |
| **Assumed money figures** | Orders, AOV and take rate come from public reports; voucher cost and success rate are my own assumptions | Everything is in the config. The value curve is flat near the best threshold, so the conclusion holds for moderate changes. An A/B test would measure the real success rate |
| **Small groups** | City tier 2 has only 34 test customers (5 churners) | I report bootstrap confidence intervals for the fairness metrics |

### 5.3 Bias & Fairness Analysis (`src/churn/fairness.py`, fairlearn 0.15; Bird et al., 2020)
**Sensitive attributes:** Gender and MaritalStatus (personal characteristics) and CityTier (a regional and income proxy,
which in the Philippines would be like Metro Manila vs the provinces).
Gender and MaritalStatus are **not used as model inputs** ("fairness through unawareness"). I kept CityTier in the model
because it carries real delivery and logistics information, but I still audited it.

Metrics on the test set at my threshold of 0.13 (95% bootstrap confidence intervals, 500 resamples):

| Attribute | Demographic-parity diff | Disparate impact (DI; Feldman et al., 2015) | DI 95% CI | Equalized-odds diff | EO 95% CI | Four-fifths rule | EO < 0.1 |
|---|---|---|---|---|---|---|---|
| Gender | 0.027 | **0.87** | 0.69-0.99 | 0.151 | 0.04-0.26 | pass | **fail** |
| MaritalStatus | 0.124 | 0.55 | 0.41-0.71 | 0.135 | 0.06-0.29 | **fail** | **fail** |
| CityTier | 0.119 | 0.55 | 0.13-0.74 | 0.259 | 0.19-0.35 | **fail** | **fail** |

![fairness](figures/18_fairness_by_group.png)

What this means:

* **Gender:** men and women are flagged at similar rates (DI 0.87), but the model catches 89% of female churners and only
  74% of male churners. So male churners are missed more often and get fewer vouchers (an equal-opportunity gap).
* **Marital status:** single customers are flagged a lot more (27% vs 15% for married), so DI fails. But single customers
  *really do* churn more (30% vs 11%). The more important gap is in errors: the model catches 77% of married churners vs
  91% of divorced churners. Since a voucher is a benefit and not a punishment, I think **equalized odds is the better
  test** here than demographic parity.
* **City tier:** tier-3 customers get more false positives (12% vs 6% in tier 1), so they get more vouchers they did not
  strictly need. Tier 2 has only 5 churners in the test set, and its confidence interval is very wide (DI 0.13 to 0.74),
  so I can't say much about that group.
* **Data warning:** marital status is different between near-copies of the same customer in 657 pairs, so part of this
  column looks synthetic. The marital-status results should be checked again on real data.
* **What if I add the sensitive columns?** Retraining *with* Gender and MaritalStatus as inputs makes the gender gap
  smaller (EO 0.15 → 0.04) but makes marital status much worse (EO 0.135 → 0.224, DI 0.55 → 0.42), with no accuracy
  gain. So adding protected attributes isn't the fix. Keeping them out and fixing the gap on purpose is safer.

### 5.4 Mitigation experiments
I fitted each mitigation on out-of-fold **training** predictions (or the training data) and tested it on the untouched test set.

| Gender | Recall | Precision | DI | EO diff |
|---|---|---|---|---|
| Original (single threshold 0.13) | 0.80 | 0.70 | 0.87 | 0.151 |
| **Pre-processing: reweighing (Kamiran & Calders)** | 0.79 | **0.71** | **0.91** | **0.096** |
| Post-processing: ThresholdOptimizer (equalized odds; Hardt et al., 2016) | 0.95 | 0.57 | 0.98 | 0.061 |

| MaritalStatus | Recall | Precision | DI | EO diff |
|---|---|---|---|---|
| Original | 0.80 | 0.70 | 0.55 | 0.135 |
| **ThresholdOptimizer (equalized odds)** | 0.92 | 0.59 | 0.64 | **0.025** |
| ThresholdOptimizer (demographic parity) | 0.94 | 0.50 | 0.97 | 0.155 |
| Reweighing | 0.80 | 0.69 | 0.58 | 0.135 |

| CityTier | Recall | Precision | DI | EO diff |
|---|---|---|---|---|
| Original | 0.80 | 0.70 | 0.55 | 0.259 |
| ThresholdOptimizer (equalized odds) | 0.95 | 0.58 | 0.81 | 0.166 |
| ThresholdOptimizer (demographic parity) | 0.94 | 0.55 | 0.97 | 0.069 |
| Reweighing | 0.81 | 0.69 | 0.54 | 0.250 |

Look at the marital-status table: forcing demographic parity makes the *selection* rates equal, but makes the error rates
*less* equal (EO 0.155). When the real churn rates are different between groups, you can't satisfy both criteria at the same time.

**My recommendations**

1. **Gender: use the reweighed model for the pilot.** It brings the equalized-odds gap under 0.1 and DI up to 0.91,
   and on the same test customers it does at least as well on every business number: recall 0.79 vs 0.80, precision
   0.71 vs 0.70, PR-AUC 0.810 vs 0.802 and **US$111 vs US$109 per 1,000 customers**. Gender is only used as a training
   weight, never when deciding who gets a voucher. It is saved as `models/final_model_gender_reweighed.joblib`. To be
   clear about what is and isn't done: the model behind the other numbers in this report, the API and the GenAI
   examples is still the original LightGBM, because I fixed the model choice and threshold before running the audit.
   Switching is the first step of the pilot.
2. **Marital status: equalized-odds post-processing works** (gap 0.135 → 0.025) and catches more churners, but costs
   11 points of precision, meaning more vouchers go to people who would have stayed. Since an 85-cent voucher is cheap, this is
   affordable. But it uses marital status at decision time, so it needs a legal and ethics review first (for example
   under the Philippine Data Privacy Act). I wouldn't force demographic parity.
3. **City tier: find the cause first.** Tier-3 customers live further from warehouses, and delivery distance is a real
   problem the platform can fix. Faster provincial delivery or free-shipping vouchers might reduce churn on their own.
4. **Check every month:** recompute these tables on new data and raise an alert if DI < 0.8 or EO > 0.1 and the
   confidence interval doesn't include the threshold.

---

### 5.5 Back to my three questions

* **Does it move the numbers?** Yes, on paper: about US$109 more per 1,000 customers than doing nothing, and it avoids
  the US$50k loss (per 100k customers) of blasting vouchers to everyone. The pilot with a control group (business deck) is how I'd prove it for real.
* **Will people use it?** Every flagged customer comes with their top reasons, so the team knows whether to send a
  free-shipping voucher, bonus Coins or fix a complaint first. That's the part I'd train the team on.
* **What if it's wrong?** I picked the threshold based on what a mistake costs in dollars, I checked who the model
  misses most, and I showed how to close those gaps. I'd keep checking every month, especially after big sale days.

---

## 6. Presentations

* Both decks follow one rule: **one message per slide**, written as the slide title, with one large chart.
* Technical deck (for data science peers, 12 slides): `presentations/technical_deck.slides.html` (Jupyter/reveal.js slides, opens in any browser) and `presentations/technical_deck.pdf`. Source: `notebooks/05_technical_slides.ipynb`.
* Business deck (for managers, non-technical, 12 slides): `presentations/business_deck.pptx`.
* Both decks are also uploaded as `John_Richell_Rodriguez_Pillar_5_Capstone_Technical_Deck.pdf` and `..._Business_Deck.pptx`.

## 7. Repository and reproducibility
Repository: <https://github.com/kuyarich18/ecommerce-churn-capstone> (release **v1.0.0**). See `README.md` for set-up.

* **One command rebuilds everything.** The Kaggle file is in the repo (its CC BY-NC-SA 4.0 license allows sharing it for
  non-commercial use with credit), so `make run` rebuilds every figure, table, model and number in this report in about
  6 minutes on a 4-core laptop, with no download. `make shopee external` adds the Shopee check.
* **Tested.** `pytest` runs 17 unit tests on synthetic data with the real columns; GitHub Actions runs them and `ruff` on every push.
* **Open-source basics:** `src/`, `notebooks/`, `data/`, `models/`, `requirements.txt`, `pyproject.toml`, MIT license for the code,
  `CHANGELOG.md`, `CONTRIBUTING.md`, `CITATION.cff`, status badges and a commit history that follows the build step by step.

## 8. Optional: deployment and MLOps
Deployment guide: [`docs/DEPLOYMENT.md`](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/docs/DEPLOYMENT.md). Demo: [`docs/demo.mp4`](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/docs/demo.mp4) and the GIF in the README.

* **Local API:** a FastAPI app (`app/main.py`) with `/health`, `/predict`, `/explain` (adds the GenAI note, Section 9) and a demo page at `/`. It returns the churn probability, the
  voucher decision and the top 3 SHAP reasons. Run `make app`, then open <http://localhost:8000/docs>.
* **Container:** `Dockerfile` (`make docker`).
* **CI:** GitHub Actions runs `ruff` and `pytest` on every push (`.github/workflows/ci.yml`).
* **Config-driven:** every setting, including the dollar assumptions and exchange rate, is in `config/config.yaml`; the model card saves the config and library versions.
* **Experiment tracking (MLflow):** every pipeline run is logged to MLflow (`src/churn/tracking.py`, local SQLite store in
  `mlruns/`): one parent run with the config, threshold, test metrics and dollar value, and one child run per model with
  its tuned settings and scores. The same headline numbers are appended to `reports/experiment_log.csv`, so the run
  history is visible in the repository without MLflow.
* **Monitoring plan:** weekly drift check on the scores (PSI > 0.2 on the score or the top 5 features means review),
  monthly comparison of actual vs predicted churn (PR-AUC on newly labeled customers), and the monthly fairness tables.
  I would also check the score distribution right after each mega campaign, because 11.11 and 12.12 change shopping behavior a lot.
* **Versioning and rollback:** each model is saved with a timestamped model card. I keep the previous `final_model.joblib`
  and roll back to it if live PR-AUC drops more than 0.05 below the validation figure.

## 9. Use of generative AI

Full write-up: [`docs/GENAI.md`](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/docs/GENAI.md) · Demo video: <https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/docs/demo.mp4>
(direct download: <https://github.com/kuyarich18/ecommerce-churn-capstone/raw/main/docs/demo.mp4>; the portal can't take video, so the link is the way to watch it).

I used Generative AI in two ways: as a **pair programmer** while building the project, and as a **feature inside the
product**.

**The feature: a plain-English note for the retention team.** A score like "0.70" and a SHAP list like
`Complain (+3.86)` mean nothing to a CRM agent. So `POST /explain` in the FastAPI app ([`src/churn/genai.py`](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/src/churn/genai.py),
[`app/main.py`](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/app/main.py)) sends Claude (`claude-opus-5-5`) a short fact sheet: the score, the cut-off, the top SHAP
factors and the shopper's own values. Claude writes 3 to 4 sentences with one action that fits the reason. No customer
ID, name, gender or marital status is sent.

![GenAI demo](figures/25_genai_demo.png)

| Example (all in [`docs/genai/examples/`](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/docs/genai/examples)) | Score | Claude's suggested action |
|---|---|---|
| New shopper (1 month), 6 addresses, complained | 1.00 | Fix the complaint first, then a small second-order voucher |
| Provincial shopper, 30 km from the warehouse, complained | 0.70 | Resolve the complaint, then a free-shipping voucher |
| Loyal grocery shopper, 26 months | 0.00 | No voucher needed |
| EDA summary for a manager (`summarize_eda`) | – | 5 plain bullet points on the main EDA findings |

**Guardrails.** The system prompt says to use only the numbers given. On top of that, `unsupported_numbers()` flags any
number in Claude's answer that wasn't in the facts, and the app shows the result ("number check passed"). Without an API
key, the app uses a saved Claude answer for the exact same prompt, then a plain template. So it runs offline, in CI and
in the demo, and every note is labeled with where it came from. The build environment had no API key, so the saved
answers were written by Claude Opus 5.5 in my development session from the exact prompts stored with them. With
`ANTHROPIC_API_KEY` set (or `ant auth login`), the app calls the API live. Tests: [`tests/test_genai.py`](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/tests/test_genai.py).

**Limits.** The number check can't catch a wrong *meaning*. For example, it's easy to misread `DaySinceLastOrder -0.18`
as "recent orders go with staying" when it says the opposite. So a person still needs to spot-check notes, the same way a
team lead samples calls for QA. The voucher decision itself never depends on the LLM, only the wording does.

**As a pair programmer**, the AI assistant (Claude) helped me set up the repository, draft code, notebooks and
documentation, look up Southeast Asian market figures, review my analysis, and edit the write-up in my own style. Every
market figure has a source in the references, and the near-duplicate leakage finding came from an explicit check of
train/test overlap. I reviewed the results and conclusions myself.
[`docs/GENAI.md`](https://github.com/kuyarich18/ecommerce-churn-capstone/blob/main/docs/GENAI.md) has the full table of what the assistant did and what I checked.

## References

Bird, S., Dudík, M., Edgar, R., Horn, B., Lutz, R., Milan, V., Sameki, M., Wallach, H., & Walker, K. (2020). *Fairlearn: A toolkit for assessing and improving fairness in AI* (Technical Report MSR-TR-2020-32). Microsoft. https://www.microsoft.com/en-us/research/publication/fairlearn-a-toolkit-for-assessing-and-improving-fairness-in-ai/

BigSeller. (2025). *Shopee Philippines 2026 seller program service fees adjustment*. https://www.bigseller.com/blog/articleDetails/shopee-philippines-2026-seller-program-service-fees-adjustment.4259.htm

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). ACM. https://doi.org/10.1145/2939672.2939785

Cube Asia. (2026). *E-commerce in the Philippines*. https://cube.asia/e-commerce-in-philippines/

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall. https://doi.org/10.1201/9780429246593

Feldman, M., Friedler, S. A., Moeller, J., Scheidegger, C., & Venkatasubramanian, S. (2015). Certifying and removing disparate impact. In *Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 259–268). ACM. https://doi.org/10.1145/2783258.2783311

Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K. (2021). Datasheets for datasets. *Communications of the ACM, 64*(12), 86–92. https://doi.org/10.1145/3458723

Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. In *Advances in Neural Information Processing Systems 29* (pp. 3315–3323). Curran Associates.

Hopkins, B., & Skellam, J. G. (1954). A new method for determining the type of distribution of plant individuals. *Annals of Botany, 18*(2), 213–227. https://doi.org/10.1093/oxfordjournals.aob.a083391

Kamiran, F., & Calders, T. (2012). Data preprocessing techniques for classification without discrimination. *Knowledge and Information Systems, 33*(1), 1–33. https://doi.org/10.1007/s10115-011-0463-8

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30* (pp. 3146–3154). Curran Associates.

Khosasi, S. (2020). *Preprocessed Shopee marketing data* [Data set; Shopee Code League 2020, Marketing Analytics]. Kaggle. https://www.kaggle.com/datasets/ilosvigil/shopee-marketing-data

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765–4774). Curran Associates.

Manila Bulletin. (2025, September 30). *Filipino MSMEs hit 11 million items sold on Shopee 9.9, boosted by livestream and affiliate networks*. https://mb.com.ph/2025/09/30/filipino-msmes-hit-11-million-items-sold-on-shopee-99-boosted-by-livestream-and-affiliate-networks

Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *The Annals of Mathematical Statistics, 18*(1), 50–60. https://doi.org/10.1214/aoms/1177730491

Momentum Works. (2026). *Southeast Asia's platform e-commerce reaches US$157.6B in 2025, with top platforms expanding share to 98.8%*. The Low Down. https://thelowdown.momentum.asia/new-report-southeast-asias-platform-ecommerce-reaches-us157-6b-in-2025-with-top-platforms-expanding-share-to-98-8/

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Philippine Daily Inquirer. (2025, December 30). *Yearender: Peso faces pressure heading into 2026*. https://business.inquirer.net/566829/peso-faces-pressure-heading-into-2026

Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 1135–1144). ACM. https://doi.org/10.1145/2939672.2939778

Sea Limited. (2026, March 2). *Sea Limited reports fourth quarter and full year 2025 results* [Press release]. Business Wire. https://www.businesswire.com/news/home/20260302039769/en/sea-limited-reports-fourth-quarter-and-full-year-2025-results/

Verma, A. (2021). *E-commerce customer churn analysis and prediction* [Data set]. Kaggle. https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction
