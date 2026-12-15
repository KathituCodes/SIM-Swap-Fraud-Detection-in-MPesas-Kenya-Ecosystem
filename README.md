# SIM Swap Fraud Detection in Kenya's M-Pesa Ecosystem

A supervised machine learning system that flags SIM swap style account drains in M-Pesa transactions and explains every decision for regulatory audit.

**[Live App](https://sim-swap-fraud-detection-in-m-pesa-pzuecggagee65k9kdsyzs4.streamlit.app/)** | **[Documentation Report](https://drive.google.com/file/d/18rPBH-QXOq9LO_g_YNWePTxK2QCi00MJ/view?usp=drive_link)** | **[Dataset](https://www.kaggle.com/datasets/calebboen/mpesa-transactions-fraud)**

---

## The Problem

SIM swap fraud lets criminals take over a victim's phone number, reset their M-Pesa PIN and drain their wallet and linked credit lines (Fuliza, M-Shwari) within minutes. Kenyan mobile banking fraud losses rose 344% to KSh 810 million in 2024, and INTERPOL reports a 327% rise in SIM swap fraud in Kenya. Current defences are reactive. This project scores each transaction as it happens.

## Approach

| Phase | What was done |
|---|---|
| 1. Exploration & preparation | 120,000 synthetic transactions, 33:1 class imbalance. Engineered four SIM swap proxy features (balance wipeout, depletion rate, balance ratio, high value) |
| 2. Model selection | Non-linear boundaries and multicollinearity pointed to gradient boosted trees |
| 3. Training | Logistic Regression baseline, XGBoost (primary), LightGBM. Tuned with RandomizedSearchCV and class weighting |
| 4. Interpretability | WoE logistic regression scorecard for regulator-friendly explanations, plus PSI drift monitoring |
| 5. Deployment | Two-layer Streamlit app on Streamlit Community Cloud |

## Results (24,000-transaction test set)

| Model | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| **XGBoost** (real-time blocking) | 0.99 | 0.66 | 0.79 | 0.82 |
| LightGBM | 0.96 | 0.65 | 0.78 | 0.83 |
| **WoE Scorecard** (audit layer) | 0.40 | 0.67 | 0.50 | 0.83 |
| Logistic Regression | 0.52 | 0.66 | 0.58 | 0.83 |

XGBoost raised only 4 false positives in 24,000 transactions. Recall is capped at about 0.66 because the remaining fraud looks identical to legitimate traffic without true SIM swap signals (swap timestamps, device changes). See the documentation for the full analysis and limitations.

## The App

- **Check a Transaction:** instant XGBoost fraud risk score
- **Scorecard Audit:** feature-by-feature explanation of each decision
- **Model Results:** side-by-side comparison of all four models

## Repository Structure

```
├── app.py                  Streamlit app
├── requirements.txt        Pinned dependencies
├── models/                 Trained models, WoE bins and app config
├── notebooks/              Full Colab notebook (EDA to deployment)
└── reports/                Documentation report and data profile
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.13.

## Revision: Reviewer Feedback (December 2026)

A reviewer suggested four changes to the feature generation and imbalance handling. This section records how each was handled, step by step, so the reasoning and evidence stay with the code.
This log records how the reviewer's feedback on the notebook was handled, step by step: what was raised, where it applied in the notebook, what was found, what changed, and the effect on the models.

### 1. The feedback

> Perhaps a few considerations for the feature generation
> 1. ratio of the amount to the receiver balance before
> 2. ratio of the amount sent to the receiver balance after
> 3. Also create a feature using the time, it looks like the fraud is higher from 9pm to 4 am in the morning. You can divide the day into 2 or 3
> 4. I see the data is highly imbalanced, could you consider resampling?

### 2. Pre-fix audit: problems found before any feature work

| # | Problem | Severity | Fix |
|---|---|---|---|
| A | The notebook in `notebooks/` was an empty 2-byte file (a single line break), both on GitHub and in the local copy. The full notebook (150 cells, about 7 MB) existed only in commit `3245174` ("Created using Colab"). Moving it into `notebooks/` with GitHub's web rename (commit `7defd52`) replaced it with an empty file. Anyone opening the repository, including the reviewer, would see nothing. | Critical | Restored from git history, then edited |
| B | `reports/mpesa_profile_report.html` had the same problem: 2 bytes after the move into `reports/`. | High | Restored the 4.3 MB original from history |
| C | The README listed `.streamlit/config.toml`, which has never existed in the repository. | Low | Removed the line from the README |
| D | The "Class Imbalance Strategy (No SMOTE)" cell printed comparison numbers (precision 0.88 vs 0.66 with SMOTE) that no code in the notebook produced. They also contradict the final XGBoost precision of 0.99. A reviewer cannot verify them. | Medium | Replaced with a reproducible experiment (section 6) |
| E | The `is_high_value` threshold (90th percentile of `amount`) is computed on the full dataset before the train/test split, a small leak of test information into a feature. | Low | Not changed in this round, to keep the before/after comparison clean. Logged for the next revision |

### 3. Where each review point applied

| Review point | Notebook location | Existed already? |
|---|---|---|
| 1. amount / receiver balance before | Phase 1, Step 17 (feature engineering) | No. `receiver_balance_before` was used only as a raw column |
| 2. amount / receiver balance after | Phase 1, Step 17 | No. `receiver_balance_after` was used only as a raw column |
| 3. Time-of-day period | Phase 1, Step 12 (fraud rate by hour chart) and Step 17 | No. `hour` was used as a raw number 0 to 23 |
| 4. Resampling | Phase 3, Step 3 (class imbalance strategy) | Partly. Imbalance was handled with class weighting (`scale_pos_weight=33`, `class_weight='balanced'`). No resampling was implemented, and the claimed SMOTE comparison had no code |

### 4. Points 1 and 2: receiver balance ratios

**Change.** New cell, Phase 1 Step 17b:

```python
df_clean['amount_to_receiver_before'] = df_clean['amount'] / (df_clean['receiver_balance_before'] + 1)
df_clean['amount_to_receiver_after']  = df_clean['amount'] / (df_clean['receiver_balance_after'] + 1)
```

The `+ 1` prevents division by zero when a receiver starts at KES 0, matching the existing sender features. Both columns were added to `scale_cols` in Phase 3 Step 2 so Logistic Regression sees them on the same scale as the other numeric features. Trees are not affected by scaling.

**Finding to report back to the reviewer.** In this dataset `receiver_balance_after = receiver_balance_before + amount` in 100% of rows (checked in Phase 5). That makes the second ratio a fixed function of the first: `after_ratio ≈ before_ratio / (1 + before_ratio)`. Their rank order is identical, so a tree model splits on them identically, and feature 2 cannot add information beyond feature 1. Both were added as requested, and the ablation in section 6 measures their combined value.

### 5. Point 3: time-of-day period

**Check before building.** The notebook's own chart (Phase 1 Step 12) does not support a consistent 9pm to 4am effect:

- The hourly fraud rate ranges from about 2.5% to 3.4%.
- With about 5,000 transactions per hour, the 95% sampling noise on each hour is about ±0.47 percentage points, so most of that range is noise.
- 21:00 and 04:00 are the two highest hours, but 22:00, 23:00, 00:00, 01:00 and 02:00 are all below the 2.93% average. Midnight is the lowest hour of the day.

The reviewer may have read the two end points of the window as a trend. This was added as a markdown observation under the chart.

**Change.** The feature was still built, so the claim is tested rather than dismissed. Three periods, with `day` as the reference category:

| Period | Hours | Column |
|---|---|---|
| night | 21:00 to 04:59 | `time_period_night` |
| day | 05:00 to 16:59 | reference (no column) |
| evening | 17:00 to 20:59 | `time_period_evening` |

The new cell prints the fraud rate per period with a 95% confidence interval, so a difference can be judged against noise.

### 6. Point 4: resampling

**Change.** New cell, Phase 3 Step 3b. Six strategies compared with 5-fold stratified cross-validation on the training set only, all using the same fixed XGBoost settings so only the imbalance handling changes:

1. Class weighting, `scale_pos_weight=33` (current approach)
2. No handling (reference)
3. Random undersampling to 1:1
4. Random undersampling to 1:5
5. Random oversampling to 1:1
6. SMOTENC to 1:5

**How leakage is prevented.** Each sampler sits inside an `imblearn` pipeline, so it is applied only to the training rows of each fold. Validation folds and the 24,000-row test set keep the real 2.9% fraud rate.

**Why SMOTENC instead of SMOTE.** Most columns are one-hot flags. Plain SMOTE would create impossible values such as `device_type_smartphone = 0.4`. SMOTENC interpolates only numeric columns and copies flags from a real neighbour.

**Decision rule.** Judge by PR-AUC and F1 on the fraud class. If class weighting is within one fold standard deviation of the best resampler, keep class weighting, because it uses only real transactions. Switch only if a resampler is clearly better.

The same cell runs a feature ablation (original features, + receiver ratios, + time period, all features) to measure whether the new features add signal.

### 7. Streamlit app

`app.py` builds the model's input row in `engineer_features()`. It now also computes the four new features using the same formulas and hour bins as the notebook. The function selects columns by the names stored in the XGBoost model, so:

- With the current (old) model files, the extra columns are ignored and the app behaves as before. Deploying this `app.py` alone is safe.
- After retraining, the new model expects the new columns and the app supplies them. The scaler's column list is read from `scaler.pkl`, so the two new scaled columns are picked up automatically.

The notebook's `%%writefile deploy/app.py` cell was updated with the same change so a future re-export does not undo it.

### 8. Results: before and after

*To be completed after the notebook is re-run on the full dataset.*

| Model | Before: Precision | Before: Recall | Before: F1 | Before: AUC | After: Precision | After: Recall | After: F1 | After: AUC |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.9914 | 0.6553 | 0.7890 | 0.8209 | | | | |
| LightGBM | 0.9603 | 0.6538 | 0.7780 | 0.8267 | | | | |
| Logistic Regression | 0.5219 | 0.6624 | 0.5838 | 0.8343 | | | | |
| WoE Scorecard | 0.3971 | 0.6681 | 0.4981 | 0.8304 | | | | |

"Before" values are from `models/app_config.json` (24,000-row test set). The WoE scorecard uses its own selected features and is not expected to change.

Resampling comparison and feature ablation tables: *to be pasted from Phase 3 Step 3b output.*

**Expectation, stated in advance.** The notebook already shows that one rule (`sender_balance_after < 100`) matches XGBoost on 99.87% of test rows, and that the remaining fraud looks identical to legitimate traffic on the available columns. New features built from the same columns are unlikely to lift recall far above 0.66. A null result is still a valid answer to the reviewer and should be reported as such.

### 9. Redeployment

1. Re-run the notebook top to bottom in Colab (Runtime, Run all).
2. Download the regenerated `deploy/models/` files and replace the seven files in `models/`.
3. Fill in section 8 from the outputs.
4. Commit to the `reviewer-feedback-features` branch, merge the pull request into `main`.
5. Streamlit Community Cloud redeploys automatically on push to `main`. If it does not, open the app's menu at share.streamlit.io and choose Reboot app.
6. Check the live app: the fraud and legitimate example buttons should give the same verdicts as the notebook.

---

## Tech Stack

Python, pandas, scikit-learn, XGBoost, LightGBM, scorecardpy, Matplotlib, Streamlit

---

**Author:** Urbanus Kathitu ([Kat.Codes](https://github.com/KathituCodes))
