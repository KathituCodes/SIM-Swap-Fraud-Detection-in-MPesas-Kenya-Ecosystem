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
| LightGBM | 0.95 | 0.65 | 0.77 | 0.82 |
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

The notebook was re-run end to end on the full 120,000-row dataset. "Before" values come from the previously deployed `models/app_config.json`. All figures are on the same 24,000-row test set.

| Model | Precision (before → after) | Recall | F1 | AUC-ROC | False positives |
|---|---|---|---|---|---|
| XGBoost (primary) | 0.9914 → 0.9914 | 0.6553 → 0.6553 | 0.7890 → 0.7890 | 0.8209 → 0.8229 | 4 → 4 |
| LightGBM | 0.9603 → 0.9519 | 0.6538 → 0.6481 | 0.7780 → 0.7712 | 0.8267 → 0.8241 | 19 → 23 |
| Logistic Regression | 0.5219 → 0.5213 | 0.6624 → 0.6638 | 0.5838 → 0.5840 | 0.8343 → 0.8332 | 426 → 428 |
| WoE Scorecard | 0.3971 → 0.3971 | 0.6681 → 0.6681 | 0.4981 → 0.4981 | 0.8304 → 0.8304 | 712 → 712 |

XGBoost makes the same decisions as before (460 fraud caught, 4 false positives). The WoE scorecard does not use the new features, so it is unchanged. The small LightGBM change comes from the hyperparameter search picking a different configuration, not from the new features adding signal.

**Resampling comparison** (XGBoost, fixed settings, 5-fold CV on training data only):

| Strategy | Precision | Recall | F1 | PR-AUC (± sd) |
|---|---|---|---|---|
| Class weighting (`scale_pos_weight=33`) | 0.9932 | 0.6638 | 0.7955 | 0.6929 ± 0.0185 |
| No handling (reference) | 0.9963 | 0.6624 | 0.7955 | 0.6931 ± 0.0179 |
| Random undersampling 1:1 | 0.9235 | 0.6645 | 0.7712 | 0.6889 ± 0.0182 |
| Random undersampling 1:5 | 0.9930 | 0.6617 | 0.7940 | 0.6933 ± 0.0159 |
| Random oversampling 1:1 | 0.9868 | 0.6638 | 0.7935 | 0.6931 ± 0.0195 |
| SMOTENC 1:5 | 0.9961 | 0.6556 | 0.7906 | 0.6868 ± 0.0174 |

**Feature ablation** (class weighting, same CV):

| Feature set | F1 | PR-AUC |
|---|---|---|
| Original features | 0.7957 | 0.6929 |
| + receiver ratios | 0.7954 | 0.6933 |
| + time period | 0.7957 | 0.6926 |
| All features | 0.7955 | 0.6929 |

**Time period check:** fraud rate is 2.96% by day, 2.92% in the evening and 2.88% at night (95% intervals ±0.14 to ±0.23). The night rate is slightly lower, not higher.

**Conclusions for the reviewer**

1. **Receiver ratios:** added and tested. They add no measurable signal (PR-AUC +0.0004, noise ±0.018). The two ratios rank transactions identically (Spearman 1.0), because receiver balances always update exactly by the amount.
2. **Time period:** added and tested. The data shows no 9pm to 4am fraud peak, and the feature adds no signal.
3. **Resampling:** tested five alternatives without leakage. None beats class weighting beyond fold noise, and 1:1 undersampling is clearly worse on precision. Class weighting is kept. Even no imbalance handling scores the same, because most fraud is caught by a single balance-wipeout split.
4. **Why nothing moved:** the features are built from the same columns the model already uses. The roughly one third of fraud that the models miss looks like legitimate traffic on every available column. Raising recall needs new information, such as SIM swap timestamps and device-change events, not new combinations of existing columns.

The new features stay in the deployed model, so the app and the notebook match. They do not change any XGBoost decision on the test set.

**Run note:** the re-run used scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.7.0 and pandas 2.2.3. LightGBM now uses `n_jobs=1` per fit. With all cores per fit inside a parallel search, the CPU was oversubscribed and tuning stalled for over an hour. This change only affects speed.

### 9. Redeployment

1. Re-run the notebook top to bottom (done).
2. Replace the seven files in `models/` with the regenerated `deploy/models/` files (done). The app was tested against them: no errors on any page, the fraud example scores 99.7% and the safe example 23.6%.
3. Merge the `reviewer-feedback-features` pull request into `main`.
4. Streamlit Community Cloud redeploys automatically on push to `main`. If it does not, open the app's menu at share.streamlit.io and choose Reboot app.
5. Check the live app: the fraud and legitimate example buttons should give the same verdicts as the notebook.

---

## Tech Stack

Python, pandas, scikit-learn, XGBoost, LightGBM, scorecardpy, Matplotlib, Streamlit

---

**Author:** Urbanus Kathitu ([Kat.Codes](https://github.com/KathituCodes))
