# 🏦 Bank Marketing: Term Deposit Subscription Prediction

An end-to-end machine learning project that predicts which bank customers are likely to subscribe to a term deposit, so a marketing team can **call the most promising customers first**. It includes EDA, a leak-free scikit-learn pipeline, model comparison and tuning, a business-oriented evaluation, and a deployed Streamlit app.

**Live app:** _add your Streamlit link here_

## Problem
Phone campaigns are expensive and only ~11.7% of customers subscribe. The goal is to rank customers by their likelihood to subscribe and choose a call threshold that balances missed subscribers against wasted calls.

## Data
[UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-full.csv`): 45,211 customers, 16 features (demographics, loans, previous campaign history, contact details) and the target `y` (subscribed or not). Download it and place it next to the notebook (it is not included in this repo).

## Approach
1. **EDA:** subscription rate by job, age, previous outcome, contact type and month.
2. **No leakage:** `duration` (call length) is excluded because it is only known after the call.
3. **Feature engineering:** age group, "previously contacted" flag, total contacts. Implemented in `bank_features.py` and shared by the notebook and the app.
4. **One `Pipeline`:** feature engineering, then scaling and one-hot encoding, then model. Cross-validation is leak-free.
5. **Models:** Logistic Regression, Random Forest, XGBoost, each tuned with `RandomizedSearchCV` on PR-AUC.
6. **Imbalance handling:** class weights / `scale_pos_weight`, and evaluation with PR-AUC, ROC-AUC, precision, recall and F1 instead of accuracy.
7. **Threshold selection:** chosen from out-of-fold predictions on the training set only; the test set is used once at the end.
8. **Business view:** lift and cumulative gains by decile.
9. **Explainability:** permutation importance on held-out data.
10. **Deployment:** Streamlit app that loads a single `bank_model.joblib` file.

## Results (hold-out test set, 9,043 customers)
Final model: **tuned XGBoost**, decision threshold **0.63** (chosen on out-of-fold training predictions).

| Metric | Value |
|---|---|
| ROC-AUC | 0.806 |
| PR-AUC (random baseline = 0.117) | 0.471 |
| Precision (subscribers) | 0.48 |
| Recall (subscribers) | 0.51 |
| F1 (subscribers) | 0.49 |
| Top 20% of customers contacted | reaches **63%** of all subscribers |
| Top decile conversion vs random calling | **4.5x** lift |

Model comparison on the test set (all tuned):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| XGBoost | 0.806 | 0.471 |
| Random Forest | 0.800 | 0.445 |
| Logistic Regression | 0.776 | 0.410 |

Most important features (permutation importance): month, previous outcome, contact type, day, days since previous contact. Plots are saved in `images/`.

## Run locally
```bash
pip install -r requirements.txt
# 1. open bank_marketing_part2.ipynb and run all cells (creates bank_model.joblib)
# 2. start the app
streamlit run app.py
```

## Project structure
```
├── bank_marketing_part2.ipynb   # analysis, modelling, evaluation
├── bank_features.py             # shared feature engineering
├── app.py                       # Streamlit app
├── bank_model.joblib            # saved pipeline + threshold (created by the notebook)
├── requirements.txt
├── images/                      # saved plots
└── README.md
```

## Key decisions
- **Why PR-AUC?** With 11.7% positives, accuracy is misleading (always predicting "no" scores 88.3%).
- **Why drop `duration`?** It leaks the outcome and would not be available when deciding whom to call.
- **Why choose the threshold on out-of-fold data?** Tuning it on the test set would inflate the reported results.

## Limitations and next steps
- Data comes from one Portuguese bank's 2008-2010 campaigns; performance may not transfer to other markets or periods.
- `month` and `day` rank highly, which likely reflects when campaigns ran rather than a causal effect, so they should be read with caution.
- Probabilities are not calibrated; add `CalibratedClassifierCV`.
- Add SHAP explanations, LightGBM/CatBoost comparison and Optuna tuning.

## Author
J.V. Charitha, B.Tech Robotics & AI, Amrita Vishwa Vidyapeetham; IIT Madras Data Science minor.
