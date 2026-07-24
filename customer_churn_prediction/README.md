# Customer Churn Prediction

An end-to-end tabular ML pipeline for estimating telecom customer churn risk and prioritizing retention outreach.

## Problem

Given a customer's account and usage profile, estimate the probability that the customer will churn. The output is a risk score for prioritization, not an automatic retention decision.

## Approach

1. Generate 3,000 deterministic synthetic customer records with realistic signal and irreducible noise.
2. Split data into train and test sets with stratification and a fixed random seed.
3. Standardize numeric features and one-hot encode categorical features inside a single `ColumnTransformer` and `Pipeline`, preventing preprocessing leakage.
4. Compare Logistic Regression, Random Forest, and Gradient Boosting.
5. Select the best model by held-out ROC-AUC, then save the complete preprocessing-plus-model pipeline.
6. Expose the model through a Streamlit what-if scoring interface.

## Results

| Model | Accuracy | Precision | Recall | F1 | Test ROC-AUC | 5-fold CV ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6453 | 0.6829 | 0.6528 | 0.6675 | **0.7137** | 0.7373 +/- 0.0244 |
| Random Forest | 0.6507 | 0.6788 | 0.6822 | 0.6805 | 0.6937 | 0.7170 +/- 0.0279 |
| Gradient Boosting | 0.6373 | 0.6643 | 0.6773 | 0.6707 | 0.6885 | 0.7035 +/- 0.0355 |

**Selected model:** Logistic Regression, based on the highest held-out ROC-AUC. The test set contains 750 customers and the generated dataset has a 54.6% churn rate.

The strongest global signals are contract type, tenure, monthly charges, and support-call volume. These are model associations, not causal explanations.

## Features

Numeric: `tenure_months`, `monthly_charges`, `total_charges`, `senior_citizen`, `num_support_calls`

Categorical: `contract_type`, `internet_service`, `tech_support`, `online_security`, `paperless_billing`, `payment_method`

## Run Locally

```powershell
python -m pip install -r requirements.txt
python generate_data.py
python train.py
streamlit run app.py
```

The Streamlit app provides editable customer attributes and displays a predicted churn probability. The default example is only a demonstration; it is not a customer recommendation.

## Repository Files

- `generate_data.py`: creates `customer_churn.csv`
- `train.py`: trains, compares, evaluates, and saves the selected pipeline
- `app.py`: Streamlit what-if scoring app
- `churn_pipeline.joblib`: saved preprocessing and Logistic Regression pipeline
- `results.json`: metrics, model selection, and feature lists
- `confusion_matrix.png`: held-out confusion matrix
- `roc_curve.png`: held-out ROC comparison
- `model_comparison.png`: model metric comparison
- `feature_importance.png`: top absolute Logistic Regression coefficients

## Honest Limitations

- The data is synthetic and generated from an assumed probability formula, so it cannot establish real-world performance.
- The random train/test split may be more optimistic than a time-based split in a changing customer base.
- ROC-AUC measures ranking quality; it does not guarantee calibrated probabilities or business value.
- A 0.5 classification threshold is used in the demo and should be chosen against retention cost, contact capacity, and customer experience.
- Feature importance shows association and model behavior, not causation.

## What I Would Improve

- Validate on an anonymized historical dataset and use time-based evaluation to measure drift.
- Tune hyperparameters and compare threshold choices using expected retention cost and lift charts.
- Calibrate probabilities and monitor ROC-AUC, precision, recall, calibration, and subgroup performance after deployment.
- Add SHAP or local explanations for individual scores, with clear safeguards against treating explanations as causal claims.
- Add data validation, experiment tracking, model versioning, and a retraining schedule before production use.
