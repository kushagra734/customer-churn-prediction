# Customer Churn Prediction (Tabular ML)

End-to-end tabular ML pipeline predicting which telecom customers are
likely to churn, with model comparison, evaluation, feature importance,
and a Streamlit demo app.

## Problem
Predict `churn` (Yes/No) for each customer from account and usage
attributes (tenure, charges, contract type, support usage, etc.) so the
business can proactively target at-risk customers with retention offers.

## Approach
1. **Data**: 3,000 synthetically generated customers (`generate_data.py`).
   Churn probability is built from a realistic logistic combination of
   features (short tenure, month-to-month contracts, high charges, no
   tech support/security add-ons, more support calls → higher churn risk)
   plus random noise — mirroring the correlations seen in real telecom
   churn datasets (e.g. IBM's public Telco Customer Churn dataset), while
   keeping the task genuinely uncertain rather than trivially separable.
2. **Preprocessing**: `ColumnTransformer` — `StandardScaler` for numeric
   features, `OneHotEncoder` for categoricals, wrapped in a single
   `sklearn.Pipeline` (no data leakage between train/test).
3. **Modeling**: compared Logistic Regression, Random Forest, and
   Gradient Boosting with 5-fold cross-validated ROC-AUC.
4. **Evaluation**: accuracy, precision, recall, F1, ROC-AUC, confusion
   matrix, ROC curve, and feature importance for the best model.
5. **Deployment**: Streamlit app for live "what-if" churn risk scoring
   on a hypothetical customer profile.

## Results
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.645 | 0.683 | 0.653 | 0.668 | **0.714** | 0.737 |
| Random Forest | 0.651 | 0.679 | 0.682 | 0.681 | 0.694 | 0.717 |
| Gradient Boosting | 0.637 | 0.664 | 0.677 | 0.671 | 0.689 | 0.704 |

Best model: **Logistic Regression** (highest ROC-AUC on held-out test set).
Full per-class report and plots in `results.json` / `*.png`.

Top churn drivers (from feature importance / logistic coefficients):
contract type (month-to-month), tenure, monthly charges, and number of
support calls — consistent with real-world churn literature.

## Files
- `generate_data.py` — builds the synthetic dataset (`customer_churn.csv`)
- `train.py` — full pipeline: preprocessing, model comparison, evaluation
- `app.py` — Streamlit demo app for live churn scoring
- `churn_pipeline.joblib` — trained best pipeline (preprocessing + model)
- `results.json` — full metrics
- `confusion_matrix.png`, `roc_curve.png`, `model_comparison.png`,
  `feature_importance.png` — result plots

## Run it
```bash
pip install scikit-learn pandas matplotlib streamlit joblib
python generate_data.py
python train.py
streamlit run app.py
```

## What I'd improve with more time
- Validate against a real dataset (e.g. IBM Telco Customer Churn on
  Kaggle) to sanity-check the synthetic correlations
- Hyperparameter tuning (GridSearchCV / Optuna) instead of fixed params
- Handle class imbalance more rigorously with SMOTE and compare against
  `class_weight="balanced"`
- Add SHAP values for per-customer explainability instead of only global
  feature importance
