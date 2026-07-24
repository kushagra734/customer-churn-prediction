# Customer Churn Prediction

An end-to-end tabular machine learning project that estimates telecom customer churn risk. It includes reproducible data generation, leakage-safe preprocessing, three-model comparison, evaluation plots, feature importance, and a Streamlit what-if scoring app.

## Quick Start

From the repository root:

```powershell
cd customer_churn_prediction
python -m pip install -r requirements.txt
python generate_data.py
python train.py
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Result Snapshot

The best held-out model is Logistic Regression with a test ROC-AUC of `0.7137` and accuracy of `64.53%`. The score is intentionally realistic rather than suspiciously perfect.

| Model | Test accuracy | Test ROC-AUC | 5-fold CV ROC-AUC |
| --- | ---: | ---: | ---: |
| Logistic Regression | 64.53% | **0.7137** | 0.7373 +/- 0.0244 |
| Random Forest | 65.07% | 0.6937 | 0.7170 +/- 0.0279 |
| Gradient Boosting | 63.73% | 0.6885 | 0.7035 +/- 0.0355 |

ROC-AUC is the selection metric because the model is intended to rank customers by risk, not only make a default yes/no decision. Full metrics are stored in `customer_churn_prediction/results.json`.

## Project Contents

See [customer_churn_prediction/README.md](customer_churn_prediction/README.md) for the problem framing, feature details, evaluation notes, limitations, and next improvements.

## Interview Summary

Customer churn model: compared Logistic Regression, Random Forest, and Gradient Boosting in a leakage-safe pipeline; selected Logistic Regression with a held-out ROC-AUC of `0.71` and a live Streamlit what-if scorer.

## Data Note

The dataset is deterministic synthetic data. It is designed to demonstrate the engineering and evaluation workflow without exposing private customer records, so these results must not be treated as production performance.
