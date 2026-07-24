# Applied Machine Learning Projects

An end-to-end customer churn project demonstrating a reproducible tabular ML workflow with generated data, evaluation artifacts, and a Streamlit demo.

## Customer Churn Prediction (Tabular)

A preprocessing pipeline with Logistic Regression, Random Forest, and Gradient Boosting comparison for telecom churn risk. Includes ROC-AUC evaluation, confusion matrix, ROC curve, feature importance, saved pipeline, and a Streamlit what-if scoring app.

Folder: `customer_churn_prediction/`

```text
cd customer_churn_prediction
pip install -r requirements.txt
python generate_data.py
python train.py
streamlit run app.py
```

## Notes

The project uses deterministic synthetic data so the training run is reproducible without sharing private customer records. The project README includes results, honest limitations, and concrete next improvements.
