import streamlit as st
import joblib
import json
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Churn Predictor", page_icon="📉")

st.title("📉 Customer Churn Predictor")
st.write("Tabular ML project: preprocessing + model comparison (Logistic Regression, "
         "Random Forest, Gradient Boosting) to predict which customers are likely to churn.")

@st.cache_resource
def load_model():
    pipe = joblib.load(PROJECT_DIR / "churn_pipeline.joblib")
    classifier = pipe.named_steps.get("clf")
    if classifier is not None and not hasattr(classifier, "multi_class"):
        classifier.multi_class = "auto"
    return pipe

pipe = load_model()

with open(PROJECT_DIR / "results.json") as f:
    results = json.load(f)

st.sidebar.header("Model Info")
st.sidebar.write(f"**Best model:** {results['best_model']}")
best_metrics = results["model_results"][results["best_model"]]
st.sidebar.write(f"**Test ROC-AUC:** {best_metrics['roc_auc']}")
st.sidebar.write(f"**Test F1:** {best_metrics['f1']}")
st.sidebar.write(f"**Dataset size:** {results['n_customers']} customers")
st.sidebar.write(f"**Churn rate:** {results['churn_rate']:.1%}")

st.subheader("Enter customer details")
col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 15.0, 150.0, 75.0)
    total_charges = st.number_input("Total Charges ($)", value=float(tenure * monthly_charges))
    num_calls = st.slider("Support calls (last period)", 0, 10, 2)
    senior = st.selectbox("Senior citizen", [0, 1])
with col2:
    contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    tech_support = st.selectbox("Tech support", ["Yes", "No"])
    online_security = st.selectbox("Online security", ["Yes", "No"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox("Payment method",
                            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])

if st.button("Predict Churn Risk"):
    row = pd.DataFrame([{
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "senior_citizen": senior,
        "num_support_calls": num_calls,
        "contract_type": contract,
        "internet_service": internet,
        "tech_support": tech_support,
        "online_security": online_security,
        "paperless_billing": paperless,
        "payment_method": payment,
    }])
    prob = pipe.predict_proba(row)[0, 1]
    pred = "Likely to Churn" if prob >= 0.5 else "Likely to Stay"
    st.success(f"Prediction: **{pred}**")
    st.progress(float(prob), text=f"Churn probability: {prob:.1%}")

st.divider()
st.caption("Model comparison, ROC curve, and feature importance from training:")
c1, c2, c3 = st.columns(3)
with c1:
    st.image(PROJECT_DIR / "model_comparison.png")
with c2:
    st.image(PROJECT_DIR / "roc_curve.png")
with c3:
    st.image(PROJECT_DIR / "feature_importance.png")
