"""
Generates a realistic synthetic telecom customer churn dataset.
Features and churn probability are deliberately correlated (higher
monthly charges + low tenure + no contract => higher churn) so the
models have genuine signal to learn, like a real business dataset.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 3000


def generate():
    tenure_months = np.random.exponential(scale=24, size=N).clip(0, 72).round().astype(int)
    monthly_charges = np.random.normal(70, 25, N).clip(15, 150).round(2)
    contract_type = np.random.choice(
        ["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.25, 0.20]
    )
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"], N, p=[0.35, 0.45, 0.20]
    )
    tech_support = np.random.choice(["Yes", "No"], N, p=[0.35, 0.65])
    online_security = np.random.choice(["Yes", "No"], N, p=[0.35, 0.65])
    paperless_billing = np.random.choice(["Yes", "No"], N, p=[0.55, 0.45])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], N
    )
    senior_citizen = np.random.choice([0, 1], N, p=[0.84, 0.16])
    num_support_calls = np.random.poisson(1.5, N).clip(0, 10)
    total_charges = (monthly_charges * tenure_months.clip(min=1)).round(2)

    # Build churn probability from a realistic logit combination of features
    logit = (
        -1.8
        + 0.035 * (36 - tenure_months)
        + 0.018 * (monthly_charges - 70)
        + np.where(contract_type == "Month-to-month", 1.1, 0)
        + np.where(contract_type == "One year", 0.2, 0)
        + np.where(internet_service == "Fiber optic", 0.4, 0)
        + np.where(tech_support == "No", 0.35, 0)
        + np.where(online_security == "No", 0.3, 0)
        + np.where(payment_method == "Electronic check", 0.3, 0)
        + 0.15 * num_support_calls
        + np.random.normal(0, 0.6, N)  # irreducible noise
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = (np.random.rand(N) < churn_prob).astype(int)
    churn_label = np.where(churn == 1, "Yes", "No")

    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:05d}" for i in range(N)],
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract_type": contract_type,
        "internet_service": internet_service,
        "tech_support": tech_support,
        "online_security": online_security,
        "paperless_billing": paperless_billing,
        "payment_method": payment_method,
        "senior_citizen": senior_citizen,
        "num_support_calls": num_support_calls,
        "churn": churn_label,
    })
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("customer_churn.csv", index=False)
    print(f"Generated {len(df)} rows")
    print(df["churn"].value_counts(normalize=True).round(3))
    print(df.head())
