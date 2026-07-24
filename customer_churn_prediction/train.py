"""
Project 2: Customer Churn Prediction (Tabular ML)
---------------------------------------------------
End-to-end pipeline: load data -> preprocess (encode + scale) ->
train/compare multiple models -> evaluate -> feature importance ->
save best model.
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "total_charges",
                     "senior_citizen", "num_support_calls"]
CATEGORICAL_FEATURES = ["contract_type", "internet_service", "tech_support",
                         "online_security", "paperless_billing", "payment_method"]


def load_data():
    df = pd.read_csv("customer_churn.csv")
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = (df["churn"] == "Yes").astype(int)
    return df, X, y


def build_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def main():
    print("Loading customer churn dataset...")
    df, X, y = load_data()
    print(f"Total customers: {len(df)} | Churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=8,
                                                 class_weight="balanced", random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                          learning_rate=0.08, random_state=42),
    }

    results = {}
    fitted_pipes = {}

    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]

        cv_auc = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc")

        metrics = {
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "precision": round(precision_score(y_test, preds), 4),
            "recall": round(recall_score(y_test, preds), 4),
            "f1": round(f1_score(y_test, preds), 4),
            "roc_auc": round(roc_auc_score(y_test, probs), 4),
            "cv_auc_mean": round(cv_auc.mean(), 4),
            "cv_auc_std": round(cv_auc.std(), 4),
        }
        results[name] = metrics
        fitted_pipes[name] = pipe
        print(f"\n[{name}] " + " ".join(f"{k}={v}" for k, v in metrics.items()))

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipe = fitted_pipes[best_name]
    print(f"\nBest model (by ROC-AUC): {best_name}")

    preds = best_pipe.predict(X_test)
    probs = best_pipe.predict_proba(X_test)[:, 1]
    print("\nClassification report (best model):")
    print(classification_report(y_test, preds, target_names=["No Churn", "Churn"]))

    # --- Confusion matrix plot ---
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Churn", "Churn"]); ax.set_yticklabels(["No Churn", "Churn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {best_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)

    # --- ROC curve plot ---
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, pipe in fitted_pipes.items():
        p = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=150)

    # --- Model comparison bar chart ---
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(results.keys())
    aucs = [results[n]["roc_auc"] for n in names]
    ax.bar(names, aucs, color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_ylabel("ROC-AUC"); ax.set_ylim(0, 1)
    ax.set_title("Model Comparison (Test ROC-AUC)")
    for i, v in enumerate(aucs):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)

    # --- Feature importance for the selected model ---
    if best_name in ("RandomForest", "GradientBoosting", "LogisticRegression"):
        cat_encoder = best_pipe.named_steps["prep"].named_transformers_["cat"]
        cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
        feature_names = NUMERIC_FEATURES + cat_names
        classifier = best_pipe.named_steps["clf"]
        if best_name == "LogisticRegression":
            importances = np.abs(classifier.coef_[0])
        else:
            importances = classifier.feature_importances_
        order = np.argsort(importances)[-10:]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh([feature_names[i] for i in order], importances[order], color="#4C72B0")
        ax.set_title(f"Top 10 Feature Importances - {best_name}")
        plt.tight_layout()
        plt.savefig("feature_importance.png", dpi=150)
        print("Saved feature_importance.png")

    joblib.dump(best_pipe, "churn_pipeline.joblib")
    with open("results.json", "w") as f:
        json.dump({
            "n_customers": len(df),
            "churn_rate": round(float(y.mean()), 4),
            "model_results": results,
            "best_model": best_name,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        }, f, indent=2)
    print("\nSaved results.json, churn_pipeline.joblib, and plots.")


if __name__ == "__main__":
    main()
