
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve
)

# Load test data
test = pd.read_csv("data/test.csv")

X_test = test.drop(columns=["Churn"])
y_test = test["Churn"]

# Load trained models
models = {
    "Logistic Regression": joblib.load(
        "models/logistic_regression.pkl"
    ),
    "Random Forest": joblib.load(
        "models/random_forest.pkl"
    ),
    "XGBoost": joblib.load(
        "models/xgboost_model.pkl"
    )
}

# ROC Curve
plt.figure(figsize=(9, 6))

for name, model in models.items():
    probabilities = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {roc_auc:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Model")

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()
plt.savefig("outputs/roc_curve_comparison.png")
plt.close()

# Precision-Recall Curve
plt.figure(figsize=(9, 6))

for name, model in models.items():
    probabilities = model.predict_proba(X_test)[:, 1]

    precision, recall, _ = precision_recall_curve(
        y_test,
        probabilities
    )

    plt.plot(
        recall,
        precision,
        label=name
    )

plt.title("Precision-Recall Curve Comparison")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid()
plt.savefig("outputs/precision_recall_comparison.png")
plt.close()

print("Evaluation charts generated successfully!")
print("Saved: outputs/roc_curve_comparison.png")
print("Saved: outputs/precision_recall_comparison.png")
