
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt

# Load test data
test = pd.read_csv("data/test.csv")
X_test = test.drop(columns=["Churn"])

# Load trained XGBoost pipeline
xgb_model = joblib.load("models/xgboost_model.pkl")

# Select a small sample
X_sample = X_test.sample(
    n=min(100, len(X_test)),
    random_state=42
)

# Prediction function accepts original customer data
def predict_churn(data):
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data, columns=X_test.columns)

    return xgb_model.predict_proba(data)[:, 1]

# Background data for SHAP
background = X_test.sample(
    n=min(20, len(X_test)),
    random_state=42
)

print("Calculating SHAP values...")

# Model-agnostic SHAP explainer
explainer = shap.KernelExplainer(
    predict_churn,
    background
)

# Calculate SHAP values
shap_values = explainer.shap_values(
    X_sample,
    nsamples=100
)

# Summary plot
shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)

plt.savefig(
    "outputs/shap_summary.png",
    bbox_inches="tight"
)
plt.close()

# Feature importance plot
shap.summary_plot(
    shap_values,
    X_sample,
    plot_type="bar",
    show=False
)

plt.savefig(
    "outputs/shap_feature_importance.png",
    bbox_inches="tight"
)
plt.close()

print("\nSHAP EXPLAINABILITY COMPLETED!")
print("Saved: outputs/shap_summary.png")
print("Saved: outputs/shap_feature_importance.png")
