# ChurnShield — Customer Churn Prediction Dashboard

## 1. Project Overview

ChurnShield is a machine learning project designed to predict customer churn in the telecommunications industry. It analyzes customer information and identifies customers who are likely to discontinue their services.

The project uses machine learning models and an interactive Streamlit dashboard to support customer retention decisions.

## 2. Objectives

- Analyze customer churn patterns.
- Clean and prepare customer data.
- Perform Exploratory Data Analysis (EDA).
- Train and compare machine learning models.
- Explain model predictions using SHAP.
- Build an interactive customer churn prediction dashboard.

## 3. Dataset Information

**Dataset:** IBM Telco Customer Churn Dataset

- Original records: 7,043
- Cleaned records: 7,032
- Original features: 20
- Target column: Churn
- Stayed customers: 5,163
- Churned customers: 1,869

Eleven records with missing TotalCharges values were removed.

## 4. Exploratory Data Analysis

The following visualizations were created:

1. Customer churn distribution.
2. Churn rate by contract type.
3. Average customer tenure by churn status.
4. Average monthly charges by churn status.
5. Churn rate by internet service.
6. Numerical feature correlation heatmap.

### Key Findings

- Month-to-month contract customers have a higher churn rate.
- Customers who leave have a shorter average tenure.
- Customers who leave have higher average monthly charges.
- Fiber optic customers show a higher churn rate than DSL customers.

These are observed associations, not proof of causation.

## 5. Feature Engineering

- Removed the customerID column.
- Converted Churn into numeric values (No = 0, Yes = 1).
- Separated input features and target variable.
- Split the data into 80% training and 20% testing sets.
- Used stratified splitting to preserve target distribution.
- Applied numerical scaling and categorical encoding through a preprocessing pipeline.

Training records: 5,625

Testing records: 1,407

## 6. Machine Learning Models

Three classification models were trained:

- Logistic Regression
- Random Forest
- XGBoost

### Model Performance

| Model | Accuracy | ROC-AUC | Churn Recall |
|---|---:|---:|---:|
| Logistic Regression | 80.38% | 0.8359 | 57% |
| Random Forest | 78.39% | 0.8120 | 47% |
| XGBoost | 73.70% | 0.8379 | 80% |

### Selected Model

XGBoost was selected as the primary model because it achieved the highest churn recall (80%) and ROC-AUC (0.8379) among the three models.

Its churn precision was 50%, meaning some customers predicted to leave may actually stay. This trade-off should be considered when planning retention campaigns.

## 7. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- Precision-Recall curves

The evaluation results help compare the models and understand their prediction performance.

## 8. Explainable AI

SHAP (SHapley Additive exPlanations) was used to understand the contribution of customer features to model predictions.

The following visualizations were generated:

- SHAP summary plot.
- SHAP feature importance plot.

## 9. Streamlit Dashboard

An interactive Streamlit application was developed.

Dashboard features:

- Customer information input.
- Churn probability prediction.
- Predicted churn or stay status.
- Interactive customer profile simulation.

The application loads the saved XGBoost model.

## 10. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Joblib
- Jupyter Notebook

## 11. Conclusion

ChurnShield demonstrates how machine learning can help identify customers who are at risk of leaving a telecommunications service.

The project includes data cleaning, exploratory analysis, feature engineering, model training, model evaluation, explainable AI, and an interactive prediction dashboard.

The results can help businesses identify at-risk customers and plan targeted customer retention strategies.

## 12. Future Improvements

- Improve churn prediction precision.
- Experiment with model hyperparameter tuning.
- Add more interactive dashboard visualizations.
- Develop customer-specific retention recommendations.
