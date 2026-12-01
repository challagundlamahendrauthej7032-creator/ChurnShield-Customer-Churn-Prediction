# ChurnShield — Customer Churn Prediction Dashboard

## Project Overview
ChurnShield is a Machine Learning project that predicts customer churn in the telecommunications industry. It helps identify customers who are likely to leave a service.

## Project Objectives
- Analyze customer churn patterns.
- Perform data cleaning and exploratory data analysis.
- Build and compare machine learning models.
- Identify customers at risk of leaving.
- Develop an interactive Streamlit dashboard.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Joblib
- Jupyter Notebook

## Dataset
IBM Telco Customer Churn Dataset.

- Original records: 7,043
- Cleaned records: 7,032
- Features: 19 input features
- Target: Churn

Dataset source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Machine Learning Models

Three models were trained:

1. Logistic Regression
2. Random Forest
3. XGBoost

### Model Performance

| Model | Accuracy | ROC-AUC | Churn Recall |
|---|---:|---:|---:|
| Logistic Regression | 80.38% | 0.8359 | 57% |
| Random Forest | 78.39% | 0.8120 | 47% |
| XGBoost | 73.70% | 0.8379 | 80% |

XGBoost was selected as the primary model because it achieved the highest churn recall.

## Project Structure

```text
ChurnShield/
├── data/
├── models/
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Training.ipynb
├── outputs/
├── src/
├── app.py
├── FINAL_REPORT.md
├── README.md
└── requirements.txt
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/challagundlamahendrauthej7032-creator/ChurnShield-Customer-Churn-Prediction.git
```

2. Open the project folder:

```bash
cd ChurnShield
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit dashboard:

```bash
streamlit run app.py
```

## Dashboard Features
- Customer profile input.
- Churn probability prediction.
- Churn or stay prediction.
- Interactive customer simulation.

## Explainable AI
SHAP was used to understand feature contributions to churn predictions.

## Conclusion
ChurnShield demonstrates how machine learning can help businesses identify customers at risk of leaving and support customer retention strategies.

## Author
Data Science Internship Project — Code-A-Nova
