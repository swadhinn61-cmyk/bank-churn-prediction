# 🏦 Bank Customer Churn Prediction

Predictive modeling app to identify customers likely to churn from a bank.

## 🔍 Problem Statement
Banks lose revenue when customers leave. This app predicts churn risk using ML.

## 📊 Dataset
- 10,000 customer records
- Features: CreditScore, Age, Geography, Balance, etc.
- Target: `Exited` (1 = Churned, 0 = Retained)

## 🤖 Model
- Algorithm: XGBoost Classifier
- Accuracy: 86.2%
- ROC-AUC: 85.9%

## 🚀 How to Run
pip install -r requirements.txt
python train.py
streamlit run app.py

## 🛠️ Tech Stack
Python | Pandas | Scikit-learn | XGBoost | Streamlit
