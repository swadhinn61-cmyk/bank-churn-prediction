import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model
model   = joblib.load('model/churn_model.pkl')
scaler  = joblib.load('model/scaler.pkl')
features = joblib.load('model/features.pkl')

st.set_page_config(page_title="Bank Churn Predictor", page_icon="🏦", layout="centered")
st.title("🏦 Bank Customer Churn Predictor")
st.markdown("Customer details bharo aur churn risk dekho")

# ── Inputs ────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    credit_score    = st.slider("Credit Score", 300, 850, 650)
    age             = st.slider("Age", 18, 92, 35)
    tenure          = st.slider("Tenure (Years)", 0, 10, 5)
    balance         = st.number_input("Balance (€)", 0.0, 250000.0, 50000.0)
    num_products    = st.selectbox("Number of Products", [1, 2, 3, 4])

with col2:
    geography       = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender          = st.selectbox("Gender", ["Male", "Female"])
    has_cr_card     = st.selectbox("Has Credit Card?", [1, 0], format_func=lambda x: "Yes" if x==1 else "No")
    is_active       = st.selectbox("Is Active Member?", [1, 0], format_func=lambda x: "Yes" if x==1 else "No")
    salary          = st.number_input("Estimated Salary (€)", 0.0, 200000.0, 60000.0)

# ── Predict ───────────────────────────────────────────
if st.button("🔍 Predict Churn Risk", use_container_width=True):

    # Build input dict
    input_dict = {
        'CreditScore': credit_score, 'Age': age, 'Tenure': tenure,
        'Balance': balance, 'NumOfProducts': num_products,
        'HasCrCard': has_cr_card, 'IsActiveMember': is_active,
        'EstimatedSalary': salary,
        'Geography_Germany': 1 if geography == 'Germany' else 0,
        'Geography_Spain':   1 if geography == 'Spain'   else 0,
        'Gender_Male':       1 if gender == 'Male'       else 0,
    }

    # Feature Engineering (same as train.py)
    input_dict['Balance_Salary_Ratio'] = balance / (salary + 1)
    input_dict['Product_Density']      = num_products / (tenure + 1)

    input_df = pd.DataFrame([input_dict])[features]
    input_sc = scaler.transform(input_df)

    prob  = model.predict_proba(input_sc)[0][1]
    label = model.predict(input_sc)[0]

    st.divider()

    if label == 1:
        st.error(f"⚠️ High Churn Risk — {prob*100:.1f}% probability")
    else:
        st.success(f"✅ Low Churn Risk — {prob*100:.1f}% probability")

    # Risk meter
    st.metric("Churn Probability", f"{prob*100:.1f}%")
    st.progress(float(prob))