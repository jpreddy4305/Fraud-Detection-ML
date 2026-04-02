import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load model
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# Page config
st.set_page_config(page_title="Fraud Detection App", page_icon="💳")

# Title
st.title("💳 Fraud Detection System")
st.markdown("### Detect fraudulent transactions using Machine Learning")

# Sidebar
st.sidebar.header("ℹ️ About")
st.sidebar.write("""
This app predicts fraudulent transactions using a trained ML model.

Features V1–V28 are anonymized using PCA for privacy.
""")

# -------- FEATURE DESCRIPTION -------- #

st.subheader("📘 Feature Explanation")

st.info("""
- **Time**: Time elapsed since first transaction  
- **Amount**: Transaction amount  
- **V1–V28**: PCA-transformed features (hidden patterns in data)  
""")

# -------- SINGLE PREDICTION -------- #

st.subheader("🔍 Single Transaction Prediction")

col1, col2 = st.columns(2)

with col1:
    time = st.number_input("Transaction Time", min_value=0.0)
    amount = st.number_input("Transaction Amount", min_value=0.0)

with col2:
    v1 = st.number_input("V1 (PCA feature)")
    v2 = st.number_input("V2 (PCA feature)")
    v3 = st.number_input("V3 (PCA feature)")
    v4 = st.number_input("V4 (PCA feature)")

if st.button("Predict"):

    if amount == 0 and time == 0:
        st.warning("⚠️ Enter valid values")
    else:
        input_data = np.array([[time, v1, v2, v3, v4, amount]])
        input_scaled = scaler.transform(input_data)

        pred = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1]

        st.subheader("📊 Result")

        if pred == 1:
            st.error("🚨 Fraud Transaction")
        else:
            st.success("✅ Legit Transaction")

        st.write(f"### Fraud Probability: {prob:.2%}")
        st.progress(float(prob))

        if prob > 0.7:
            st.error("High Risk")
        elif prob > 0.4:
            st.warning("Medium Risk")
        else:
            st.success("Low Risk")

# -------- CSV UPLOAD (ADVANCED) -------- #

st.subheader("📂 Batch Prediction (Upload CSV)")

file = st.file_uploader("Upload CSV file", type=["csv"])

if file is not None:
    df = pd.read_csv(file)

    st.write("Preview of data:")
    st.dataframe(df.head())

    if st.button("Run Batch Prediction"):
        X = scaler.transform(df)
        preds = model.predict(X)
        probs = model.predict_proba(X)[:, 1]

        df["Prediction"] = preds
        df["Fraud_Probability"] = probs

        st.write("Results:")
        st.dataframe(df.head())

        st.download_button(
            "Download Results",
            df.to_csv(index=False),
            "results.csv"
        )

# -------- SIMPLE EDA -------- #

st.subheader("📊 Quick Insights")

if file is not None:
    st.bar_chart(df["Amount"].head(20))

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit")