import streamlit as st
import pandas as pd
import joblib

# Page config
st.set_page_config(page_title="Fraud Detection App", layout="centered")

# Load model & scaler
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

# Title
st.title("💳 Credit Card Fraud Detection")
st.write("Enter transaction details to check if it's fraudulent.")

# -----------------------------
# INPUT SECTION
# -----------------------------
st.subheader("Transaction Details")

# Basic inputs
time = st.number_input("Time", value=10000.0)
amount = st.number_input("Transaction Amount", value=100.0)

st.write("Enter PCA Features (V1 - V5 for simplicity):")

inputs = {}

# Take only V1–V5 from user
for i in range(1, 6):
    inputs[f'V{i}'] = st.number_input(f'V{i}', value=0.0)

# Fill remaining features with 0
for i in range(6, 29):
    inputs[f'V{i}'] = 0.0

# -----------------------------
# CREATE INPUT DATAFRAME
# -----------------------------
input_data = pd.DataFrame([{
    'Time': time,
    **inputs,
    'Amount': amount
}])

# Ensure correct column order
columns = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
input_data = input_data[columns]

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict"):

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Get probability
    prob = model.predict_proba(input_scaled)[:, 1]

    # Apply threshold
    threshold = 0.3
    prediction = (prob > threshold).astype(int)

    # -----------------------------
    # OUTPUT
    # -----------------------------
    st.subheader("Result")

    st.write(f"Fraud Probability: {prob[0]:.4f}")

    if prediction[0] == 1:
        st.error("⚠️ Fraudulent Transaction Detected!")
    else:
        st.success("✅ Normal Transaction")