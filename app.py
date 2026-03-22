import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="centered"
)

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# HEADER
# -----------------------------
st.title("💳 Credit Card Fraud Detection")
st.markdown("### 🔍 Detect fraudulent transactions using Machine Learning")

st.info("⚠️ This model predicts whether a transaction is fraudulent based on input features.")

st.write("---")

# -----------------------------
# INPUT SECTION
# -----------------------------
st.subheader("📝 Enter Transaction Details")

col1, col2 = st.columns(2)

with col1:
    time = st.number_input("⏱ Time", value=10000.0)

with col2:
    amount = st.number_input("💰 Transaction Amount", value=100.0)

st.write("### PCA Features (V1–V5)")

inputs = {}

cols = st.columns(5)
for i in range(5):
    with cols[i]:
        inputs[f'V{i+1}'] = st.number_input(f'V{i+1}', value=0.0)

# Fill remaining features with 0
for i in range(6, 29):
    inputs[f'V{i}'] = 0.0

# -----------------------------
# CREATE INPUT DATA
# -----------------------------
input_data = pd.DataFrame([{
    'Time': time,
    **inputs,
    'Amount': amount
}])

columns = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
input_data = input_data[columns]

# -----------------------------
# PREDICTION
# -----------------------------
st.write("---")

if st.button("🚀 Predict", use_container_width=True):

    input_scaled = scaler.transform(input_data)

    prob = model.predict_proba(input_scaled)[:, 1]

    threshold = 0.3
    prediction = (prob > threshold).astype(int)

    st.subheader("📊 Prediction Result")

    # Display probability
    st.metric("Fraud Probability", f"{prob[0]*100:.2f}%")

    st.write(f"Threshold used: **{threshold}**")

    st.write("---")

    if prediction[0] == 1:
        st.error("⚠️ Fraudulent Transaction Detected!")
        st.progress(int(prob[0]*100))
    else:
        st.success("✅ Normal Transaction")
        st.progress(int(prob[0]*100))

# -----------------------------
# FOOTER
# -----------------------------
st.write("---")
st.markdown(
    "<center>Built with ❤️ using Machine Learning & Streamlit</center>",
    unsafe_allow_html=True
)