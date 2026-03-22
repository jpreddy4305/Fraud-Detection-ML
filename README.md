# 💳 Credit Card Fraud Detection (End-to-End ML Project)

## 📌 Overview

This project focuses on detecting fraudulent credit card transactions using machine learning.
It is a real-world classification problem with **highly imbalanced data**, where detecting fraud accurately is more important than overall accuracy.

---

## 🚨 Problem Statement

Credit card fraud detection is challenging because fraudulent transactions are extremely rare.

* Normal Transactions → ~99.8%
* Fraud Transactions → ~0.2%

A naive model can achieve high accuracy by predicting all transactions as normal, but this fails in real-world scenarios.

👉 **Goal:** Maximize fraud detection (**Recall**) while maintaining good precision.

---

## 📊 Dataset

* Source: Kaggle — Credit Card Fraud Detection
* Total Records: 284,807
* Features:

  * `Time`
  * `Amount`
  * `V1–V28` (PCA-transformed features)
* Target:

  * `Class` → 0 (Normal), 1 (Fraud)

---

## 🧠 About PCA Features

The dataset uses **Principal Component Analysis (PCA)** to anonymize sensitive financial data.

* `V1–V28` are **not original features**
* They are **linear combinations of original confidential variables**
* They preserve patterns but are **not directly interpretable**

👉 This ensures **data privacy while maintaining model performance**

---

## ⚙️ Project Workflow

```text
Data Loading → Preprocessing → Handling Imbalance → Model Training
→ Evaluation → Threshold Tuning → Deployment
```

---

## 🧹 Data Preprocessing

* No missing values
* Feature scaling using **StandardScaler**
* Maintained consistency between training and prediction

---

## ⚖️ Handling Imbalanced Data

Applied **undersampling**:

* Selected equal number of normal and fraud transactions
* Balanced dataset:

  * Normal: 492
  * Fraud: 492

👉 Helps model learn fraud patterns effectively

---

## 🤖 Models Used

* Logistic Regression
* Random Forest

---

## 📈 Evaluation Metrics

Since the dataset is imbalanced, accuracy is not reliable.

Used:

* Precision
* Recall (**Primary Focus**)
* F1-score

---

## 🚀 Model Optimization

### 🔹 Threshold Tuning

Default threshold = 0.5
Optimized threshold = **0.3**

👉 Result:

* Increased fraud detection (Recall ↑)
* Balanced precision

---

## 📊 Final Model Performance

| Metric            | Value    |
| ----------------- | -------- |
| Recall (Fraud)    | **0.95** |
| Precision (Fraud) | **0.94** |
| F1-score          | **0.94** |

---

## 💡 Key Insights

* Accuracy is misleading for imbalanced datasets
* Recall is critical in fraud detection systems
* Threshold tuning significantly improves real-world performance
* Simpler models (Logistic Regression) can outperform complex ones

---

## 🧪 Prediction Logic

* Model predicts probability using `predict_proba`
* Custom threshold (0.3) is applied
* Output:

  * `1` → Fraud
  * `0` → Normal

---

## 💻 Deployment

Built an interactive web app using **Streamlit**:

* User inputs transaction details
* Model predicts fraud probability
* Displays result with confidence score

---

## 📦 Technologies Used

* Python
* Pandas, NumPy
* Scikit-learn
* Joblib
* Streamlit

---

## 🔮 Future Improvements

* Apply SMOTE (oversampling)
* Hyperparameter tuning
* Use advanced models (XGBoost, LightGBM)
* Deploy on cloud (Streamlit Cloud / AWS)

---

## 🎯 Conclusion

This project demonstrates how to handle real-world challenges like class imbalance and decision threshold tuning to build an effective fraud detection system.

---

## 👨‍💻 Author

**Jaya Prakash Reddy**
