import pandas as pd

df = pd.read_csv("creditcard.csv")
"""
print(df.head())

print(df.shape)
print(df.info())
print(df.describe())

print(df.isnull().sum())
print(df['Class'].value_counts())
"""

# Separate classes
fraud = df[df['Class'] == 1]
normal = df[df['Class'] == 0]

# Undersample normal
normal_sample = normal.sample(n=len(fraud), random_state=42)

# Combine
df_balanced = pd.concat([fraud, normal_sample])

# Shuffle
df_balanced = df_balanced.sample(frac=1, random_state=42)

print(df_balanced['Class'].value_counts())

X=df_balanced.drop('Class',axis=1)
y=df_balanced['Class']

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()

x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)


from sklearn.linear_model import LogisticRegression

lr=LogisticRegression()
lr.fit(x_train,y_train)

y_pred_lr=lr.predict(x_test)

from sklearn.ensemble import RandomForestClassifier

rf=RandomForestClassifier(n_estimators=100)
rf.fit(x_train,y_train)

y_pred_rf=rf.predict(x_test)

from sklearn.metrics import classification_report

print("Logistic Regression:")
print(classification_report(y_test, y_pred_lr))

print("Random Forest:")
print(classification_report(y_test, y_pred_rf))




"""
lr = LogisticRegression(class_weight='balanced')
lr.fit(x_train, y_train)

y_pred = lr.predict(x_test)

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
"""




y_prob = lr.predict_proba(x_test)[:,1]

y_pred_new = (y_prob > 0.3).astype(int)

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred_new))

"""
y_prob = lr.predict_proba(x_test)[:,1]

y_pred_new2 = (y_prob > 0.2).astype(int)

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred_new2))

y_prob = lr.predict_proba(x_test)[:,1]

y_pred_new3 = (y_prob > 0.1).astype(int)

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred_new3))

"""

import joblib

joblib.dump(lr, "fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")




model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

new_data = X.iloc[0:1]  # example

new_data = scaler.transform(new_data)

prob = model.predict_proba(new_data)[:,1]

prediction = (prob > 0.3).astype(int)

print("Prediction:", prediction)