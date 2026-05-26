import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import joblib
import os

# ── 1. Load Data ──────────────────────────────────────
df = pd.read_csv('data/European_Bank.csv')

# ── 2. Drop useless columns ───────────────────────────
df.drop(['CustomerId', 'Surname', 'Year'], axis=1, inplace=True)

# ── 3. Encode Categorical ─────────────────────────────
df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)

# ── 4. Feature Engineering ────────────────────────────
df['Balance_Salary_Ratio'] = df['Balance'] / (df['EstimatedSalary'] + 1)
df['Product_Density'] = df['NumOfProducts'] / (df['Tenure'] + 1)

# ── 5. Split X, y ─────────────────────────────────────
X = df.drop('Exited', axis=1)
y = df['Exited']

# ── 6. Train/Test Split ───────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 7. Scale ──────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 8. Train Model ────────────────────────────────────
model = XGBClassifier(n_estimators=200, learning_rate=0.05,
                      max_depth=6, random_state=42, eval_metric='logloss')
model.fit(X_train_sc, y_train)

# ── 9. Evaluate ───────────────────────────────────────
y_pred = model.predict(X_test_sc)
y_prob = model.predict_proba(X_test_sc)[:, 1]

print("Accuracy :", accuracy_score(y_test, y_pred))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob))
print(classification_report(y_test, y_pred))

# ── 10. Save Model ────────────────────────────────────
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/churn_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(list(X.columns), 'model/features.pkl')
print("✅ Model saved!")