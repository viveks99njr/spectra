import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv("autism_dataset.csv")
df.columns = df.columns.str.strip()

print("Columns:", df.columns.tolist())

# Fix typo
if "Jauundice" in df.columns:
    df.rename(columns={"Jauundice": "Jaundice"}, inplace=True)

# ===============================
# TARGET COLUMN
# ===============================
target_col = "Class"

df[target_col] = df[target_col].astype(str).str.strip().str.upper()
df[target_col] = df[target_col].map({"NO": 0, "YES": 1})

print("Target values:", df[target_col].unique())
print("Class distribution:\n", df[target_col].value_counts())

# ===============================
# ENCODE CATEGORICAL FEATURES
# ===============================
categorical_cols = ["Sex", "Jaundice", "Family_ASD"]

for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

# ===============================
# FEATURES & LABEL
# ===============================
X = df.drop(columns=[target_col])
y = df[target_col]

print("\nTotal samples:", len(df))

# ===============================
# TRAIN TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===============================
# SMOTE — BALANCE TRAINING DATA
# ===============================
print("\nBefore SMOTE:", y_train.value_counts().to_dict())

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print("After SMOTE: ", pd.Series(y_train_bal).value_counts().to_dict())

# ===============================
# TRAIN MODEL (same as before)
# ===============================
model = xgb.XGBClassifier(
    max_depth=4,
    learning_rate=0.1,
    n_estimators=200,
    eval_metric="logloss"
)

model.fit(X_train_bal, y_train_bal)

# ===============================
# EVALUATE
# ===============================
y_pred = model.predict(X_test)

accuracy  = accuracy_score(y_test, y_pred)
cm        = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print("\n========== MODEL RESULTS ==========")
print(f"  Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}")
print(f"  F1 Score  : {f1:.4f}")
print("====================================")

print("\nConfusion Matrix:")
print(cm)
print(f"  TP={tp}  FP={fp}")
print(f"  FN={fn}  TN={tn}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No Autism", "Autism"]))

# ===============================
# PLOT — CONFUSION MATRIX
# ===============================
plt.figure(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Autism", "Autism"])
disp.plot(cmap="Blues", colorbar=False)
plt.title("Confusion Matrix — XGBoost Autism Prediction", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Saved: confusion_matrix.png")

# ===============================
# SHAP — EXPLAINABILITY
# ===============================
print("\nGenerating SHAP values...")

explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# SHAP Summary Plot (global feature importance)
plt.figure()
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.title("SHAP Feature Importance", fontsize=13)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150)
plt.show()
print("Saved: shap_summary.png")

# SHAP Dot Plot (direction of impact)
plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.title("SHAP Value Impact on Prediction", fontsize=13)
plt.tight_layout()
plt.savefig("shap_dot.png", dpi=150)
plt.show()
print("Saved: shap_dot.png")

# ===============================
# SAVE MODEL
# ===============================
joblib.dump(model, "asd_model.pkl")
joblib.dump(X.columns.tolist(), "feature_order.pkl")

print("\nModel saved successfully.")
print("\nDone! Check confusion_matrix.png, shap_summary.png, shap_dot.png")