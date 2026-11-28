# ============================================================
# STUDENT PASS/FAIL PREDICTION
# Machine Learning Project: Logistic Regression
# ============================================================

# 1. IMPORT LIBRARIES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

# ============================================================
# 2. GENERATE SYNTHETIC DATA
# ============================================================

np.random.seed(42)

n_students = 500

study_hours = np.random.uniform(0, 10, n_students)
attendance = np.random.uniform(40, 100, n_students)
previous_score = np.random.uniform(20, 100, n_students)

# Score used to create a realistic synthetic pass/fail target
score = (
    study_hours * 5
    + attendance * 0.3
    + previous_score * 0.4
    + np.random.normal(0, 8, n_students)
)

# Create target
pass_fail = (score >= 55).astype(int)

# Create DataFrame
df = pd.DataFrame({
    "study_hours": study_hours.round(2),
    "attendance": attendance.round(2),
    "previous_score": previous_score.round(2),
    "pass": pass_fail
})

print("\n========== DATASET ==========")
print(df.head())

print("\nDataset Shape:", df.shape)

# ============================================================
# 3. DATA UNDERSTANDING
# ============================================================

print("\n========== DATA INFORMATION ==========")
print(df.info())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== TARGET DISTRIBUTION ==========")
print(df["pass"].value_counts())

print("\nPass Percentage:")
print((df["pass"].mean() * 100).round(2), "%")

# ============================================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# Pass vs Fail count
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="pass")
plt.title("Student Pass vs Fail")
plt.xticks([0, 1], ["Fail", "Pass"])
plt.show()

# Study Hours distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="study_hours", kde=True)
plt.title("Study Hours Distribution")
plt.show()

# Attendance distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="attendance", kde=True)
plt.title("Attendance Distribution")
plt.show()

# Previous score distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="previous_score", kde=True)
plt.title("Previous Score Distribution")
plt.show()

# Feature relationship with target
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="pass", y="study_hours")
plt.title("Study Hours vs Pass/Fail")
plt.xticks([0, 1], ["Fail", "Pass"])
plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="pass", y="attendance")
plt.title("Attendance vs Pass/Fail")
plt.xticks([0, 1], ["Fail", "Pass"])
plt.show()

# Correlation heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# ============================================================
# 5. FEATURES AND TARGET
# ============================================================

X = df[["study_hours", "attendance", "previous_score"]]
y = df["pass"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# ============================================================
# 6. TRAIN, VALIDATION AND TEST SPLIT

# First: 70% training and 30% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second: split temporary data equally into validation and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\n========== DATA SPLIT ==========")
print("Training Data:", X_train.shape)
print("Validation Data:", X_val.shape)
print("Testing Data:", X_test.shape)

# ============================================================
# 7. FEATURE SCALING
# ============================================================

scaler = StandardScaler()

# Fit only on training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform validation and test data
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# 8. TRAIN LOGISTIC REGRESSION MODEL
# ============================================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train_scaled, y_train)

print("\n========== MODEL TRAINED ==========")
print("Logistic Regression Training Completed!")

# ============================================================
# 9. VALIDATION PREDICTIONS
# ============================================================

val_probabilities = model.predict_proba(X_val_scaled)[:, 1]

# Default threshold
default_threshold = 0.50

val_predictions = (val_probabilities >= default_threshold).astype(int)

print("\nValidation Accuracy:",
      accuracy_score(y_val, val_predictions))

# ============================================================
# 10. THRESHOLD TUNING ON VALIDATION DATA
# ============================================================

thresholds = np.arange(0.20, 0.81, 0.05)

threshold_results = []

for threshold in thresholds:

    predictions = (val_probabilities >= threshold).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    threshold_results.append({
        "threshold": round(threshold, 2),
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

threshold_df = pd.DataFrame(threshold_results)

print("\n========== THRESHOLD RESULTS ==========")
print(threshold_df.round(3))

# Select threshold with best validation F1
best_index = threshold_df["f1"].idxmax()
best_threshold = threshold_df.loc[best_index, "threshold"]

print("\nBest Threshold:", best_threshold)

# ============================================================
# 11. FINAL TEST EVALUATION
# ============================================================

# Test probabilities
test_probabilities = model.predict_proba(X_test_scaled)[:, 1]

# Final prediction using validation-selected threshold
test_predictions = (test_probabilities >= best_threshold).astype(int)
print("\n========== MODEL EVALUATION ==========")

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, test_probabilities)

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))
print("ROC-AUC  :", round(roc_auc, 4))

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_test,
    test_predictions,
    target_names=["Fail", "Pass"],
    zero_division=0
))

# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, test_predictions)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ============================================================
# 13. ROC CURVE
# ============================================================

fpr, tpr, roc_thresholds = roc_curve(
    y_test, test_probabilities
)

plt.figure(figsize=(6, 5))

plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.show()

# ============================================================
# 14. FEATURE COEFFICIENTS
# ============================================================

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_[0]
})

print("\n========== MODEL COEFFICIENTS ==========")
print(coefficients.sort_values(
    by="Coefficient", ascending=False
))

plt.figure(figsize=(7, 4))

sns.barplot(
    data=coefficients,
    x="Coefficient",
    y="Feature"
)

plt.title("Logistic Regression Feature Coefficients")
plt.show()

# ============================================================
# 15. PREDICT NEW STUDENT
# ============================================================

new_student = pd.DataFrame({
    "study_hours": [5],
    "attendance": [80],
    "previous_score": [65]
})

# Scale new student data
new_student_scaled = scaler.transform(new_student)

# Probability
pass_probability = model.predict_proba(new_student_scaled)[0][1]

# Prediction using selected threshold
prediction = int(pass_probability >= best_threshold)
print("\n========== NEW STUDENT PREDICTION ==========")

print("Study Hours:", new_student.iloc[0]["study_hours"])
print("Attendance:", new_student.iloc[0]["attendance"])
print("Previous Score:", new_student.iloc[0]["previous_score"])

print("Pass Probability:", round(pass_probability * 100, 2), "%")
print("Fail Probability:", round((1 - pass_probability) * 100, 2), "%")

if prediction == 1:
    print("Final Prediction: PASS")
else:
    print("Final Prediction: FAIL")

# ============================================================
# 16. PREDICTION USING DIFFERENT THRESHOLDS
# ============================================================

print("\n========== THRESHOLD COMPARISON ==========")

for threshold in [0.30, 0.50, 0.70, best_threshold]:

    predicted_class = int(pass_probability >= threshold)

    result = "PASS" if predicted_class == 1 else "FAIL"

    print(
        f"Threshold: {threshold:.2f} | "
        f"Probability: {pass_probability:.3f} | "
        f"Prediction: {result}"
    )

# ============================================================
# 17. SAVE DATASET
# ============================================================

df.to_csv("student_data.csv", index=False)

print("\nDataset saved as student_data.csv")

print("\n========== PROJECT COMPLETED ==========")