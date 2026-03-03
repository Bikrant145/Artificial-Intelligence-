"""
Medical Condition Prediction using Random Forest
Dataset: healthcare_dataset.csv
Author: Student Project
"""

# ============================
# IMPORT LIBRARIES
# ============================
import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

warnings.filterwarnings("ignore")

# ============================
# 1. LOAD DATASET
# ============================
DATA_PATH = r"C:\Users\ASUS\OneDrive\Desktop\Introductionto ai\healthcare_dataset.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Dataset not found.")

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print("Dataset loaded successfully\n")

# ============================
# 2. SELECT TARGET & FEATURES
# ============================
TARGET = "Medical Condition"

drop_cols = [
    "Name", "Doctor", "Hospital", "Insurance Provider",
    "Date of Admission", "Discharge Date", "Room Number"
]

drop_cols = [c for c in drop_cols if c in df.columns]

X = df.drop(columns=drop_cols + [TARGET])
y = df[TARGET]

# ============================
# 3. ENCODE TARGET
# ============================
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("Classes:", label_encoder.classes_)
print("Number of Classes:", len(label_encoder.classes_), "\n")

# ============================
# 4. PREPROCESSING
# ============================
numerical_cols = ["Age", "Billing Amount"]
categorical_cols = [c for c in X.columns if c not in numerical_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# ============================
# 5. TRAIN / TEST SPLIT
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# ============================
# 6. MODEL PIPELINE
# ============================
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=30,
        max_depth=8,
        random_state=42,
        class_weight="balanced",
        n_jobs=1
    ))
])

# ============================
# 7. TRAIN MODEL
# ============================
print("Training Random Forest model...")
model.fit(X_train, y_train)
print("Training completed\n")

# ============================
# 8. EVALUATION
# ============================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

cm = confusion_matrix(y_test, y_pred)

# ============================
# 9. MULTI-CLASS ROC CURVE
# ============================
y_probs = model.predict_proba(X_test)

# Binarize labels
y_test_bin = label_binarize(y_test, classes=np.arange(len(label_encoder.classes_)))

plt.figure(figsize=(7,6))

for i in range(len(label_encoder.classes_)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{label_encoder.classes_[i]} (AUC={roc_auc:.3f})")

plt.plot([0,1], [0,1], 'k--')
plt.title("ROC Curve - Random Forest (Multi-Class)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()

# ============================
# 10. CROSS VALIDATION
# ============================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(
    model,
    X,
    y_encoded,
    cv=cv,
    scoring="accuracy",
    n_jobs=1
)

print("Mean CV Accuracy:", cv_scores.mean())

# ============================
# 11. FEATURE IMPORTANCE
# ============================
ohe = model.named_steps["preprocessor"].named_transformers_["cat"]
cat_features = ohe.get_feature_names_out(categorical_cols)

all_features = numerical_cols + list(cat_features)
importances = model.named_steps["classifier"].feature_importances_

feature_importance_df = pd.DataFrame({
    "Feature": all_features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

# ============================
# 12. CONFUSION MATRIX IMAGE
# ============================
plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# ============================
# 13. FEATURE IMPORTANCE IMAGE
# ============================
top_features = feature_importance_df.head(10)

plt.figure(figsize=(8,5))
sns.barplot(
    x="Importance",
    y="Feature",
    data=top_features
)
plt.title("Top 10 Feature Importances")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

# ============================
# 14. CROSS VALIDATION IMAGE
# ============================
plt.figure(figsize=(6,4))
plt.plot(range(1,6), cv_scores, marker="o")
plt.title("5-Fold Cross Validation Accuracy")
plt.xlabel("Fold")
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.grid(True)
plt.tight_layout()
plt.savefig("cross_validation_accuracy.png")
plt.show()

# ============================
# 15. DATA DISTRIBUTION PLOTS
# ============================
plt.figure(figsize=(6,4))
plt.hist(df["Age"], bins=10)
plt.title("Distribution of Patients by Age")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("age_distribution.png")
plt.show()

plt.figure(figsize=(6,4))
plt.hist(df["Billing Amount"], bins=10)
plt.title("Distribution of Billing Amount")
plt.xlabel("Billing Amount")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("billing_distribution.png")
plt.show()

print("\n✅ Program finished successfully.")