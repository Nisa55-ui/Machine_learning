# pekan6.py
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# ======================
# 1. Load data
# ======================
df = pd.read_csv("processed_kelulusan.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# ======================
# 2. Split data tanpa stratify
# ======================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

# ======================
# 3. Preprocessing
# ======================
num_cols = X_train.select_dtypes(include="number").columns
pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler())
    ]), num_cols)
], remainder="drop")

# ======================
# 4. Baseline: Logistic Regression
# ======================
pipe_lr = Pipeline([
    ("pre", pre),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])
pipe_lr.fit(X_train, y_train)
y_val_lr = pipe_lr.predict(X_val)
print("=== Baseline Logistic Regression ===")
print("F1(val):", f1_score(y_val, y_val_lr, average="macro"))
print(classification_report(y_val, y_val_lr, digits=3))

# ======================
# 5. Random Forest
# ======================
if os.path.exists("rf_model.pkl"):
    mdl = joblib.load("rf_model.pkl")
    print("\nModel RF berhasil dimuat dari 'rf_model.pkl'.")
else:
    rf = RandomForestClassifier(
        n_estimators=300, max_features="sqrt",
        class_weight="balanced", random_state=42
    )
    pipe_rf = Pipeline([("pre", pre), ("clf", rf)])
    pipe_rf.fit(X_train, y_train)
    mdl = pipe_rf
    joblib.dump(mdl, "rf_model.pkl")
    print("\nModel RF baru dibuat dan disimpan sebagai 'rf_model.pkl'.")

# Evaluasi RF di validation
y_val_rf = mdl.predict(X_val)
print("\n=== Random Forest ===")
print("F1(val):", f1_score(y_val, y_val_rf, average="macro"))
print(classification_report(y_val, y_val_rf, digits=3))

# ======================
# 6. Evaluasi Test Set
# ======================
y_test_pred = mdl.predict(X_test)
print("\n=== Evaluasi Test Set (Random Forest) ===")
print("F1(test):", f1_score(y_test, y_test_pred, average="macro"))
print(classification_report(y_test, y_test_pred, digits=3))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

# ROC Curve
if hasattr(mdl, "predict_proba"):
    y_test_proba = mdl.predict_proba(X_test)[:,1]
    try:
        print("ROC-AUC(test):", roc_auc_score(y_test, y_test_proba))
    except:
        print("ROC-AUC: Tidak valid karena dataset kecil.")
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    plt.figure()
    plt.plot(fpr, tpr, marker='.')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve (Test Set)")
    plt.tight_layout()
    plt.savefig("roc_test.png", dpi=120)
    print("ROC Curve disimpan sebagai 'roc_test.png'")

# ======================
# 7. Top 3 Feature Importance (RF)
# ======================
feat_names = X_train.columns
importances = mdl.named_steps['clf'].feature_importances_
feat_imp = pd.Series(importances, index=feat_names).sort_values(ascending=False)
print("\nTop 3 Fitur Teratas:")
print(feat_imp.head(3))

print("\nInterpretasi fitur teratas:")
print(f"1. {feat_imp.index[0]} -> paling berpengaruh terhadap kelulusan")
print(f"2. {feat_imp.index[1]} -> penting kedua")
print(f"3. {feat_imp.index[2]} -> kontribusi signifikan terhadap prediksi")

# ======================
# 8. Prediksi Input Fiktif
# ======================
sample = pd.DataFrame([{
    "IPK": 3.4,
    "Jumlah_Absensi": 4,
    "Waktu_Belajar_Jam": 7,
    "Rasio_Absensi": 4/14,
    "IPK_x_Study": 3.4*7
}])

pred = mdl.predict(sample)[0]
print("\nPrediksi input fiktif (Lulus=1 / Tidak Lulus=0):", int(pred))
