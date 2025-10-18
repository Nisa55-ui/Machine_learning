import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# ======================
# 1. Load Data
# ======================
df = pd.read_csv("processed_kelulusan.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# ======================
# 2. Split Data (tanpa stratify karena dataset kecil)
# ======================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)
print("Ukuran Dataset:", X_train.shape, X_val.shape, X_test.shape)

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
logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
pipe_lr = Pipeline([("pre", pre), ("clf", logreg)])
pipe_lr.fit(X_train, y_train)
y_val_lr = pipe_lr.predict(X_val)
print("\nBaseline Logistic Regression")
print("F1(val):", f1_score(y_val, y_val_lr, average="macro"))
print(classification_report(y_val, y_val_lr, digits=3))

# ======================
# 5. Model Alternatif: Random Forest
# ======================
rf = RandomForestClassifier(
    n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=42
)
pipe_rf = Pipeline([("pre", pre), ("clf", rf)])
pipe_rf.fit(X_train, y_train)
y_val_rf = pipe_rf.predict(X_val)
print("\nRandom Forest")
print("F1(val):", f1_score(y_val, y_val_rf, average="macro"))
print(classification_report(y_val, y_val_rf, digits=3))

# ======================
# 6. Hyperparameter Tuning Random Forest
# ======================
param_grid = {
    "clf__max_depth": [None, 5, 10],
    "clf__min_samples_split": [2, 5]
}

skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)  # 2-fold karena dataset kecil
gs = GridSearchCV(pipe_rf, param_grid=param_grid, cv=skf, scoring="f1_macro", n_jobs=-1, verbose=1)
gs.fit(X_train, y_train)

print("\nBest RF params:", gs.best_params_)
print("Best RF CV F1:", gs.best_score_)

best_rf = gs.best_estimator_
y_val_best = best_rf.predict(X_val)
print("Best RF F1(val):", f1_score(y_val, y_val_best, average="macro"))

# ======================
# 7. Evaluasi Akhir di Test Set
# ======================
final_model = best_rf  # bisa diganti pipe_lr jika baseline lebih baik
y_test_pred = final_model.predict(X_test)

print("\nEvaluasi Test Set")
print("F1(test):", f1_score(y_test, y_test_pred, average="macro"))
print(classification_report(y_test, y_test_pred, digits=3))
print("Confusion Matrix (test):")
print(confusion_matrix(y_test, y_test_pred))

# ROC-AUC
if hasattr(final_model, "predict_proba"):
    y_test_proba = final_model.predict_proba(X_test)[:,1]
    try:
        print("ROC-AUC(test):", roc_auc_score(y_test, y_test_proba))
    except:
        pass
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    plt.figure()
    plt.plot(fpr, tpr, marker='.')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve (Test)")
    plt.tight_layout()
    plt.savefig("roc_test.png", dpi=120)
