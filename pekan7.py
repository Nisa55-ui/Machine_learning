# =========================
# 📌 1. Import library
# =========================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

# =========================
# 📌 2. Load & cek dataset
# =========================
df = pd.read_csv("processed_kelulusan.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

print("Distribusi kelas sebelum split:")
print(y.value_counts())

# =========================
# 📌 3. Standarisasi fitur
# =========================
sc = StandardScaler()
Xs = sc.fit_transform(X)

# =========================
# 📌 4. Split Train–Test (1x saja)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    Xs, y, test_size=0.3, stratify=y, random_state=42
)

print("\nJumlah data setelah split:")
print("Train :", X_train.shape[0])
print("Test  :", X_test.shape[0])

# =========================
# 📌 5. Bangun model TensorFlow
# =========================
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")  # klasifikasi biner
])

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", "AUC"]
)

model.summary()

# =========================
# 📌 6. Early stopping
# =========================
es = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)

# =========================
# 📌 7. Training (validation_split dari train)
# =========================
history = model.fit(
    X_train, y_train,
    validation_split=0.2,   # otomatis ambil 20% data train untuk val
    epochs=100,
    batch_size=4,          # kecil karena dataset kecil
    callbacks=[es],
    verbose=1
)

# =========================
# 📌 8. Evaluasi di test set
# =========================
loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
print("\n📊 Evaluasi di Test Set")
print("Test Accuracy :", acc)
print("Test AUC      :", auc)

y_proba = model.predict(X_test).ravel()
y_pred = (y_proba >= 0.5).astype(int)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=3))

# =========================
# 📌 9. Plot Learning Curve
# =========================
plt.figure(figsize=(6,4))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Learning Curve")
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=120)
plt.show()
