import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ======================
# 1. Load Data
# ======================
df = pd.read_csv("kelulusan_mahasiswa.csv")
print("Info Data Awal:")
print(df.info())
print("\nPreview Data:")
print(df.head())

# ======================
# 2. Cleaning Data
# ======================
print("\nCek Missing Value:")
print(df.isnull().sum())

# Hapus duplikat
df = df.drop_duplicates()

# ======================
# 3. Feature Engineering
# ======================
df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14
df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']

# ======================
# 4. Statistik EDA Lengkap
# ======================
print("\nStatistik Deskriptif:")
print(df.describe())

print("\nDistribusi Lulus:")
print(df['Lulus'].value_counts())

print("\nRata-rata fitur per kelas Lulus:")
print(df.groupby('Lulus')[['IPK','Jumlah_Absensi','Waktu_Belajar_Jam']].mean())

# ======================
# 5. Visualisasi EDA (grid 2x2)
# ======================
fig, axes = plt.subplots(2, 2, figsize=(12,10))

# Boxplot IPK
sns.boxplot(x=df['IPK'], ax=axes[0,0])
axes[0,0].set_title("Boxplot IPK")

# Histogram IPK
sns.histplot(df['IPK'], bins=10, kde=True, ax=axes[0,1])
axes[0,1].set_title("Distribusi IPK")

# Scatterplot IPK vs Waktu Belajar
sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', hue='Lulus', data=df, ax=axes[1,0], palette='Set1', s=100)
axes[1,0].set_title("IPK vs Waktu Belajar")

# Heatmap korelasi
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=axes[1,1])
axes[1,1].set_title("Korelasi Fitur")

plt.tight_layout()
plt.show()

# ======================
# 6. Save Cleaned Data
# ======================
output_file = "processed_kelulusan.csv"
df.to_csv(output_file, index=False)
print(f"\nFile {output_file} berhasil dibuat!")

# Preview beberapa baris dari file yang sudah disimpan
df_saved = pd.read_csv(output_file)
print("\nPreview processed_kelulusan.csv:")
print(df_saved.head())

# ======================
# 7. Split Data (tanpa stratify karena dataset kecil)
# ======================
X = df.drop('Lulus', axis=1)
y = df['Lulus']

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42)

print("\nUkuran Dataset:")
print("Train :", X_train.shape, y_train.shape)
print("Val   :", X_val.shape, y_val.shape)
print("Test  :", X_test.shape, y_test.shape)
