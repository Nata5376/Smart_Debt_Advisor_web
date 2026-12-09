
import pandas as pd
import importlib.util
from pathlib import Path

# ==========================================
# 1. PERSIAPAN PATH DAN IMPORT FILE
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

file_path = BASE_DIR / "01_feature_eng.py"

spec = importlib.util.spec_from_file_location(
    "feature_engineering", file_path
)

feature_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feature_module)

engineer_features = feature_module.engineer_features


# ==========================================
# 2. MEMBACA DATASET
# ==========================================

dataset_path = BASE_DIR / "data" / "credit_risk_dataset.csv"

df = pd.read_csv(dataset_path)

print("=" * 60)
print("DATA SEBELUM FEATURE ENGINEERING")
print("=" * 60)

print(df.head())
print("\nUkuran dataset:", df.shape)


# ==========================================
# 3. PROSES FEATURE ENGINEERING
# ==========================================

df_engineered = engineer_features(df)

print("\n" + "=" * 60)
print("DATA SETELAH FEATURE ENGINEERING")
print("=" * 60)

print(df_engineered.head())


# ==========================================
# 4. MENAMPILKAN FITUR BARU
# ==========================================

kolom_fitur = [
    'monthly_income',
    'tenor_bulan',
    'cicilan_wajib',
    'dti_ratio',
    'expense_ratio_simulasi',
    'pengeluaran_pokok',
    'eir_ratio',
    'disposable_income',
    'risk_bucket'
]

print("\n" + "=" * 60)
print("HASIL FITUR BARU")
print("=" * 60)

print(df_engineered[kolom_fitur].head(10))


# ==========================================
# 5. MENYIMPAN HASIL FEATURE ENGINEERING
# ==========================================

output_path = (
    BASE_DIR / "data" / "credit_risk_feature_engineered.csv"
)

df_engineered.to_csv(output_path, index=False)

print("\nFeature Engineering berhasil!")
print("File tersimpan di:", output_path)
print("Ukuran dataset:", df_engineered.shape)


# ==========================================
# 6. RINGKASAN STATISTIK
# ==========================================

print("\n" + "=" * 60)
print("RINGKASAN STATISTIK FITUR NUMERIK")
print("=" * 60)

print(df_engineered[kolom_fitur[:-1]].describe())


# ==========================================
# 7. PEMERIKSAAN MISSING VALUE
# ==========================================

print("\n" + "=" * 60)
print("PEMERIKSAAN MISSING VALUE")
print("=" * 60)

missing = df_engineered.isnull().sum()

print(missing)

print(
    "\nTotal seluruh missing value:",
    df_engineered.isnull().sum().sum()
)


# ==========================================
# 8. PEMERIKSAAN DATA DUPLIKAT
# ==========================================

print("\n" + "=" * 60)
print("PEMERIKSAAN DATA DUPLIKAT")
print("=" * 60)

print(
    "Jumlah data duplikat:",
    df_engineered.duplicated().sum()
)


# ==========================================
# 9. PEMERIKSAAN NILAI TIDAK WAJAR
# ==========================================

print("\n" + "=" * 60)
print("PEMERIKSAAN NILAI TIDAK WAJAR")
print("=" * 60)

print(
    "Usia di atas 100 tahun:",
    (df_engineered['person_age'] > 100).sum()
)

print(
    "Pengalaman kerja melebihi usia:",
    (
        df_engineered['person_emp_length']
        > df_engineered['person_age']
    ).sum()
)

print(
    "Pendapatan kurang dari atau sama dengan 0:",
    (df_engineered['person_income'] <= 0).sum()
)

print(
    "Jumlah pinjaman kurang dari atau sama dengan 0:",
    (df_engineered['loan_amnt'] <= 0).sum()
)

print(
    "Disposable Income negatif:",
    (df_engineered['disposable_income'] < 0).sum()
)


# ==========================================
# 10. DISTRIBUSI RISK BUCKET
# ==========================================

print("\n" + "=" * 60)
print("DISTRIBUSI RISK BUCKET")
print("=" * 60)

print(
    df_engineered['risk_bucket'].value_counts(
        dropna=False
    )
)


# ==========================================
# 11. PEMERIKSAAN AKHIR
# ==========================================

print("\n" + "=" * 60)
print("RINGKASAN AKHIR")
print("=" * 60)

print("Jumlah baris:", len(df_engineered))
print("Jumlah kolom:", len(df_engineered.columns))
print("Jumlah fitur baru:", len(kolom_fitur))

print("\nSeluruh proses Feature Engineering selesai.")
