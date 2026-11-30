
import pandas as pd
import importlib.util
from pathlib import Path

# Menentukan lokasi folder ml_pipeline
BASE_DIR = Path(__file__).resolve().parent

# Mengambil fungsi dari 01_feature_eng.py
file_path = BASE_DIR / "01_feature_eng.py"

spec = importlib.util.spec_from_file_location(
    "feature_engineering",
    file_path
)

feature_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feature_module)

engineer_features = feature_module.engineer_features


# Membaca dataset
dataset_path = BASE_DIR / "data" / "credit_risk_dataset.csv"
df = pd.read_csv(dataset_path)

print("DATA SEBELUM FEATURE ENGINEERING")
print(df.head())


# Menjalankan Feature Engineering
df_engineered = engineer_features(df)

print("\nDATA SETELAH FEATURE ENGINEERING")
print(df_engineered.head())


# Menampilkan fitur hasil perhitungan
kolom_fitur = [
    'monthly_income',
    'tenor_bulan',
    'cicilan_wajib',
    'dti_ratio',
    'pengeluaran_pokok',
    'eir_ratio',
    'disposable_income'
]

print("\nHASIL FITUR BARU")
print(df_engineered[kolom_fitur].head(10))


# Menyimpan dataset hasil
output_path = BASE_DIR / "data" / "credit_risk_feature_engineered.csv"

df_engineered.to_csv(output_path, index=False)

print("\nFeature Engineering berhasil!")
print(f"File tersimpan di: {output_path}")

print("\nUKURAN DATASET:", df_engineered.shape)

print("\nRINGKASAN FITUR:")
print(df_engineered.describe())

print("\nMISSING VALUE:")
print(df_engineered.isnull().sum())