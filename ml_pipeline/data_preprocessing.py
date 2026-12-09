
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PERSIAPAN DIREKTORI DAN DATA
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

INPUT_FILE = DATA_DIR / "credit_risk_feature_engineered.csv"
TRAIN_FILE = DATA_DIR / "credit_risk_train.csv"
TEST_FILE = DATA_DIR / "credit_risk_test.csv"


def garis():
    print("=" * 65)


def judul(teks):
    print("\n")
    garis()
    print(teks)
    garis()


print("\nMEMULAI PROSES DATA PREPROCESSING")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"File tidak ditemukan: {INPUT_FILE}\n"
        "Jalankan main.py terlebih dahulu."
    )

df = pd.read_csv(INPUT_FILE)


# ============================================================
# 2. PEMERIKSAAN DATA AWAL
# ============================================================

judul("1. DATA SEBELUM PREPROCESSING")

print(f"Nama file       : {INPUT_FILE.name}")
print(f"Jumlah baris    : {df.shape[0]}")
print(f"Jumlah kolom    : {df.shape[1]}")
print(f"Ukuran dataset  : {df.shape}")

print("\nContoh data:")
print(df.head())


# ============================================================
# 3. DATA CLEANING
# ============================================================

judul("2. DATA CLEANING")

# Pemeriksaan duplikasi
jumlah_duplikat = df.duplicated().sum()

print(f"Jumlah data duplikat: {jumlah_duplikat}")

if jumlah_duplikat > 0:
    df = df.drop_duplicates()
    print(f"Data duplikat berhasil dihapus: {jumlah_duplikat}")
else:
    print("Tidak ditemukan data duplikat.")
    print("Tidak diperlukan penghapusan data.")

# Pemeriksaan usia tidak wajar
if "person_age" in df.columns:
    usia_tidak_wajar = (
        (df["person_age"] < 18) |
        (df["person_age"] > 100)
    )

    jumlah_usia = usia_tidak_wajar.sum()

    print(f"\nUsia tidak wajar: {jumlah_usia}")

    if jumlah_usia > 0:
        df.loc[usia_tidak_wajar, "person_age"] = np.nan
        print("Usia tidak wajar diubah menjadi missing value.")
    else:
        print("Tidak ditemukan usia yang tidak wajar.")

# Pemeriksaan lama bekerja melebihi usia
if {"person_emp_length", "person_age"}.issubset(df.columns):
    emp_tidak_wajar = (
        df["person_emp_length"] > df["person_age"]
    )

    jumlah_emp = emp_tidak_wajar.sum()

    print(f"\nLama bekerja melebihi usia: {jumlah_emp}")

    if jumlah_emp > 0:
        df.loc[emp_tidak_wajar, "person_emp_length"] = np.nan
        print("Nilai lama bekerja tidak wajar diubah menjadi missing value.")
    else:
        print("Tidak ditemukan nilai lama bekerja yang tidak wajar.")

print("\nData cleaning selesai.")


# ============================================================
# 4. PEMBAGIAN DATA TRAINING DAN TESTING
# ============================================================

judul("3. PEMBAGIAN DATASET")

if "loan_status" not in df.columns:
    raise ValueError("Kolom target loan_status tidak ditemukan.")

X = df.drop(columns=["loan_status"])
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Total data : {len(df)}")
print(
    f"Data latih : {len(X_train)} "
    f"({len(X_train) / len(df) * 100:.0f}%)"
)
print(
    f"Data uji   : {len(X_test)} "
    f"({len(X_test) / len(df) * 100:.0f}%)"
)

print("\nPembagian dataset berhasil dilakukan.")


# ============================================================
# 5. IMPUTASI DATA NUMERIK
# ============================================================

judul("4. PROSES IMPUTASI DATA NUMERIK")

numeric_cols = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length"
]

numeric_cols = [
    col for col in numeric_cols if col in X_train.columns
]

total_missing_numeric = (
    X_train[numeric_cols].isnull().sum().sum()
    + X_test[numeric_cols].isnull().sum().sum()
)

if total_missing_numeric == 0:
    print("Tidak ditemukan missing value pada data numerik.")
    print("Tidak diperlukan proses imputasi numerik.")

else:
    print(f"Total missing value numerik: {total_missing_numeric}")

    for col in numeric_cols:

        missing_train = X_train[col].isnull().sum()
        missing_test = X_test[col].isnull().sum()

        if missing_train == 0 and missing_test == 0:
            continue

        # Median dihitung dari data training saja
        median_value = X_train[col].median()

        print(f"\nKolom: {col}")
        print("Metode: Median")
        print(f"Nilai pengganti: {median_value}")

        # Simpan data sebelum imputasi
        before_train = X_train[col].copy()
        before_test = X_test[col].copy()

        # Imputasi
        X_train[col] = X_train[col].fillna(median_value)
        X_test[col] = X_test[col].fillna(median_value)

        # Menampilkan perubahan training
        changed_train = before_train.isnull()

        if changed_train.any():
            print("\nPerubahan pada data training:")

            perubahan_train = pd.DataFrame({
                "Index": before_train[changed_train].index,
                "Sebelum": before_train[changed_train].values,
                "Sesudah": X_train.loc[changed_train, col].values
            })

            print(perubahan_train.head(10).to_string(index=False))
            print(f"Total diimputasi: {changed_train.sum()}")

        # Menampilkan perubahan testing
        changed_test = before_test.isnull()

        if changed_test.any():
            print("\nPerubahan pada data testing:")

            perubahan_test = pd.DataFrame({
                "Index": before_test[changed_test].index,
                "Sebelum": before_test[changed_test].values,
                "Sesudah": X_test.loc[changed_test, col].values
            })

            print(perubahan_test.head(10).to_string(index=False))
            print(f"Total diimputasi: {changed_test.sum()}")

print("\nImputasi data numerik selesai.")


# ============================================================
# 6. IMPUTASI DATA KATEGORIKAL
# ============================================================

judul("5. PROSES IMPUTASI DATA KATEGORIKAL")

categorical_cols = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file"
]

categorical_cols = [
    col for col in categorical_cols if col in X_train.columns
]

total_missing_cat = (
    X_train[categorical_cols].isnull().sum().sum()
    + X_test[categorical_cols].isnull().sum().sum()
)

if total_missing_cat == 0:
    print("Tidak ditemukan missing value pada data kategorikal.")
    print("Tidak diperlukan proses imputasi kategorikal.")

else:
    print(f"Total missing value kategorikal: {total_missing_cat}")

    for col in categorical_cols:

        missing_train = X_train[col].isnull().sum()
        missing_test = X_test[col].isnull().sum()

        if missing_train == 0 and missing_test == 0:
            continue

        mode_values = X_train[col].mode(dropna=True)

        if len(mode_values) > 0:
            mode_value = mode_values.iloc[0]
        else:
            mode_value = "Unknown"

        print(f"\nKolom: {col}")
        print("Metode: Modus")
        print(f"Nilai pengganti: {mode_value}")

        before_train = X_train[col].copy()
        before_test = X_test[col].copy()

        X_train[col] = X_train[col].fillna(mode_value)
        X_test[col] = X_test[col].fillna(mode_value)

        # Perubahan training
        changed_train = before_train.isnull()

        if changed_train.any():
            print("\nPerubahan pada data training:")

            perubahan_train = pd.DataFrame({
                "Index": before_train[changed_train].index,
                "Sebelum": before_train[changed_train].values,
                "Sesudah": X_train.loc[changed_train, col].values
            })

            print(perubahan_train.head(10).to_string(index=False))
            print(f"Total diimputasi: {changed_train.sum()}")

        # Perubahan testing
        changed_test = before_test.isnull()

        if changed_test.any():
            print("\nPerubahan pada data testing:")

            perubahan_test = pd.DataFrame({
                "Index": before_test[changed_test].index,
                "Sebelum": before_test[changed_test].values,
                "Sesudah": X_test.loc[changed_test, col].values
            })

            print(perubahan_test.head(10).to_string(index=False))
            print(f"Total diimputasi: {changed_test.sum()}")

print("\nImputasi data kategorikal selesai.")


# ============================================================
# 7. PERHITUNGAN ULANG FITUR TURUNAN
# ============================================================

judul("6. PERHITUNGAN ULANG FITUR TURUNAN")

def hitung_fitur_turunan(data):

    data = data.copy()

    # Pendapatan bulanan
    data["monthly_income"] = data["person_income"] / 12

    # Asumsi tenor pinjaman
    data["tenor_bulan"] = 12

    # Perhitungan cicilan
    bunga_bulanan = (data["loan_int_rate"] / 100) / 12
    pokok = data["loan_amnt"]
    tenor = data["tenor_bulan"]

    data["cicilan_wajib"] = np.nan

    bunga_positif = bunga_bulanan > 0

    data.loc[bunga_positif, "cicilan_wajib"] = (
        pokok[bunga_positif] * bunga_bulanan[bunga_positif]
        /
        (
            1 - (1 + bunga_bulanan[bunga_positif])
            ** (-tenor[bunga_positif])
        )
    )

    bunga_nol = bunga_bulanan == 0

    data.loc[bunga_nol, "cicilan_wajib"] = (
        pokok[bunga_nol] / tenor[bunga_nol]
    )

    # DTI
    data["dti_ratio"] = (
        data["cicilan_wajib"]
        / data["monthly_income"].replace(0, np.nan)
    ) * 100

    # Pengeluaran pokok berdasarkan simulasi
    data["pengeluaran_pokok"] = (
        data["monthly_income"] * data["expense_ratio_simulasi"]
    )

    # EIR
    data["eir_ratio"] = (
        data["pengeluaran_pokok"]
        / data["monthly_income"].replace(0, np.nan)
    ) * 100

    # Disposable income
    data["disposable_income"] = (
        data["monthly_income"]
        - data["pengeluaran_pokok"]
        - data["cicilan_wajib"]
    )

    # Risk bucketing
    conditions = [
        data["dti_ratio"] <= 20,
        (data["dti_ratio"] > 20) & (data["dti_ratio"] <= 35),
        data["dti_ratio"] > 35
    ]

    categories = ["Low", "Medium", "High"]

    data["risk_bucket"] = np.select(
        conditions,
        categories,
        default="Unknown"
    )

    data.loc[data["dti_ratio"].isna(), "risk_bucket"] = "Unknown"

    return data


X_train = hitung_fitur_turunan(X_train)
X_test = hitung_fitur_turunan(X_test)

print("Fitur turunan berhasil dihitung ulang.")
print("- Monthly income")
print("- Tenor bulan")
print("- Cicilan wajib")
print("- DTI ratio")
print("- Pengeluaran pokok")
print("- EIR ratio")
print("- Disposable income")
print("- Risk bucket")


# ============================================================
# 8. MENGGABUNGKAN FITUR DAN TARGET
# ============================================================

judul("7. PENGGABUNGAN FITUR DAN TARGET")

train_data = X_train.copy()
train_data["loan_status"] = y_train

test_data = X_test.copy()
test_data["loan_status"] = y_test

print("Data fitur dan target berhasil digabungkan.")
print(f"Jumlah kolom training: {train_data.shape[1]}")
print(f"Jumlah kolom testing : {test_data.shape[1]}")


# ============================================================
# 9. PEMERIKSAAN HASIL PREPROCESSING
# ============================================================

judul("8. PEMERIKSAAN HASIL PREPROCESSING")

# Missing value training
print("\nMissing Value Data Training:")

missing_train = train_data.isnull().sum()
missing_train = missing_train[missing_train > 0]

if missing_train.empty:
    print("Tidak ditemukan missing value.")
else:
    print(missing_train)

# Missing value testing
print("\nMissing Value Data Testing:")

missing_test = test_data.isnull().sum()
missing_test = missing_test[missing_test > 0]

if missing_test.empty:
    print("Tidak ditemukan missing value.")
else:
    print(missing_test)

# Pemeriksaan duplikasi
print("\nPemeriksaan Duplikasi:")

print(f"Data training: {train_data.duplicated().sum()}")
print(f"Data testing : {test_data.duplicated().sum()}")

# Ukuran akhir
print("\nUkuran Data Hasil Preprocessing:")
print(f"Data Training: {train_data.shape}")
print(f"Data Testing : {test_data.shape}")

print("\nContoh data training:")
print(train_data.head())

print("\nContoh data testing:")
print(test_data.head())


# ============================================================
# 10. MENYIMPAN HASIL PREPROCESSING
# ============================================================

judul("9. PENYIMPANAN HASIL PREPROCESSING")

train_data.to_csv(TRAIN_FILE, index=False)
test_data.to_csv(TEST_FILE, index=False)

print("Data training berhasil disimpan.")
print(f"Lokasi: {TRAIN_FILE}")

print("\nData testing berhasil disimpan.")
print(f"Lokasi: {TEST_FILE}")

judul("PREPROCESSING SELESAI")

print("Seluruh tahapan preprocessing telah selesai.")
print("File hasil preprocessing:")
print("- credit_risk_train.csv")
print("- credit_risk_test.csv")
