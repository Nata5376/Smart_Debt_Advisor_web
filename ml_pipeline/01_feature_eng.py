import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "monthly_income",
    "tenor_bulan",
    "cicilan_wajib",
    "dti_ratio",
    "pengeluaran_pokok",
    "eir_ratio",
    "disposable_income",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

IDR_PER_USD = 16000.0


def engineer_features(df, tenor_bulan=12, expense_ratio=0.40):

    data = df.copy()

    # Validasi kolom wajib
    required = [
        "person_income",
        "loan_amnt",
        "loan_int_rate",
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom wajib tidak tersedia: {missing}"
        )

    # Mengatasi missing value
    data["person_income"] = (
        data["person_income"]
        .fillna(data["person_income"].median())
        .clip(lower=1)
    )

    data["loan_amnt"] = (
        data["loan_amnt"]
        .fillna(data["loan_amnt"].median())
        .clip(lower=0)
    )

    data["loan_int_rate"] = (
        data["loan_int_rate"]
        .fillna(data["loan_int_rate"].median())
        .clip(lower=0)
    )

    # 1. Pendapatan bulanan
    data["monthly_income"] = (
        data["person_income"] / 12
    )

    # 2. Tenor pinjaman
    data["tenor_bulan"] = max(
        int(tenor_bulan), 1
    )

    # 3. Menghitung bunga bulanan
    monthly_rate = (
        data["loan_int_rate"] / 100 / 12
    )

    principal = data["loan_amnt"]
    tenor = data["tenor_bulan"]

    # 4. Menghitung cicilan anuitas
    data["cicilan_wajib"] = np.where(
        monthly_rate > 0,
        principal * monthly_rate /
        (1 - (1 + monthly_rate) ** (-tenor)),
        principal / tenor
    )

    # 5. Debt to Income Ratio
    data["dti_ratio"] = (
        data["cicilan_wajib"] /
        data["monthly_income"].replace(0, np.nan)
    ) * 100

    # 6. Estimasi kebutuhan pokok
    data["pengeluaran_pokok"] = (
        data["monthly_income"] * expense_ratio
    )

    # 7. Expense to Income Ratio
    data["eir_ratio"] = (
        data["pengeluaran_pokok"] /
        data["monthly_income"].replace(0, np.nan)
    ) * 100

    # 8. Disposable Income
    data["disposable_income"] = (
        data["monthly_income"]
        - data["pengeluaran_pokok"]
        - data["cicilan_wajib"]
    )

    # Default untuk fitur kategorikal
    defaults = {
        "person_age": 30,
        "person_emp_length": 5.0,
        "loan_percent_income": 0.0,
        "cb_person_cred_hist_length": 5,
        "person_home_ownership": "RENT",
        "loan_intent": "PERSONAL",
        "loan_grade": "C",
        "cb_person_default_on_file": "N",
    }

    for col, value in defaults.items():

        if col not in data.columns:
            data[col] = value

        data[col] = data[col].fillna(value)

    # Rasio pinjaman terhadap pendapatan
    data["loan_percent_income"] = np.where(
        data["loan_percent_income"] == 0,
        data["loan_amnt"] / data["person_income"],
        data["loan_percent_income"]
    )

    return data


def build_inference_frame(
    pemasukan_bulanan,
    total_hutang,
    tenor_bulan,
    pengeluaran_pokok,
    age=30
):

    income_month = max(
        float(pemasukan_bulanan) / IDR_PER_USD,
        1
    )

    amount = max(
        float(total_hutang) / IDR_PER_USD,
        0
    )

    rate = 10.0

    raw = pd.DataFrame([{
        "person_age": age,
        "person_income": income_month * 12,
        "person_home_ownership": "RENT",
        "person_emp_length": 5.0,
        "loan_intent": "PERSONAL",
        "loan_grade": "C",
        "loan_amnt": amount,
        "loan_int_rate": rate,
        "loan_percent_income": (
            amount / max(income_month * 12, 1)
        ),
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 5,
    }])

    engineered = engineer_features(
        raw,
        tenor_bulan=tenor_bulan
    )

    engineered["pengeluaran_pokok"] = (
        max(float(pengeluaran_pokok), 0)
        / IDR_PER_USD
    )

    engineered["eir_ratio"] = (
        engineered["pengeluaran_pokok"]
        / income_month * 100
    )

    engineered["disposable_income"] = (
        income_month
        - engineered["pengeluaran_pokok"]
        - engineered["cicilan_wajib"]
    )

    return engineered[MODEL_FEATURES]
