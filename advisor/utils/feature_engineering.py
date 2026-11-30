import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DEFAULT_TENOR_BULAN = 12
DEFAULT_EXPENSE_RATIO = 0.40  # asumsi pengeluaran pokok = 40% pemasukan bulanan
BUDGET_RULES = {"max_cicilan_pct_income": 0.35, "target_tabungan_pct_income": 0.20}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # 1. Pendapatan tahunan -> bulanan
    data['monthly_income'] = data['person_income'] / 12

    # 2. Tenor
    if 'tenor_bulan' not in data.columns:
        data['tenor_bulan'] = DEFAULT_TENOR_BULAN

    # 3. Cicilan wajib per bulan (anuitas)
    bunga_bulanan = (data['loan_int_rate'] / 100) / 12
    pokok = data['loan_amnt']
    tenor = data['tenor_bulan']
    data['cicilan_wajib'] = np.where(
        bunga_bulanan > 0,
        pokok * bunga_bulanan / (1 - (1 + bunga_bulanan) ** (-tenor)),
        pokok / tenor,
    )

    # 4. DTI Ratio (%)
    income_aman = data['monthly_income'].replace(0, np.nan)
    data['dti_ratio'] = (data['cicilan_wajib'] / income_aman) * 100

    # 5. Pengeluaran pokok
    if 'pengeluaran_pokok' not in data.columns:
        data['pengeluaran_pokok'] = data['monthly_income'] * DEFAULT_EXPENSE_RATIO

    # 6. EIR Ratio (%)
    data['eir_ratio'] = (data['pengeluaran_pokok'] / income_aman) * 100

    # 7. Disposable Income
    data['disposable_income'] = (
        data['monthly_income'] - data['pengeluaran_pokok'] - data['cicilan_wajib']
    )

    # 8. Disposable Income sebagai % pemasukan (bebas skala mata uang)
    data['disposable_ratio'] = (data['disposable_income'] / income_aman) * 100

    # 9. Pinjaman / pendapatan tahunan (sama dengan loan_percent_income di dataset)
    if 'loan_percent_income' not in data.columns:
        data['loan_percent_income'] = data['loan_amnt'] / data['person_income'].replace(0, np.nan)

    # 10. Fitur anggaran (% pemasukan) yang sudah dibatasi aturan -> dipakai model Ridge
    dti_cap = data['dti_ratio'].clip(lower=0, upper=BUDGET_RULES['max_cicilan_pct_income'] * 100)
    data['dti_terbatas'] = dti_cap
    data['eir_terbatas'] = data['eir_ratio'].clip(lower=0).clip(upper=100 - dti_cap)
    data['ruang_tabungan'] = (100 - dti_cap - data['eir_terbatas']).clip(
        lower=0, upper=BUDGET_RULES['target_tabungan_pct_income'] * 100)

    return data


# Batas wajar fitur rasio supaya outlier ekstrem tidak merusak model.
CLIP_BOUNDS = {
    'dti_ratio': (0, 300),
    'eir_ratio': (0, 300),
    'disposable_ratio': (-300, 100),
    'loan_percent_income': (0, 3),
}


class DebtFeatureEngineer(BaseEstimator, TransformerMixin):

    def __init__(self, columns=None, clip_bounds=None):
        self.columns = columns
        self.clip_bounds = clip_bounds  # None -> pakai CLIP_BOUNDS

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        feats = engineer_features(X)
        bounds = CLIP_BOUNDS if self.clip_bounds is None else self.clip_bounds
        for col, (lo, hi) in bounds.items():
            if col in feats.columns:
                feats[col] = feats[col].clip(lo, hi)
        return feats[list(self.columns)]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns)