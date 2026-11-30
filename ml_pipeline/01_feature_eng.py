import pandas as pd
import numpy as np

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature Engineering untuk Credit Risk Dataset.

    Kolom input:
    - person_income : pendapatan tahunan
    - loan_amnt     : jumlah pinjaman
    - loan_int_rate : suku bunga tahunan (%)

    Asumsi simulasi:
    - Tenor pinjaman: 12 bulan
    - Pengeluaran pokok: 40% pendapatan bulanan
    """

    data = df.copy()

    # 1. Mengubah pendapatan tahunan menjadi bulanan
    data['monthly_income'] = data['person_income'] / 12

    # 2. Menentukan asumsi tenor pinjaman
    data['tenor_bulan'] = 12

    # 3. Menghitung estimasi cicilan wajib per bulan
    bunga_bulanan = (data['loan_int_rate'] / 100) / 12

    pokok = data['loan_amnt']
    tenor = data['tenor_bulan']

    data['cicilan_wajib'] = np.where(
        bunga_bulanan > 0,
        pokok * bunga_bulanan /
        (1 - (1 + bunga_bulanan) ** (-tenor)),
        pokok / tenor
    )

    # 4. Menghitung DTI Ratio
    data['dti_ratio'] = (
        data['cicilan_wajib'] /
        data['monthly_income'].replace(0, np.nan)
    ) * 100

    # 5. Mengestimasi pengeluaran pokok (40%)
    data['pengeluaran_pokok'] = data['monthly_income'] * 0.40

    # 6. Menghitung EIR Ratio
    data['eir_ratio'] = (
        data['pengeluaran_pokok'] /
        data['monthly_income'].replace(0, np.nan)
    ) * 100

    # 7. Menghitung Disposable Income
    data['disposable_income'] = (
        data['monthly_income']
        - data['pengeluaran_pokok']
        - data['cicilan_wajib']
    )

    return data
