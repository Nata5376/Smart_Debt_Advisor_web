
import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature Engineering untuk Credit Risk Dataset.

    Data simulasi:
    - Tenor pinjaman: 12 bulan
    - Pengeluaran pokok: 30%-60% pendapatan bulanan
    - Risk Bucketing berdasarkan DTI Ratio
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

    data['cicilan_wajib'] = np.nan

    # Jika bunga lebih dari 0%
    bunga_positif = bunga_bulanan > 0

    data.loc[bunga_positif, 'cicilan_wajib'] = (
        pokok[bunga_positif] * bunga_bulanan[bunga_positif] /
        (
            1 - (1 + bunga_bulanan[bunga_positif])
            ** (-tenor[bunga_positif])
        )
    )

    # Jika bunga tepat 0%
    bunga_nol = bunga_bulanan == 0

    data.loc[bunga_nol, 'cicilan_wajib'] = (
        pokok[bunga_nol] / tenor[bunga_nol]
    )

    # 4. Menghitung DTI Ratio
    data['dti_ratio'] = (
        data['cicilan_wajib'] /
        data['monthly_income'].replace(0, np.nan)
    ) * 100

    # 5. Simulasi pengeluaran pokok bervariasi (30%-60%)
    rng = np.random.default_rng(42)

    data['expense_ratio_simulasi'] = rng.uniform(
        0.30, 0.60, size=len(data)
    )

    data['pengeluaran_pokok'] = (
        data['monthly_income'] *
        data['expense_ratio_simulasi']
    )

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

    # 8. Risk Bucketing berdasarkan DTI
    conditions = [
        data['dti_ratio'] <= 20,
        (data['dti_ratio'] > 20) &
        (data['dti_ratio'] <= 35),
        data['dti_ratio'] > 35
    ]

    categories = ['Low', 'Medium', 'High']

    data['risk_bucket'] = np.select(
        conditions,
        categories,
        default='Unknown'
    )

    data.loc[
        data['dti_ratio'].isna(),
        'risk_bucket'
    ] = 'Unknown'

    return data
