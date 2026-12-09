import logging
import os

import joblib
import numpy as np
import pandas as pd

from django.conf import settings
from .feature_engineering import engineer_features


logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    'advisor',
    'ml_models',
    'debt_advisor.joblib'
)

# Asumsi konversi mata uang dataset USD ke Rupiah
IDR_PER_USD = 16000.0

# Threshold klasifikasi risiko
RISK_THRESHOLDS = {
    'low': 0.30,
    'high': 0.60
}

_bundle_cache = {
    'loaded': False,
    'bundle': None
}

# 1. LOAD MODEL MACHINE LEARNING
def load_bundle():

    if not _bundle_cache['loaded']:

        _bundle_cache['loaded'] = True

        if os.path.exists(MODEL_PATH):

            try:
                bundle = joblib.load(MODEL_PATH)

                required_models = [
                    'random_forest',
                    'xgboost',
                    'ridge_regression'
                ]

                for name in required_models:

                    if name not in bundle:
                        raise ValueError(
                            f'Model {name} tidak ditemukan!'
                        )

                _bundle_cache['bundle'] = bundle

                logger.info(
                    'Model ML berhasil dimuat.'
                )

            except Exception:

                logger.exception(
                    'Gagal memuat model ML.'
                )

    return _bundle_cache['bundle']

# 2. KATEGORI RISIKO
def _kategori_risiko(prob, thresholds):

    if prob >= thresholds['high']:
        return 'High Risk'

    if prob >= thresholds['low']:
        return 'Medium Risk'

    return 'Low Risk'

# 3. MEMBUAT DATA INPUT MODEL
def _build_model_input(
    pemasukan,
    total_hutang,
    tenor_bulan,
    pengeluaran_pokok
):

    # Konversi Rupiah ke USD
    income_usd = pemasukan / IDR_PER_USD

    hutang_usd = total_hutang / IDR_PER_USD

    pengeluaran_usd = (
        pengeluaran_pokok / IDR_PER_USD
    )

    # Data mentah sesuai struktur dataset training
    raw = pd.DataFrame([{

        'person_age': 30,

        'person_income': income_usd * 12,

        'person_emp_length': 5.0,

        'person_home_ownership': 'RENT',

        'loan_intent': 'PERSONAL',

        'loan_grade': 'C',

        'loan_amnt': hutang_usd,

        # Total hutang dianggap sudah termasuk bunga.
        # Karena itu tidak ditambahkan bunga lagi.
        'loan_int_rate': 0.0,

        'loan_percent_income': (
            hutang_usd / max(income_usd * 12, 1)
        ),

        'cb_person_default_on_file': 'N',

        'cb_person_cred_hist_length': 5,

        'tenor_bulan': tenor_bulan,

        'pengeluaran_pokok': pengeluaran_usd

    }])

    # Feature Engineering
    features = engineer_features(raw)

    return features

# 4. PERHITUNGAN SALDO HUTANG
def _saldo_series(
    total_hutang,
    bayar,
    tenor
):

    saldo = float(total_hutang)

    hasil = []

    for _ in range(tenor):

        saldo = max(
            0.0,
            saldo - bayar
        )

        hasil.append(round(saldo))

    return hasil

# 5. FALLBACK JIKA MODEL TIDAK TERSEDIA
def _fallback_models(
    dti_ratio,
    disposable_income,
    cicilan,
    pemasukan,
    pengeluaran
):

    if dti_ratio > 40 or disposable_income < 0:

        rf = ('High Risk', 84.5)
        xgb = ('High Risk', 87.2)

    elif dti_ratio > 25:

        rf = ('Medium Risk', 55.0)
        xgb = ('Medium Risk', 57.0)

    else:

        rf = ('Low Risk', 8.8)
        xgb = ('Low Risk', 7.0)

    tabungan = max(
        0,
        round(disposable_income * 0.4)
    )

    return (
        rf,
        xgb,
        round(cicilan),
        round(pengeluaran),
        tabungan
    )


# 6. FUNGSI UTAMA PREDIKSI
def run_prediction(
    pemasukan: float,
    total_hutang: float,
    tenor_bulan: int,
    pengeluaran_pokok: float,
    bunga_tahunan: float = 12.0
) -> dict:

    # VALIDASI INPUT
    pemasukan = max(
        float(pemasukan),
        1.0
    )

    total_hutang = max(
        float(total_hutang),
        0.0
    )

    tenor_bulan = max(
        int(tenor_bulan),
        1
    )

    pengeluaran_pokok = max(
        float(pengeluaran_pokok),
        0.0
    )

    # CICILAN WAJIB
    # Total hutang dibagi tenor.
    # Tidak menggunakan prediksi Ridge.

    cicilan_standar = round(
        total_hutang / tenor_bulan
    )

    cicilan_wajib = cicilan_standar

    # RASIO KEUANGAN AKTUAL
    dti_ratio = round(
        (cicilan_wajib / pemasukan) * 100,
        2
    )

    eir_ratio = round(
        (pengeluaran_pokok / pemasukan) * 100,
        2
    )

    disposable_income = round(
        pemasukan
        - cicilan_wajib
        - pengeluaran_pokok
    )
    
    # FEATURE ENGINEERING
    raw = _build_model_input(
        pemasukan=pemasukan,
        total_hutang=total_hutang,
        tenor_bulan=tenor_bulan,
        pengeluaran_pokok=pengeluaran_pokok
    )

    # LOAD MODEL
    bundle = load_bundle()

    if bundle:
        
        # 7. RANDOM FOREST
        model_rf = bundle['random_forest']

        prob_rf_raw = float(
            model_rf.predict_proba(raw)[0, 1]
        )

        # 8. XGBOOST
        model_xgb = bundle['xgboost']

        prob_xgb_raw = float(
            model_xgb.predict_proba(raw)[0, 1]
        )

        # 9. KATEGORI RISIKO
        risiko_rf = _kategori_risiko(
            prob_rf_raw,
            RISK_THRESHOLDS
        )

        risiko_xgb = _kategori_risiko(
            prob_xgb_raw,
            RISK_THRESHOLDS
        )

        prob_rf = round(
            prob_rf_raw * 100,
            1
        )

        prob_xgb = round(
            prob_xgb_raw * 100,
            1
        )
        
        # 10. RIDGE REGRESSION
        model_ridge = bundle['ridge_regression']

        budget = model_ridge.predict(raw)[0]

        # Target Ridge disimpan dalam USD.
        # Konversi hasil ke Rupiah.

        kebutuhan_harian = max(
            0,
            float(budget[1]) * IDR_PER_USD
        )

        tabungan_prediksi = max(
            0,
            float(budget[2]) * IDR_PER_USD
        )

        # Kebutuhan bulanan
        rek_kebutuhan = round(
            kebutuhan_harian * 30
        )

        # Tabungan tidak boleh melebihi sisa
        # pendapatan setelah cicilan dan kebutuhan.

        sisa_setelah_kebutuhan = (
            pemasukan
            - cicilan_wajib
            - rek_kebutuhan
        )

        rek_tabungan = round(
            min(
                tabungan_prediksi,
                max(0, sisa_setelah_kebutuhan)
            )
        )

        # Cicilan tetap berdasarkan kontrak
        rek_cicilan = cicilan_wajib

        # Rata-rata probabilitas kedua model
        prob_rata = (
            prob_rf_raw + prob_xgb_raw
        ) / 2

        level = _kategori_risiko(
            prob_rata,
            RISK_THRESHOLDS
        )

        model_source = 'ml'

    else:

        # 11. FALLBACK
        (
            (risiko_rf, prob_rf),
            (risiko_xgb, prob_xgb),
            rek_cicilan,
            rek_kebutuhan,
            rek_tabungan
        ) = _fallback_models(
            dti_ratio,
            disposable_income,
            cicilan_wajib,
            pemasukan,
            pengeluaran_pokok
        )

        level = risiko_rf

        model_source = 'fallback'

    # 12. PENGAMAN RISIKO KEUANGAN
    if disposable_income < 0:

        level = 'High Risk'

    # 13. SISA PENDAPATAN
    sisa_bebas = max(
        0,
        round(
            pemasukan
            - rek_cicilan
            - rek_kebutuhan
            - rek_tabungan
        )
    )

    # 14. SARAN KEUANGAN
    if disposable_income < 0:

        saran_teks = (
            f'PERINGATAN: Pendapatan tidak mencukupi '
            f'untuk membayar cicilan dan kebutuhan pokok. '
            f'Terdapat defisit sebesar '
            f'Rp{abs(disposable_income):,.0f}. '
            f'Pertimbangkan pengurangan pengeluaran '
            f'atau restrukturisasi hutang.'
        )

    elif level == 'High Risk':

        saran_teks = (
            f'Risiko gagal bayar tinggi (DTI {dti_ratio}% '
            f'dari pemasukan). Disarankan melakukan '
            f'evaluasi pengeluaran dan mempertimbangkan '
            f'restrukturisasi tenor.'
        )

    elif level == 'Medium Risk':

        saran_teks = (
            'Kondisi keuangan masih perlu diperhatikan. '
            'Pertahankan pengeluaran pokok dan '
            'prioritaskan pembayaran cicilan.'
        )

    else:

        saran_teks = (
            'Kondisi keuangan relatif aman. '
            'Pertahankan pembayaran cicilan tepat waktu '
            'dan tingkatkan tabungan secara bertahap.'
        )

    # 15. DATA GRAFIK
    labels_bulan = [
        f'Bln {i}'
        for i in range(1, tenor_bulan + 1)
    ]

    saldo_standar = _saldo_series(
        total_hutang,
        cicilan_wajib,
        tenor_bulan
    )

    # Simulasi pembayaran dipercepat
    akselerasi = (
        cicilan_wajib
        + round(rek_tabungan * 0.5)
    )

    saldo_akselerasi = _saldo_series(
        total_hutang,
        akselerasi,
        tenor_bulan
    )

    # 16. HASIL PREDIKSI
    return {

        'dti_ratio': dti_ratio,

        'eir_ratio': eir_ratio,

        'disposable_income': disposable_income,

        'risiko_rf': risiko_rf,

        'prob_rf': prob_rf,

        'risiko_xgb': risiko_xgb,

        'prob_xgb': prob_xgb,

        'rekomendasi_cicilan': rek_cicilan,

        'rekomendasi_kebutuhan': rek_kebutuhan,

        'rekomendasi_tabungan': rek_tabungan,

        'sisa_bebas': sisa_bebas,

        'saran_teks': saran_teks,

        'model_source': model_source,

        'chart_data': {

            'labels': labels_bulan,

            'saldo_standar': saldo_standar,

            'saldo_akselerasi': saldo_akselerasi,

            'alokasi': [
                rek_cicilan,
                rek_kebutuhan,
                rek_tabungan + sisa_bebas
            ]
        }
    }