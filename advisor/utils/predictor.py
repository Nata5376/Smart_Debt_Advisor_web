import logging
import os

import joblib
import pandas as pd
from django.conf import settings

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(settings.BASE_DIR, 'advisor', 'ml_models', 'debt_advisor.joblib')
DEFAULT_BUNGA_TAHUNAN = 12.0

_bundle_cache = {'loaded': False, 'bundle': None}


def load_bundle():
    if not _bundle_cache['loaded']:
        _bundle_cache['loaded'] = True
        if os.path.exists(MODEL_PATH):
            try:
                _bundle_cache['bundle'] = joblib.load(MODEL_PATH)
            except Exception:
                logger.exception("Gagal memuat %s, memakai mode fallback.", MODEL_PATH)
    return _bundle_cache['bundle']


def _kategori_risiko(prob: float, thresholds: dict) -> str:
    if prob >= thresholds['high']:
        return "High Risk"
    if prob >= thresholds['low']:
        return "Medium Risk"
    return "Low Risk"


def _saldo_series(pokok: float, bunga_bulanan: float, bayar: float, n: int) -> list:
    saldo, hasil = pokok, []
    for _ in range(n):
        saldo = max(0.0, saldo * (1 + bunga_bulanan) - bayar)
        hasil.append(round(saldo))
    return hasil


def _fallback_models(dti_ratio: float, disposable_income: float, cicilan: float, pemasukan: float, pengeluaran: float):
    if dti_ratio > 40 or disposable_income < 0:
        rf, xgb = ("High Risk", 84.5), ("High Risk", 87.2)
    elif dti_ratio > 25:
        rf, xgb = ("Medium Risk", 55.0), ("Medium Risk", 57.0)
    else:
        rf, xgb = ("Low Risk", 8.8), ("Low Risk", 7.0)
    tabungan = max(0, round(disposable_income * 0.4))
    return rf, xgb, round(cicilan), round(pengeluaran), tabungan


def run_prediction(pemasukan: float, total_hutang: float, tenor_bulan: int,
                   pengeluaran_pokok: float, bunga_tahunan: float = DEFAULT_BUNGA_TAHUNAN) -> dict:
    tenor_bulan = max(int(tenor_bulan), 1)
    pemasukan = max(float(pemasukan), 1.0)
    bunga_bulanan = bunga_tahunan / 100 / 12

    # Data mentah -> dijalankan lewat Feature Engineering
    raw = pd.DataFrame([{
        'person_income': pemasukan * 12,
        'loan_amnt': total_hutang,
        'loan_int_rate': bunga_tahunan,
        'tenor_bulan': tenor_bulan,
        'pengeluaran_pokok': pengeluaran_pokok,
    }])
    from .feature_engineering import engineer_features
    fe = engineer_features(raw).iloc[0]
    cicilan_wajib = float(fe['cicilan_wajib'])
    dti_ratio = round(float(fe['dti_ratio']), 2)
    eir_ratio = round(float(fe['eir_ratio']), 2)
    disposable_income = round(float(fe['disposable_income']))

    bundle = load_bundle()
    if bundle:
        thr = bundle['risk_thresholds']
        prob_rf_raw = float(bundle['classifiers']['random_forest'].predict_proba(raw)[0, 1])
        prob_xgb_raw = float(bundle['classifiers']['xgboost'].predict_proba(raw)[0, 1])
        risiko_rf, risiko_xgb = _kategori_risiko(prob_rf_raw, thr), _kategori_risiko(prob_xgb_raw, thr)
        prob_rf, prob_xgb = round(prob_rf_raw * 100, 1), round(prob_xgb_raw * 100, 1)

        # Ridge memprediksi % pemasukan -> nominal Rupiah
        pct = bundle['regressor'].predict(raw)[0].clip(0, 100)
        rules = bundle['budget_rules']
        # Pagar aturan anggaran: cicilan ideal tidak melebihi batas & cicilan wajib, tabungan tidak melebihi target
        rek_cicilan = min(max(0.0, pct[0] / 100 * pemasukan), rules['max_cicilan_pct_income'] * pemasukan, cicilan_wajib)
        rek_kebutuhan = max(0.0, pct[1] / 100 * pemasukan)
        rek_tabungan = min(max(0.0, pct[2] / 100 * pemasukan), rules['target_tabungan_pct_income'] * pemasukan)
        # Total alokasi tidak boleh melebihi pemasukan: tabungan yang dikorbankan lebih dulu
        rek_tabungan = min(rek_tabungan, max(0.0, pemasukan - rek_cicilan - rek_kebutuhan))
        rek_cicilan, rek_kebutuhan, rek_tabungan = round(rek_cicilan), round(rek_kebutuhan), round(rek_tabungan)
        prob_rata = (prob_rf_raw + prob_xgb_raw) / 2
        level = _kategori_risiko(prob_rata, thr)
        model_source = 'ml'
    else:
        (risiko_rf, prob_rf), (risiko_xgb, prob_xgb), rek_cicilan, rek_kebutuhan, rek_tabungan = _fallback_models(
            dti_ratio, disposable_income, cicilan_wajib, pemasukan, pengeluaran_pokok)
        level = risiko_rf
        model_source = 'fallback'

    # Pengaman: kas bulanan negatif berarti cicilan tidak terbayar, apa pun kata model
    if disposable_income < 0:
        level = "High Risk"

    sisa_bebas = max(0, round(pemasukan - rek_cicilan - rek_kebutuhan - rek_tabungan))

    if level == "High Risk":
        saran_teks = (f"Risiko gagal bayar tinggi (DTI {dti_ratio}% dari pemasukan). Disarankan restrukturisasi tenor "
                      "menjadi lebih panjang dan pangkas pengeluaran non-esensial minimal 15%.")
    elif level == "Medium Risk":
        saran_teks = ("Kondisi masih terkendali namun ruang dana darurat sempit. Pertahankan pengeluaran pokok dan "
                      "alokasikan sisa dana untuk pelunasan dipercepat.")
    else:
        saran_teks = ("Kesehatan kas sangat aman. Anda dapat menambah cicilan akselerasi agar hutang lunas lebih cepat "
                      "dari tenor awal.")

    # Data deret waktu untuk grafik Chart.js (amortisasi dengan bunga)
    labels_bulan = [f"Bln {i}" for i in range(1, tenor_bulan + 1)]
    saldo_standar = _saldo_series(total_hutang, bunga_bulanan, cicilan_wajib, tenor_bulan)
    akselerasi = cicilan_wajib + round(rek_tabungan * 0.5)
    saldo_akselerasi = _saldo_series(total_hutang, bunga_bulanan, akselerasi, tenor_bulan)

    return {
        "dti_ratio": dti_ratio,
        "eir_ratio": eir_ratio,
        "disposable_income": disposable_income,
        "risiko_rf": risiko_rf,
        "prob_rf": prob_rf,
        "risiko_xgb": risiko_xgb,
        "prob_xgb": prob_xgb,
        "rekomendasi_cicilan": rek_cicilan,
        "rekomendasi_kebutuhan": rek_kebutuhan,
        "rekomendasi_tabungan": rek_tabungan,
        "sisa_bebas": sisa_bebas,
        "saran_teks": saran_teks,
        "model_source": model_source,
        "chart_data": {
            "labels": labels_bulan,
            "saldo_standar": saldo_standar,
            "saldo_akselerasi": saldo_akselerasi,
            "alokasi": [rek_cicilan, rek_kebutuhan, rek_tabungan + sisa_bebas],
        },
    }