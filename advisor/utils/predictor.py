import logging
import os

import joblib
import pandas as pd
from django.conf import settings

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(settings.BASE_DIR, 'advisor', 'ml_models', 'debt_advisor.joblib')
# Total hutang yang diinput user sudah mencakup total kewajiban akhir (flat / include bunga)
DEFAULT_BUNGA_TAHUNAN = 0.0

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


def _fallback_models(dti_ratio: float, disposable_income: float):
    if dti_ratio > 40 or disposable_income < 0:
        return ("High Risk", 84.5), ("High Risk", 87.2)
    if dti_ratio > 25:
        return ("Medium Risk", 55.0), ("Medium Risk", 57.0)
    return ("Low Risk", 8.8), ("Low Risk", 7.0)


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

        # Prediksi rasio tabungan dari regressor Ridge sebagai acuan proporsi
        pct = bundle['regressor'].predict(raw)[0].clip(0, 100)
        rules = bundle['budget_rules']
        target_tabungan_ml = min(
            max(0.0, pct[2] / 100 * pemasukan),
            rules['target_tabungan_pct_income'] * pemasukan,
        )
        prob_rata = (prob_rf_raw + prob_xgb_raw) / 2
        level = _kategori_risiko(prob_rata, thr)
        model_source = 'ml'
    else:
        (risiko_rf, prob_rf), (risiko_xgb, prob_xgb) = _fallback_models(dti_ratio, disposable_income)
        target_tabungan_ml = max(0.0, disposable_income * 0.5)
        level = risiko_rf
        model_source = 'fallback'

    # Pengaman: kas bulanan negatif berarti cicilan tidak tertutup penuh
    if disposable_income < 0:
        level = "High Risk"

    # Alokasi anggaran aktual berbasis kewajiban nyata (tidak memotong cicilan wajib)
    rek_cicilan = round(cicilan_wajib)
    rek_kebutuhan = round(pengeluaran_pokok)

    if disposable_income <= 0:
        rek_tabungan = 0
        sisa_bebas = 0
    else:
        rek_tabungan = round(min(target_tabungan_ml, float(disposable_income)))
        sisa_bebas = max(0, round(pemasukan - rek_cicilan - rek_kebutuhan - rek_tabungan))

    ruang_cadangan = rek_tabungan + sisa_bebas
    kas_cukup_akselerasi = (disposable_income >= 0.10 * pemasukan) and (ruang_cadangan >= 100_000)

    catatan_konsensus = ""
    if risiko_rf != risiko_xgb:
        catatan_konsensus = (
            f" (Catatan konsensus: Random Forest menilai {risiko_rf} [{prob_rf}%] sedangkan "
            f"XGBoost menilai {risiko_xgb} [{prob_xgb}%], sehingga sistem menetapkan status {level})."
        )

    if disposable_income < 0:
        defisit = abs(disposable_income)
        saran_teks = (
            f"Risiko gagal bayar tinggi karena kas bulanan defisit Rp {defisit:,} "
            f"(cicilan wajib Rp {rek_cicilan:,} + kebutuhan Rp {rek_kebutuhan:,} melebihi pemasukan). "
            "Disarankan mengajukan restrukturisasi tenor agar cicilan turun atau memangkas pengeluaran pokok "
            f"minimal Rp {defisit:,}/bulan."
        ).replace(",", ".") + catatan_konsensus
        tambahan_akselerasi = 0
    elif level == "High Risk":
        saran_teks = (
            f"Risiko gagal bayar tinggi (DTI {dti_ratio}%, sisa kas Rp {disposable_income:,}). "
            "Disarankan memperpanjang tenor pinjaman atau memangkas pengeluaran non-esensial minimal 15%."
        ).replace(",", ".") + catatan_konsensus
        tambahan_akselerasi = 0
    elif level == "Medium Risk":
        saran_teks = (
            f"Risiko moderat dengan ruang sisa kas terbatas (Rp {disposable_income:,}/bulan). "
            "Fokuskan arus kas untuk membayar cicilan Rp "
            f"{rek_cicilan:,}/bulan tepat waktu, amankan dana cadangan, dan tunda pinjaman baru."
        ).replace(",", ".") + catatan_konsensus
        tambahan_akselerasi = 0
    elif kas_cukup_akselerasi:
        tambahan_akselerasi = round(ruang_cadangan * 0.5)
        saran_teks = (
            f"Kesehatan kas sangat aman dengan sisa kas Rp {disposable_income:,}/bulan. "
            f"Anda dapat menambah cicilan akselerasi sebesar Rp {tambahan_akselerasi:,}/bulan "
            "(menjadi Rp "
            f"{rek_cicilan + tambahan_akselerasi:,}/bulan) agar hutang lunas lebih cepat dari tenor awal."
        ).replace(",", ".") + catatan_konsensus
    else:
        tambahan_akselerasi = 0
        saran_teks = (
            f"Rasio cicilan terkendali (DTI {dti_ratio}%), namun pengeluaran pokok menyita {eir_ratio}% pemasukan "
            f"sehingga sisa kas hanya Rp {disposable_income:,}/bulan. Prioritaskan pengamanan dana cadangan "
            "sebelum melakukan percepatan pelunasan."
        ).replace(",", ".") + catatan_konsensus

    # Data deret waktu untuk grafik Chart.js (pelunasan bulanan)
    labels_bulan = [f"Bln {i}" for i in range(1, tenor_bulan + 1)]
    saldo_standar = _saldo_series(total_hutang, bunga_bulanan, cicilan_wajib, tenor_bulan)
    akselerasi = cicilan_wajib + tambahan_akselerasi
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