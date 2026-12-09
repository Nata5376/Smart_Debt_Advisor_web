
import os
import sys

# =====================================
# 1. MENENTUKAN ROOT PROJECT
# =====================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


# =====================================
# 2. KONFIGURASI DJANGO
# =====================================

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "config.settings"
)

import django

django.setup()


# =====================================
# 3. IMPORT PREDICTOR
# =====================================

from advisor.utils.predictor import (
    load_bundle,
    run_prediction
)


# =====================================
# 4. TEST LOAD MODEL
# =====================================

def test_load_model():

    bundle = load_bundle()

    assert bundle is not None

    assert "random_forest" in bundle
    assert "xgboost" in bundle
    assert "ridge_regression" in bundle

    print("TEST LOAD MODEL: BERHASIL")


# =====================================
# 5. TEST PREDICTION
# =====================================

def test_prediction():

    hasil = run_prediction(
        pemasukan=3_000_000,
        total_hutang=24_344_000,
        tenor_bulan=34,
        pengeluaran_pokok=1_500_000
    )

    assert hasil["model_source"] == "ml"

    assert hasil["rekomendasi_cicilan"] == 716_000

    print("TEST PREDICTION: BERHASIL")

    print("\nHASIL PREDIKSI:")

    for key, value in hasil.items():

        if key != "chart_data":
            print(f"{key}: {value}")


# =====================================
# 6. TEST BUDGET ALLOCATION
# =====================================

def test_budget_allocation():

    hasil = run_prediction(
        pemasukan=3_000_000,
        total_hutang=24_344_000,
        tenor_bulan=34,
        pengeluaran_pokok=1_500_000
    )

    total_alokasi = (
        hasil["rekomendasi_cicilan"]
        + hasil["rekomendasi_kebutuhan"]
        + hasil["rekomendasi_tabungan"]
        + hasil["sisa_bebas"]
    )

    assert total_alokasi <= 3_000_000

    print("TEST BUDGET ALLOCATION: BERHASIL")


# =====================================
# 7. MENJALANKAN SEMUA TEST
# =====================================

if __name__ == "__main__":

    print("\n=== MULAI PENGUJIAN PREDICTOR ===\n")

    test_load_model()

    test_prediction()

    test_budget_allocation()

    print("\n=== SEMUA PENGUJIAN BERHASIL ===")
