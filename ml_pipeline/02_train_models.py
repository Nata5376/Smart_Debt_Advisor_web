import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (f1_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Fungsi yang sama dengan 01_feature_eng.py (file itu me-re-export modul ini).
from advisor.utils.feature_engineering import BUDGET_RULES, DebtFeatureEngineer, engineer_features 

RANDOM_STATE = 42
DATA_PATH = ROOT_DIR / "ml_pipeline" / "data" / "credit_risk_dataset.csv"
DEFAULT_OUTPUT = ROOT_DIR / "advisor" / "ml_models" / "debt_advisor.joblib"
REPORT_PATH = ROOT_DIR / "ml_pipeline" / "model_report.json"

# Kolom mentah yang harus diberikan saat inferensi
RAW_COLUMNS = ["person_income", "loan_amnt", "loan_int_rate", "tenor_bulan", "pengeluaran_pokok"]

# Fitur bebas skala (rasio) -> dataset berbasis USD tetap valid dipakai untuk input Rupiah
CLF_FEATURES = ["loan_int_rate", "loan_percent_income", "dti_ratio", "disposable_ratio"]
REG_FEATURES = ["dti_terbatas", "eir_terbatas", "ruang_tabungan", "dti_ratio", "eir_ratio", "disposable_ratio"]
REG_TARGETS = ["cicilan_pct", "kebutuhan_pct", "tabungan_pct"]

# Ambang kategori risiko berdasarkan probabilitas gagal bayar
RISK_THRESHOLDS = {"low": 0.25, "high": 0.50}

TENOR_CHOICES = [3, 6, 12, 18, 24, 36, 48, 60]
EXPENSE_RATIO_RANGE = (0.05, 0.90)

# Input Ridge dibatasi ke rentang yang wajar agar tidak melenceng untuk nilai ekstrem
REG_CLIP_BOUNDS = {"dti_ratio": (0, 100), "eir_ratio": (0, 100), "disposable_ratio": (-100, 100),
                   "dti_terbatas": (0, 100), "eir_terbatas": (0, 100), "ruang_tabungan": (0, 100)}


def load_clean_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df[(df["person_income"] > 0) & (df["loan_amnt"] > 0)].reset_index(drop=True)
    return df


def make_scenarios(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Dataset asli selalu bertenor 12 bln & pengeluaran 40%, sehingga tidak ada variasi untuk
    model anggaran. Untuk model regresi, tiap baris asli (pendapatan, pinjaman, bunga nyata)
    dipasangkan dengan tenor & rasio pengeluaran acak. Ini data simulasi, bukan data nyata.
    """
    rng = np.random.default_rng(seed)
    sc = df[["person_income", "loan_amnt", "loan_int_rate"]].copy()
    sc["tenor_bulan"] = rng.choice(TENOR_CHOICES, size=len(sc))
    ratio = rng.uniform(*EXPENSE_RATIO_RANGE, size=len(sc))
    sc["pengeluaran_pokok"] = sc["person_income"] / 12 * ratio
    return sc


def budget_targets(raw: pd.DataFrame) -> pd.DataFrame:
    f = engineer_features(raw)
    inc = f["monthly_income"]
    cicilan = np.minimum(f["cicilan_wajib"], BUDGET_RULES["max_cicilan_pct_income"] * inc)
    kebutuhan = np.minimum(f["pengeluaran_pokok"], np.maximum(0, inc - cicilan))
    tabungan = np.clip(inc - cicilan - kebutuhan, 0, BUDGET_RULES["target_tabungan_pct_income"] * inc)
    return pd.DataFrame({
        "cicilan_pct": cicilan / inc * 100,
        "kebutuhan_pct": kebutuhan / inc * 100,
        "tabungan_pct": tabungan / inc * 100,
    })


def make_classifier(model) -> Pipeline:
    return Pipeline([
        ("fe", DebtFeatureEngineer(columns=CLF_FEATURES)),
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model),
    ])


def eval_classifier(pipe, X_te, y_te) -> dict:
    prob = pipe.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
        "f1": round(float(f1_score(y_te, pred)), 4),
        "precision": round(float(precision_score(y_te, pred)), 4),
        "recall": round(float(recall_score(y_te, pred)), 4),
    }


def main(output_path: Path):
    df = load_clean_data()
    # Fitur klasifikasi pakai data nyata saja: kolom mentah + target loan_status
    X = df[["person_income", "loan_amnt", "loan_int_rate"]]
    y = df["loan_status"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Data: {len(df)} baris | train {len(X_tr)} | test {len(X_te)} | gagal bayar {y.mean():.1%}")

    # ---------- 1) Klasifikasi risiko gagal bayar: RF vs XGBoost ----------
    rf = make_classifier(RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=10,
        n_jobs=-1, random_state=RANDOM_STATE))
    xgb = make_classifier(XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        n_jobs=-1, random_state=RANDOM_STATE))

    classifiers = {"random_forest": rf, "xgboost": xgb}
    metrics = {"classification": {}, "regression": {}}
    for name, pipe in classifiers.items():
        pipe.fit(X_tr, y_tr)
        metrics["classification"][name] = eval_classifier(pipe, X_te, y_te)
        print(f"[{name}] {metrics['classification'][name]}")
    best = max(metrics["classification"], key=lambda n: metrics["classification"][n]["roc_auc"])
    print(f"Model klasifikasi terbaik (ROC-AUC): {best}")

    # ---------- 2) Regresi alokasi anggaran ideal: Ridge ----------
    sc_tr = make_scenarios(X_tr, RANDOM_STATE)
    sc_te = make_scenarios(X_te, RANDOM_STATE + 1)
    t_tr, t_te = budget_targets(sc_tr), budget_targets(sc_te)

    ridge = Pipeline([
        ("fe", DebtFeatureEngineer(columns=REG_FEATURES, clip_bounds=REG_CLIP_BOUNDS)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])
    ridge.fit(sc_tr, t_tr[REG_TARGETS])
    pred = ridge.predict(sc_te)
    for i, tname in enumerate(REG_TARGETS):
        metrics["regression"][tname] = {
            "r2": round(float(r2_score(t_te[tname], pred[:, i])), 4),
            "mae_poin_persen": round(float(mean_absolute_error(t_te[tname], pred[:, i])), 3),
        }
    print("[ridge]", metrics["regression"])

    # ---------- 3) Bungkus semuanya jadi satu file .joblib ----------
    bundle = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "library_versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
        "raw_columns": RAW_COLUMNS,
        "classifier_features": CLF_FEATURES,
        "regressor_features": REG_FEATURES,
        "classifiers": classifiers,
        "best_classifier": best,
        "risk_thresholds": RISK_THRESHOLDS,
        "regressor": ridge,
        "regressor_targets": REG_TARGETS,
        "budget_rules": BUDGET_RULES,
        "metrics": metrics,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"Tersimpan: {output_path} ({size_mb:.2f} MB)")

    report = {k: bundle[k] for k in ("created_at", "library_versions", "best_classifier",
                                      "risk_thresholds", "budget_rules", "metrics")}
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output)