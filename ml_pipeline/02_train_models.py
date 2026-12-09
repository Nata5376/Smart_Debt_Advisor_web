import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error
)

from xgboost import XGBClassifier

# 1. MENENTUKAN LOKASI FILE
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

TRAIN_PATH = BASE_DIR / "data" / "credit_risk_train.csv"
TEST_PATH = BASE_DIR / "data" / "credit_risk_test.csv"

MODEL_PATH = (
    PROJECT_DIR
    / "advisor"
    / "ml_models"
    / "debt_advisor.joblib"
)

METRIC_PATH = BASE_DIR / "model_metrics.json"

# 2. MENENTUKAN FITUR MODEL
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

MODEL_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

# 3. MEMBUAT PREPROCESSING
def make_preprocessor():

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    return preprocessor

# 4. MENYIAPKAN DATASET
def prepare_dataset(df):

    data = df.copy()

    required = MODEL_FEATURES + ["loan_status"]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom dataset tidak lengkap: {missing}"
        )

    # Pastikan label klasifikasi berbentuk integer
    data["loan_status"] = (
        pd.to_numeric(
            data["loan_status"],
            errors="raise"
        ).astype(int)
    )

    if not set(data["loan_status"].unique()).issubset({0, 1}):
        raise ValueError(
            "loan_status harus berisi label 0 dan 1."
        )

    return data

# 5. MEMBUAT TARGET RIDGE REGRESSION
def create_budget_target(df):

    monthly_income = (
        df["monthly_income"].clip(lower=1)
    )

    cicilan = (
        df["cicilan_wajib"].clip(lower=0)
    )

    kebutuhan = (
        df["pengeluaran_pokok"].clip(lower=0)
    )

    disposable = (
        monthly_income - cicilan - kebutuhan
    )

    tabungan = (
        disposable.clip(lower=0) * 0.40
    )

    target = pd.DataFrame({
        "rekomendasi_cicilan": cicilan,
        "kebutuhan_harian": kebutuhan / 30,
        "tabungan_bulanan": tabungan
    }, index=df.index)

    return target


# 6. TRAINING MODEL
def main():

    print("\nMEMBACA DATASET...")

    train_df = prepare_dataset(
        pd.read_csv(TRAIN_PATH)
    )

    test_df = prepare_dataset(
        pd.read_csv(TEST_PATH)
    )

    print("Data training:", train_df.shape)
    print("Data testing :", test_df.shape)

    # Fitur training dan testing
    X_train = train_df[MODEL_FEATURES]
    X_test = test_df[MODEL_FEATURES]

    # Target klasifikasi
    y_train = train_df["loan_status"]
    y_test = test_df["loan_status"]

    # Target regresi
    y_budget_train = create_budget_target(train_df)
    y_budget_test = create_budget_target(test_df)

    # 7. RANDOM FOREST CLASSIFIER

    print("\nTRAINING RANDOM FOREST...")

    random_forest = Pipeline([
        (
            "preprocessor",
            make_preprocessor()
        ),
        (
            "model",
            RandomForestClassifier(
                n_estimators=350,
                max_depth=14,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    random_forest.fit(
        X_train,
        y_train
    )

    print("Random Forest selesai!")

    # 8. XGBOOST CLASSIFIER
    print("\nTRAINING XGBOOST...")

    xgboost = Pipeline([
        (
            "preprocessor",
            make_preprocessor()
        ),
        (
            "model",
            XGBClassifier(
                n_estimators=350,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    xgboost.fit(
        X_train,
        y_train
    )

    print("XGBoost selesai!")

    # 9. RIDGE REGRESSION
    print("\nTRAINING RIDGE REGRESSION...")

    ridge = Pipeline([
        (
            "preprocessor",
            make_preprocessor()
        ),
        (
            "model",
            Ridge(alpha=10.0)
        )
    ])

    ridge.fit(
        X_train,
        y_budget_train
    )

    print("Ridge Regression selesai!")

    # 10. EVALUASI KLASIFIKASI
    print("\nMENGHITUNG EVALUASI MODEL...")

    metrics = {}

    models = {
        "random_forest": random_forest,
        "xgboost": xgboost
    }

    for name, model in models.items():

        prediction = model.predict(X_test)

        probability = model.predict_proba(
            X_test
        )[:, 1]

        metrics[name] = {
            "accuracy": float(
                accuracy_score(y_test, prediction)
            ),

            "precision": float(
                precision_score(
                    y_test,
                    prediction,
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_test,
                    prediction,
                    zero_division=0
                )
            ),

            "f1_score": float(
                f1_score(
                    y_test,
                    prediction,
                    zero_division=0
                )
            ),

            "roc_auc": float(
                roc_auc_score(
                    y_test,
                    probability
                )
            )
        }

    # 11. EVALUASI RIDGE REGRESSION
    ridge_prediction = ridge.predict(X_test)

    metrics["ridge_regression"] = {

        "mae_cicilan": float(
            mean_absolute_error(
                y_budget_test.iloc[:, 0],
                ridge_prediction[:, 0]
            )
        ),

        "mae_kebutuhan_harian": float(
            mean_absolute_error(
                y_budget_test.iloc[:, 1],
                ridge_prediction[:, 1]
            )
        ),

        "mae_tabungan": float(
            mean_absolute_error(
                y_budget_test.iloc[:, 2],
                ridge_prediction[:, 2]
            )
        )
    }

    # 12. MENAMPILKAN HASIL EVALUASI
    print("\n========== HASIL EVALUASI ==========")

    print(json.dumps(
        metrics,
        indent=4
    ))

    # 13. MENGGABUNGKAN MODEL
    bundle = {

        "version": "2.0.0",

        "feature_columns": MODEL_FEATURES,

        "numeric_features": NUMERIC_FEATURES,

        "categorical_features": CATEGORICAL_FEATURES,

        "random_forest": random_forest,

        "xgboost": xgboost,

        "ridge_regression": ridge,

        "classification_classes": [0, 1],

        "regression_targets": [
            "rekomendasi_cicilan",
            "kebutuhan_harian",
            "tabungan_bulanan"
        ],

        "metrics": metrics,

        "metadata": {

            "training_dataset": "credit_risk_train.csv",

            "testing_dataset": "credit_risk_test.csv",

            "training_rows": len(train_df),

            "testing_rows": len(test_df),

            "classification_target": "loan_status",

            "regression_target_note": (
                "Target regresi merupakan pseudo-label "
                "berdasarkan data fitur anggaran, "
                "bukan observasi anggaran aktual."
            )
        }
    }

    # 14. MENYIMPAN MODEL JOBLIB
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        bundle,
        MODEL_PATH,
        compress=3
    )

    # Simpan hasil evaluasi
    with open(
        METRIC_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\n===================================")
    print("TRAINING BERHASIL!")
    print("===================================")

    print("Model tersimpan:", MODEL_PATH)

    print("Ukuran model:",
          round(MODEL_PATH.stat().st_size / 1024 / 1024, 2),
          "MB")

    print("Evaluasi tersimpan:", METRIC_PATH)


if __name__ == "__main__":
    main()