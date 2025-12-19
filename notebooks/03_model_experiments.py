# 03_model_experiments.py
"""
Сравнение и оптимизация моделей (LightGBM, SVM, RF).
- Источник: features.customer_features (PostgreSQL)
- Сохранение: src/models/final_model.*
"""

import sys
from pathlib import Path

# Определяем корень проекта и добавляем в PYTHONPATH
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import time
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_size, average_precision_score,
    precision_recall_curve, confusion_matrix
)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
sns.set(style="whitegrid")

from src.utils.database import get_db_connection

# === Пути ===
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EXPERIMENTS_LOG_PATH = PROJECT_ROOT / "src" / "models" / "experiments_log.csv"
FINAL_MODEL_PATH = PROJECT_ROOT / "src" / "models" / "final_model.joblib"

# === Признаки (точно как в features.customer_features) ===
NUMERIC_COLS = [
    'Tenure', 'WarehouseToHome', 'HourSpendOnApp', 'SatisfactionScore',
    'NumberOfAddress', 'OrderAmountHikeFromlastYear', 'CouponUsed',
    'OrderCount', 'DaySinceLastOrder', 'CashbackAmount', 'orders_per_tenure',
    'cashback_per_order'
]

CATEGORICAL_COLS = [
    'PreferredLoginDevice', 'CityTier', 'PreferredPaymentMode',
    'Gender', 'NumberOfDeviceRegistered', 'PreferedOrderCat',
    'MaritalStatus'
]

BINARY_COLS = ['Complain', 'is_long_inactive', 'high_spenders', 'frequent_coupon']
ALL_FEATURES = NUMERIC_COLS + CATEGORICAL_COLS + BINARY_COLS

def main():
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "src" / "models").mkdir(parents=True, exist_ok=True)
    
    print("🔍 Загрузка данных из features.customer_features...")
    engine = get_db_connection()
    df = pd.read_sql('SELECT * FROM features.customer_features', con=engine)
    print(f"✅ Загружено: {df.shape[0]} записей")

    # Подготовка данных
    X = df[ALL_FEATURES].copy()
    y = df['Churn'].copy()

    # --- Tree-based: LabelEncoder ---
    X_tree = X.copy()
    label_encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        X_tree[col] = le.fit_transform(X_tree[col].astype(str))
        label_encoders[col] = le

    X_train_tree, X_test_tree, y_train, y_test = train_test_split(
        X_tree, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- SVM: One-Hot + StandardScaler ---
    X_svm = X.copy()
    X_svm = pd.get_dummies(X_svm, columns=CATEGORICAL_COLS, drop_first=True)
    numeric_in_svm = NUMERIC_COLS + BINARY_COLS

    preprocessor_svm = ColumnTransformer(
        transformers=[('num', StandardScaler(), numeric_in_svm)],
        remainder='passthrough'
    )
    X_svm_scaled = preprocessor_svm.fit_transform(X_svm)

    X_train_svm, X_test_svm, _, _ = train_test_split(
        X_svm_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # === Функция оптимизации и оценки ===
    def optimize_and_evaluate(
        model, param_dist, X_train, X_test, y_train, y_test,
        model_name, n_iter=25, precision_target=0.70
    ):
        print(f"\n--- {model_name} ---")
        cv_inner = StratifiedKFold(5, shuffle=True, random_state=42)
        search = RandomizedSearchCV(
            model, param_dist, n_iter=n_iter, scoring='average_precision',
            cv=cv_inner, random_state=42, n_jobs=1,  # ← КЛЮЧЕВОЕ: n_jobs=1
            verbose=1  # ← показывает прогресс
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_

        # Время инференса
        start_inf = time.time()
        _ = best_model.predict_proba(X_test[:1])
        inf_time = (time.time() - start_inf) * 1000

        # Оценка на hold-out
        y_proba = best_model.predict_proba(X_test)[:, 1]
        prec, rec, thr = precision_recall_curve(y_test, y_proba)
        pr_df = pd.DataFrame({'thr': thr, 'prec': prec[:-1], 'rec': rec[:-1]})
        valid = pr_df[pr_df['prec'] >= precision_target]

        if valid.empty:
            print(f"❌ Не достигает Precision ≥ {precision_target}")
            return None, None

        best_row = valid.loc[valid['rec'].idxmax()]
        y_pred = (y_proba >= best_row['thr']).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        # CV на train
        cv_outer = StratifiedKFold(5, shuffle=True, random_state=43)
        cv_recall = cross_val_score(best_model, X_train, y_train, cv=cv_outer, scoring='recall')
        cv_precision = cross_val_score(best_model, X_train, y_train, cv=cv_outer, scoring='precision')

        metrics = {
            'model_name': model_name,
            'precision': round(best_row['prec'], 4),
            'recall': round(best_row['rec'], 4),
            'f1': round(f1_score(y_test, y_pred), 4),
            'roc_auc': round(roc_auc_score(y_test, y_proba), 4),
            'pr_auc': round(average_precision_score(y_test, y_proba), 4),
            'threshold': round(best_row['thr'], 4),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
            'train_time_sec': round(search.cv_results_['mean_fit_time'].mean(), 2),
            'inference_time_ms': round(inf_time, 2),
            'best_params': search.best_params_,
            'cv_recall_mean': round(cv_recall.mean(), 4),
            'cv_recall_std': round(cv_recall.std(), 4),
            'cv_precision_mean': round(cv_precision.mean(), 4),
            'cv_precision_std': round(cv_precision.std(), 4)
        }

        return metrics, best_model

    # === Запуск экспериментов ===
    print("🚀 Запуск экспериментов...")
    rf_metrics, rf_model = optimize_and_evaluate(
        RandomForestClassifier(random_state=42),
        {'n_estimators': [100, 200], 'max_depth': [5, 7], 'class_weight': ['balanced']},
        X_train_tree, X_test_tree, y_train, y_test, "Random Forest"
    )

    lgb_metrics, lgb_model = optimize_and_evaluate(
        LGBMClassifier(random_state=42, verbose=-1),
        {'n_estimators': [200], 'max_depth': [5, 7], 'learning_rate': [0.05, 0.1], 'class_weight': ['balanced']},
        X_train_tree, X_test_tree, y_train, y_test, "LightGBM"
    )

    svm_metrics, svm_model = optimize_and_evaluate(
        CalibratedClassifierCV(SVC(class_weight='balanced', random_state=42), method='isotonic'),
        {'estimator__C': [1, 10], 'estimator__kernel': ['rbf']},
        X_train_svm, X_test_svm, y_train, y_test, "SVM"
    )

    # === Сохранение результатов ===
    results = [r for r in [rf_metrics, lgb_metrics, svm_metrics] if r is not None]
    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv(EXPERIMENTS_LOG_PATH, index=False)
        print(f"\n✅ Результаты сохранены: {EXPERIMENTS_LOG_PATH}")

        print("\n=== Сравнение моделей ===")
        cols = ['model_name', 'precision', 'recall', 'f1', 'pr_auc', 'inference_time_ms']
        print(results_df[cols].to_string(index=False))

        valid = results_df[results_df['recall'] >= 0.65]
        if not valid.empty:
            best = valid.loc[valid['recall'].idxmax()]
            print(f"\n🏆 Лучшая модель: {best['model_name']} (Recall={best['recall']:.3f})")
        else:
            print("\n⚠️ Ни одна модель не достигла Recall ≥ 0.65")
    else:
        print("Нет моделей, соответствующих Precision ≥ 0.70")

    # === Сохранение финальной модели (LightGBM) ===
    if lgb_metrics is not None and lgb_metrics['recall'] >= 0.65:
        best_lgb = lgb_model
        threshold = lgb_metrics['threshold']

        joblib.dump(best_lgb, FINAL_MODEL_PATH)
        joblib.dump({
            'threshold': threshold,
            'features': ALL_FEATURES,
            'categorical_cols': CATEGORICAL_COLS,
            'label_encoders': label_encoders,  # ← обязательно для 04 и API
            'model_name': 'LightGBM',
            'cv_recall_mean': lgb_metrics['cv_recall_mean'],
            'cv_recall_std': lgb_metrics['cv_recall_std'],
            'precision': lgb_metrics['precision'],
            'recall': lgb_metrics['recall'],
            'best_params': lgb_metrics['best_params']
        }, FINAL_MODEL_PATH.with_suffix('.metadata.joblib'))

        print(f"\n✅ Финальная модель сохранена: {FINAL_MODEL_PATH}")
    else:
        print("\n⚠️ LightGBM не прошёл порог — финальная модель не сохранена")

if __name__ == "__main__":
    main()
