# 02_baseline_model.py
"""
Baseline-модель: Logistic Regression.
- Источник: features.customer_features (PostgreSQL)
- Сохранение: src/models/baseline_*
"""

import sys
from pathlib import Path

# Определяем корень проекта и добавляем в PYTHONPATH
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, precision_score, recall_score, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from src.utils.database import get_db_connection
import joblib

# === Пути ===
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
BASELINE_LOG_PATH = PROJECT_ROOT / "src" / "models" / "baseline_log.csv"
BASELINE_MODEL_PATH = PROJECT_ROOT / "src" / "models" / "baseline_logreg.joblib"

# === Признаки (точно как в features.customer_features) ===
FEATURES = [
    'Tenure', 'DaySinceLastOrder', 'OrderCount', 'SatisfactionScore',
    'Complain', 'CouponUsed', 'CashbackAmount', 'CityTier',
    'NumberOfDeviceRegistered', 'NumberOfAddress',
    'is_long_inactive', 'high_spenders', 'frequent_coupon',
    'cashback_per_order', 'orders_per_tenure'
]

def main():
    # Создаём директории
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "src" / "models").mkdir(parents=True, exist_ok=True)
    
    print("🔍 Загрузка данных из features.customer_features...")
    engine = get_db_connection()
    df = pd.read_sql('SELECT * FROM features.customer_features', con=engine)
    print(f"✅ Загружено {len(df)} строк.")

    # Подготовка данных
    X = df[FEATURES]
    y = df['Churn']  # CamelCase, как в PostgreSQL

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Масштабирование
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Обучение baseline
    print("🛠️ Обучение Logistic Regression (baseline)...")
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Предсказание
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    print("\n📊 Метрики baseline:")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print("\n", classification_report(y_test, y_pred))

    # === Сохранение baseline_log.csv ===
    from datetime import datetime
    as_of_date = datetime.now().strftime("%d%m%Y")

    new_log = pd.DataFrame([{
        "model": "baseline_logistic_regression",
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "threshold": 0.5,
        "as_of_date": as_of_date
    }])

    if BASELINE_LOG_PATH.exists():
        existing_log = pd.read_csv(BASELINE_LOG_PATH)
        full_log = pd.concat([existing_log, new_log], ignore_index=True)
        full_log.to_csv(BASELINE_LOG_PATH, index=False)
    else:
        new_log.to_csv(BASELINE_LOG_PATH, index=False)

    print(f"✅ Запись добавлена в: {BASELINE_LOG_PATH}")

    # === Сохранение модели ===
    joblib.dump(model, BASELINE_MODEL_PATH)
    print(f"✅ Модель сохранена: {BASELINE_MODEL_PATH}")

    # === Графики в data/processed/ ===
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Stayed', 'Churned'],
                yticklabels=['Stayed', 'Churned'])
    plt.title("Confusion Matrix — Baseline (Logistic Regression)")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig(DATA_PROCESSED_DIR / "baseline_confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()

    # Распределение вероятностей
    plt.figure(figsize=(8, 5))
    plt.hist(y_proba[y_test == 0], bins=30, alpha=0.7, label="Stayed", color='green')
    plt.hist(y_proba[y_test == 1], bins=30, alpha=0.7, label="Churned", color='red')
    plt.axvline(0.5, color='black', linestyle='--', label="Threshold = 0.5")
    plt.xlabel("Predicted Probability of Churn")
    plt.ylabel("Frequency")
    plt.legend()
    plt.title("Baseline: Predicted Probability Distribution")
    plt.savefig(DATA_PROCESSED_DIR / "baseline_probability_dist.png", dpi=150, bbox_inches='tight')
    plt.close()

    print("✅ Графики сохранены в data/processed/")
    print("\n🎉 Baseline завершён.")

if __name__ == "__main__":
    main()
