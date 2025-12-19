"""
Скрипт для переобучения финальной модели (LightGBM) в production.
Использует данные из data/processed/ и сохраняет модель в src/models/.

ПРЕДНАЗНАЧЕН ДЛЯ:
- Автоматического retraining по расписанию (cron/Airflow),
- Future production pipeline (в текущей итерации обучение выполняется в ноутбуках).

⚠️ В текущем MVP обучение и подбор гиперпараметров — в notebooks/03_model_experiments.ipynb.
Этот скрипт воспроизводит финальную конфигурацию модели без оптимизации.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from lightgbm import LGBMClassifier
import joblib


def load_latest_processed_data():
    """Загружает самый свежий файл из data/processed/."""
    PROCESSED_DIR = Path("../../data/processed")
    files = list(PROCESSED_DIR.glob("ecommerce_cleaned_*.csv"))
    if not files:
        raise FileNotFoundError("Нет файлов в data/processed/")

    # Сортируем по дате в имени (DDMMYYYY)
    def extract_date(f):
        import re
        match = re.search(r'(\d{8})\.csv$', f.name)
        return match.group(1) if match else "00000000"
    
    latest_file = max(files, key=extract_date)
    df = pd.read_csv(latest_file)
    return df, latest_file.name


def prepare_features(df):
    """Готовит признаки в том же формате, что и в ноутбуках."""
    # Все колонки, кроме CustomerID и Churn
    feature_cols = [col for col in df.columns if col not in ['CustomerID', 'Churn']]
    X = df[feature_cols].copy()
    y = df['Churn'].copy()
    
    # Категориальные признаки: применяем LabelEncoder (как в 03_model_experiments.ipynb)
    CATEGORICAL_COLS = [
        'PreferredLoginAssistant', 'CityTier', 'PreferredPaymentMode',
        'Gender', 'NumberOfDeviceRegistered', 'PreferedOrderCat',
        'MaritalStatus'
    ]
    
    from sklearn.preprocessing import LabelEncoder
    for col in CATEGORICAL_COLS:
        if col in X.columns:
            le = LabelEncoder()
            # Заполняем пропуски и преобразуем в строки
            X[col] = X[col].fillna("Unknown").astype(str)
            X[col] = le.fit_transform(X[col])
    
    return X, y


def train_and_save_model():
    """Обучает и сохраняет финальную модель."""
    print("🔄 Загрузка данных...")
    df, filename = load_latest_processed_data()
    print(f"Загружен файл: {filename}")

    print("🔄 Подготовка признаков...")
    X, y = prepare_features(df)

    print("🔄 Обучение финальной модели (LightGBM)...")
    # Используем ТЕ ЖЕ гиперпараметры, что и в 03_model_experiments.ipynb
    model = LGBMClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        class_weight='balanced',
        random_state=42,
        verbose=-1
    )
    model.fit(X, y)

    # Сохранение модели
    MODEL_PATH = Path(__file__).parent / "final_model_retrained.joblib"
    joblib.dump(model, MODEL_PATH)
    print(f"✅ Модель сохранена: {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    try:
        train_and_save_model()
    except Exception as e:
        print(f"❌ Ошибка при обучении модели: {e}")
        raise
