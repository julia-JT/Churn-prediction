"""
Модуль для загрузки модели и выполнения предсказаний с интерпретацией (SHAP).
Используется в FastAPI endpoint'е /predict.
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import shap

# === Пути ===
MODEL_DIR = Path("/app/models")  # ← путь в контейнере
MODEL_PATH = MODEL_DIR / "final_model.joblib"
METADATA_PATH = MODEL_DIR / "final_model.metadata.joblib"

# === Глобальные переменные (загружаются один раз при старте API) ===
_model = None
_threshold = None
_explainer = None
_feature_names = None


def load_model():
    """Загружает модель, порог и инициализирует SHAP-эксплейнер."""
    global _model, _threshold, _explainer, _feature_names

    if _model is not None:
        return  # Уже загружена

    # Загрузка модели
    _model = joblib.load(MODEL_PATH)

    # Загрузка метаданных (порог)
    metadata = joblib.load(METADATA_PATH)
    _threshold = metadata['threshold']

    # Определяем имена признаков (важно для SHAP)
    # LightGBM хранит их в атрибуте feature_name_
    if hasattr(_model, 'feature_name_'):
        _feature_names = _model.feature_name_
    else:
        # Для других моделей — заглушка (можно расширить)
        _feature_names = [f"feature_{i}" for i in range(_model.n_features_in_)]

    # Инициализация SHAP TreeExplainer
    _explainer = shap.TreeExplainer(_model)

    print(f"✅ Модель загружена. Порог = {_threshold:.4f}")


def predict_churn(input_data: pd.DataFrame):
    """
    Выполняет предсказание оттока и возвращает вероятность, бинарный результат и SHAP-объяснение.
    
    Args:
        input_data: DataFrame с признаками (1 строка)
    
    Returns:
        dict: {
            "churn_probability": float,
            "is_churn": bool,
            "explanation": dict  # топ-3 признака по влиянию
        }
    """
    global _model, _threshold, _explainer, _feature_names

    if _model is None:
        load_model()

    # Предсказание вероятности
    proba = _model.predict_proba(input_data)[0][1]
    is_churn = bool(proba >= _threshold)

    # SHAP-объяснение
    shap_values = _explainer(input_data)
    # Берём вклады для класса 1 (отток)
    shap_impact = shap_values.values[0][:, 1] if len(shap_values.values.shape) == 3 else shap_values.values[0]
    
    # Создаём mapping: признак → вклад
    feature_impact = dict(zip(_feature_names, shap_impact))
    
    # Сортируем по абсолютному значению и берём топ-3
    top_features = sorted(feature_impact.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
    explanation = {feat: round(float(impact), 4) for feat, impact in top_features}

    return {
        "churn_probability": float(proba),
        "is_churn": is_churn,
        "explanation": explanation
    }
