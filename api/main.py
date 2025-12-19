"""
FastAPI сервис для прогнозирования оттока клиентов.
Принимает ТОЛЬКО базовые признаки.
Engineered-признаки и кодировка категорий — внутри API.
"""

import os
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
import shap
from pydantic import ValidationError

from api.models import CustomerFeatures, ChurnPrediction
import sys
# Добавляем корень проекта в PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent.parent))

# === Пути ===
MODEL_DIR = Path(__file__).parent.parent.resolve() / "src" / "models"
MODEL_PATH = MODEL_DIR / "final_model.joblib"
METADATA_PATH = MODEL_DIR / "final_model.metadata.joblib"

# === Загрузка модели и метаданных ===
if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    raise RuntimeError(
        f"Модель или метаданные отсутствуют: {MODEL_PATH}, {METADATA_PATH}. "
        "Убедитесь, что 03_model_experiments.py завершился успешно."
    )

model = joblib.load(MODEL_PATH)
metadata = joblib.load(METADATA_PATH)
threshold = metadata["threshold"]
feature_names = metadata["features"]  # порядок признаков при обучении
categorical_cols = metadata["categorical_cols"]
label_encoders = metadata.get("label_encoders", {})

# === Инициализация SHAP ===
explainer = shap.TreeExplainer(model)

# === Вспомогательные функции ===
def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет engineered-признаки."""
    df = df.copy()
    df["is_long_inactive"] = (df["DaySinceLastOrder"] > 30).astype(int)
    df["high_spenders"] = (df["OrderAmountHikeFromlastYear"] > 20).astype(int)
    df["frequent_coupon"] = (df["CouponUsed"] > 2).astype(int)
    df["cashback_per_order"] = df["CashbackAmount"] / df["OrderCount"].clip(lower=1)
    df["orders_per_tenure"] = df["OrderCount"] / df["Tenure"].clip(lower=1)
    return df

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Кодирует категориальные признаки тем же LabelEncoder, что и при обучении."""
    df = df.copy()
    for col in categorical_cols:
        if col in df.columns:
            le = label_encoders.get(col)
            if le is not None:
                # Обработка новых категорий (не было при обучении)
                df[col] = df[col].map(lambda x: x if x in le.classes_ else le.classes_[0])
                df[col] = le.transform(df[col])
            else:
                raise ValueError(f"LabelEncoder для {col} не найден в метаданных")
    return df

# === FastAPI app ===
app = FastAPI(
    title="Churn Prediction API",
    description="Прогнозирование оттока клиентов для E-commerce",
    version="1.0.0"
)

@app.post("/predict", response_model=ChurnPrediction)
async def predict_churn(features: CustomerFeatures):
    """Предсказывает вероятность оттока и возвращает SHAP-объяснение."""
    try:
        # 1. Преобразуем в DataFrame
        df = pd.DataFrame([features.dict()])

        # 2. Добавляем engineered-признаки
        df = add_engineered_features(df)

        # 3. Кодируем категориальные признаки
        df = encode_categoricals(df)

        # 4. Выбираем признаки в правильном порядке
        X = df[feature_names]

        # 5. Предсказание
        prob = model.predict_proba(X)[0][1]
        is_churn = prob >= threshold

        # 6. SHAP-объяснение (топ-5)
        shap_values = explainer.shap_values(X)
        shap_importance = dict(zip(feature_names, shap_values[0]))
        top_shap = dict(sorted(shap_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:5])

        return ChurnPrediction(
            churn_probability=round(float(prob), 4),
            is_churn=bool(is_churn),
            explanation=top_shap
        )

    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка модели: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "ok", "model_loaded": True}
