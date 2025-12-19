# 04_final_model.py
"""
Финальная оценка модели: метрики, SHAP, выводы.
- Источник: features.customer_features
- Модель: src/models/final_model.joblib
"""

import sys
from pathlib import Path

# Определяем корень проекта
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, precision_score, recall_score, roc_auc_score,
    confusion_matrix, precision_recall_curve
)
from sklearn.model_selection import train_test_split
from src.utils.database import get_db_connection
import joblib
import shap

# === Пути ===
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FINAL_MODEL_PATH = PROJECT_ROOT / "src" / "models" / "final_model.joblib"
METADATA_PATH = FINAL_MODEL_PATH.with_suffix('.metadata.joblib')

def main():
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    # === Загрузка данных ===
    print("🔍 Загрузка данных из features.customer_features...")
    engine = get_db_connection()
    df = pd.read_sql('SELECT * FROM features.customer_features', con=engine)
    print(f"✅ Загружено {len(df)} строк.")

    # === Загрузка модели и метаданных ===
    if not FINAL_MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Финальная модель или метаданные отсутствуют. Запустите 03_model_experiments.py")

    model = joblib.load(FINAL_MODEL_PATH)
    metadata = joblib.load(METADATA_PATH)
    threshold = metadata["threshold"]
    feature_names = metadata["features"]
    label_encoders = metadata["label_encoders"]
    categorical_cols = metadata["categorical_cols"]

    print(f"✅ Модель загружена. Порог: {threshold}")

    # === Подготовка данных с кодировкой категориальных признаков ===
    X = df[feature_names].copy()
    y = df['Churn'].copy()

    # Применяем сохранённые LabelEncoder
    for col in categorical_cols:
        if col in X.columns:
            le = label_encoders[col]
            # Обработка новых категорий (если есть)
            X[col] = X[col].map(lambda x: x if x in le.classes_ else le.classes_[0])
            X[col] = le.transform(X[col])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # === Предсказание ===
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print("\n📊 Финальные метрики:")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"AUC: {auc:.3f}")
    print("\n", classification_report(y_test, y_pred))

    # === Confusion Matrix ===
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Stayed', 'Churned'],
                yticklabels=['Stayed', 'Churned'])
    plt.title("Confusion Matrix — Final Model")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig(DATA_PROCESSED_DIR / "final_model_confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()

    # === Precision-Recall Curve ===
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    plt.figure(figsize=(8, 5))
    plt.plot(rec, prec, color='purple', linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve — Final Model")
    plt.grid(True)
    plt.savefig(DATA_PROCESSED_DIR / "final_model_pr_curve.png", dpi=150, bbox_inches='tight')
    plt.close()

    # === SHAP Explanation (топ-10) ===
    print("🧠 Генерация SHAP-объяснений...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, max_display=10, show=False)
    plt.title("SHAP Feature Importance — Final Model")
    plt.tight_layout()
    plt.savefig(DATA_PROCESSED_DIR / "final_model_shap_summary.png", dpi=150, bbox_inches='tight')
    plt.close()

    # === Сохранение финального отчёта ===
    report = pd.DataFrame([{
        "model": "final_lightgbm",
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "auc": round(auc, 3),
        "threshold": threshold,
        "test_size": len(y_test),
        "as_of_date": pd.Timestamp.now().strftime("%d%m%Y")
    }])
    report.to_csv(DATA_PROCESSED_DIR / "final_model_report.csv", index=False)
    print("✅ Финальный отчёт сохранён: data/processed/final_model_report.csv")

    print("\n🎉 Оценка завершена. Все артефакты в data/processed/")

if __name__ == "__main__":
    main()
