# 01_data_preparation.py
"""
EDA для последней очищенной таблицы в PostgreSQL.
- Источник: cleaned.customers_DDMMYYYY (последняя по дате)
- Все пути вычисляются относительно корня проекта
- Сохранение: data/processed/
"""

import sys
from pathlib import Path
from sqlalchemy import text

# Добавляем корень проекта в PYTHONPATH
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.utils.database import get_db_connection

# === Пути ===
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LOG_PATH = PROCESSED_DIR / "processed_log.csv"

# === Определение признаков (точно как в cleaned.customers_DDMMYYYY) ===
NUMERIC_COLS = [
    'Tenure', 'WarehouseToHome', 'HourSpendOnApp', 'SatisfactionScore',
    'NumberOfAddress', 'OrderAmountHikeFromlastYear', 'CouponUsed',
    'OrderCount', 'DaySinceLastOrder', 'CashbackAmount',
    'CityTier', 'NumberOfDeviceRegistered'
]

CATEGORICAL_COLS = [
    'PreferredLoginDevice', 'PreferredPaymentMode',
    'Gender', 'PreferedOrderCat', 'MaritalStatus'
]

BINARY_COLS = ['Complain']
ALL_FEATURES = NUMERIC_COLS + CATEGORICAL_COLS + BINARY_COLS

def get_latest_cleaned_table_name(engine) -> str:
    """
    Возвращает имя последней таблицы в cleaned.customers_DDMMYYYY
    """
    query = text("""
        SELECT tablename
        FROM pg_tables
        WHERE schemaname = 'cleaned'
          AND tablename LIKE 'customers_%'
        ORDER BY tablename DESC
        LIMIT 1;
    """)
    with engine.connect() as connection:
        result = pd.read_sql(query, con=connection)
    
    if result.empty:
        raise ValueError("Нет таблиц в схеме 'cleaned', соответствующих шаблону customers_DDMMYYYY")
    return result.iloc[0, 0]


def main():
    # Создаём директорию, если не существует
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("🔍 Поиск последней таблицы в cleaned...")
    engine = get_db_connection()
    latest_table = get_latest_cleaned_table_name(engine)
    print(f"✅ Найдена таблица: {latest_table}")

    # Извлекаем as_of_date из имени: customers_14122025 → 14122025
    as_of_date = latest_table.replace("customers_", "")

    # Загружаем данные
    df = pd.read_sql(f'SELECT * FROM cleaned."{latest_table}"', con=engine)
    print(f"✅ Загружено {len(df)} строк.")

    # === 1. Распределение целевой переменной ===
    plt.figure(figsize=(6, 4))
    sns.countplot(x=df['Churn'].astype(float))
    plt.title("Распределение целевой переменной (Churn)")
    plt.savefig(PROCESSED_DIR / "churn_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()

    # === 2. Числовые признаки vs Churn ===
    numeric_for_plot = [col for col in NUMERIC_COLS if col in df.columns]
    n = len(numeric_for_plot)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = axes.flatten() if n > 1 else [axes]

    for i, col in enumerate(numeric_for_plot):
        if i < len(axes):
            df_clean = df.dropna(subset=[col, 'Churn'])
            sns.boxplot(data=df_clean, x=df_clean['Churn'].astype(int), y=col, ax=axes[i])
            axes[i].set_title(f"{col} vs Churn")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(PROCESSED_DIR / "numeric_vs_churn.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Числовые признаки сохранены")

    # === 3. Категориальные признаки vs Churn ===
    cat_for_plot = [col for col in CATEGORICAL_COLS if col in df.columns][:8]
    n_cat = len(cat_for_plot)
    cols = 4
    rows = (n_cat + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = axes.flatten() if n_cat > 1 else [axes]

    cat_churn_diff = {}
    for i, col in enumerate(cat_for_plot):
        if i < len(axes):
            df_clean = df.dropna(subset=[col, 'Churn'])
            if len(df_clean) == 0:
                cat_churn_diff[col] = 0.0
                continue
            churn_rate = df_clean.groupby(col)['Churn'].mean().sort_values(ascending=False)
            churn_rate.plot(kind='bar', ax=axes[i], color='salmon')
            axes[i].set_title(f"{col} — Churn Rate")
            if len(churn_rate) > 1:
                cat_churn_diff[col] = float(churn_rate.max() - churn_rate.min())
            else:
                cat_churn_diff[col] = 0.0

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(PROCESSED_DIR / "categorical_vs_churn.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Категориальные признаки сохранены")

    # === 4. Тепловая карта корреляции ===
    corr_features = NUMERIC_COLS + BINARY_COLS
    corr_data = df[corr_features + ['Churn']].corr()[['Churn']].T
    plt.figure(figsize=(10, 2))
    sns.heatmap(corr_data, annot=True, cmap='coolwarm', center=0, fmt=".2f", cbar=True)
    plt.title("Корреляция признаков с Churn")
    plt.savefig(PROCESSED_DIR / "correlation_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Тепловая карта сохранена")

    # === 5. Единый лог качества (processed_log.csv) ===
    log_data = []
    feature_cols = [col for col in df.columns if col not in ['CustomerID', 'Churn']]

    for col in feature_cols:
        missing_pct = df[col].isnull().sum() / len(df) * 100
        null_after = df[col].isnull().sum()

        outlier_ratio = 0.0
        corr_with_churn = np.nan
        ratio_not_0 = np.nan

        if col in NUMERIC_COLS:
            clean_series = df[col].dropna()
            if len(clean_series) > 0:
                Q1, Q3 = clean_series.quantile([0.25, 0.75])
                IQR = Q3 - Q1
                lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
                outlier_ratio = ((clean_series < lower) | (clean_series > upper)).mean()
                corr_with_churn = df[col].corr(df['Churn'])
                ratio_not_0 = (df[col] > 0).sum() / len(df)

        elif col in BINARY_COLS:
            corr_with_churn = df[col].corr(df['Churn'])

        else:  # категориальные
            corr_with_churn = cat_churn_diff.get(col, np.nan)

        log_data.append({
            'column': col,
            'missing_%': round(missing_pct, 2),
            'outlier_summary': round(outlier_ratio, 4),
            'corr': round(corr_with_churn, 4) if not np.isnan(corr_with_churn) else np.nan,
            'ratio_not_0': round(ratio_not_0, 4) if not np.isnan(ratio_not_0) else np.nan,
            'last_Null Count': int(null_after),
            'as_of_date': as_of_date  # ← Дата из имени таблицы!
        })

    # === Сохранение лога ===
    log_df = pd.DataFrame(log_data)
    if LOG_PATH.exists():
        existing = pd.read_csv(LOG_PATH)
        if as_of_date not in existing['as_of_date'].astype(str).values:
            full_log = pd.concat([existing, log_df], ignore_index=True)
            full_log.to_csv(LOG_PATH, index=False)
            print("✅ Добавлены данные в processed_log.csv")
        else:
            print("ℹ️ Срез за эту дату уже существует")
    else:
        log_df.to_csv(LOG_PATH, index=False)
        print("✅ Создан файл processed_log.csv")

    print(f"\n🎉 EDA завершён для таблицы {latest_table}. Все артефакты сохранены в data/processed/")

if __name__ == "__main__":
    main()
