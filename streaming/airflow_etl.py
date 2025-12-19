# streaming/airflow_etl.py
# streaming/airflow_etl.py
"""
Заполняет feature_store.customer_features на основе последней cleaned-таблицы.
Запускается по расписанию (Airflow) для поддержки актуальных признаков в production.
"""

import sys
from pathlib import Path
import pandas as pd
from datetime import datetime

# Добавляем корень проекта в PYTHONPATH
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.database import get_db_connection

def get_latest_cleaned_table(engine) -> str:
    """Возвращает имя последней таблицы в схеме cleaned: cleaned.customers_YYYYMMDD"""
    query = """
    SELECT tablename
    FROM pg_tables
    WHERE schemaname = 'cleaned'
      AND tablename LIKE 'customers_%'
    ORDER BY tablename DESC
    LIMIT 1;
    """
    result = pd.read_sql(query, con=engine)
    if result.empty:
        raise ValueError("No cleaned tables found in schema 'cleaned'")
    return f"cleaned.{result.iloc[0, 0]}"

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Та же логика, что и в etl_pipeline.py"""
    df = df.copy()
    df['is_long_inactive'] = (df['DaySinceLastOrder'] > 30).astype(int)
    df['high_spenders'] = (df['OrderAmountHikeFromlastYear'] > 20).astype(int)
    df['frequent_coupon'] = (df['CouponUsed'] > 2).astype(int)
    df['cashback_per_order'] = df['CashbackAmount'] / df['OrderCount'].clip(lower=1)
    df['orders_per_tenure'] = df['OrderCount'] / df['Tenure'].clip(lower=1)
    return df

def main():
    engine = get_db_connection()

    # 1. Найти последнюю cleaned-таблицу
    cleaned_table = get_latest_cleaned_table(engine)
    print(f"🔍 Использую таблицу: {cleaned_table}")

    # 2. Загрузить данные
    df = pd.read_sql(f"SELECT * FROM {cleaned_table}", con=engine)
    print(f"✅ Загружено {len(df)} строк")

    # 3. Извлечь дату из имени таблицы: customers_20251219 → 2025-12-19
    table_name = cleaned_table.split(".")[-1]
    date_str = table_name.replace("customers_", "")  # "20251219"
    as_of_date = datetime.strptime(date_str, "%Y%m%d").date()

    # 4. Добавить engineered-признаки
    df = add_engineered_features(df)

    # 5. Добавить as_of_date
    df["as_of_date"] = as_of_date

    # 6. Сохранить в feature_store.customer_features
    # Вариант A: полная перезапись (если нужна только актуальная версия)
    df.to_sql(
        name="customer_features",
        schema="feature_store",
        con=engine,
        if_exists="replace",  # ← заменить всю таблицу
        index=False
    )
    print("✅ feature_store.customer_features обновлён (replace)")

    # Вариант B: append (если нужно хранить историю)
    # df.to_sql(..., if_exists="append", ...)

if __name__ == "__main__":
    main()
