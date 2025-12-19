# src/etl_pipeline.py
"""
ETL-пайплайн:
- raw: raw.customers_DDMMYYYY
- cleaned: cleaned.customers_DDMMYYYY
- features: features.customer_features (с as_of_date = DDMMYYYY)
"""

import sys
from pathlib import Path
import pandas as pd
from datetime import datetime

# Добавляем корень проекта в PYTHONPATH
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.database import get_db_connection

# === Пути и константы ===
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_LOG_FILE = RAW_DIR / "raw_log.csv"
DQ_REPORT_FILE = RAW_DIR / "data_quality_report.csv"

NUMERIC_COLS = [
    'Tenure', 'WarehouseToHome', 'HourSpendOnApp', 'SatisfactionScore',
    'NumberOfAddress', 'OrderAmountHikeFromlastYear', 'CouponUsed',
    'OrderCount', 'DaySinceLastOrder', 'CashbackAmount',
    'CityTier', 'NumberOfDeviceRegistered'
]
BINARY_COLS = ['Complain']

def get_latest_raw_file():
    xlsx_files = list(RAW_DIR.glob("E Commerce Dataset_*.xlsx"))
    if not xlsx_files:
        raise FileNotFoundError("No XLSX files found in data/raw/")

    def extract_date(f):
        name = f.stem
        date_str = name.split("_")[-1]
        return datetime.strptime(date_str, "%d%m%Y")

    return max(xlsx_files, key=extract_date)

def load_raw_log():
    if RAW_LOG_FILE.exists():
        return pd.read_csv(RAW_LOG_FILE)
    return pd.DataFrame(columns=["filename", "loaded_at"])

def save_raw_log(log_df):
    log_df.to_csv(RAW_LOG_FILE, index=False)

def analyze_data_quality(df: pd.DataFrame, as_of_date: str, output_file: Path):
    """Генерирует отчёт о качестве данных."""
    completeness = 1 - df.isnull().sum() / len(df)

    validity_rules = {
        'Tenure': lambda x: (x >= 0) & (x <= 100),
        'WarehouseToHome': lambda x: (x >= 0) & (x <= 100),
        'HourSpendOnApp': lambda x: (x >= 0) & (x <= 24),
        'SatisfactionScore': lambda x: (x >= 1) & (x <= 5),
        'NumberOfAddress': lambda x: (x >= 1) & (x <= 20),
        'OrderAmountHikeFromlastYear': lambda x: (x >= -100) & (x <= 1000),
        'CouponUsed': lambda x: (x >= 0) & (x <= 100),
        'OrderCount': lambda x: (x >= 0) & (x <= 1000),
        'DaySinceLastOrder': lambda x: (x >= 0) & (x <= 3650),
        'CashbackAmount': lambda x: (x >= 0) & (x <= 100000),
        'CityTier': lambda x: (x >= 1) & (x <= 3),
        'NumberOfDeviceRegistered': lambda x: (x >= 1) & (x <= 10),
        'Complain': lambda x: x.isin([0, 1]),
        'Churn': lambda x: x.isin([0, 1]),
        'CustomerID': lambda x: x.notna()
    }
    validity = {}
    for col in df.columns:
        if col in validity_rules:
            valid_ratio = validity_rules[col](df[col]).mean()
            validity[col] = round(valid_ratio, 4)
        else:
            validity[col] = None

    uniqueness = {}
    if "CustomerID" in df.columns:
        uniqueness["CustomerID"] = round(df["CustomerID"].nunique() / len(df), 4)

    report_rows = []
    for col in df.columns:
        row = {
            "as_of_date": as_of_date,
            "feature": col,
            "completeness": completeness.get(col, None),
            "validity": validity.get(col, None),
            "uniqueness": uniqueness.get(col, None)
        }
        report_rows.append(row)

    new_report_df = pd.DataFrame(report_rows)

    if output_file.exists():
        existing_df = pd.read_csv(output_file)
        full_df = pd.concat([existing_df, new_report_df], ignore_index=True)
    else:
        full_df = new_report_df

    full_df = full_df[["as_of_date", "feature", "completeness", "validity", "uniqueness"]]
    full_df.to_csv(output_file, index=False)
    print(f"✅ Отчёт сохранён: {output_file}")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    initial_rows = len(df)
    df.drop_duplicates(inplace=True)
    print(f"🗑️ Удалено дубликатов: {initial_rows - len(df)}")

    key_cols = ['CustomerID', 'Churn'] + NUMERIC_COLS + BINARY_COLS
    missing = set(key_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Отсутствуют колонки в данных: {missing}")

    df.dropna(subset=key_cols, inplace=True)

    for col in key_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df.dropna(subset=key_cols, inplace=True)

    df['CustomerID'] = df['CustomerID'].astype(str)
    print(f"🧹 После очистки: {len(df)} строк")
    return df

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['is_long_inactive'] = (df['DaySinceLastOrder'] > 30).astype(int)
    df['high_spenders'] = (df['OrderAmountHikeFromlastYear'] > 20).astype(int)
    df['frequent_coupon'] = (df['CouponUsed'] > 2).astype(int)
    df['cashback_per_order'] = df['CashbackAmount'] / df['OrderCount'].clip(lower=1)
    df['orders_per_tenure'] = df['OrderCount'] / df['Tenure'].clip(lower=1)
    return df

def main():
    # 1. Выбор файла
    latest_file = get_latest_raw_file()
    filename = latest_file.name
    as_of_date = filename.split("_")[-1].replace(".xlsx", "")  # DDMMYYYY

    print(f"📄 Обрабатываю файл: {filename}")
    log_df = load_raw_log()
    if filename in log_df["filename"].values:
        print("⚠️ Файл уже загружен. Пропускаем.")
        return

    # 2. Загрузка
    df_raw = pd.read_excel(latest_file, sheet_name="E Comm")
    df_raw.columns = df_raw.columns.str.strip()

    required_cols = ['CustomerID', 'Churn'] + NUMERIC_COLS + BINARY_COLS
    missing = set(required_cols) - set(df_raw.columns)
    if missing:
        raise ValueError(f"❌ Отсутствуют колонки: {missing}")

    engine = get_db_connection()

    # === 3. Сохранение в raw с именем customers_DDMMYYYY ===
    raw_table_name = f"customers_{as_of_date}"
    df_raw.to_sql(raw_table_name, con=engine, schema="raw", if_exists="replace", index=False)
    print(f"✅ Данные сохранены в raw.{raw_table_name}")

    # 4. Анализ качества
    analyze_data_quality(df_raw, as_of_date=as_of_date, output_file=DQ_REPORT_FILE)

    # 5. Очистка
    df_cleaned = clean_data(df_raw)

    PROCESSED_DIR.mkdir(exist_ok=True)
    cleaned_path = PROCESSED_DIR / f"ecommerce_cleaned_{as_of_date}.csv"
    df_cleaned.to_csv(cleaned_path, index=False)
    print(f"✅ Резервная копия: {cleaned_path}")

    # === 6. Сохранение в cleaned с именем customers_DDMMYYYY ===
    cleaned_table_name = f"customers_{as_of_date}"
    df_cleaned.to_sql(cleaned_table_name, con=engine, schema="cleaned", if_exists="replace", index=False)
    print(f"✅ Данные сохранены в cleaned.{cleaned_table_name}")

    # 7. Feature Engineering
    df_features = add_engineered_features(df_cleaned)
    df_features["as_of_date"] = as_of_date  # TEXT в формате DDMMYYYY

    # === 8. Полная перезапись features.customer_features ===
    df_features.to_sql(
        name="customer_features",
        con=engine,
        schema="features",
        if_exists="replace",
        index=False
    )
    print("✅ Данные сохранены в features.customer_features")

    # 9. Лог
    new_log = pd.DataFrame([{"filename": filename, "loaded_at": datetime.now().isoformat()}])
    log_df = pd.concat([log_df, new_log], ignore_index=True)
    save_raw_log(log_df)
    print("✅ Лог загрузок обновлён")

if __name__ == "__main__":
    main()
