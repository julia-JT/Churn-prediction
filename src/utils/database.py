"""
Утилиты для подключения к PostgreSQL.
Используется в etl_pipeline.py, ноутбуках и других компонентах.
"""

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
import os
from pathlib import Path


def get_database_url() -> str:
    """
    Возвращает строку подключения к БД.
    Поддерживает как локальный запуск, так и переменные окружения (для Docker).
    """
    # Попытка загрузить из .env (опционально)
    env_path = Path("../.env")
    if env_path.exists():
        from dotenv import load_dotenv
        load_dotenv(env_path)

    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    db_name = os.getenv("DB_NAME", "ecommerce")
    user = os.getenv("DB_USER", "user")
    password = os.getenv("DB_PASS", "pass")

    return f"postgresql://{user}:{password}@{host}:{port}/{db_name}"


def get_engine() -> Engine:
    """
    Создаёт и возвращает SQLAlchemy engine для работы с PostgreSQL.
    """
    return create_engine(get_database_url(), echo=False)


# Экспорт для удобства импорта
engine = get_engine()

# Для обратной совместимости
def get_db_connection():
    """
    Совместимость с существующим кодом.
    Возвращает SQLAlchemy engine.
    """
    return get_engine()
