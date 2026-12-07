import os

from sqlalchemy import create_engine


def get_engine():
    """Подключение к БД мониторинга из переменной окружения MONITORING_DB_URL."""
    return create_engine(os.environ["MONITORING_DB_URL"])
