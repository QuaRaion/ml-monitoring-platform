"""Шаги расчёта, которые вызывает DAG: витрина → проверка → метрики → статус."""
from datetime import datetime

import pandas as pd
from sqlalchemy import inspect, text

from monitoring import compute, status
from monitoring.config import MODELS_DIR, load_config
from monitoring.db import get_engine

REQUIRED_COLUMNS = ["id", "event_time", "client_id", "product_type", "sample_part", "score", "decision", "target"]
RESULT_TABLES = ["metrics", "bins", "status", "runs"]


def etl_query(config: dict) -> str:
    sql = (MODELS_DIR / config["name"] / "etl.sql").read_text(encoding="utf-8")
    return sql.replace("{source}", config["source"]).strip().rstrip(";")


def build_mart(model: str, report_date: str) -> None:
    config = load_config(model)
    with get_engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(1)"))
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS marts"))
        conn.execute(text(f"DROP TABLE IF EXISTS marts.{model}"))
        conn.execute(text(f"CREATE TABLE marts.{model} AS\n{etl_query(config)}"), {"report_date": report_date})


def read_mart(model: str) -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(text(f"SELECT * FROM marts.{model} ORDER BY id"), conn)


def data_problems(data: pd.DataFrame, config: dict) -> list[str]:
    """Проверки, без которых поломка ETL выглядела бы как дрифт."""
    if data.empty:
        return ["витрина пустая"]
    features = [f["name"] for f in config["features"]]
    missing = [c for c in REQUIRED_COLUMNS + features if c not in data.columns]
    if missing:
        return [f"нет колонок: {', '.join(missing)}"]
    problems = []
    for column in ["id", "event_time", "product_type", "sample_part", "score", "decision"]:
        if data[column].isna().any():
            problems.append(f"пустые значения в {column}")
    if data.id.duplicated().any():
        problems.append("повторяющиеся id")
    if not data.score.dropna().between(0, 1).all():
        problems.append("score вне диапазона 0..1")
    for column, allowed in [("sample_part", {"train", "val", "test", "prod"}),
                            ("decision", set(compute.DECISIONS)), ("target", {0, 1})]:
        unknown = set(data[column].dropna().unique()) - allowed
        if unknown:
            problems.append(f"неизвестные значения в {column}: {sorted(map(str, unknown))}")
    no_cutoff = set(data.product_type.dropna()) - set(config["cutoffs"])
    if no_cutoff:
        problems.append(f"нет cut-off для продуктов: {sorted(no_cutoff)}")
    no_train = set(data.product_type.dropna()) - set(data[data.sample_part == "train"].product_type)
    if no_train:
        problems.append(f"нет строк train для продуктов: {sorted(no_train)}")
    for name in features:
        if data[name].isna().all():
            problems.append(f"признак {name} полностью пустой")
    return problems


def check_quality(model: str) -> None:
    problems = data_problems(read_mart(model), load_config(model))
    if problems:
        raise ValueError("Проверка витрины не пройдена: " + "; ".join(problems))


def save(model: str, tables: dict) -> None:
    """Заменяет результаты модели одной транзакцией, поэтому повторный запуск не даёт дублей."""
    with get_engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(1)"))
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS results"))
        existing = set(inspect(conn).get_table_names(schema="results"))
        for name, frame in tables.items():
            if name in existing:
                conn.execute(text(f"DELETE FROM results.{name} WHERE model = :model"), {"model": model})
            frame.assign(model=model).to_sql(name, conn, schema="results", if_exists="append",
                                             index=False, chunksize=2000, method="multi")


def compute_metrics(model: str, report_date: str) -> None:
    config = load_config(model)
    metrics, bins = compute.compute(read_mart(model), config, report_date)
    statuses = status.evaluate(metrics, config)
    runs = pd.DataFrame([{"report_date": pd.Timestamp(report_date), "calculated_at": datetime.utcnow()}])
    save(model, {"metrics": metrics, "bins": bins, "status": statuses, "runs": runs})


def evaluate_status(model: str) -> None:
    """Падает при критическом статусе, чтобы задача в Airflow стала красной."""
    with get_engine().connect() as conn:
        statuses = pd.read_sql(text("SELECT * FROM results.status WHERE model = :m"), conn, params={"m": model})
    bad = statuses[statuses.status != "ok"].sort_values(["status", "product", "check"])
    for r in bad.itertuples():
        print(f"{r.status.upper():8} {r.product}: {r.check} {r.feature} = {r.value:.3f}")
    critical = int((statuses.status == "critical").sum())
    if critical:
        raise ValueError(f"Критичных отклонений: {critical}. Расчёт выполнен, подробности выше и в интерфейсе.")
