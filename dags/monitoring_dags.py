"""Один шаблон DAG на все модели: models/<имя>/config.yaml → DAG monitoring_<имя>."""
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

from monitoring import pipeline
from monitoring.config import list_models, load_config


def build_dag(config: dict) -> DAG:
    model = config["name"]
    with DAG(
        dag_id=f"monitoring_{model}",
        description=config["title"],
        schedule=config["schedule"],
        start_date=datetime(2026, 12, 1),
        catchup=False,        # один запуск уже пересчитывает всю историю по месяцам
        max_active_runs=1,    # витрина модели общая для запусков
        tags=["monitoring"],
    ) as dag:
        def task(function, **kwargs):
            return PythonOperator(task_id=function.__name__, python_callable=function,
                                  op_kwargs={"model": model, **kwargs})

        (task(pipeline.build_mart, report_date="{{ ds }}")
         >> task(pipeline.check_quality)
         >> task(pipeline.compute_metrics, report_date="{{ ds }}")
         >> task(pipeline.evaluate_status))
    return dag


# Ошибка в конфиге одной модели не должна убирать DAG'и остальных
errors = []
for name in list_models():
    try:
        globals()[f"monitoring_{name}"] = build_dag(load_config(name))
    except Exception as error:
        errors.append(f"{name}: {error}")

if errors:
    def report_errors():
        raise ValueError("; ".join(errors))

    with DAG("monitoring_config_errors", schedule="@daily", start_date=datetime(2026, 12, 1), catchup=False) as broken:
        PythonOperator(task_id="report_errors", python_callable=report_errors)
