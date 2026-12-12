"""CLI: python -m monitoring validate <модель> | run <модель> [дата]"""
import sys
from datetime import date

from sqlalchemy import text

from monitoring import pipeline
from monitoring.config import ConfigError, load_config
from monitoring.db import get_engine


def validate(model: str, report_date: str) -> None:
    import pandas as pd

    config = load_config(model)
    with get_engine().connect() as conn:
        data = pd.read_sql(text(pipeline.etl_query(config)), conn, params={"report_date": report_date})
    problems = pipeline.data_problems(data, config)
    if problems:
        raise ConfigError("; ".join(problems))
    print(f"{model}: конфиг и etl.sql в порядке, строк в витрине {len(data)}")


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] not in ("validate", "run"):
        print(__doc__)
        return 2
    command, model = argv[0], argv[1]
    report_date = argv[2] if len(argv) > 2 else date.today().isoformat()
    try:
        if command == "validate":
            validate(model, report_date)
        else:
            pipeline.build_mart(model, report_date)
            pipeline.check_quality(model)
            pipeline.compute_metrics(model, report_date)
            pipeline.evaluate_status(model)
    except Exception as error:
        print(f"Ошибка: {str(error).splitlines()[0]}")
        return 1
    return 0


sys.exit(main(sys.argv[1:]))
