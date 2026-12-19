"""Страницы открываются без ошибок. Нужна БД с посчитанными результатами."""
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from monitoring.compute import ALL

APP = str(Path(__file__).parents[1] / "app" / "main.py")
pytestmark = pytest.mark.skipif("MONITORING_DB_URL" not in os.environ, reason="нет БД")


@pytest.mark.parametrize("product", [ALL, "CashLoan", "Mortgage"])
@pytest.mark.parametrize("section", ["Качество", "Поток", "Признаки", "Скор"])
def test_model_page(product, section):
    app = AppTest.from_file(APP, default_timeout=60)
    app.query_params.update({"model": "model1", "product": product, "section": section})
    app.run()
    assert not app.exception, app.exception[0].message
    assert app.get("plotly_chart") and len(app.metric) == 5


def test_overview():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception and len(app.dataframe) == 1
    assert not any("None" in m.value for m in app.markdown)


@pytest.mark.parametrize("model", ["model1", "model2"])
def test_custom_charts(model):
    app = AppTest.from_file(APP, default_timeout=60)
    app.query_params.update({"model": model, "section": "Кастомные"})
    app.run()
    assert not app.exception and not app.error
    assert app.get("plotly_chart")
