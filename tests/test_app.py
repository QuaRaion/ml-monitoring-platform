"""Страницы открываются без ошибок. Нужна БД с посчитанными результатами."""
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ButtonGroup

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


def test_overview_search_and_open():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception and {b.key for b in app.button} == {"open-model1", "open-model2", "open-model3"}
    app.text_input(key="filter-name").input("DEL2").run()
    assert [b.key for b in app.button] == ["open-model2"]
    app.text_input(key="filter-name").input("").run()
    app.multiselect(key="filter-product").select("CashLoan").run()
    assert [b.key for b in app.button] == ["open-model1"]
    app.button(key="open-model1").click().run()
    assert not app.exception and app.title[0].value.startswith("model1") and len(app.metric) == 5


def test_tabs_switch_from_first_click(monkeypatch):
    # AppTest 1.41 считает значение одиночного выбора списком и разбирает строку по буквам
    def indices(group):
        value = [group.value] if isinstance(group.value, str) else group.value or []
        return [[o.content for o in group.options].index(v) for v in value]

    monkeypatch.setattr(ButtonGroup, "indices", property(indices))
    app = AppTest.from_file(APP, default_timeout=60)
    app.query_params["model"] = "model1"
    app.run()
    for section in ["Поток", "Скор", "Признаки", "Качество"]:
        app.button_group(key="choice-section").set_value([section]).run()
        assert not app.exception and app.query_params["section"] == [section]
    app.button_group(key="choice-product").set_value(["Mortgage"]).run()
    assert app.query_params["product"] == ["Mortgage"] and "cut-off: Mortgage 0.05" in app.caption[0].value
    app.button_group(key="choice-section").set_value([]).run()  # повторное нажатие не снимает выбор
    assert not app.exception and app.session_state["choice-section"] == "Качество"


@pytest.mark.parametrize("section", ["Качество", "Поток", "Признаки", "Скор"])
def test_model_without_charts_block_shows_all_sections(section):
    app = AppTest.from_file(APP, default_timeout=60)
    app.query_params.update({"model": "model3", "section": section})
    app.run()
    assert not app.exception and not app.error and app.get("plotly_chart")


@pytest.mark.parametrize("model", ["model1", "model2"])
def test_custom_charts(model):
    app = AppTest.from_file(APP, default_timeout=60)
    app.query_params.update({"model": model, "section": "Кастомные"})
    app.run()
    assert not app.exception and not app.error
    assert app.get("plotly_chart")
