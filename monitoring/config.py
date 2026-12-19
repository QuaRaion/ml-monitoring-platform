"""Чтение и проверка конфигов моделей."""
import ast
import re
from pathlib import Path

import yaml

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
REQUIRED = ["name", "title", "source", "schedule", "cutoffs", "target_maturity_days", "thresholds", "features"]
THRESHOLDS = ["psi", "hit_rate_drop", "auc_drop", "adversarial_auc", "data_age_days"]
# Пул стандартных графиков; сами функции — в monitoring/charts.py
STANDARD_CHARTS = [
    "precision_recall", "auc", "adversarial", "fraud_rate", "expected_vs_actual",
    "model_calls", "decision_shares", "flow_psi",
    "psi_timeline", "feature_table", "feature_stability", "distribution",
    "score_stability",
]


class ConfigError(ValueError):
    pass


def list_models() -> list[str]:
    return sorted(p.parent.name for p in MODELS_DIR.glob("*/config.yaml"))


def load_config(model_name: str) -> dict:
    path = MODELS_DIR / model_name / "config.yaml"
    if not path.exists():
        raise ConfigError(f"нет файла {path}")
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    check_config(config, model_name)
    return config


def custom_functions(model_name: str) -> set[str]:
    """Имена функций в charts.py модели. Файл разбирается, но не выполняется."""
    path = MODELS_DIR / model_name / "charts.py"
    if not path.exists():
        return set()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as error:
        raise ConfigError(f"{model_name}: синтаксическая ошибка в charts.py, строка {error.lineno}")
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}


def check_config(config: dict, model_name: str) -> None:
    errors = [f"не задан параметр '{key}'" for key in REQUIRED if key not in (config or {})]
    if errors:
        raise ConfigError(f"{model_name}: " + "; ".join(errors))

    if config["name"] != model_name or not re.fullmatch(r"[a-z][a-z0-9_]*", model_name):
        errors.append("name должен совпадать с именем папки (латиница, цифры, _)")
    if not re.fullmatch(r"\w+(\.\w+)?", str(config["source"])):
        errors.append("source должен быть именем таблицы вида schema.table")
    for product, cut in config["cutoffs"].items():
        if not (isinstance(cut, (int, float)) and 0 <= cut <= 1):
            errors.append(f"cutoffs.{product}: одно число от 0 до 1")
    for name in THRESHOLDS:
        value = config["thresholds"].get(name, {})
        if not value or value.get("warning", 1) > value.get("critical", 0):
            errors.append(f"thresholds.{name}: нужны warning <= critical")
    if not isinstance(config["target_maturity_days"], int) or config["target_maturity_days"] < 0:
        errors.append("target_maturity_days: целое число дней >= 0")
    names = [f.get("name") for f in config["features"]]
    if len(names) != len(set(names)):
        errors.append("features: есть повторы")
    for feature in config["features"]:
        if feature.get("type") not in ("numeric", "categorical"):
            errors.append(f"features.{feature.get('name')}: type = numeric или categorical")
        if not isinstance(feature.get("bins", 4), int) or feature.get("bins", 4) < 2:
            errors.append(f"features.{feature.get('name')}: bins — целое число от 2")
    custom = custom_functions(model_name)
    for chart in config.get("charts", []):
        if isinstance(chart, dict) and list(chart) == ["custom"]:
            if chart["custom"] not in custom:
                errors.append(f"charts: в models/{model_name}/charts.py нет функции '{chart['custom']}'")
        elif chart not in STANDARD_CHARTS:
            errors.append(f"charts: неизвестный график '{chart}' (есть: {', '.join(STANDARD_CHARTS)})")
    if errors:
        raise ConfigError(f"{model_name}: " + "; ".join(errors))
