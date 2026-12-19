"""Интерфейс мониторинга: обзор моделей и страница модели."""
import pandas as pd
import streamlit as st
from sqlalchemy import text

from monitoring import charts, status
from monitoring.compute import ALL
from monitoring.config import ConfigError, STANDARD_CHARTS, list_models, load_config
from monitoring.db import get_engine

OVERVIEW = "Обзор"
LABELS = {"ok": "в норме", "warning": "внимание", "critical": "критично"}
CHECKS = {"psi": "PSI", "hit_rate_drop": "падение Hit Rate", "auc_drop": "падение ROC AUC",
          "adversarial_auc": "ROC AUC prod vs ref", "data_age_days": "дней без новых данных"}

st.set_page_config(page_title="Мониторинг моделей", layout="wide")


@st.cache_data(ttl=60)
def load_results(model):
    """Результаты расчёта модели или None, если расчёта ещё не было."""
    try:
        with get_engine().connect() as conn:
            tables = {name: pd.read_sql(text(f"SELECT * FROM results.{name} WHERE model = :m"), conn,
                                        params={"m": model}) for name in ["metrics", "bins", "status", "runs"]}
    except Exception:
        return None
    if tables["runs"].empty:
        return None
    for name in ["metrics", "bins"]:
        tables[name]["period"] = pd.to_datetime(tables[name].period)
    return tables


@st.cache_data(ttl=60)
def load_mart(model):
    with get_engine().connect() as conn:
        data = pd.read_sql(text(f"SELECT * FROM marts.{model}"), conn)
    data["event_time"] = pd.to_datetime(data.event_time)
    return data


def choose(label, options, param, container=st):
    """Переключатель, значение которого хранится в адресе страницы (можно слать ссылкой)."""
    current = st.query_params.get(param)
    index = options.index(current) if current in options else 0
    value = container.radio(label, options, index=index, horizontal=container is st)
    st.query_params[param] = value
    return value


def badge(statuses):
    level = status.worst(statuses)
    return f"{charts.STATUS_ICON[level]} {LABELS[level]}"


def main_metrics(metrics):
    """(название, значение, база сравнения, её имя, строка с интервалом) для главных метрик одного продукта."""
    months = metrics[(metrics.period_type == "month") & metrics.mature.astype(bool)]
    test = metrics[(metrics.period_type == "sample") & (metrics.segment == "test")].set_index("metric").value
    items = []
    for title, name in [("Precision", "precision"), ("Recall", "recall"), ("ROC AUC", "roc_auc"),
                        ("Average Precision", "pr_auc")]:
        rows = months[(months.metric == name) & months.value.notna()].sort_values("period")
        if len(rows):
            items.append((title, name, rows.iloc[-1], test.get(name)))
    rows = metrics[(metrics.period_type == "window") & (metrics.metric == "adversarial_auc") & metrics.value.notna()]
    if len(rows):
        items.append(("ROC AUC prod vs ref", "adversarial_auc", rows.iloc[0], 0.5))
    return items


def show_number(name, value):
    return f"{value:.1%}" if name in ("precision", "recall") else f"{value:.3f}"


def metric_cards(metrics):
    items = main_metrics(metrics)
    if not items:
        return
    for column, (title, name, row, base) in zip(st.columns(len(items)), items):
        interval = f"95% интервал: {show_number(name, row.ci_low)} – {show_number(name, row.ci_high)}."
        if name == "adversarial_auc":
            delta, color = f"{row.value - base:+.3f} к 0.5", "inverse"
            about = "Насколько прод за последние 30 дней отличается от train: 0.5 — неотличим, 1 — полностью другой. "
        else:
            gap = None if base is None else row.value - base
            delta = None if gap is None else (f"{gap * 100:+.1f} п.п." if "%" in show_number(name, 0) else f"{gap:+.3f}") + " к test"
            color, about = "normal", "Последний созревший месяц против test. "
        column.metric(title, show_number(name, row.value), delta, delta_color=color, help=about + interval)
    mature = [row.period for _, name, row, _ in items if name != "adversarial_auc"]
    if mature:
        st.caption(f"Качество — за {mature[0]:%m.%Y} (последний месяц с созревшим таргетом), "
                   "prod vs ref — за последние 30 дней.")


def overview(models):
    st.title("Обзор моделей")
    rows = []
    for name in models:
        try:
            title = load_config(name)["title"]
        except ConfigError as error:
            rows.append({"Модель": name, "Статус": "⚠️ ошибка конфига", "Комментарий": str(error)})
            continue
        results = load_results(name)
        if results is None:
            rows.append({"Модель": title, "Статус": "⚪ нет расчёта"})
            continue
        s = results["status"]
        rows.append({
            "Модель": title, "Статус": badge(s.status),
            "Критичных": int((s.status == "critical").sum()),
            "Предупреждений": int((s.status == "warning").sum()),
            "Отчёт на": f"{results['runs'].report_date.max():%d.%m.%Y}",
            **{title: show_number(metric, row.value) for title, metric, row, _ in
               main_metrics(results["metrics"][results["metrics"]["product"] == ALL])},
            **{p: badge(g.status) for p, g in sorted(s.groupby("product"), key=lambda item: (item[0] != ALL, item[0]))},
        })
    table = pd.DataFrame(rows)
    text_columns = table.select_dtypes("object").columns
    table[text_columns] = table[text_columns].fillna("—")
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption("Откройте модель в меню слева.")


def model_page(name):
    try:
        config = load_config(name)
    except ConfigError as error:
        st.error(f"Ошибка конфига: {error}")
        return
    st.title(config["title"])
    results = load_results(name)
    if results is None:
        st.info("Расчёта ещё не было. Запустите DAG этой модели в Airflow.")
        return
    metrics = results["metrics"]
    products = [ALL] + sorted(set(metrics["product"]) - {ALL})
    product = choose("Продукт", products, "product")
    selected = {key: results[key][results[key]["product"] == product] for key in ["metrics", "bins", "status"]}

    m = selected["metrics"]
    months = sorted(m[m.period_type == "month"].period.unique(), reverse=True)
    periods = [("window", pd.Timestamp(p)) for p in m[m.period_type == "window"].period.unique()]
    periods += [("month", pd.Timestamp(p)) for p in months]

    def label(item):
        return "последние 30 дней" if item[0] == "window" else f"{item[1]:%m.%Y}"

    period = st.sidebar.selectbox("Показать данные за", periods, format_func=label,
                                  help="Влияет на таблицу признаков, сравнение распределений и кастомные "
                                       "графики. Графики по времени от него не зависят.")
    s = selected["status"]
    st.caption(f"Отчёт на {results['runs'].report_date.max():%d.%m.%Y} · "
               f"таргет созревает {config['target_maturity_days']} дней · "
               f"cut-off: "
               + ", ".join(f"{p} {c}" for p, c in config["cutoffs"].items()
                           if product in (ALL, p)))
    st.subheader(badge(s.status))
    metric_cards(m)
    bad = s[s.status != "ok"].sort_values("value", ascending=False)
    if len(bad):
        with st.expander(f"Отклонения: {len(bad)}"):
            st.dataframe(pd.DataFrame({
                "Статус": bad.status.map(charts.STATUS_ICON), "Проверка": bad.check.map(CHECKS),
                "Признак": bad.feature, "Значение": bad.value.round(3),
                "Период": [f"{pd.Timestamp(p):%m.%Y}" if c == "auc_drop" else "на дату отчёта" if c == "data_age_days"
                       else "последние 30 дней"
                       for c, p in zip(bad.check, bad.period)],
            }), use_container_width=True, hide_index=True)

    enabled = config.get("charts", STANDARD_CHARTS)
    sections = [title for title, names in charts.SECTIONS.items() if any(n in enabled for n in names)]
    custom = [item["custom"] for item in enabled if isinstance(item, dict)]
    if custom:
        sections.append("Кастомные")
    section = choose("Раздел", sections, "section")
    context = charts.Context(config, selected["metrics"], selected["bins"], s, *period, label(period))
    if section == "Кастомные":
        data = load_mart(name)
        if product != ALL:
            data = data[data.product_type == product]
        if context.period_type == "window":
            end = results["runs"].report_date.max() + pd.Timedelta(days=1)
            current = data[(data.event_time >= context.period) & (data.event_time < end)]
        else:
            current = data[data.event_time.dt.to_period("M") == context.period.to_period("M")]
        for function in custom:
            charts.custom(context, function, current, data[data.sample_part == "train"])
        return
    for chart in enabled:
        if chart in charts.SECTIONS[section]:
            charts.REGISTRY[chart](context)


models = list_models()
page = choose("Модель", [OVERVIEW] + models, "model", st.sidebar)
if page == OVERVIEW:
    overview(models)
else:
    model_page(page)
