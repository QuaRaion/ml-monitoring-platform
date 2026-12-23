"""Интерфейс мониторинга: обзор моделей и страница модели."""
import pandas as pd
import streamlit as st
from sqlalchemy import text

from monitoring import charts, status
from monitoring.compute import ALL
from monitoring.config import ConfigError, STANDARD_CHARTS, list_models, load_config
from monitoring.db import get_engine

NO_REPORT, BAD_CONFIG = "⚪ нет расчёта", "⚠️ ошибка конфига"
LABELS = {"ok": "в норме", "warning": "внимание", "critical": "критично"}
CHECKS = {"psi": "PSI", "hit_rate_drop": "падение Hit Rate", "auc_drop": "падение ROC AUC",
          "adversarial_auc": "ROC AUC prod vs ref", "data_age_days": "дней без новых данных"}

st.set_page_config(page_title="Мониторинг моделей", layout="wide")
# размеры Streamlit заданы в rem, поэтому это уменьшает весь интерфейс на 15%
st.html("""<style>
html {font-size: 13.6px}
.stMainBlockContainer {padding-top: 3.5rem; padding-bottom: 2rem}
</style>""")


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


def choose(label, options, param, hide_label=False):
    """Вкладки, выбор которых хранится и в адресе страницы (можно слать ссылкой)."""
    value = charts.switch(label, options, f"choice-{param}", st.query_params.get(param), hide_label)
    st.query_params[param] = value
    return value


def open_page(model=None):
    """Переход к отчёту модели или к списку; выбор вкладок прошлого отчёта сбрасывается."""
    for key in [k for k in st.session_state if str(k).startswith("choice-")]:
        del st.session_state[key]
    st.query_params.clear()
    if model:
        st.query_params["model"] = model


def badge(statuses):
    level = status.worst(statuses)
    return f"{charts.STATUS_ICON[level]} {LABELS[level]}"


def main_metrics(metrics):
    """(название, имя метрики, строка со значением и интервалом, значение на test) для одного продукта."""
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
        items.append(("ROC AUC prod vs ref", "adversarial_auc", rows.iloc[0], test.get("adversarial_auc")))
    return items


def show_number(name, value):
    return f"{value:.1%}" if name in ("precision", "recall") else f"{value:.3f}"


def metric_cards(metrics):
    items = main_metrics(metrics)
    if not items:
        return
    for column, (title, name, row, base) in zip(st.columns(len(items)), items):
        interval = f"ДИ 95%: {show_number(name, row.ci_low)} – {show_number(name, row.ci_high)}"
        drift = name == "adversarial_auc"
        delta = None if base is None else f"{(row.value - base) * 100:+.1f}%"
        about = "last 30 days vs test" if drift else "last month vs test"
        column.metric(title, show_number(name, row.value), delta, delta_color="inverse" if drift else "normal",
                      help=f"{about}  \n{interval}")
    mature = [row.period for _, name, row, _ in items if name != "adversarial_auc"]
    if mature:
        st.caption(f"Качество — за {mature[0]:%m.%Y} (последний месяц с созревшим таргетом), "
                   "prod vs ref — за последние 30 дней. Изменение — разница с test в процентных пунктах "
                   "(для ROC AUC и Average Precision 0.01 = 1%).")


def model_rows(models):
    """Краткая информация по каждой модели для главной страницы."""
    rows = []
    for name in models:
        row = {"name": name, "title": name, "level": None, "status": NO_REPORT, "products": {}, "numbers": {},
               "critical": None, "warning": None, "date": None, "error": None}
        rows.append(row)
        try:
            config = load_config(name)
        except ConfigError as error:
            row.update(status=BAD_CONFIG, error=str(error))
            continue
        row.update(title=config["title"], products=dict.fromkeys(config["cutoffs"]))
        results = load_results(name)
        if results is None:
            continue
        s, metrics = results["status"], results["metrics"]
        row.update(
            level=status.worst(s.status), status=badge(s.status), critical=int((s.status == "critical").sum()),
            warning=int((s.status == "warning").sum()), date=results["runs"].report_date.max(),
            products={p: status.worst(g.status) for p, g in s.groupby("product") if p != ALL},
            numbers={title: show_number(metric, value.value) for title, metric, value, _ in
                     main_metrics(metrics[metrics["product"] == ALL])},
        )
    # сначала те, на кого надо смотреть
    order = {"critical": 0, "warning": 1, None: 2, "ok": 3}
    return sorted(rows, key=lambda r: (order[r["level"]], r["title"]))


def overview(models):
    st.title("Обзор моделей")
    rows = model_rows(models)
    search, by_status, by_product = st.columns([2, 1, 1])
    query = search.text_input("Поиск", placeholder="название модели", key="filter-name").strip().lower()
    statuses = by_status.multiselect("Статус", list(dict.fromkeys(r["status"] for r in rows)),
                                     placeholder="любой", key="filter-status")
    products = by_product.multiselect("Продукт", sorted({p for r in rows for p in r["products"]}),
                                      placeholder="любой", key="filter-product")
    found = [r for r in rows if query in f"{r['name']} {r['title']}".lower()
             and (not statuses or r["status"] in statuses)
             and (not products or set(products) & set(r["products"]))]

    numbers = ["Precision", "Recall", "ROC AUC", "Average Precision", "ROC AUC prod vs ref"]
    widths = [1.3, 1.3, 1, 1, 0.9, 0.9, 0.9, 1.4, 1.6, 1.1, 3]
    header = ["Модель", "Статус", "Критичных", "Внимание", *numbers, "Отчёт на", "Продукты"]
    for column, title in zip(st.columns(widths, vertical_alignment="bottom"), header):
        column.caption(title)
    for r in found:
        with st.container(border=True):
            cells = st.columns(widths, vertical_alignment="center")
            cells[0].button(f"**{r['title']}**", key=f"open-{r['name']}", type="tertiary", icon=":material/open_in_new:",
                            on_click=open_page, args=[r["name"]], help="Открыть отчёт")
            values = [r["status"], r["critical"], r["warning"], *(r["numbers"].get(n) for n in numbers),
                      f"{r['date']:%d.%m.%Y}" if r["date"] is not None else None,
                      " · ".join(f"{charts.STATUS_ICON[l]} {p}" if l else p for p, l in r["products"].items())]
            for cell, value in zip(cells[1:], values):
                cell.write("—" if value is None or value == "" else str(value))
            if r["error"]:
                st.caption(r["error"])
    st.caption(f"Показано моделей: {len(found)} из {len(rows)}. Чтобы открыть отчёт, нажмите на название. "
               "Числа — по всем продуктам вместе.")


def model_page(name):
    st.button("Все модели", icon=":material/arrow_back:", type="tertiary", on_click=open_page)
    try:
        config = load_config(name)
    except ConfigError as error:
        st.error(f"Ошибка конфига: {error}")
        return
    results = load_results(name)
    if results is None:
        st.title(config["title"])
        st.info("Расчёта ещё не было. Запустите DAG этой модели в Airflow.")
        return
    metrics = results["metrics"]
    heading = st.container()
    left, right = st.columns([3, 1])
    with left:
        product = choose("Продукт", [ALL] + sorted(set(metrics["product"]) - {ALL}), "product")
    selected = {key: results[key][results[key]["product"] == product] for key in ["metrics", "bins", "status"]}

    m = selected["metrics"]
    months = sorted(m[m.period_type == "month"].period.unique(), reverse=True)
    periods = [("window", pd.Timestamp(p)) for p in m[m.period_type == "window"].period.unique()]
    periods += [("month", pd.Timestamp(p)) for p in months]

    def label(item):
        return "последние 30 дней" if item[0] == "window" else f"{item[1]:%m.%Y}"

    period = right.selectbox("Показать данные за", periods, format_func=label,
                                  help="Влияет на таблицу признаков, сравнение распределений и кастомные "
                                   "графики. Графики по времени от него не зависят.")
    s = selected["status"]
    with heading:
        st.title(f"{config['title']} · {badge(s.status)}", anchor=False)
        cutoffs = ", ".join(f"{p} {c}" for p, c in config["cutoffs"].items() if product in (ALL, p))
        st.caption(f"Отчёт на {results['runs'].report_date.max():%d.%m.%Y} · таргет созревает "
                   f"{config['target_maturity_days']} дней · cut-off: {cutoffs}")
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
    section = choose("Раздел", sections, "section", hide_label=True)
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
page = st.query_params.get("model")
if page in models:
    model_page(page)
else:
    overview(models)
