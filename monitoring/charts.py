"""Пул стандартных графиков (Plotly). Каждый получает Context и рисует себя в Streamlit.

Оформление повторяет функцию plot_stab: пары графиков 1x2, заголовок в две
строки, все бакеты сразу, распределение площадями с PSI, подсказка одна и короткая.
Фон прозрачный. По времени видны последние 13 месяцев, остальное — прокруткой.
"""
import importlib.util
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st
from plotly.colors import qualitative
from plotly.subplots import make_subplots

from monitoring.binning import MISSING
from monitoring.compute import ALL, DECISIONS, SCORE
from monitoring.config import MODELS_DIR

COLORS = qualitative.Plotly
GRAY = "#7f7f7f"
TEXT = "#6b7688"  # фон прозрачный, поэтому цвет читается и на светлом, и на тёмном
GRID = "rgba(128,128,128,0.25)"
CLEAR = "rgba(0,0,0,0)"
VISIBLE_MONTHS = 13
PSI_TICKS = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4]
CI_OPACITY = 0.2
HALF_MONTH = pd.Timedelta(days=15)
STATUS_ICON = {"ok": "🟢", "warning": "🟡", "critical": "🔴"}


@dataclass
class Context:
    config: dict
    metrics: pd.DataFrame   # один продукт
    bins: pd.DataFrame      # один продукт
    status: pd.DataFrame    # один продукт
    period_type: str        # "window" (последние 30 дней) или "month" — для таблиц и распределений
    period: pd.Timestamp
    label: str

    def series(self, metric, feature="", period_type="month"):
        m = self.metrics
        rows = m[(m.period_type == period_type) & (m.metric == metric) & (m.feature == feature)]
        return rows.sort_values("period")

    def selected(self, frame):
        """Строки metrics или bins за выбранный период."""
        return frame[(frame.period_type == self.period_type) & (frame.period == self.period)]

    @property
    def product(self):
        name = self.metrics["product"].iloc[0]
        return "all products" if name == ALL else name


# ---------- общие элементы ----------

def _rgba(color, alpha):
    color = color.lstrip("#")
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def panels(titles, psi_axis=(), spacing=0.06, widths=None):
    """Ряд графиков в одной фигуре. psi_axis — номера колонок со второй осью."""
    return make_subplots(
        rows=1, cols=len(titles), subplot_titles=titles, horizontal_spacing=spacing, column_widths=widths,
        specs=[[{"secondary_y": i in psi_axis} for i in range(1, len(titles) + 1)]],
    )


def stacked(titles, second_axis=False):
    """Графики друг под другом с общей осью времени. second_axis — вторая ось Y у верхнего."""
    return make_subplots(rows=len(titles), cols=1, subplot_titles=titles, shared_xaxes=True, vertical_spacing=0.16,
                         specs=[[{"secondary_y": second_axis and i == 0}] for i in range(len(titles))])


def tip(value, date="%Y-%m"):
    """Короткая подсказка: название, дата, значение. Интервал виден полосой на графике."""
    return f"%{{fullData.name}}<br>%{{x|{date}}}: <b>{value}</b><extra></extra>"


def add_line(fig, rows, name, color, col=1, band=True, legend=True, fmt=".3f", scale=None, row=1, **axis):
    """Линия с полупрозрачным интервалом; легенда скрывает их вместе. scale меняет высоту, но не подписи."""
    scale = scale or (lambda v: v)
    rows = rows.dropna(subset=["value"])
    limits = rows.dropna(subset=["ci_low", "ci_high"])
    if band and len(limits):
        fig.add_scatter(
            x=list(limits.period) + list(limits.period[::-1]), y=list(scale(limits.ci_high)) + list(scale(limits.ci_low[::-1])),
            fill="toself", fillcolor=_rgba(color, CI_OPACITY), line={"width": 0},
            hoverinfo="skip", showlegend=False, legendgroup=name, row=row, col=col, **axis,
        )
    daily = len(rows) >= 60
    fig.add_scatter(
        x=rows.period, y=scale(rows.value), name=name, mode="lines" if daily else "lines+markers",
        line={"color": color}, legendgroup=name, showlegend=legend, customdata=rows.value,
        hovertemplate=tip(f"%{{customdata:{fmt}}}", "%Y-%m-%d" if daily else "%Y-%m"), row=row, col=col, **axis,
    )


def psi_scale(values):
    """Высота точки = корень из PSI: видны и сотые доли у стабильных признаков, и сильный дрифт."""
    return np.sqrt(np.asarray(values, float).clip(min=0))


def psi_axis(fig, values, col=1, **axis):
    """Подписи оси — настоящие значения PSI; ноль приподнят над осью X."""
    top = psi_scale([max([0.12, *pd.Series(values).dropna()])])[0] * 1.08
    fig.update_yaxes(range=[-0.08 * top, top], tickvals=psi_scale(PSI_TICKS), ticktext=[f"{v:g}" for v in PSI_TICKS],
                     zeroline=False, row=1, col=col, **axis)


def add_distribution(fig, parts, psi, col):
    """Доли бакетов площадями и PSI на второй оси. parts: (имя, цвет, строки)."""
    for name, color, rows in parts:
        fig.add_scatter(
            x=rows.period, y=rows.share, name=name, mode="lines", stackgroup="share",
            line={"color": color, "width": 0.5}, fillcolor=_rgba(color, 0.7), legendgroup=name, showlegend=False,
            hoveron="points", hovertemplate=tip("%{y:.1%}"), row=1, col=col,
        )
    fig.add_scatter(x=psi.period, y=psi_scale(psi.value), customdata=psi.value, name="PSI", mode="lines+markers",
                    line={"color": "black"}, hovertemplate=tip("%{customdata:.3f}"), row=1, col=col, secondary_y=True)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", row=1, col=col, secondary_y=False)
    psi_axis(fig, psi.value, col, showgrid=False, title_text="PSI", title_standoff=2, secondary_y=True)


def add_thresholds(fig, limits, col=1, scale=lambda v: v):
    fig.add_hline(y=float(scale(limits["warning"])), line_dash="dash", line_color="orange", row=1, col=col)
    fig.add_hline(y=float(scale(limits["critical"])), line_dash="dash", line_color="red", row=1, col=col)


def time_axis(fig, ctx, col=1, maturity=False, step="month", row=1, slider=True):
    """Последние 13 месяцев с прокруткой, границы train | test | prod, красная зона незрелого таргета."""
    months = ctx.series("model_calls")[["period", "segment", "mature"]]
    shift = HALF_MONTH if step == "month" else pd.Timedelta(0)
    first, last = months.period.min() - HALF_MONTH, months.period.max() + (HALF_MONTH if step == "month" else 2 * HALF_MONTH)
    fig.update_xaxes(tickmode="array", tickvals=months.period, tickformat="%Y-%m", tickangle=-45,
                     range=[max(first, last - pd.DateOffset(months=VISIBLE_MONTHS)), last],
                     rangeslider={"visible": slider, "thickness": 0.07 / row, "range": [first, last], "bgcolor": CLEAR},
                     row=row, col=col)

    def note(x, text):
        fig.add_annotation(x=x, y=1, yref="y domain", text=text, showarrow=False, xanchor="left", yanchor="bottom",
                           row=row, col=col)

    for segment, title in [("train", "train"), ("test", "test"), ("prod", "prod")]:
        periods = months[months.segment == segment].period
        if len(periods):
            start = periods.min() - shift
            note(start, title)
            if segment != "train":
                fig.add_vline(x=start, line_dash="dash", line_color=TEXT, line_width=1, row=row, col=col)
    immature = months[~months.mature.astype(bool)].period
    if maturity and len(immature):
        fig.add_vrect(x0=immature.min() - shift, x1=last, fillcolor="red", opacity=0.15, line_width=0,
                      layer="below", row=row, col=col)
        fig.add_annotation(x=immature.min() - shift, y=1, yref="y domain", text="таргет не созрел", showarrow=False,
                           xanchor="left", yanchor="top", xshift=3, row=row, col=col)


def style(fig, height=430):
    fig.update_layout(template="plotly", hovermode="closest", hoverdistance=50, dragmode="pan", height=height,
                      paper_bgcolor=CLEAR, plot_bgcolor=CLEAR,
                      margin={"l": 45, "r": 15, "t": 75, "b": 15})
    font, title = {"color": TEXT, "size": 10}, {"color": TEXT, "size": 13}
    fig.update_layout(font=font, title_font=title, legend_font=font)
    fig.update_layout(hoverlabel={"bgcolor": "white", "font": {"size": 11, "color": "#333333"}})
    fig.update_xaxes(tickfont=font, title_font=font, gridcolor=GRID, zerolinecolor=GRID)
    # сдвиг мышью двигает только время
    fig.update_yaxes(fixedrange=True, tickfont=font, title_font=font, gridcolor=GRID, zerolinecolor=GRID)
    fig.update_annotations(font=font)
    fig.update_traces(error_y_color=TEXT, marker_line_width=0, selector={"type": "bar"})
    # заголовки выше подписей train | test | prod
    fig.update_annotations(selector=lambda a: a.text and "<br>" in a.text, yshift=14, font=title)
    return fig


def show(fig, key=None, height=430):
    # theme=None: иначе Streamlit заменит оформление своим
    st.plotly_chart(style(fig, height), use_container_width=True, theme=None, key=key)


def switch(label, options, key, default=None, hide_label=False):
    """Переключатель вкладками. Повторное нажатие на выбранную вкладку её не снимает."""
    last = f"{key}-last"
    if st.session_state.get(key) not in options:
        st.session_state[key] = default if default in options else options[0]
    st.session_state[last] = st.session_state[key]

    def keep():
        if st.session_state[key] is None:
            st.session_state[key] = st.session_state[last]

    return st.segmented_control(label, options, key=key, on_change=keep,
                                label_visibility="collapsed" if hide_label else "visible")


def _step(key):
    """Переключатель шага для операционных графиков."""
    return "day" if switch("Шаг", ["по месяцам", "по дням"], f"step-{key}", hide_label=True) == "по дням" else "month"


def _pair(ctx, items, step="month", maturity=False, percent=False):
    """Несколько одиночных метрик рядом. items: (заголовок, метрика)."""
    fig = panels([f"{title} <br>({ctx.product})" for title, _ in items])
    for i, (title, metric) in enumerate(items, start=1):
        add_line(fig, ctx.series(metric, period_type=step), title.removesuffix(" over time"),
                 COLORS[i - 1], col=i, legend=False, fmt=".1%" if percent else ".3f")
        time_axis(fig, ctx, i, maturity=maturity, step=step)
    if percent:
        fig.update_yaxes(tickformat=".0%")
    return fig


# ---------- качество ----------

def precision_recall(ctx):
    show(_pair(ctx, [("Precision over time", "precision"), ("Recall over time", "recall")], maturity=True, percent=True))


def auc(ctx):
    show(_pair(ctx, [("ROC AUC over time", "roc_auc"), ("Average Precision over time", "pr_auc")], maturity=True))


def fraud_rate(ctx):
    fig = _pair(ctx, [("Bad Rate over time", "fraud_rate")], maturity=True, percent=True)
    fig.update_yaxes(tickformat=".1%")
    show(fig)


def adversarial(ctx):
    fig = _pair(ctx, [("ROC AUC prod vs ref over time", "adversarial_auc")])
    fig.add_hline(y=0.5, line_color="gray", line_width=1, row=1, col=1)
    add_thresholds(fig, ctx.config["thresholds"]["adversarial_auc"])
    show(fig)
    st.caption("0.5 = prod и ref неразличимы, чем выше, тем сильнее изменились данные")


def expected_vs_actual(ctx):
    items = [("Bad Rate", "fraud_rate"), ("Precision", "precision"), ("Recall", "recall")]
    fig = panels([f"{title}: expected vs actual <br>({ctx.product})" for title, _ in items])
    for i, (_, metric) in enumerate(items, start=1):
        add_line(fig, ctx.series(f"expected_{metric}"), "Expected (test)", GRAY, col=i, legend=i == 1, fmt=".1%")
        add_line(fig, ctx.series(metric), "Actual", COLORS[1], col=i, band=False, legend=i == 1, fmt=".1%")
        time_axis(fig, ctx, i, maturity=True)
    fig.update_yaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".1%", row=1, col=1)
    show(fig)
    st.caption("Факт вне серой полосы (95%) — модель ведёт себя не так, как на test.")


# ---------- поток ----------

def model_calls(ctx):
    step = _step("calls")
    fig = stacked([f"Model calls and Bad Rate over time <br>({ctx.product})",
                   f"Unique clients over time <br>({ctx.product})"], second_axis=True)
    for i, (name, metric, color) in enumerate([("Model calls", "model_calls", COLORS[0]),
                                               ("Unique clients", "unique_clients", COLORS[2])], start=1):
        rows = ctx.series(metric, period_type=step)
        fig.add_bar(x=rows.period, y=rows.value, name=name, marker_color=color, opacity=0.7,
                    hovertemplate=tip("%{y:,.0f}", "%Y-%m-%d" if step == "day" else "%Y-%m"), row=i, col=1)
        time_axis(fig, ctx, maturity=i == 1, step=step, row=i, slider=i == 2)
    add_line(fig, ctx.series("fraud_rate", period_type=step), "Bad Rate", COLORS[1], band=False, fmt=".1%",
             secondary_y=True)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", showgrid=False, title_text="Bad Rate", row=1, col=1,
                     secondary_y=True)
    show(fig, height=680)

def flow_shares(ctx):
    m = ctx.metrics
    products = sorted(m[m.metric == "product_share"].feature.unique())
    groups = [("Decision", [(d, ctx.series(f"share_{d}")) for d in DECISIONS])]
    if products:
        groups.append(("Product", [(p, ctx.series("product_share", p)) for p in products]))
    fig = panels([f"{title} distribution over time <br>({ctx.product})" for title, _ in groups])
    colors = iter(COLORS)
    for i, (_, parts) in enumerate(groups, start=1):
        for name, rows in parts:
            fig.add_bar(x=rows.period, y=rows.value, name=name, marker_color=next(colors), opacity=0.7,
                        hovertemplate=tip("%{y:.1%}"), row=1, col=i)
        time_axis(fig, ctx, i)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    show(fig)


# ---------- признаки и скор ----------

def psi_timeline(ctx):
    step = _step("hit")
    m = ctx.metrics[ctx.metrics.feature != SCORE]  # скор — в своём разделе
    psi = m[(m.metric == "psi") & (m.period_type == "month")]
    order = psi.sort_values("period").groupby("feature").value.last().sort_values(ascending=False).index
    fig = stacked([f"PSI by features over time <br>({ctx.product})", f"Hit Rate by features over time <br>({ctx.product})"])
    for i, feature in enumerate(order):
        color = COLORS[i] if i < len(COLORS) else GRAY
        add_line(fig, ctx.series("psi", feature), feature, color, scale=psi_scale)
        add_line(fig, ctx.series("hit_rate", feature, period_type=step), feature, color, row=2, legend=False,
                 fmt=".1%")
    add_thresholds(fig, ctx.config["thresholds"]["psi"], scale=psi_scale)
    psi_axis(fig, psi.ci_high)
    time_axis(fig, ctx, step=step, slider=False)
    time_axis(fig, ctx, step=step, row=2)
    # без нижней границы 95% ось растягивает сотые доли процента, и все подписи — «100%»
    hit = m[(m.metric == "hit_rate") & (m.period_type == step)]
    fig.update_yaxes(range=[min(0.95, hit.ci_low.min()) - 0.005, 1.005], tickformat=".0%", row=2, col=1)
    show(fig, height=680)
    st.caption("Шаг «по дням» только для Hit Rate")


def feature_table(ctx):
    m = ctx.selected(ctx.metrics)
    psi = m[(m.metric == "psi") & (m.feature != SCORE)].set_index("feature")
    hit = m[m.metric == "hit_rate"].set_index("feature").value
    train = ctx.metrics[(ctx.metrics.segment == "train") & (ctx.metrics.period_type == "sample")
                        & (ctx.metrics.metric == "hit_rate")].set_index("feature").value
    limits = ctx.config["thresholds"]

    def icon(value, limit):
        return STATUS_ICON["critical" if value >= limit["critical"] else "warning" if value >= limit["warning"] else "ok"]

    rows = []
    for feature, r in psi.sort_values("value", ascending=False).iterrows():
        drop = train.get(feature, float("nan")) - hit.get(feature, float("nan"))
        rows.append({
            "Признак": feature, "PSI": round(r.value, 3), "95% ДИ": f"{r.ci_low:.3f} – {r.ci_high:.3f}",
            "Статус PSI": icon(r.value, limits["psi"]),
            "Hit Rate": f"{hit[feature]:.1%}" if feature in hit else "—",
            "Статус Hit Rate": icon(drop, limits["hit_rate_drop"]) if feature in hit else "—",
        })
    st.markdown(f"**Признаки: {ctx.label}**")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _legend_order(ctx, feature):
    """Как в plot_stab: если с ростом признака растёт риск, старшие бакеты в легенде сверху."""
    kinds = {f["name"]: f["type"] for f in ctx.config["features"]}
    if kinds.get(feature, "numeric") != "numeric":
        return "normal"
    b = ctx.bins
    rows = b[(b.period_type == "sample") & (b.segment == "train") & (b.feature == feature) & (b.bin != MISSING)]
    rows = rows.sort_values("bin_order")
    bad, good = rows.n_bad.to_numpy(float), (rows.n_labeled - rows.n_bad).to_numpy(float)
    if not bad.sum() or not good.sum():
        return "normal"
    auc_value = (bad * (good.cumsum() - good / 2)).sum() / bad.sum() / good.sum()
    return "reversed" if auc_value > 0.5 else "normal"


def plot_stab(ctx, feature, target="target"):
    """Две фигуры: WoE + распределение с PSI и Bad Rate + IV."""
    rows = ctx.bins[(ctx.bins.period_type == "month") & (ctx.bins.feature == feature)].sort_values("period")
    present = rows.groupby("bin").n.sum()
    order = rows[rows.bin.isin(present[present > 0].index)][["bin_order", "bin"]].drop_duplicates().sort_values("bin_order")
    buckets = [(label, GRAY if label == MISSING else COLORS[i % len(COLORS)], rows[rows.bin == label])
               for i, label in enumerate(order.bin)]

    def bucket_lines(fig, column, low, high, fmt):
        for label, color, part in buckets:
            part = part.assign(value=part[column], ci_low=part[low], ci_high=part[high], n=part.n_labeled)
            add_line(fig, part, label, color, fmt=fmt)
        time_axis(fig, ctx, 1, maturity=True)

    names = f"({feature}, {target})"
    first = panels([f"WoE by buckets over time <br>{names}", f"Bucket distribution over time <br>{names}"], psi_axis=(2,))
    bucket_lines(first, "woe", "woe_low", "woe_high", ".2f")
    add_distribution(first, buckets, ctx.series("psi", feature), 2)
    time_axis(first, ctx, 2)

    second = panels([f"Bad Rate by buckets over time <br>{names}", f"IV_empirical dependence on time <br>{names}"])
    bucket_lines(second, "bad_rate", "bad_low", "bad_high", ".1%")
    second.update_yaxes(tickformat=".0%", row=1, col=1)
    add_line(second, ctx.series("iv", feature), "IV", COLORS[0], col=2, legend=False)
    time_axis(second, ctx, 2, maturity=True)

    for i, fig in enumerate([first, second]):
        fig.update_layout(legend_traceorder=_legend_order(ctx, feature))
        show(fig, key=f"stab-{feature}-{i}")
    st.caption("WoE > 0 - риск бакета выше среднего за месяц. Полосы WoE и Bad Rate — 68% интервал")


def _feature_select(ctx, key):
    return st.selectbox("Признак", [f["name"] for f in ctx.config["features"]], key=key)


def feature_stability(ctx):
    plot_stab(ctx, _feature_select(ctx, "stability_feature"))


def _compare(ctx, feature):
    rows = ctx.bins[ctx.bins.feature == feature]
    fig = panels([f"Bucket distribution: train vs period <br>({feature}, {ctx.label})"])
    for label, part, color in [
        ("train", rows[(rows.period_type == "sample") & (rows.segment == "train")], COLORS[0]),
        (ctx.label, ctx.selected(rows), COLORS[1]),
    ]:
        part = part.sort_values("bin_order")
        fig.add_bar(x=part.bin, y=part.share, name=label, marker_color=color,
                    hovertemplate="%{fullData.name}<br>%{x}: <b>%{y:.1%}</b><extra></extra>",
                    error_y={"type": "data", "array": part.ci_high - part.share,
                             "arrayminus": part.share - part.ci_low})
    fig.update_xaxes(type="category", tickangle=-45)
    fig.update_yaxes(tickformat=".0%")
    show(fig)


def distribution(ctx):
    _compare(ctx, _feature_select(ctx, "distribution_feature"))


def score_stability(ctx):
    plot_stab(ctx, "score")
    _compare(ctx, "score")


def custom(ctx, name, current, reference):
    """График из models/<модель>/charts.py. Его ошибка не роняет страницу."""
    try:
        path = MODELS_DIR / ctx.config["name"] / "charts.py"
        spec = importlib.util.spec_from_file_location(f"custom_{ctx.config['name']}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        show(getattr(module, name)(current.copy(), reference.copy(), ctx.metrics.copy()), key=f"custom-{name}")
    except Exception as error:
        st.error(f"Кастомный график '{name}' не построился: {type(error).__name__}: {error}")


SECTIONS = {
    "Качество": ["precision_recall", "auc", "adversarial", "fraud_rate", "expected_vs_actual"],
    "Поток": ["model_calls", "flow_shares"],
    "Признаки": ["psi_timeline", "feature_table", "feature_stability", "distribution"],
    "Скор": ["score_stability"],
}
REGISTRY = {name: globals()[name] for names in SECTIONS.values() for name in names}
