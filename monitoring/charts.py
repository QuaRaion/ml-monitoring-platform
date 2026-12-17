"""Пул стандартных графиков (Plotly). Каждый получает Context и рисует себя в Streamlit."""
import importlib.util
from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import qualitative, sample_colorscale

from monitoring.binning import MISSING
from monitoring.config import MODELS_DIR

COLORS = qualitative.D3
STATUS_ICON = {"ok": "🟢", "warning": "🟡", "critical": "🔴"}
SEGMENTS = {"train": ("обучение (train/val)", "#4c78a8"), "test": ("test", "#b279a2"), "prod": ("prod", None)}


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


def _rgba(color, alpha):
    color = color.lstrip("#")
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def add_line(fig, rows, name, color, band=True):
    """Линия с полупрозрачным 95% ДИ; легенда скрывает их вместе."""
    ci = rows.dropna(subset=["ci_low", "ci_high"])
    if band and len(ci):
        fig.add_scatter(
            x=list(ci.period) + list(ci.period[::-1]), y=list(ci.ci_high) + list(ci.ci_low[::-1]),
            fill="toself", fillcolor=_rgba(color, 0.18), line={"width": 0},
            hoverinfo="skip", showlegend=False, legendgroup=name,
        )
    fig.add_scatter(
        x=rows.period, y=rows.value, name=name, mode="lines+markers", line={"color": color},
        legendgroup=name, customdata=rows[["ci_low", "ci_high", "n"]],
        hovertemplate="%{y:.4g}<br>95% ДИ: %{customdata[0]:.4g} – %{customdata[1]:.4g}<br>n = %{customdata[2]}",
    )


def shade(fig, ctx, maturity=False, step="month"):
    """Фоном выделяет обучающий период, test и (для метрик качества) незрелые месяцы."""
    months = ctx.series("model_calls", period_type=step)[["period", "segment", "mature"]]
    half = pd.Timedelta(days=15 if step == "month" else 0.5)

    def band(periods, label, color, opacity):
        if len(periods):
            fig.add_vrect(x0=periods.min() - half, x1=periods.max() + half, fillcolor=color, opacity=opacity,
                          line_width=0, layer="below", annotation_text=label, annotation_position="top left")

    for segment, (label, color) in SEGMENTS.items():
        if color:
            band(months[months.segment == segment].period, label, color, 0.10)
    if maturity:
        band(months[~months.mature.astype(bool)].period, "таргет не созрел", "gray", 0.25)


def show(fig, ctx, title, percent=False, maturity=False, shading=True, step="month"):
    if shading:
        shade(fig, ctx, maturity, step)
    fig.update_layout(title=title, height=380, margin={"l": 10, "r": 10, "t": 60, "b": 10},
                      legend={"orientation": "h", "y": fig.layout.legend.y or -0.15})
    if percent:
        fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, use_container_width=True)


def thresholds(fig, limits):
    fig.add_hline(y=limits["warning"], line_dash="dash", line_color="orange")
    fig.add_hline(y=limits["critical"], line_dash="dash", line_color="red")


def precision_recall(ctx):
    fig = go.Figure()
    add_line(fig, ctx.series("precision"), "Precision", COLORS[0])
    add_line(fig, ctx.series("recall"), "Recall", COLORS[1])
    show(fig, ctx, "Precision и Recall на cut-off", percent=True, maturity=True)


def _step(key):
    """Переключатель шага для операционных графиков."""
    choice = st.radio("Шаг", ["по месяцам", "по дням"], horizontal=True, key=f"step-{key}")
    return "day" if choice == "по дням" else "month"


def auc(ctx):
    fig = go.Figure()
    add_line(fig, ctx.series("roc_auc"), "ROC AUC", COLORS[0])
    add_line(fig, ctx.series("pr_auc"), "PR AUC", COLORS[3])
    show(fig, ctx, "ROC AUC и PR AUC", maturity=True)


def fraud_rate(ctx):
    fig = go.Figure()
    add_line(fig, ctx.series("fraud_rate"), "Доля фрода", COLORS[3])
    show(fig, ctx, "Доля фрода", percent=True, maturity=True)


def adversarial(ctx):
    left, right = st.columns([2, 1])
    with left:
        fig = go.Figure()
        add_line(fig, ctx.series("adversarial_auc"), "ROC AUC детектора", COLORS[4])
        fig.add_hline(y=0.5, line_color="gray", line_width=1)
        thresholds(fig, ctx.config["thresholds"]["adversarial_auc"])
        show(fig, ctx, "Отличимость месяца от train (0.5 — неразличимы)")
    with right:
        m = ctx.metrics
        rows = ctx.selected(m)
        rows = rows[rows.metric == "adversarial_importance"].sort_values("value")
        if rows.empty:
            st.caption("Для месяцев обучающей выборки детектор не считается.")
            return
        fig = go.Figure(go.Bar(x=rows.value.clip(lower=0), y=rows.feature, orientation="h", marker_color=COLORS[4],
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        show(fig, ctx, f"Что изменилось: {ctx.label}", shading=False)


def expected_vs_actual(ctx):
    options = {
        "Доля фрода": "fraud_rate", "Recall": "recall", "Precision": "precision",
    }
    metric = options[st.selectbox("Ожидаемое против факта", list(options))]
    fig = go.Figure()
    add_line(fig, ctx.series(f"expected_{metric}"), "Ожидаемое (по test) и его 95% интервал", "#7f7f7f")
    add_line(fig, ctx.series(metric), "Факт", COLORS[3], band=False)
    show(fig, ctx, "Факт вне серой полосы — модель ведёт себя не так, как на test", percent=True, maturity=True)


def model_calls(ctx):
    step = _step("calls")
    calls = ctx.series("model_calls", period_type=step)
    clients = ctx.series("unique_clients", period_type=step)
    fig = go.Figure()
    fig.add_bar(x=calls.period, y=calls.value, name="Вызовы модели", marker_color=COLORS[0])
    fig.add_scatter(x=clients.period, y=clients.value, name="Уникальные клиенты", line={"color": COLORS[1]})
    show(fig, ctx, "ModelCalls (последний месяц может быть неполным)", step=step)


def decision_shares(ctx):
    step = _step("decisions")
    fig = go.Figure()
    add_line(fig, ctx.series("share_review", period_type=step), "Ручная проверка", COLORS[1])
    show(fig, ctx, "Доля заявок на ручной проверке (остальное — одобрено)", percent=True, step=step)


def flow_psi(ctx):
    fig = go.Figure()
    add_line(fig, ctx.series("psi_decision"), "PSI долей решений", COLORS[0])
    if len(ctx.series("psi_product")):
        add_line(fig, ctx.series("psi_product"), "PSI долей продуктов", COLORS[2])
    thresholds(fig, ctx.config["thresholds"]["psi"])
    show(fig, ctx, "Стабильность потока: PSI против train")
    shares = ctx.metrics[(ctx.metrics.metric == "product_share") & (ctx.metrics.period_type == "month")]
    if len(shares):
        fig = go.Figure()
        for product, color in zip(sorted(shares.feature.unique()), COLORS):
            add_line(fig, shares[shares.feature == product].sort_values("period"), product, color)
        show(fig, ctx, "Доли продуктов в потоке", percent=True)


def psi_timeline(ctx):
    current = ctx.selected(ctx.metrics)
    current = current[current.metric == "psi"]
    ranked = current.sort_values("value", ascending=False).feature.tolist()
    chosen = st.multiselect("Признаки на графике PSI", ranked, default=ranked[:3])
    fig = go.Figure()
    for i, feature in enumerate(chosen):
        add_line(fig, ctx.series("psi", feature), feature, COLORS[i % len(COLORS)])
    thresholds(fig, ctx.config["thresholds"]["psi"])
    show(fig, ctx, "PSI признаков и скора против train")


def feature_table(ctx):
    m = ctx.selected(ctx.metrics)
    psi = m[m.metric == "psi"].set_index("feature")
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


def _bin_shares(ctx, feature, title):
    rows = ctx.bins[(ctx.bins.period_type == "month") & (ctx.bins.feature == feature)]
    fig = go.Figure()
    bins = rows[["bin_order", "bin"]].drop_duplicates().sort_values("bin_order")
    labels = list(bins.bin)
    numeric = {f["name"]: f["type"] for f in ctx.config["features"]}.get(feature, "numeric") == "numeric"
    ordered = [b for b in labels if b != MISSING]
    if numeric:  # числовые бакеты упорядочены, поэтому градиент; пропуски серые
        palette = dict(zip(ordered, sample_colorscale("Viridis", [i / max(len(ordered) - 1, 1) for i in range(len(ordered))])))
    else:
        palette = dict(zip(ordered, qualitative.Safe))
    for label in labels:
        part = rows[rows.bin == label].sort_values("period")
        fig.add_bar(x=part.period, y=part.share, name=label, marker_color=palette.get(label, "#bbbbbb"),
                    customdata=part[["ci_low", "ci_high", "n"]],
                    hovertemplate="%{y:.1%}<br>95% ДИ: %{customdata[0]:.1%} – %{customdata[1]:.1%}<br>n = %{customdata[2]}")
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    show(fig, ctx, title, percent=True, shading=False)


def _feature_select(ctx, key):
    return st.selectbox("Признак", [f["name"] for f in ctx.config["features"]], key=key)


def feature_stability(ctx):
    feature = _feature_select(ctx, "stability_feature")
    _bin_shares(ctx, feature, f"{feature}: доли бакетов по месяцам")
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        add_line(fig, ctx.series("psi", feature), "PSI", COLORS[0])
        thresholds(fig, ctx.config["thresholds"]["psi"])
        show(fig, ctx, f"{feature}: PSI")
    with right:
        step = _step("hit")
        fig = go.Figure()
        add_line(fig, ctx.series("hit_rate", feature, period_type=step), "Hit Rate", COLORS[2])
        fig.update_yaxes(range=[0, 1.05])
        show(fig, ctx, f"{feature}: Hit Rate", percent=True, step=step)


def _bucket_lines(ctx, feature, column, low, high, title, percent=False, key=""):
    """Линия с ДИ на каждый выбранный бакет."""
    rows = ctx.bins[(ctx.bins.period_type == "month") & (ctx.bins.feature == feature) & ctx.bins[column].notna()]
    labels = rows[["bin_order", "bin"]].drop_duplicates().sort_values("bin_order").bin.tolist()
    if not labels:
        st.caption("Нет размеченных созревших данных.")
        return
    default = list(dict.fromkeys([labels[0], labels[len(labels) // 2], labels[-1]]))
    chosen = st.multiselect("Бакеты", labels, default=default, key=f"{key}-{feature}")
    fig = go.Figure()
    for i, label in enumerate(chosen):
        part = rows[rows.bin == label].sort_values("period")
        part = part.assign(value=part[column], ci_low=part[low], ci_high=part[high], n=part.n_labeled)
        add_line(fig, part, label, COLORS[i % len(COLORS)])
    show(fig, ctx, title, percent=percent, maturity=True)


def feature_risk(ctx):
    feature = _feature_select(ctx, "risk_feature")
    fig = go.Figure()
    add_line(fig, ctx.series("iv", feature), "IV", COLORS[5])
    show(fig, ctx, f"{feature}: Information Value", maturity=True)
    _bucket_lines(ctx, feature, "bad_rate", "bad_low", "bad_high", f"{feature}: BadRate по бакетам",
                  percent=True, key="bad")
    _bucket_lines(ctx, feature, "woe", "woe_low", "woe_high", f"{feature}: WoE по бакетам", key="woe")


def _compare(ctx, feature, title):
    rows = ctx.bins[ctx.bins.feature == feature]
    fig = go.Figure()
    for label, part, color in [
        ("train", rows[(rows.period_type == "sample") & (rows.segment == "train")], COLORS[0]),
        (ctx.label, ctx.selected(rows), COLORS[1]),
    ]:
        part = part.sort_values("bin_order")
        fig.add_bar(x=part.bin, y=part.share, name=label, marker_color=color,
                    error_y={"type": "data", "array": part.ci_high - part.share,
                             "arrayminus": part.share - part.ci_low})
    fig.update_xaxes(type="category")
    fig.update_layout(legend_y=1.12)
    show(fig, ctx, title, percent=True, shading=False)


def distribution(ctx):
    feature = _feature_select(ctx, "distribution_feature")
    _compare(ctx, feature, f"{feature}: train и выбранный период")


def score_stability(ctx):
    fig = go.Figure()
    add_line(fig, ctx.series("psi", "score"), "PSI скора", COLORS[0])
    thresholds(fig, ctx.config["thresholds"]["psi"])
    show(fig, ctx, "PSI скора против train")
    _bin_shares(ctx, "score", "Доли скор-бакетов по месяцам (границы — децили train)")
    _compare(ctx, "score", "Скор: train и выбранный период")
    _bucket_lines(ctx, "score", "bad_rate", "bad_low", "bad_high", "BadRate по скор-бакетам", percent=True, key="bad")


def custom(ctx, name, current, reference):
    """График из models/<модель>/charts.py. Его ошибка не роняет страницу."""
    try:
        path = MODELS_DIR / ctx.config["name"] / "charts.py"
        spec = importlib.util.spec_from_file_location(f"custom_{ctx.config['name']}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        figure = getattr(module, name)(current.copy(), reference.copy(), ctx.metrics.copy())
        st.plotly_chart(figure, use_container_width=True, key=f"custom-{name}")
    except Exception as error:
        st.error(f"Кастомный график '{name}' не построился: {type(error).__name__}: {error}")


SECTIONS = {
    "Качество": ["adversarial", "precision_recall", "auc", "fraud_rate", "expected_vs_actual"],
    "Поток": ["model_calls", "decision_shares", "flow_psi"],
    "Признаки": ["psi_timeline", "feature_table", "feature_stability", "feature_risk", "distribution"],
    "Скор": ["score_stability"],
}
REGISTRY = {name: globals()[name] for names in SECTIONS.values() for name in names}
