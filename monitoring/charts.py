"""Пул стандартных графиков (Plotly). Каждый получает Context и рисует себя в Streamlit."""
from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import qualitative, sample_colorscale

from monitoring.binning import MISSING

COLORS = qualitative.D3
STATUS_ICON = {"ok": "🟢", "warning": "🟡", "critical": "🔴"}
SEGMENTS = {"train": ("обучение (train/val)", "#4c78a8"), "test": ("test", "#b279a2"), "prod": ("prod", None)}


@dataclass
class Context:
    config: dict
    metrics: pd.DataFrame   # один продукт
    bins: pd.DataFrame      # один продукт
    status: pd.DataFrame    # один продукт
    month: pd.Timestamp     # выбранный месяц для таблиц и распределений

    def series(self, metric, feature=""):
        m = self.metrics
        rows = m[(m.period_type == "month") & (m.metric == metric) & (m.feature == feature)]
        return rows.sort_values("period")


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


def shade(fig, ctx, maturity=False):
    """Фоном выделяет обучающий период, test и (для метрик качества) незрелые месяцы."""
    months = ctx.series("model_calls")[["period", "segment", "mature"]]
    half = pd.Timedelta(days=15)

    def band(periods, label, color, opacity):
        if len(periods):
            fig.add_vrect(x0=periods.min() - half, x1=periods.max() + half, fillcolor=color, opacity=opacity,
                          line_width=0, layer="below", annotation_text=label, annotation_position="top left")

    for segment, (label, color) in SEGMENTS.items():
        if color:
            band(months[months.segment == segment].period, label, color, 0.10)
    if maturity:
        band(months[~months.mature.astype(bool)].period, "таргет не созрел", "gray", 0.25)


def show(fig, ctx, title, percent=False, maturity=False, shading=True):
    if shading:
        shade(fig, ctx, maturity)
    fig.update_layout(title=title, height=380, margin={"l": 10, "r": 10, "t": 60, "b": 10},
                      legend={"orientation": "h", "y": fig.layout.legend.y or -0.15})
    if percent:
        fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, use_container_width=True)


def thresholds(fig, limits):
    fig.add_hline(y=limits["warning"], line_dash="dash", line_color="orange")
    fig.add_hline(y=limits["critical"], line_dash="dash", line_color="red")


def precision_recall(ctx):
    columns = st.columns(2)
    for column, (level, label) in zip(columns, [("review", "проверка + отказ"), ("reject", "только отказ")]):
        fig = go.Figure()
        add_line(fig, ctx.series(f"precision_{level}"), "Precision", COLORS[0])
        add_line(fig, ctx.series(f"recall_{level}"), "Recall", COLORS[1])
        with column:
            show(fig, ctx, f"Precision и Recall: {label}", percent=True, maturity=True)


def auc(ctx):
    fig = go.Figure()
    add_line(fig, ctx.series("roc_auc"), "ROC AUC", COLORS[0])
    add_line(fig, ctx.series("pr_auc"), "PR AUC", COLORS[3])
    show(fig, ctx, "ROC AUC и PR AUC", maturity=True)


def fraud_rate(ctx):
    fig = go.Figure()
    add_line(fig, ctx.series("fraud_rate"), "Доля фрода", COLORS[3])
    show(fig, ctx, "Доля фрода", percent=True, maturity=True)


def model_calls(ctx):
    calls, clients = ctx.series("model_calls"), ctx.series("unique_clients")
    fig = go.Figure()
    fig.add_bar(x=calls.period, y=calls.value, name="Вызовы модели", marker_color=COLORS[0])
    fig.add_scatter(x=clients.period, y=clients.value, name="Уникальные клиенты", line={"color": COLORS[1]})
    show(fig, ctx, "ModelCalls (последний месяц может быть неполным)")


def decision_shares(ctx):
    fig = go.Figure()
    for (name, label), color in zip([("review", "Ручная проверка"), ("reject", "Отказ")], [COLORS[1], COLORS[3]]):
        add_line(fig, ctx.series(f"share_{name}"), label, color)
    show(fig, ctx, "Доли фактических решений (остальное — одобрено)", percent=True)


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
    current = ctx.metrics[(ctx.metrics.period == ctx.month) & (ctx.metrics.metric == "psi")]
    ranked = current.sort_values("value", ascending=False).feature.tolist()
    chosen = st.multiselect("Признаки на графике PSI", ranked, default=ranked[:3])
    fig = go.Figure()
    for i, feature in enumerate(chosen):
        add_line(fig, ctx.series("psi", feature), feature, COLORS[i % len(COLORS)])
    thresholds(fig, ctx.config["thresholds"]["psi"])
    show(fig, ctx, "PSI признаков и скора против train")


def feature_table(ctx):
    m = ctx.metrics[ctx.metrics.period == ctx.month]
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
    st.markdown(f"**Признаки за {ctx.month:%m.%Y}**")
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
        fig = go.Figure()
        add_line(fig, ctx.series("hit_rate", feature), "Hit Rate", COLORS[2])
        fig.update_yaxes(range=[0, 1.05])
        show(fig, ctx, f"{feature}: Hit Rate", percent=True)


def _compare(ctx, feature, title):
    rows = ctx.bins[ctx.bins.feature == feature]
    fig = go.Figure()
    for label, part, color in [
        ("train", rows[(rows.period_type == "sample") & (rows.segment == "train")], COLORS[0]),
        (f"{ctx.month:%m.%Y}", rows[(rows.period_type == "month") & (rows.period == ctx.month)], COLORS[1]),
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
    _compare(ctx, feature, f"{feature}: train и выбранный месяц")


def score_stability(ctx):
    fig = go.Figure()
    add_line(fig, ctx.series("psi", "score"), "PSI скора", COLORS[0])
    thresholds(fig, ctx.config["thresholds"]["psi"])
    show(fig, ctx, "PSI скора против train")
    _bin_shares(ctx, "score", "Доли скор-бакетов по месяцам (границы — децили train)")
    _compare(ctx, "score", "Скор: train и выбранный месяц")


SECTIONS = {
    "Качество": ["precision_recall", "auc", "fraud_rate"],
    "Поток": ["model_calls", "decision_shares", "flow_psi"],
    "Признаки": ["psi_timeline", "feature_table", "feature_stability", "distribution"],
    "Скор": ["score_stability"],
}
REGISTRY = {name: globals()[name] for names in SECTIONS.values() for name in names}
