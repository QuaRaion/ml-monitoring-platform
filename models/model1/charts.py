"""Кастомные графики модели.

Функция получает (current, reference, metrics) и возвращает фигуру Plotly:
current — витрина за выбранный период, reference — строки train (обе с учётом
выбранного продукта), metrics — история метрик.
"""
import pandas as pd
import plotly.graph_objects as go

from monitoring.calibration import logit_figure
from monitoring.stats import wilson


def logit_linearity(current, reference, metrics):
    """Предсказанный логит против эмпирического по бакетам скора."""
    return logit_figure(current, reference)


def fraud_by_age(current, reference, metrics):
    groups, labels = [17, 25, 35, 45, 55, 100], ["18–25", "26–35", "36–45", "46–55", "56+"]
    fig = go.Figure()
    for name, data in [("train", reference), ("period", current)]:
        data = data[data.target.notna()]
        stats = data.target.groupby(pd.cut(data.client_age, groups, labels=labels), observed=False).agg(["sum", "count"])
        rate = stats["sum"] / stats["count"]
        low, high = wilson(stats["sum"], stats["count"])
        fig.add_bar(x=labels, y=rate, name=name, hovertemplate="%{fullData.name}<br>%{x}: <b>%{y:.1%}</b><extra></extra>",
                    error_y={"type": "data", "array": high - rate, "arrayminus": rate - low})
    fig.update_layout(title="Bad Rate by client age <br>(train vs period)")
    fig.update_yaxes(tickformat=".1%")
    return fig
