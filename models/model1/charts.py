"""Кастомные графики модели.

Функция получает (current, reference, metrics) и возвращает фигуру Plotly:
current — витрина за выбранный период, reference — строки train (обе с учётом
выбранного продукта), metrics — история метрик.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from monitoring.stats import wilson


def gain_chart(current, reference, metrics):
    """Какую долю фрода ловим, проверяя X% заявок с самым высоким скором."""
    fig = go.Figure()
    for name, data in [("train", reference), ("period", current)]:
        target = data[data.target.notna()].sort_values("score", ascending=False).target.to_numpy(float)
        if target.sum():
            points = np.linspace(0, len(target), 101).astype(int)
            caught = np.r_[0, target.cumsum()][points] / target.sum()
            fig.add_scatter(x=points / len(target), y=caught, name=name, mode="lines",
                            hovertemplate="%{y:.1%} of fraud")
    fig.add_scatter(x=[0, 1], y=[0, 1], name="random", mode="lines", line={"dash": "dash", "color": "gray"},
                    hoverinfo="skip")
    fig.update_layout(title="Gain Chart by score <br>(train vs period)")
    fig.update_xaxes(title="Share of applications, highest score first", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Share of fraud caught", tickformat=".0%", range=[0, 1.02])
    return fig


def fraud_by_age(current, reference, metrics):
    groups, labels = [17, 25, 35, 45, 55, 100], ["18–25", "26–35", "36–45", "46–55", "56+"]
    fig = go.Figure()
    for name, data in [("train", reference), ("period", current)]:
        data = data[data.target.notna()]
        stats = data.target.groupby(pd.cut(data.client_age, groups, labels=labels), observed=False).agg(["sum", "count"])
        rate = stats["sum"] / stats["count"]
        low, high = wilson(stats["sum"], stats["count"])
        fig.add_bar(x=labels, y=rate, name=name,
                    error_y={"type": "data", "array": high - rate, "arrayminus": rate - low})
    fig.update_layout(title="Bad Rate by client age <br>(train vs period)")
    fig.update_yaxes(tickformat=".1%")
    return fig
