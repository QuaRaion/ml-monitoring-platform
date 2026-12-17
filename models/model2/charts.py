import plotly.graph_objects as go


def amount_by_hour(current, reference, metrics):
    fig = go.Figure()
    for name, data in [("train", reference), ("выбранный период", current)]:
        median = data.groupby("hour").amount.median()
        fig.add_scatter(x=median.index, y=median.values, name=name, mode="lines+markers")
    fig.update_layout(title="Кастомный: медианная сумма операции по часам")
    return fig
