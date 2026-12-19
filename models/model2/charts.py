import plotly.graph_objects as go


def amount_by_hour(current, reference, metrics):
    fig = go.Figure()
    for name, data in [("train", reference), ("period", current)]:
        median = data.groupby("hour").amount.median()
        fig.add_scatter(x=median.index, y=median.values, name=name, mode="lines+markers")
    fig.update_layout(title="Median amount by hour <br>(train vs period)")
    return fig
