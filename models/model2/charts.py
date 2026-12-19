import numpy as np
import plotly.graph_objects as go


def gain_chart(current, reference, metrics):
    """Какую долю фрода ловим, проверяя X% операций с самым высоким скором."""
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
    fig.update_xaxes(title="Share of transactions, highest score first", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Share of fraud caught", tickformat=".0%", range=[0, 1.02])
    return fig


def amount_by_hour(current, reference, metrics):
    fig = go.Figure()
    for name, data in [("train", reference), ("period", current)]:
        median = data.groupby("hour").amount.median()
        fig.add_scatter(x=median.index, y=median.values, name=name, mode="lines+markers")
    fig.update_layout(title="Median amount by hour <br>(train vs period)")
    return fig
