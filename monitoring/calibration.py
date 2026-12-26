"""Линейность логитов: насколько скор соответствует фактическим шансам фрода."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative
from scipy.special import expit, logit
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def score_edges(scores, n_bins=10):
    """Внутренние границы бакетов: квантили скора."""
    return np.unique(np.quantile(scores, np.linspace(0, 1, n_bins + 1)[1:-1]))


def logit_buckets(data: pd.DataFrame, edges) -> pd.DataFrame:
    """Логит среднего скора и эмпирический логит с 95% интервалом в каждом бакете.

    Эмпирический логит = ln((bad + 0.5) / (good + 0.5)), интервал Джеффриса для
    доли переведён в логиты: оба конечны, даже если фрода в бакете нет.
    """
    groups = data.groupby(np.searchsorted(edges, data.score, side="right"))
    result = groups.agg(score=("score", "mean"), n=("target", "size"), bad=("target", "sum"))
    a, b = result.bad + 0.5, result.n - result.bad + 0.5
    return result.assign(predicted=logit(result.score.clip(EPS, 1 - EPS)), actual=np.log(a / b),
                         low=logit(beta.ppf(0.025, a, b)), high=logit(beta.ppf(0.975, a, b)))


def calibration_line(data: pd.DataFrame) -> tuple[float, float]:
    """Наклон и сдвиг: logit(P(фрод)) = сдвиг + наклон * logit(скор). Идеал: 1 и 0."""
    x = logit(data.score.clip(EPS, 1 - EPS)).to_numpy().reshape(-1, 1)
    model = LogisticRegression(penalty=None).fit(x, data.target.astype(int))
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def logit_figure(current: pd.DataFrame, reference: pd.DataFrame) -> go.Figure:
    """Бакеты — децили скора на train, одни и те же для train и периода."""
    fig = go.Figure()
    edges = score_edges(reference.score)
    bounds, heights = [], []
    for name, data, color in [("train", reference, qualitative.Plotly[0]), ("period", current, qualitative.Plotly[1])]:
        data = data[data.target.notna()]
        if data.target.nunique() < 2:
            continue
        b = logit_buckets(data, edges)
        slope, intercept = calibration_line(data)
        bounds += [b.predicted.min(), b.predicted.max()]
        heights += [b.actual.min() - 1.5, b.high.max() + 0.3]
        fig.add_scatter(
            x=b.predicted, y=b.actual, name=name, mode="markers", marker={"color": color, "size": 8}, legendgroup=name,
            error_y={"type": "data", "array": b.high - b.actual, "arrayminus": b.actual - b.low, "color": color},
            customdata=np.c_[b.score, b.bad / b.n, expit(b.low), expit(b.high), b.n],
            hovertemplate="score %{customdata[0]:.2%}, bad rate %{customdata[1]:.2%} "
                          "[%{customdata[2]:.2%}; %{customdata[3]:.2%}] 95% CI, n=%{customdata[4]:.0f}",
        )
        x = np.array([b.predicted.min(), b.predicted.max()])
        fig.add_scatter(x=x, y=intercept + slope * x, mode="lines", line={"color": color}, legendgroup=name,
                        name=f"{name} fit: slope {slope:.2f}, intercept {intercept:+.2f}", hoverinfo="skip")
    if bounds:
        diagonal = [min(bounds), max(bounds)]
        fig.add_scatter(x=diagonal, y=diagonal, name="ideal: slope 1, intercept 0", mode="lines",
                        line={"dash": "dash", "color": "gray"}, hoverinfo="skip")
        # в бакете без фрода нижняя граница уходит далеко вниз и сжала бы весь график
        fig.update_yaxes(range=[min(heights), max(heights)])
    fig.update_layout(title="Log-Odds Calibration / Linearity Plot <br>(score, train vs period)")
    fig.update_xaxes(title="Predicted logit: ln(p / (1 - p))")
    fig.update_yaxes(title="Empirical logit, 95% CI")
    return fig
