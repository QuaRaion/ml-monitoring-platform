"""Бакеты: границы определяются на train и дальше не меняются."""
import numpy as np
import pandas as pd

MISSING, OTHER = "нет значения", "другое"


def _fmt(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ") if abs(x) >= 1000 else f"{x:.3g}"


class Binner:
    def __init__(self, train: pd.Series, kind: str, n_bins: int = 10):
        self.kind = kind
        if kind == "numeric":
            values = train.dropna().astype(float)
            quantiles = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]) if len(values) else []
            cuts = np.unique(quantiles)
            # граница, равная минимуму, дала бы пустой первый бакет
            self.cuts = cuts[cuts > values.min()] if len(values) else cuts
            edges = [_fmt(c) for c in self.cuts]
            if not edges:
                self.labels = ["все значения"]
            else:
                self.labels = [f"< {edges[0]}"]
                self.labels += [f"{a} – {b}" for a, b in zip(edges, edges[1:])]
                self.labels += [f"≥ {edges[-1]}"]
        else:
            self.labels = sorted(train.dropna().astype(str).unique()) + [OTHER]
        self.labels = self.labels + [MISSING]

    def transform(self, values: pd.Series) -> np.ndarray:
        """Номер бакета для каждого значения; последний номер — пропуски."""
        missing = values.isna().to_numpy()
        if self.kind == "numeric":
            codes = np.searchsorted(self.cuts, values.astype(float).to_numpy(), side="right")
        else:
            known = {label: i for i, label in enumerate(self.labels[:-2])}
            codes = values.astype(str).map(known).fillna(len(self.labels) - 2).to_numpy()
        return np.where(missing, len(self.labels) - 1, codes).astype(int)
