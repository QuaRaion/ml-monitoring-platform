"""Статистики и 95% доверительные интервалы."""
import numpy as np
from scipy.stats import rankdata

Z = 1.959964
EPS = 1e-4  # пол для долей, чтобы логарифм не уходил в бесконечность


def wilson(k, n):
    """Интервал Уилсона для доли k/n."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        denom = 1 + Z**2 / n
        center = (p + Z**2 / (2 * n)) / denom
        half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / denom
    return np.clip(center - half, 0, 1), np.clip(center + half, 0, 1)


def _psi_from_shares(actual, expected):
    a, e = np.clip(actual, EPS, None), np.clip(expected, EPS, None)
    return np.sum((a - e) * np.log(a / e), axis=-1)


def psi(actual_counts, expected_counts, n_boot=500, seed=0):
    """PSI и его интервал. Возвращает (значение, нижняя, верхняя граница).

    Бутстрап по счётчикам бакетов с поправкой на смещение: на ресемплах PSI
    систематически больше исходного, поэтому берётся «basic»-интервал.
    """
    actual = np.asarray(actual_counts, float)
    expected = np.asarray(expected_counts, float)
    n, m = actual.sum(), expected.sum()
    if n == 0 or m == 0:
        return np.nan, np.nan, np.nan
    p, q = actual / n, expected / m
    value = float(_psi_from_shares(p, q))
    rng = np.random.default_rng(seed)
    sample = _psi_from_shares(rng.multinomial(int(n), p, n_boot) / n, q)
    low, high = 2 * value - np.quantile(sample, [0.975, 0.025])
    return value, float(max(0, min(low, value))), float(max(high, value))


def roc_auc(y, score):
    """ROC AUC и интервал по Делонгу."""
    y, score = np.asarray(y), np.asarray(score, float)
    pos, neg = score[y == 1], score[y == 0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return np.nan, np.nan, np.nan
    ranks = rankdata(np.concatenate([pos, neg]))
    v_pos = (ranks[:m] - rankdata(pos)) / n
    v_neg = 1 - (ranks[m:] - rankdata(neg)) / m
    auc = v_pos.mean()
    half = Z * np.sqrt(v_pos.var(ddof=1) / m + v_neg.var(ddof=1) / n)
    return float(auc), float(max(0, auc - half)), float(min(1, auc + half))


def _average_precision(y_sorted, weights, ends):
    """AP по данным, отсортированным по убыванию скора; ends: концы групп равных скоров."""
    tp = np.cumsum(y_sorted * weights)[ends]
    total = np.cumsum(weights)[ends]
    if tp[-1] == 0:
        return np.nan
    precision = tp / np.maximum(total, 1)
    return float(np.sum(np.diff(tp, prepend=0) * precision) / tp[-1])


def pr_auc(y, score, n_boot=200, seed=0):
    """PR AUC (average precision) и бутстрап-интервал."""
    y, score = np.asarray(y, float), np.asarray(score, float)
    if y.sum() < 2:
        return np.nan, np.nan, np.nan
    order = np.argsort(-score, kind="stable")
    y, score = y[order], score[order]
    ends = np.append(np.flatnonzero(np.diff(score)), len(score) - 1)
    value = _average_precision(y, np.ones_like(y), ends)
    rng = np.random.default_rng(seed)
    probs = np.full(len(y), 1 / len(y))
    sample = [_average_precision(y, rng.multinomial(len(y), probs), ends) for _ in range(n_boot)]
    low, high = np.nanquantile(sample, [0.025, 0.975])
    return value, float(low), float(high)
