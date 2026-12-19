"""WoE/IV, ожидаемое против факта и детектор выборок (adversarial validation)."""
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from monitoring import stats


BUCKET_ALPHA = 0.32  # интервалы WoE и Bad Rate — 68%, как в plot_stab


def avoid_null(total, bad):
    """Псевдособытия вместо нулей: 0.5 плохих там, где их не было."""
    total, bad = np.asarray(total, float).copy(), np.asarray(bad, float).copy()
    zero = (total == 0) | (bad == 0)
    total[zero] = np.maximum(total[zero], 1)
    bad[zero] = np.minimum(np.maximum(bad[zero], 0.5), total[zero] - 0.75)
    return total, bad


def bucket_risk(n_labeled, n_bad, active=None):
    """Bad Rate и WoE бакетов с интервалами и IV периода (расчёт StabPlotWoE).

    WoE = logit(Bad Rate бакета) - logit(Bad Rate периода): больше нуля — риск
    выше среднего. Интервал Bad Rate — Клоппера–Пирсона, WoE получается из его
    границ. active отмечает бакеты, которые вообще встречаются в данных: только
    они входят в IV.
    """
    n_labeled, n_bad = np.asarray(n_labeled, float), np.asarray(n_bad, float)
    names = ["bad_rate", "bad_low", "bad_high", "woe", "woe_low", "woe_high"]
    if n_labeled.sum() == 0:
        return {name: np.full(len(n_labeled), np.nan) for name in names}, np.nan
    active = n_labeled > 0 if active is None else np.asarray(active, bool)
    total, bad = avoid_null(n_labeled, n_bad)
    (total_all,), (bad_all,) = avoid_null([n_labeled.sum()], [n_bad.sum()])

    with np.errstate(divide="ignore", invalid="ignore"):
        rate = bad / total
        low = beta.ppf(BUCKET_ALPHA / 2, bad, total - bad + 1)
        high = beta.ppf(1 - BUCKET_ALPHA / 2, bad + 1, total - bad)
        offset = logit(bad_all / total_all)
        values = [rate, low, high, logit(rate) - offset, logit(low) - offset, logit(high) - offset]
        bad_share = bad / bad_all
        good_share = (total - bad) / (total_all - bad_all)
        iv = np.sum(((bad_share - good_share) * np.log(bad_share / good_share))[active])

    # бакеты без размеченных строк не рисуются; бесконечности (все строки — фрод) тоже
    result = {name: np.where((n_labeled > 0) & np.isfinite(v), v, np.nan) for name, v in zip(names, values)}
    return result, float(iv) if np.isfinite(iv) else np.nan


def strata(data: pd.DataFrame, cutoffs: dict) -> pd.DataFrame:
    """Страта = продукт × интервал скора. Границы: децили train и cut-off продукта."""
    result = pd.DataFrame(index=data.index, columns=["stratum", "flagged"])
    for product, rows in data.groupby("product_type"):
        cut = cutoffs[product]
        train = rows.score[rows.sample_part == "train"]
        edges = np.unique(np.r_[np.quantile(train, np.linspace(0.1, 0.9, 9)), cut])
        code = np.searchsorted(edges, rows.score.to_numpy(), side="right")
        result.loc[rows.index, "stratum"] = [f"{product}|{c}" for c in code]
        result.loc[rows.index, "flagged"] = (rows.score >= cut).to_numpy()
    return result.astype({"flagged": bool})


def expected(period: pd.DataFrame, test: pd.DataFrame, n_sim=1000, seed=0):
    """Что было бы в периоде, если доля фрода в каждой страте осталась как на test.

    period и test содержат колонки stratum и flagged (у test ещё target).
    Интервал предсказательный: учитывает неопределённость test и самого периода.
    """
    groups = period.groupby("stratum").agg(n=("flagged", "size"), flagged=("flagged", "first"))
    observed = test.groupby("stratum").target.agg(["sum", "count"]).reindex(groups.index).fillna(0)
    prior = test.target.mean()
    bad = observed["sum"].to_numpy(float) + prior
    good = (observed["count"] - observed["sum"]).to_numpy(float) + 1 - prior
    n = groups.n.to_numpy()
    rng = np.random.default_rng(seed)
    rates = rng.beta(bad, good, (n_sim, len(n)))
    simulated = rng.binomial(n, rates)
    mean = n * bad / (bad + good)

    def metrics(bads):
        total = bads.sum(axis=-1)
        yield "fraud_rate", total / n.sum()
        flagged = groups.flagged.to_numpy(bool)
        caught = bads[..., flagged].sum(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            yield "precision", caught / n[flagged].sum()
            yield "recall", caught / total

    for (name, value), (_, sample) in zip(metrics(mean), metrics(simulated)):
        if np.isfinite(value):
            low, high = np.nanquantile(sample, [0.025, 0.975])
            yield f"expected_{name}", float(value), float(low), float(high)


def adversarial(reference: pd.DataFrame, current: pd.DataFrame, features: list, max_rows=4000, seed=0):
    """ROC AUC модели, отличающей reference от current, на отложенных фолдах.

    Около 0.5: выборки неразличимы. Возвращает ((auc, low, high), важности).
    Важность — падение AUC при перемешивании признака на отложенном фолде.
    """
    rng = np.random.default_rng(seed)
    size = min(len(reference), len(current), max_rows)
    if size < 100:
        return (np.nan, np.nan, np.nan), {}
    names = [f["name"] for f in features]
    data = pd.concat([reference[names].iloc[rng.choice(len(reference), size, replace=False)],
                      current[names].iloc[rng.choice(len(current), size, replace=False)]], ignore_index=True)
    categorical = [f["type"] == "categorical" for f in features]
    for feature in features:
        if feature["type"] == "categorical":
            data[feature["name"]] = data[feature["name"]].astype("category").cat.codes
    x = data.to_numpy(float)
    y = np.repeat([0, 1], size)

    predictions = np.zeros(len(y))
    importance = np.zeros(len(names))
    for train, test in StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y):
        model = HistGradientBoostingClassifier(
            max_iter=40, max_depth=3, learning_rate=0.1, min_samples_leaf=50,
            categorical_features=categorical, early_stopping=False, random_state=seed,
        ).fit(x[train], y[train])
        predictions[test] = model.predict_proba(x[test])[:, 1]
        base = stats.roc_auc(y[test], predictions[test])[0]
        for i in range(len(names)):
            shuffled = x[test].copy()
            shuffled[:, i] = rng.permutation(shuffled[:, i])
            importance[i] += (base - stats.roc_auc(y[test], model.predict_proba(shuffled)[:, 1])[0]) / 3
    return stats.roc_auc(y, predictions), dict(zip(names, importance))
