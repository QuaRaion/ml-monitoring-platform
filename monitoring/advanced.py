"""WoE/IV, ожидаемое против факта и детектор выборок (adversarial validation)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from monitoring import stats


def woe_iv(n_labeled, n_bad, n_boot=300, seed=0):
    """WoE = ln(доля good / доля bad) по бакетам и IV с интервалами.

    Пустые бакеты не участвуют; к счётчикам добавляется 0.5 против деления на ноль.
    """
    n_labeled, n_bad = np.asarray(n_labeled, float), np.asarray(n_bad, float)
    nan = np.full(len(n_labeled), np.nan)
    good, bad = n_labeled - n_bad, n_bad
    used = n_labeled > 0
    if good.sum() < 2 or bad.sum() < 2:
        return nan, nan, nan, (np.nan, np.nan, np.nan)

    def calc(g, b):
        g_share = (g + 0.5) / (g + 0.5).sum(axis=-1, keepdims=True)
        b_share = (b + 0.5) / (b + 0.5).sum(axis=-1, keepdims=True)
        woe = np.log(g_share / b_share)
        return woe, np.sum((g_share - b_share) * woe, axis=-1)

    woe_used, iv = calc(good[used], bad[used])
    half = stats.Z * np.sqrt(1 / (good[used] + 0.5) + 1 / (bad[used] + 0.5))
    woe, low, high = nan.copy(), nan.copy(), nan.copy()
    woe[used], low[used], high[used] = woe_used, woe_used - half, woe_used + half

    counts = np.concatenate([good[used], bad[used]])
    sample = np.random.default_rng(seed).multinomial(int(counts.sum()), counts / counts.sum(), n_boot)
    boot = calc(sample[:, : used.sum()], sample[:, used.sum():])[1]
    # бутстрап смещён вверх, поэтому «basic»-интервал, как для PSI
    iv_low, iv_high = 2 * iv - np.quantile(boot, [0.975, 0.025])
    return woe, low, high, (float(iv), float(max(0, min(iv_low, iv))), float(max(iv_high, iv)))


def strata(data: pd.DataFrame, cutoffs: dict) -> pd.DataFrame:
    """Страта = продукт × интервал скора. Границы: децили train и cut-off'ы продукта."""
    result = pd.DataFrame(index=data.index, columns=["stratum", "review", "reject"])
    for product, rows in data.groupby("product_type"):
        cut = cutoffs[product]
        train = rows.score[rows.sample_part == "train"]
        edges = np.unique(np.r_[np.quantile(train, np.linspace(0.1, 0.9, 9)), cut["review"], cut["reject"]])
        code = np.searchsorted(edges, rows.score.to_numpy(), side="right")
        result.loc[rows.index, "stratum"] = [f"{product}|{c}" for c in code]
        result.loc[rows.index, "review"] = (rows.score >= cut["review"]).to_numpy()
        result.loc[rows.index, "reject"] = (rows.score >= cut["reject"]).to_numpy()
    return result.astype({"review": bool, "reject": bool})


def expected(period: pd.DataFrame, test: pd.DataFrame, n_sim=1000, seed=0):
    """Что было бы в периоде, если доля фрода в каждой страте осталась как на test.

    period и test содержат колонки stratum, review, reject (у test ещё target).
    Интервал предсказательный: учитывает неопределённость test и самого периода.
    """
    groups = period.groupby("stratum").agg(n=("review", "size"), review=("review", "first"), reject=("reject", "first"))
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
        for level in ["review", "reject"]:
            flagged = groups[level].to_numpy(bool)
            caught = bads[..., flagged].sum(axis=-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                yield f"precision_{level}", caught / n[flagged].sum()
                yield f"recall_{level}", caught / total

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
