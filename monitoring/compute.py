"""Расчёт метрик по витрине: по месяцам и выборкам, по продуктам и в целом."""
import numpy as np
import pandas as pd

from monitoring import advanced, stats
from monitoring.binning import FEATURE_BINS, SCORE_BINS, Binner

ALL = "Все продукты"
SCORE = "score"
DECISIONS = ["approve", "review"]
WINDOW_DAYS = 30


def is_mature(month: pd.Timestamp, report_date: pd.Timestamp, maturity_days: int) -> bool:
    """Таргет месяца созрел, если после его последнего дня прошло maturity_days."""
    return month + pd.offsets.MonthEnd(0) + pd.Timedelta(days=maturity_days) <= report_date


def slices(data: pd.DataFrame, report_date, maturity_days):
    """(period_type, period, segment, mature, строки): выборки, последние 30 дней и месяцы."""
    for part in ["train", "val", "test"]:
        rows = data[data.sample_part == part]
        if len(rows):
            yield "sample", None, part, True, rows
    start = report_date - pd.Timedelta(days=WINDOW_DAYS - 1)
    window = data[(data.event_time >= start) & (data.event_time < report_date + pd.Timedelta(days=1))]
    if len(window):
        # статусы считаются по окну: в начале месяца календарный месяц слишком мал
        yield "window", start, "prod" if "prod" in set(window.sample_part) else "test", False, window
    for month, rows in data.groupby(data.event_time.dt.to_period("M")):
        start = month.to_timestamp()
        parts = set(rows.sample_part.unique())
        segment = "prod" if "prod" in parts else "test" if "test" in parts else "train"
        yield "month", start, segment, is_mature(start, report_date, maturity_days), rows


def quality(rows: pd.DataFrame, cutoffs: dict):
    """Качество по размеченным строкам. Cut-off берётся из конфига по продукту."""
    labeled = rows[rows.target.notna()]
    if labeled.empty:
        return
    y = labeled.target.to_numpy(int)
    score = labeled.score.to_numpy(float)
    n = len(labeled)
    yield ("fraud_rate", y.mean(), *stats.wilson(y.sum(), n), n)
    yield ("roc_auc", *stats.roc_auc(y, score), n)
    yield ("pr_auc", *stats.pr_auc(y, score), n)
    flagged = score >= labeled.product_type.map(cutoffs).to_numpy(float)
    tp = int((flagged & (y == 1)).sum())
    for metric, base in [("precision", int(flagged.sum())), ("recall", int(y.sum()))]:
        if base:
            yield (metric, tp / base, *stats.wilson(tp, base), base)


def daily(data: pd.DataFrame, features: list, product: str) -> pd.DataFrame:
    """Операционные метрики по дням: вызовы, доля проверок, Hit Rate."""
    day = data.event_time.dt.normalize()
    grouped = data.groupby(day)
    calls = grouped.size()
    parts = grouped.sample_part.agg(lambda s: "prod" if "prod" in s.values else "test" if "test" in s.values else "train")

    def frame(metric, value, low=np.nan, high=np.nan, feature=""):
        return pd.DataFrame({"product": product, "period_type": "day", "period": calls.index,
                             "segment": parts.to_numpy(), "mature": False, "metric": metric, "feature": feature,
                             "value": np.asarray(value, float), "ci_low": low, "ci_high": high, "n": calls.to_numpy()})

    def share(metric, flags, feature=""):
        k = flags.groupby(day).sum()
        return frame(metric, k / calls, *stats.wilson(k, calls), feature=feature)

    frames = [frame("model_calls", calls), frame("unique_clients", grouped.client_id.nunique()),
              share("share_review", data.decision == "review")]
    frames += [share("hit_rate", data[name].notna(), name) for name in features]
    return pd.concat(frames, ignore_index=True)


def compute(data: pd.DataFrame, config: dict, report_date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает таблицы metrics и bins."""
    report_date = pd.Timestamp(report_date)
    data = data.copy()
    data["event_time"] = pd.to_datetime(data.event_time)
    kinds = {f["name"]: f["type"] for f in config["features"]}
    columns = {**kinds, SCORE: "numeric"}
    n_bins = {**{f["name"]: f.get("bins", FEATURE_BINS) for f in config["features"]}, SCORE: SCORE_BINS}

    metrics, bins = [], []
    data = data.join(advanced.strata(data, config["cutoffs"]))
    products = [ALL] + sorted(data.product_type.unique())
    train_all = data[data.sample_part == "train"]
    product_train = np.array([(train_all.product_type == p).sum() for p in products[1:]])

    for product in products:
        subset = data if product == ALL else data[data.product_type == product]
        train_mask = (subset.sample_part == "train").to_numpy()
        if not train_mask.any():
            raise ValueError(f"нет строк train для продукта {product}")

        binners = {name: Binner(subset[name][train_mask], kind, n_bins[name]) for name, kind in columns.items()}
        codes = pd.DataFrame(
            {name: binner.transform(subset[name]) for name, binner in binners.items()}, index=subset.index
        )
        codes["decision"] = subset.decision.map({d: i for i, d in enumerate(DECISIONS)})
        base = {name: np.bincount(codes[name][train_mask], minlength=len(b.labels)) for name, b in binners.items()}
        base_decision = np.bincount(codes.decision[train_mask], minlength=len(DECISIONS))
        active = {name: np.bincount(codes[name], minlength=len(b.labels)) > 0 for name, b in binners.items()}

        # отдельно от срезов: если свежих строк нет, окна за 30 дней тоже нет
        last_day = subset.event_time.max().normalize()
        metrics.append({"product": product, "period_type": "report", "period": report_date, "segment": "prod",
                        "mature": False, "metric": "data_age_days", "feature": "",
                        "value": float(max(0, (report_date - last_day).days)),
                        "ci_low": np.nan, "ci_high": np.nan, "n": len(subset)})

        for period_type, period, segment, mature, rows in slices(subset, report_date, config["target_maturity_days"]):
            key = {"product": product, "period_type": period_type, "period": period,
                   "segment": segment, "mature": mature}
            n = len(rows)

            def add(metric, value, low=np.nan, high=np.nan, size=n, feature=""):
                metrics.append({**key, "metric": metric, "feature": feature, "value": value,
                                "ci_low": low, "ci_high": high, "n": size})

            add("model_calls", n)
            if period_type == "month" and segment == "prod":
                # метки не нужны, поэтому считается и для незрелых месяцев
                for metric, value, low, high in advanced.expected(rows, subset[subset.sample_part == "test"]):
                    add(metric, value, low, high)
            if period_type != "sample" and not (rows.sample_part.isin(["train", "val"])).any():
                add("adversarial_auc", *advanced.adversarial(subset[train_mask], rows, config["features"]))
            add("unique_clients", rows.client_id.nunique())
            if period_type != "window":
                # незрелые месяцы тоже считаются, но в статусах не участвуют
                for metric, value, low, high, size in quality(rows, config["cutoffs"]):
                    add(metric, value, low, high, size)
                add("labeled_share", rows.target.notna().mean())

            decision = np.bincount(codes.decision.loc[rows.index], minlength=len(DECISIONS))
            low, high = stats.wilson(decision, n)
            for i, name in enumerate(DECISIONS):
                add(f"share_{name}", decision[i] / n, low[i], high[i])
            add("psi_decision", *stats.psi(decision, base_decision))
            if product == ALL:
                mix = np.array([(rows.product_type == p).sum() for p in products[1:]])
                low, high = stats.wilson(mix, n)
                for i, name in enumerate(products[1:]):
                    add("product_share", mix[i] / n, low[i], high[i], feature=name)
                add("psi_product", *stats.psi(mix, product_train))

            for name, binner in binners.items():
                size = len(binner.labels)
                bucket = codes[name].loc[rows.index].to_numpy()
                counts = np.bincount(bucket, minlength=size)
                add("psi", *stats.psi(counts, base[name]), feature=name)
                if name != SCORE:
                    filled = int(rows[name].notna().sum())
                    add("hit_rate", filled / n, *stats.wilson(filled, n), feature=name)

                labeled = rows.target.notna().to_numpy()
                n_labeled = np.bincount(bucket[labeled], minlength=size)
                n_bad = np.bincount(bucket[labeled], weights=rows.target.to_numpy(float)[labeled], minlength=size)
                low, high = stats.wilson(counts, n)
                risk, iv = advanced.bucket_risk(n_labeled, n_bad, active[name])
                if labeled.any():
                    add("iv", iv, size=int(n_labeled.sum()), feature=name)
                for i, label in enumerate(binner.labels):
                    bins.append({**key, "feature": name, "bin": label, "bin_order": i, "n": int(counts[i]),
                                 "n_labeled": int(n_labeled[i]), "n_bad": int(n_bad[i]),
                                 "share": counts[i] / n, "ci_low": low[i], "ci_high": high[i],
                                 **{column: values[i] for column, values in risk.items()}})

    features = list(kinds)
    days = [daily(data if p == ALL else data[data.product_type == p], features, p) for p in products]
    return pd.concat([pd.DataFrame(metrics), *days], ignore_index=True), pd.DataFrame(bins)
