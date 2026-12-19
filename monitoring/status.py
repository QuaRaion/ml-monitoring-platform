"""Статусы: последние 30 дней по дрифту, последний созревший месяц по качеству."""
import pandas as pd

ORDER = ["ok", "warning", "critical"]


def level(value: float, limits: dict) -> str:
    if value >= limits["critical"]:
        return "critical"
    return "warning" if value >= limits["warning"] else "ok"


def evaluate(metrics: pd.DataFrame, config: dict) -> pd.DataFrame:
    thresholds = config["thresholds"]
    rows = []
    for product, data in metrics.groupby("product"):
        months = data[data.period_type == "month"]
        current = data[data.period_type == "window"]
        samples = data[data.period_type == "sample"].set_index(["segment", "metric", "feature"]).value

        def add(check, feature, value, limits, period):
            rows.append({"product": product, "check": check, "feature": feature, "period": period,
                         "value": value, "status": level(value, limits)})

        for r in data[data.metric == "data_age_days"].itertuples():
            add("data_age_days", "", r.value, thresholds["data_age_days"], r.period)
        for r in current[current.metric == "psi"].dropna(subset=["value"]).itertuples():
            add("psi", r.feature, r.value, thresholds["psi"], r.period)
        for r in current[current.metric == "hit_rate"].itertuples():
            add("hit_rate_drop", r.feature, samples[("train", "hit_rate", r.feature)] - r.value,
                thresholds["hit_rate_drop"], r.period)
        for r in current[current.metric == "adversarial_auc"].dropna(subset=["value"]).itertuples():
            add("adversarial_auc", "", r.value, thresholds["adversarial_auc"], r.period)
        auc = months[(months.metric == "roc_auc") & months.value.notna() & months.mature.astype(bool)].sort_values("period")
        if len(auc) and ("test", "roc_auc", "") in samples.index:
            last = auc.iloc[-1]
            add("auc_drop", "", samples[("test", "roc_auc", "")] - last.value, thresholds["auc_drop"], last.period)
    return pd.DataFrame(rows)


def worst(statuses) -> str:
    return max(statuses, key=ORDER.index, default="ok")
