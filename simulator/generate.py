"""Синтетические кредитные заявки для антифрод-модели.

2025-01..09  train/val (случайное деление 80/20)
2025-10..12  test (отложен по времени)
2026-01..    prod, с заранее известными сценариями дрифта

Сценарии:
  A (с 2026-05) у CashLoan постепенно растут суммы заявок: дрифт данных;
  B (с 2026-07) новая схема фрода через партнёрский канал: модель её не знает;
  C (с 2026-09) на mobile перестаёт заполняться device_age_days: падает Hit Rate.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder
from sqlalchemy import text

from monitoring.config import load_config
from monitoring.db import get_engine
from simulator import transactions

SEED = 42
START, END = "2025-01-01", "2026-12-27"
TEST_FROM, PROD_FROM = pd.Timestamp("2025-10-01"), pd.Timestamp("2026-01-01")
DRIFT_A, DRIFT_B, DRIFT_C = (pd.Timestamp(d) for d in ("2026-05-01", "2026-07-01", "2026-09-01"))

# заявок в месяц, медианная сумма, сдвиг логита фрода
PRODUCTS = {
    "CashLoan": (3000, 250_000, 0.0),
    "CreditCard": (2000, 100_000, 0.15),
    "Mortgage": (1000, 4_000_000, -0.35),
}


def generate_month(rng, month: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    month_end = min(month + pd.offsets.MonthEnd(0), end)
    days = (month_end - month).days + 1
    share_of_month = days / month.days_in_month
    frames = []
    for product, (volume, median_amount, shift) in PRODUCTS.items():
        n = int(volume * share_of_month * rng.uniform(0.95, 1.05))
        seconds = rng.integers(0, days * 86400, n)

        growth = 1.0
        if product == "CashLoan" and month >= DRIFT_A:
            months_passed = (month.year - DRIFT_A.year) * 12 + month.month - DRIFT_A.month + 1
            growth = 1 + min(0.12 * months_passed, 0.6)

        partner_share = 0.22 if month >= DRIFT_B else 0.12
        other = (1 - partner_share) / 0.88
        channel = rng.choice(
            ["web", "mobile", "branch", "partner"], n,
            p=[0.33 * other, 0.40 * other, 0.15 * other, partner_share],
        )
        df = pd.DataFrame({
            "event_time": month + pd.to_timedelta(seconds, unit="s"),
            "client_id": rng.integers(1, 400_000, n),
            "product_type": product,
            "loan_amount": np.round(rng.lognormal(np.log(median_amount * growth), 0.5, n), -2),
            "client_age": np.clip(rng.normal(38, 11, n), 18, 75).astype(int),
            "monthly_income": np.round(rng.lognormal(np.log(80_000), 0.45, n), -2),
            "applications_24h": rng.poisson(0.5, n),
            "device_age_days": np.round(rng.exponential(300, n)),
            "phone_age_days": np.round(rng.exponential(700, n)),
            "ip_risk_score": np.round(rng.beta(1.5, 8, n), 4),
            "distance_km": np.round(rng.exponential(30, n), 1),
            "channel": channel,
            "employment_type": rng.choice(
                ["salaried", "self_employed", "unemployed", "retired"], n, p=[0.68, 0.18, 0.06, 0.08]
            ),
        })

        # Истинный процесс фрода. Сумма берётся относительно исходной медианы,
        # поэтому инфляция сумм (сценарий A) слегка меняет и риск.
        logit = (
            -5.6 + shift
            + 0.75 * df.applications_24h
            + 1.3 * (df.device_age_days < 30)
            + 1.0 * (df.phone_age_days < 60)
            + 6.0 * df.ip_risk_score
            + 0.8 * (df.distance_km > 80)
            + 0.45 * np.log(df.loan_amount / median_amount)
            + 0.9 * (df.employment_type == "unemployed")
            + 0.4 * (df.channel == "partner")
            - 0.015 * (df.client_age - 38)
            + 0.8 * ((df.channel == "web") & (df.ip_risk_score > 0.3))
        )
        if month >= DRIFT_B:
            # новая схема: партнёрский канал, "старые" устройства, чистый IP
            scheme = (df.channel == "partner") & (df.device_age_days > 200) & (df.ip_risk_score < 0.2)
            logit = logit + 3.0 * scheme
        df["is_fraud"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

        # пропуски
        df.loc[rng.random(n) < 0.05, "monthly_income"] = np.nan
        device_missing = np.where((month >= DRIFT_C) & (df.channel == "mobile"), 0.55, 0.04)
        df.loc[rng.random(n) < device_missing, "device_age_days"] = np.nan
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def generate_data(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(END)
    data = pd.concat(
        [generate_month(rng, m, end) for m in pd.date_range(START, END, freq="MS")], ignore_index=True
    ).sort_values("event_time", ignore_index=True)
    data.insert(0, "request_id", np.arange(1, len(data) + 1))

    data["sample_part"] = "prod"
    data.loc[data.event_time < PROD_FROM, "sample_part"] = "test"
    dev = data.event_time < TEST_FROM
    data.loc[dev, "sample_part"] = np.where(rng.random(dev.sum()) < 0.8, "train", "val")
    return data


def train_and_score(data: pd.DataFrame, config: dict) -> pd.DataFrame:
    numeric = [f["name"] for f in config["features"] if f["type"] == "numeric"]
    categorical = [f["name"] for f in config["features"] if f["type"] == "categorical"]
    encoder = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical)],
        remainder="passthrough",
    )
    features = data[categorical + numeric]
    train = data.sample_part == "train"
    x_train = encoder.fit_transform(features[train])
    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=100,
        early_stopping=False, random_state=SEED,
    ).fit(x_train, data.is_fraud[train])

    data = data.copy()
    data["score"] = model.predict_proba(encoder.transform(features))[:, 1].round(6)
    review = data.product_type.map({p: c["review"] for p, c in config["cutoffs"].items()})
    reject = data.product_type.map({p: c["reject"] for p, c in config["cutoffs"].items()})
    data["decision"] = np.select([data.score >= reject, data.score >= review], ["reject", "review"], "approve")
    return data


def main():
    config = load_config("antifraud")
    data = train_and_score(generate_data(), config)

    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS raw"))
        data.to_sql("antifraud_applications", conn, schema="raw", if_exists="replace",
                    index=False, chunksize=5000, method="multi")
        conn.execute(text("CREATE INDEX ON raw.antifraud_applications (event_time)"))

    transactions.main()
    print(f"Записано строк: {len(data)}")
    print("\nКачество модели по выборкам:")
    for part in ["train", "val", "test", "prod"]:
        d = data[data.sample_part == part]
        print(f"  {part:5} n={len(d):6}  фрод={d.is_fraud.mean():.2%}  ROC AUC={roc_auc_score(d.is_fraud, d.score):.3f}")
    print("\nПо месяцам (все продукты):")
    for month, d in data.groupby(data.event_time.dt.to_period("M")):
        flagged = d.decision != "approve"
        print(f"  {month} n={len(d):5} фрод={d.is_fraud.mean():.2%} AUC={roc_auc_score(d.is_fraud, d.score):.3f}"
              f" проверка+отказ={flagged.mean():.1%} precision={d.is_fraud[flagged].mean():.1%}"
              f" recall={flagged[d.is_fraud == 1].mean():.1%}"
              f" hit(device)={d.device_age_days.notna().mean():.1%}")
    print("\nДоли решений по продуктам на test:")
    test = data[data.sample_part == "test"]
    print(pd.crosstab(test.product_type, test.decision, normalize="index").round(3).to_string())


if __name__ == "__main__":
    main()
