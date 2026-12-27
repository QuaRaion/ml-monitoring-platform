"""Третий набор синтетических данных: рассрочки в магазинах.

Дрифта нет, модель хорошая. Фрод подтверждается не сразу: у каждого случая есть
дата подтверждения, до 120 дней после заявки. Поэтому в свежих месяцах часть
фрода ещё неизвестна и Bad Rate занижен.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sqlalchemy import text

from monitoring.config import load_config
from monitoring.db import get_engine

SEED = 11
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-27")
SHOPS = ["electronics", "furniture", "clothes", "jewelry"]
DELIVERY = ["pickup", "courier", "post"]
NUMERIC = ["amount", "client_age", "device_age_days", "sim_age_days", "requests_7d"]


def generate_data(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 170_000
    created_at = START + pd.to_timedelta(np.sort(rng.integers(0, ((END - START).days + 1) * 86400, n)), unit="s")
    data = pd.DataFrame({
        "application_id": np.arange(1, n + 1),
        "created_at": created_at,
        "client_id": rng.integers(1, 300_000, n),
        "product": rng.choice(["Installment", "PosLoan"], n, p=[0.45, 0.55]),
        "amount": np.round(rng.lognormal(np.log(40_000), 0.6, n), -2),
        "client_age": np.clip(rng.normal(38, 11, n), 18, 75).round(),
        "device_age_days": rng.exponential(400, n).round(),
        "sim_age_days": rng.exponential(900, n).round(),
        "requests_7d": rng.poisson(0.8, n),
        "shop_category": rng.choice(SHOPS, n, p=[0.45, 0.25, 0.20, 0.10]),
        "delivery_type": rng.choice(DELIVERY, n, p=[0.50, 0.35, 0.15]),
    })
    logit = (-8.0 + 1.3 * data.requests_7d + 4.2 * (data.device_age_days < 30) + 3.6 * (data.sim_age_days < 60)
             + 0.9 * (data.shop_category == "electronics") + 1.6 * (data.shop_category == "jewelry")
             + 0.9 * (data.delivery_type == "courier") + 1.2 * np.log(data.amount / 40_000)
             - 0.03 * (data.client_age - 38))
    fraud = rng.random(n) < 1 / (1 + np.exp(-logit))
    delay_days = np.minimum(rng.gamma(2.0, 25.0, n), 119)
    data["fraud_confirmed_at"] = (data.created_at + pd.to_timedelta(delay_days, unit="D")).dt.floor("s").where(fraud)

    for column, share in [("device_age_days", 0.03), ("sim_age_days", 0.02)]:
        data.loc[rng.random(n) < share, column] = np.nan

    data["sample_part"] = "prod"
    data.loc[data.created_at < "2026-01-01", "sample_part"] = "test"
    dev = data.created_at < "2025-10-01"
    data.loc[dev, "sample_part"] = np.where(rng.random(dev.sum()) < 0.8, "train", "val")
    return data


def main():
    cutoffs = load_config("model3")["cutoffs"]
    data = generate_data()
    target = data.fraud_confirmed_at.notna()
    features = data[NUMERIC].assign(shop=data.shop_category.map(SHOPS.index), delivery=data.delivery_type.map(DELIVERY.index))
    train = data.sample_part == "train"
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=100,
                                           early_stopping=False, random_state=SEED).fit(features[train], target[train])
    data["score"] = model.predict_proba(features)[:, 1].round(6)
    data["decision"] = np.where(data.score >= data["product"].map(cutoffs), "review", "approve")

    with get_engine().begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS raw"))
        data.to_sql("pos_applications", conn, schema="raw", if_exists="replace",
                    index=False, chunksize=5000, method="multi")
    print(f"Рассрочек: {len(data)}")
    for part in ["train", "test", "prod"]:
        rows = data.sample_part == part
        print(f"  {part:5} фрод={target[rows].mean():.2%} ROC AUC={roc_auc_score(target[rows], data.score[rows]):.3f} "
              f"на проверку={(data.decision[rows] == 'review').mean():.1%}")


if __name__ == "__main__":
    main()
