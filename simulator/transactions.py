"""Второй набор синтетических данных: операции по картам.

Дрифт с 2026-08: растут суммы онлайн-покупок, растёт доля онлайна.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sqlalchemy import text

from monitoring.config import load_config
from monitoring.db import get_engine

SEED = 7
CATEGORIES = ["grocery", "online", "travel", "electronics", "other"]


def generate_data(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-27")
    n = 90_000
    event_time = start + pd.to_timedelta(np.sort(rng.integers(0, (end - start).days * 86400 + 86400, n)), unit="s")
    drift = event_time >= pd.Timestamp("2026-08-01")
    category = np.where(drift,
                        rng.choice(CATEGORIES, n, p=[0.25, 0.45, 0.06, 0.10, 0.14]),
                        rng.choice(CATEGORIES, n, p=[0.40, 0.25, 0.08, 0.12, 0.15]))
    amount = rng.lognormal(np.log(1500), 0.9, n) * np.where(drift & (category == "online"), 2.2, 1.0)
    data = pd.DataFrame({
        "tx_id": np.arange(1, n + 1),
        "tx_time": event_time,
        "client_id": rng.integers(1, 20_000, n),
        "card_type": rng.choice(["CreditCard", "DebitCard"], n, p=[0.4, 0.6]),
        "amount": np.round(amount, 2),
        "hour": event_time.hour,
        "tx_count_1h": rng.poisson(0.4, n),
        "merchant_category": category,
        "is_foreign": np.where(rng.random(n) < 0.07, "yes", "no"),
    })
    logit = (-5.0 + 0.9 * data.tx_count_1h + 1.6 * (data.is_foreign == "yes") + 0.9 * (data.merchant_category == "online")
             + 1.0 * (data.hour < 6) + 0.5 * np.log(data.amount / 1500))
    data["is_fraud"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    data["sample_part"] = "prod"
    data.loc[data.tx_time < "2026-01-01", "sample_part"] = "test"
    dev = data.tx_time < "2025-10-01"
    data.loc[dev, "sample_part"] = np.where(rng.random(dev.sum()) < 0.8, "train", "val")
    return data


def main():
    cutoffs = load_config("card_transactions")["cutoffs"]
    data = generate_data()
    features = data[["amount", "hour", "tx_count_1h"]].assign(
        merchant_category=data.merchant_category.map(CATEGORIES.index), is_foreign=(data.is_foreign == "yes").astype(int))
    train = data.sample_part == "train"
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=100,
                                           early_stopping=False, random_state=SEED)
    model.fit(features[train], data.is_fraud[train])
    data["score"] = model.predict_proba(features)[:, 1].round(6)
    review = data.card_type.map({p: c["review"] for p, c in cutoffs.items()})
    reject = data.card_type.map({p: c["reject"] for p, c in cutoffs.items()})
    data["decision"] = np.select([data.score >= reject, data.score >= review], ["reject", "review"], "approve")

    with get_engine().begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS raw"))
        data.to_sql("card_transactions", conn, schema="raw", if_exists="replace",
                    index=False, chunksize=5000, method="multi")
    print(f"Операций по картам: {len(data)}")
