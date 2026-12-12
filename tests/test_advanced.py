import numpy as np
import pandas as pd
import pytest

from monitoring import advanced


def test_woe_and_iv():
    # бакет 0: 900 good / 10 bad; бакет 1: 100 good / 90 bad; бакет 2 пустой
    woe, low, high, (iv, iv_low, iv_high) = advanced.woe_iv([910, 190, 0], [10, 90, 0])
    assert woe[0] > 0 > woe[1] and np.isnan(woe[2])
    assert woe[0] == pytest.approx(np.log(0.9 / 0.1), abs=0.1)
    assert iv == pytest.approx((0.9 - 0.1) * np.log(9) + (0.1 - 0.9) * np.log(1 / 9), rel=0.05)
    assert low[0] < woe[0] < high[0] and iv_low <= iv <= iv_high


def test_expected_matches_test_rates():
    test = pd.DataFrame({"stratum": ["a"] * 1000 + ["b"] * 1000, "review": [False] * 1000 + [True] * 1000,
                         "reject": False, "target": [1] * 10 + [0] * 990 + [1] * 200 + [0] * 800})
    values = {name: (value, low, high) for name, value, low, high in advanced.expected(test, test)}
    value, low, high = values["expected_fraud_rate"]
    assert value == pytest.approx(0.105, abs=0.002) and low < 0.105 < high
    assert values["expected_precision_review"][0] == pytest.approx(0.2, abs=0.003)
    assert values["expected_recall_review"][0] == pytest.approx(200 / 210, abs=0.01)
    assert "expected_precision_reject" not in values  # отказов нет, делить не на что


def test_adversarial_separates_only_different_samples():
    rng = np.random.default_rng(0)
    features = [{"name": "x", "type": "numeric"}, {"name": "c", "type": "categorical"}]

    def sample(shift):
        return pd.DataFrame({"x": rng.normal(shift, 1, 2000), "c": rng.choice(["a", "b"], 2000)})

    same, _ = advanced.adversarial(sample(0), sample(0), features)
    moved, importance = advanced.adversarial(sample(0), sample(1), features)
    assert abs(same[0] - 0.5) < 0.04
    assert moved[0] > 0.7 and importance["x"] > importance["c"]
