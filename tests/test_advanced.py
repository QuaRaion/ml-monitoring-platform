import numpy as np
import pandas as pd
import pytest

from monitoring import advanced


def test_bucket_risk_matches_plot_stab():
    # бакет 0: 10 из 910, бакет 1: 90 из 190, бакет 2 пустой и неактивный
    risk, iv = advanced.bucket_risk([910, 190, 0], [10, 90, 0], [True, True, False])
    offset = np.log(100 / 1000)
    assert risk["woe"][0] == pytest.approx(np.log(10 / 900) - offset)
    assert risk["woe"][1] == pytest.approx(np.log(90 / 100) - offset) and risk["woe"][1] > 0
    assert np.isnan(risk["woe"][2])
    assert risk["bad_low"][1] < risk["bad_rate"][1] < risk["bad_high"][1]
    assert iv == pytest.approx((0.1 - 0.9) * np.log(0.1 / 0.9) + (0.9 - 0.1) * np.log(0.9 / 0.1))


def test_bucket_risk_without_bad_uses_pseudo_events():
    risk, iv = advanced.bucket_risk([100, 100], [0, 10])
    assert risk["bad_rate"][0] == pytest.approx(0.005) and np.isfinite(iv)
    assert all(np.isnan(v).all() for v in advanced.bucket_risk([0, 0], [0, 0])[0].values())


def test_expected_matches_test_rates():
    test = pd.DataFrame({"stratum": ["a"] * 1000 + ["b"] * 1000, "flagged": [False] * 1000 + [True] * 1000,
                         "target": [1] * 10 + [0] * 990 + [1] * 200 + [0] * 800})
    values = {name: (value, low, high) for name, value, low, high in advanced.expected(test, test)}
    value, low, high = values["expected_fraud_rate"]
    assert value == pytest.approx(0.105, abs=0.002) and low < 0.105 < high
    assert values["expected_precision"][0] == pytest.approx(0.2, abs=0.003)
    assert values["expected_recall"][0] == pytest.approx(200 / 210, abs=0.01)


def test_adversarial_separates_only_different_samples():
    rng = np.random.default_rng(0)
    features = [{"name": "x", "type": "numeric"}, {"name": "c", "type": "categorical"}]

    def sample(shift):
        return pd.DataFrame({"x": rng.normal(shift, 1, 2000), "c": rng.choice(["a", "b"], 2000)})

    same, _ = advanced.adversarial(sample(0), sample(0), features)
    moved, importance = advanced.adversarial(sample(0), sample(1), features)
    assert abs(same[0] - 0.5) < 0.04
    assert moved[0] > 0.7 and importance["x"] > importance["c"]
