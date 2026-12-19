import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from monitoring import stats
from monitoring.binning import MISSING, Binner
from monitoring.compute import is_mature, quality
from monitoring.config import ConfigError, check_config, load_config


def test_psi_known_value():
    value, low, high = stats.psi([60, 40], [50, 50])
    assert value == pytest.approx(0.1 * np.log(1.2) - 0.1 * np.log(0.8))
    assert low <= value <= high


def test_psi_identical_is_zero():
    assert stats.psi([10, 20], [100, 200])[0] == pytest.approx(0)


def test_wilson_known_value():
    low, high = stats.wilson(5, 10)
    assert (low, high) == (pytest.approx(0.2366, abs=1e-4), pytest.approx(0.7634, abs=1e-4))


def test_auc_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    score = np.round(rng.random(500) + 0.3 * y, 2)  # с повторами
    value, low, high = stats.roc_auc(y, score)
    assert value == pytest.approx(roc_auc_score(y, score))
    assert low < value < high
    assert stats.pr_auc(y, score)[0] == pytest.approx(average_precision_score(y, score))


def test_binner_missing_and_unseen():
    numeric = Binner(pd.Series(np.arange(100.0)), "numeric")
    assert numeric.labels[numeric.transform(pd.Series([np.nan]))[0]] == MISSING
    categorical = Binner(pd.Series(["a", "b"]), "categorical")
    assert [categorical.labels[i] for i in categorical.transform(pd.Series(["b", "z", None]))] == ["b", "другое", MISSING]


def test_feature_bins_are_limited():
    assert len(Binner(pd.Series(np.arange(100.0)), "numeric").cuts) == 3  # 4 бакета
    assert len(Binner(pd.Series(np.arange(100.0)), "numeric", 10).cuts) == 9
    assert len(Binner(pd.Series([0.0, 1.0] * 50), "numeric").cuts) == 1  # значений меньше, чем бакетов
    many = Binner(pd.Series(list("aaaabbbccdde")), "categorical")
    assert many.labels == ["a", "b", "c", "другое", MISSING]


def test_immature_months_do_not_change_auc_status():
    from monitoring.status import evaluate

    def row(kind, segment, period, mature, value):
        return {"product": "A", "period_type": kind, "segment": segment, "period": pd.Timestamp(period),
                "mature": mature, "metric": "roc_auc", "feature": "", "value": value}

    metrics = pd.DataFrame([row("sample", "test", None, True, 0.8), row("month", "prod", "2026-09-01", True, 0.8),
                            row("month", "prod", "2026-12-01", False, 0.5)])
    assert evaluate(metrics, load_config("model1")).status.tolist() == ["ok"]


def test_precision_recall_use_product_cutoffs():
    rows = pd.DataFrame({"product_type": ["A", "A", "B", "B"], "score": [0.2, 0.05, 0.2, 0.6],
                         "target": [1, 0, 0, 1]})
    cutoffs = {"A": 0.1, "B": 0.5}
    values = {metric: value for metric, value, *_ in quality(rows, cutoffs)}
    assert values["precision"] == 1.0 and values["recall"] == 1.0


def test_maturity_counts_from_month_end():
    september = pd.Timestamp("2026-09-01")
    assert is_mature(september, pd.Timestamp("2026-11-29"), 60)
    assert not is_mature(september, pd.Timestamp("2026-11-28"), 60)


def test_config_errors_are_reported():
    config = load_config("model1")
    config["cutoffs"]["CashLoan"] = {"review": 0.1, "reject": 0.5}
    with pytest.raises(ConfigError, match="CashLoan"):
        check_config(config, "model1")


def test_unknown_custom_chart_is_rejected():
    config = load_config("model1")
    config["charts"] = [{"custom": "no_such_function"}]
    with pytest.raises(ConfigError, match="no_such_function"):
        check_config(config, "model1")


def test_statuses_use_last_30_days_even_on_first_day_of_month():
    from monitoring.compute import slices

    times = pd.date_range("2026-01-01", "2026-03-01", freq="D")
    data = pd.DataFrame({"event_time": times, "sample_part": "prod"})
    window = [rows for kind, *_, rows in slices(data, pd.Timestamp("2026-03-01"), 60) if kind == "window"]
    assert len(window[0]) == 30


@pytest.mark.parametrize("age, expected", [(0, "ok"), (2, "warning"), (45, "critical")])
def test_stale_data_is_reported(age, expected):
    from monitoring.status import evaluate

    metrics = pd.DataFrame([{"product": "A", "period_type": "report", "period": pd.Timestamp("2026-12-27"),
                             "segment": "prod", "mature": False, "metric": "data_age_days", "feature": "", "value": age}])
    assert evaluate(metrics, load_config("model1")).status.tolist() == [expected]
