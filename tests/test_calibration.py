import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from monitoring.calibration import calibration_line, logit_buckets, score_edges


@pytest.mark.parametrize("slope, intercept", [(1, 0), (0.5, 0.7)])
def test_calibration_line_and_buckets(slope, intercept):
    rng = np.random.default_rng(0)
    score = expit(rng.normal(-3, 1, 100_000))
    data = pd.DataFrame({"score": score, "target": rng.random(len(score)) < expit(intercept + slope * logit(score))})
    assert calibration_line(data) == (pytest.approx(slope, abs=0.05), pytest.approx(intercept, abs=0.12))
    b = logit_buckets(data, score_edges(data.score))
    assert len(b) == 10 and b.n.sum() == len(data)
    expected = intercept + slope * b.predicted
    assert (expected - b.actual).abs().max() < 0.25
    assert ((b.low < b.actual) & (b.actual < b.high)).all()


def test_bucket_without_fraud_is_finite():
    data = pd.DataFrame({"score": [0.01] * 50 + [0.5] * 50, "target": [0] * 50 + [1] * 25 + [0] * 25})
    assert np.isfinite(logit_buckets(data, [0.1])).all().all()
