import pandas as pd

from simulator.pos_loans import generate_data


def test_late_labels_lower_bad_rate_only_in_immature_months():
    data = generate_data()
    delay = data.fraud_confirmed_at - data.created_at
    assert delay.max() <= pd.Timedelta(days=120)
    known = data.fraud_confirmed_at < "2026-12-28"
    month = data.created_at.dt.to_period("M").astype(str)
    observed, final = known.groupby(month).mean(), data.fraud_confirmed_at.notna().groupby(month).mean()
    assert (observed[:"2026-07"] == final[:"2026-07"]).all()
    assert observed["2026-11"] < 0.7 * final["2026-11"] and observed["2026-12"] < observed["2026-11"]
