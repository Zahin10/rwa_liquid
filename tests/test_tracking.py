import numpy as np
import pandas as pd

from src.tracking import prices, metrics as tmetrics, score as tscore


def _make_pair(seed=0, noise=0.8, premium=0.5, days=90):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=days, freq="D")
    xau = 2000 + np.cumsum(rng.normal(0, 3, days))
    tok = xau + premium + rng.normal(0, noise, days)
    return pd.DataFrame({"token": tok, "benchmark": xau}, index=idx)


def test_tracking_error_positive_and_correlated():
    pair = _make_pair()
    s = tmetrics.summarize(pair, fee_pct=0.25)
    assert s["pearson_levels"] > 0.9
    assert 0 < s["tracking_error_annualized"] < 1.0
    assert 0.85 < s["ols_beta"] < 1.15


def test_weekday_vs_24_7_differ():
    tok = pd.DataFrame(
        {"close": [100, 101, 102, 103, 104, 105, 106]},
        index=pd.date_range("2024-01-01", periods=7, freq="D"),
    )
    bench = pd.DataFrame(
        {"close": [100, 101, 103, 104]},
        index=pd.to_datetime(
            ["2024-01-01", "2024-01-02", "2024-01-05", "2024-01-06"]
        ),
    )
    weekday = prices.align_pair(tok, bench, mode="weekday")
    seven = prices.align_pair(tok, bench, mode="24_7")
    assert len(weekday) == 4
    assert len(seven) == 7


def test_tight_tracker_scores_higher_than_loose():
    tight = _make_pair(seed=1, noise=0.3, premium=0.1)
    loose = _make_pair(seed=1, noise=2.5, premium=40.0)
    st = tscore.composite_tracking_score(tight, fee_pct=0.25)
    sl = tscore.composite_tracking_score(loose, fee_pct=1.0)
    assert st["score"] > sl["score"]
