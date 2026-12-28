import numpy as np
import pandas as pd

from src import transfers, balances
from src.liquidity import metrics, score


def test_turnover_and_metrics(three_month_raw_18dec):
    df = transfers.transfers_to_dataframe(three_month_raw_18dec, decimals=18)
    panel = balances.monthly_panel(df)
    m = metrics.build_monthly_metrics(panel, df)
    # Jan supply 15, Feb supply 13 (burn 2), Mar supply 13
    assert abs(m.iloc[0].supply - 15.0) < 1e-9
    assert abs(m.iloc[1].supply - 13.0) < 1e-9
    assert abs(m.iloc[1].turnover - 3 / 13) < 1e-9
    assert abs(m.iloc[2].turnover - 1.5 / 13) < 1e-9


def test_hhi_closed_form(three_month_raw_18dec):
    df = transfers.transfers_to_dataframe(three_month_raw_18dec, decimals=18)
    bal = balances.final_balances(df)
    h = metrics.herfindahl_hirschman(bal)
    expected = (8 / 13) ** 2 + (3.5 / 13) ** 2 + (1.5 / 13) ** 2
    assert abs(h - expected) < 1e-9


def test_temporal_streak(three_month_raw_18dec):
    df = transfers.transfers_to_dataframe(three_month_raw_18dec, decimals=18)
    t = metrics.temporal_stats(df)
    assert t.cumulative_transfer_count == 3
    assert t.unique_days_active_total == 3
    assert t.longest_active_day_streak == 2  # Mar 1 + Mar 2 consecutive


def test_theater_flag_catches_high_value_low_activity():
    rows = []
    for m in pd.date_range("2024-01-01", periods=4, freq="MS"):
        rows.append({
            "token": "LIQ", "month": m, "supply": 1_000_000, "holders": 500,
            "active_addresses": 200, "transfer_count": 1200, "transfer_volume": 400_000,
            "active_month": 1, "unique_days_active": 25,
        })
    for i, m in enumerate(pd.date_range("2024-01-01", periods=4, freq="MS")):
        rows.append({
            "token": "THR", "month": m, "supply": 50_000_000, "holders": 15,
            "active_addresses": 3 if i == 2 else 0, "transfer_count": 2 if i == 2 else 0,
            "transfer_volume": 50_000 if i == 2 else 0,
            "active_month": 1 if i == 2 else 0,
            "unique_days_active": 1 if i == 2 else 0,
        })
    mf = pd.DataFrame(rows)
    mf["turnover"] = (mf["transfer_volume"] / mf["supply"]).fillna(0)
    mf["active_address_ratio"] = np.where(
        mf["holders"] > 0, mf["active_addresses"] / mf["holders"], 0
    )
    mf["log_active_addresses"] = np.log1p(mf["active_addresses"])
    mf["log_holders"] = np.log1p(mf["holders"])
    scored = score.composite_liquidity_score(mf)
    liq_avg = scored[scored["token"] == "LIQ"]["liquidity_score"].mean()
    thr_avg = scored[scored["token"] == "THR"]["liquidity_score"].mean()
    assert liq_avg > thr_avg
    assert scored[scored["token"] == "LIQ"]["liquidity_theater"].sum() == 0
    assert scored[scored["token"] == "THR"]["liquidity_theater"].sum() >= 3
