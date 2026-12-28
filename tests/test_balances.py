from src import config, transfers, balances


def test_final_balances(three_month_raw_18dec):
    df = transfers.transfers_to_dataframe(three_month_raw_18dec, decimals=18)
    bal = balances.final_balances(df)
    assert abs(bal["0xaaa"] - 8.0) < 1e-9
    assert abs(bal["0xbbb"] - 3.5) < 1e-9
    assert abs(bal["0xccc"] - 1.5) < 1e-9
    assert config.ZERO_ADDRESS not in bal.index


def test_holder_count_and_supply(three_month_raw_18dec):
    df = transfers.transfers_to_dataframe(three_month_raw_18dec, decimals=18)
    assert balances.holder_count(df) == 3
    assert abs(balances.total_supply(df) - 13.0) < 1e-9


def test_monthly_panel(three_month_raw_18dec):
    df = transfers.transfers_to_dataframe(three_month_raw_18dec, decimals=18)
    panel = balances.monthly_panel(df)
    assert len(panel) == 3
    # Jan: only mints; volume 0, active 0, holders 2.
    assert panel.iloc[0].transfer_volume == 0
    assert panel.iloc[0].active_month == 0
    assert panel.iloc[0].holders == 2
    # Feb: real volume 3, holders include new 0xccc.
    assert abs(panel.iloc[1].transfer_volume - 3.0) < 1e-9
    assert panel.iloc[1].holders == 3
