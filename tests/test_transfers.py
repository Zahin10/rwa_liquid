from src import config, transfers


def test_scaling_and_dedup():
    raw = [
        {"blockNumber": "1", "timeStamp": "1700000000", "hash": "0xA",
         "logIndex": "0", "from": config.ZERO_ADDRESS, "to": "0xaaa",
         "value": "1000000000000000000"},
        {"blockNumber": "2", "timeStamp": "1700000010", "hash": "0xB",
         "logIndex": "0", "from": "0xaaa", "to": "0xbbb",
         "value": "500000000000000000"},
        # Duplicate of the previous row (same tx_hash, log_index).
        {"blockNumber": "2", "timeStamp": "1700000010", "hash": "0xB",
         "logIndex": "0", "from": "0xaaa", "to": "0xbbb",
         "value": "500000000000000000"},
    ]
    df = transfers.transfers_to_dataframe(raw, decimals=18)
    assert len(df) == 2
    assert df.iloc[0].value == 1.0
    assert df.iloc[0].is_mint is True or bool(df.iloc[0].is_mint) is True
    assert df.iloc[1].value == 0.5


def test_mint_burn_summary(three_month_raw_18dec):
    df = transfers.transfers_to_dataframe(three_month_raw_18dec, decimals=18)
    s = transfers.mint_burn_summary(df)
    assert s["mints"] == 2
    assert s["burns"] == 1
    assert s["real_transfers"] == 3
    assert abs(s["total_minted"] - 15.0) < 1e-9
    assert abs(s["total_burned"] - 2.0) < 1e-9
    assert abs(s["net_supply"] - 13.0) < 1e-9
