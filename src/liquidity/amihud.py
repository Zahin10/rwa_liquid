"""
Amihud (2002) illiquidity ratio.

  ILLIQ_t = |daily_return_t| / daily_dollar_volume_t

Averaged across days gives the asset's price-impact proxy: how much the
price moves per dollar traded. Higher = more illiquid.

For an RWA token this is computed from:
  - daily token return from a price series (CoinGecko)
  - daily "dollar volume" = transfer_volume * token_price_at_end_of_day

Caveat: for a tokenized asset whose on-chain transfer volume is dominated
by custodial moves rather than real market trading, this measure will
understate illiquidity. We compute and report it regardless; the paper
treats it as one proxy among many, not an oracle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_dollar_volume(transfer_df: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Join daily transfer volume (real transfers only) with price,
    compute dollar-volume.
    prices: DataFrame indexed by date with a 'close' column."""
    if transfer_df.empty:
        return pd.DataFrame(columns=["date", "transfer_volume", "price", "dollar_volume"])
    df = transfer_df[(~transfer_df["is_mint"]) & (~transfer_df["is_burn"])].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "transfer_volume", "price", "dollar_volume"])
    df["date"] = (
        df["block_timestamp"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    )
    daily = df.groupby("date", sort=True)["value"].sum().rename("transfer_volume").to_frame()
    joined = daily.join(prices["close"].rename("price"), how="left")
    joined["price"] = joined["price"].ffill()
    joined["dollar_volume"] = joined["transfer_volume"] * joined["price"]
    return joined.reset_index()


def illiquidity_series(transfer_df: pd.DataFrame, prices: pd.DataFrame) -> pd.Series:
    """Daily ILLIQ series: |return| / dollar_volume. Returns NaN where
    dollar_volume is zero."""
    dv = daily_dollar_volume(transfer_df, prices)
    if dv.empty:
        return pd.Series(dtype="float64", name="illiq")
    dv = dv.set_index("date").sort_index()
    ret = dv["price"].pct_change().abs()
    illiq = (ret / dv["dollar_volume"].replace(0, np.nan)).rename("illiq")
    return illiq


def amihud_illiquidity(transfer_df: pd.DataFrame, prices: pd.DataFrame) -> float:
    """Mean of the daily ILLIQ series. The canonical Amihud measure."""
    s = illiquidity_series(transfer_df, prices).dropna()
    if s.empty:
        return float("nan")
    return float(s.mean())
