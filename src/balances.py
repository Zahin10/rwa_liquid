"""
Reconstruct holder balances from the transfer stream.

Etherscan's `tokenholderlist` endpoint is a paid PRO feature. Since every
Transfer event is public, we can rebuild the holder table ourselves by
replaying the stream: each transfer is a debit to `from` and a credit to
`to`, with the zero address excluded from both sides (mints only credit,
burns only debit). The running sum per address gives balance at any point
in time, and a month-end snapshot gives the holder count that enters the
monthly liquidity panel.

Key outputs:
- final_balances(df) -> Series[address -> balance] at the end of the stream
- holder_count(df) -> int at end of stream (balance strictly > 0)
- monthly_panel(df) -> DataFrame indexed by month with holders, active
  addresses, transfer count, transfer volume, active-month flag.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


HOLDER_BALANCE_EPS: float = 1e-12  # treat tinier balances as dust


def _flows(df: pd.DataFrame) -> pd.DataFrame:
    """Expand each transfer into one debit row and one credit row.

    The zero address never appears in the result — mints produce only a
    credit and burns produce only a debit."""
    if df.empty:
        return pd.DataFrame(
            columns=["block_timestamp", "address", "flow"]
        )
    credits = df[["block_timestamp", "to_address", "value"]].copy()
    credits.columns = ["block_timestamp", "address", "flow"]
    credits = credits[credits["address"] != config.ZERO_ADDRESS]

    debits = df[["block_timestamp", "from_address", "value"]].copy()
    debits.columns = ["block_timestamp", "address", "flow"]
    debits["flow"] = -debits["flow"]
    debits = debits[debits["address"] != config.ZERO_ADDRESS]

    out = pd.concat([credits, debits], ignore_index=True)
    out = out.sort_values("block_timestamp").reset_index(drop=True)
    return out


def final_balances(df: pd.DataFrame) -> pd.Series:
    """Balance per address at the end of the transfer stream."""
    flows = _flows(df)
    if flows.empty:
        return pd.Series(dtype="float64", name="balance")
    bal = flows.groupby("address", sort=False)["flow"].sum()
    bal.name = "balance"
    # Guard against floating noise producing negatives near zero.
    return bal.where(bal.abs() > HOLDER_BALANCE_EPS, 0.0)


def holder_count(df: pd.DataFrame) -> int:
    """Number of non-zero-balance addresses at the end of the stream."""
    bal = final_balances(df)
    return int((bal > HOLDER_BALANCE_EPS).sum())


def total_supply(df: pd.DataFrame) -> float:
    """On-chain supply = sum of mints minus sum of burns (equivalently,
    the sum of positive balances once we've netted everything)."""
    bal = final_balances(df)
    return float(bal[bal > HOLDER_BALANCE_EPS].sum())


# ---------------------------------------------------------------------------
# Monthly panel — the row shape Mafrur's framework consumes.
# ---------------------------------------------------------------------------
@dataclass
class MonthlyPanelConfig:
    include_mint_burn_in_volume: bool = False  # transfers only, per the paper
    month_freq: str = "MS"  # pandas month-start


def _month_floor(ts: pd.Series) -> pd.Series:
    # Drop tz before to_period to avoid pandas warning; timestamps are UTC already.
    return ts.dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("M").dt.to_timestamp(how="start")


def monthly_activity(
    df: pd.DataFrame, cfg: MonthlyPanelConfig | None = None
) -> pd.DataFrame:
    """Per-month: active address count, transfer count, transfer volume,
    active-month flag, and unique days active."""
    cfg = cfg or MonthlyPanelConfig()
    if df.empty:
        return pd.DataFrame(
            columns=[
                "month",
                "active_addresses",
                "transfer_count",
                "transfer_volume",
                "active_month",
                "unique_days_active",
            ]
        )

    work = df.copy()
    if not cfg.include_mint_burn_in_volume:
        work = work[(~work["is_mint"]) & (~work["is_burn"])]

    if work.empty:
        return pd.DataFrame(
            columns=[
                "month",
                "active_addresses",
                "transfer_count",
                "transfer_volume",
                "active_month",
                "unique_days_active",
            ]
        )

    work["month"] = _month_floor(work["block_timestamp"])
    work["day"] = work["block_timestamp"].dt.tz_convert("UTC").dt.date

    # Active addresses = distinct from/to per month (excluding zero address).
    endpoints = pd.concat(
        [
            work[["month", "from_address"]].rename(columns={"from_address": "addr"}),
            work[["month", "to_address"]].rename(columns={"to_address": "addr"}),
        ],
        ignore_index=True,
    )
    endpoints = endpoints[endpoints["addr"] != config.ZERO_ADDRESS]
    active = (
        endpoints.groupby("month", sort=True)["addr"].nunique().rename("active_addresses")
    )

    grouped = work.groupby("month", sort=True)
    panel = pd.DataFrame(
        {
            "transfer_count": grouped.size(),
            "transfer_volume": grouped["value"].sum(),
            "unique_days_active": grouped["day"].nunique(),
        }
    )
    panel = panel.join(active, how="left").fillna({"active_addresses": 0})
    panel["active_month"] = (panel["transfer_volume"] > 0).astype(int)
    return panel.reset_index()


def _month_end_balances(df: pd.DataFrame) -> pd.DataFrame:
    """Balance per address at the end of each month (long form)."""
    flows = _flows(df)
    if flows.empty:
        return pd.DataFrame(columns=["month", "address", "balance"])
    flows["month"] = _month_floor(flows["block_timestamp"])
    monthly_flow = (
        flows.groupby(["month", "address"], sort=True)["flow"].sum().reset_index()
    )
    monthly_flow = monthly_flow.sort_values(["address", "month"])
    monthly_flow["balance"] = monthly_flow.groupby("address", sort=False)["flow"].cumsum()
    return monthly_flow[["month", "address", "balance"]]


def monthly_holders(df: pd.DataFrame) -> pd.DataFrame:
    """Per-month: count of addresses holding a positive balance at
    month end. We forward-fill each address's balance across months it
    had no activity (its balance didn't change)."""
    mb = _month_end_balances(df)
    if mb.empty:
        return pd.DataFrame(columns=["month", "holders"])
    months = pd.Series(sorted(mb["month"].unique()), name="month")
    addresses = mb["address"].unique()
    # Dense address x month grid, then ffill each address's last known balance.
    idx = pd.MultiIndex.from_product([addresses, months], names=["address", "month"])
    dense = mb.set_index(["address", "month"]).reindex(idx).sort_index()
    dense["balance"] = dense.groupby(level="address")["balance"].ffill()
    dense["balance"] = dense["balance"].fillna(0.0)
    holders_per_month = (
        (dense["balance"] > HOLDER_BALANCE_EPS)
        .groupby(level="month")
        .sum()
        .astype(int)
        .rename("holders")
        .reset_index()
    )
    return holders_per_month


def monthly_panel(
    df: pd.DataFrame, cfg: MonthlyPanelConfig | None = None
) -> pd.DataFrame:
    """Join activity + holders. The row for a token in a month is the
    primary input to the Mafrur liquidity score."""
    activity = monthly_activity(df, cfg)
    holders = monthly_holders(df)
    if activity.empty and holders.empty:
        return pd.DataFrame(
            columns=[
                "month",
                "active_addresses",
                "transfer_count",
                "transfer_volume",
                "active_month",
                "unique_days_active",
                "holders",
            ]
        )
    panel = pd.merge(activity, holders, on="month", how="outer").sort_values("month")
    panel["holders"] = panel["holders"].fillna(0).astype(int)
    panel["active_addresses"] = panel["active_addresses"].fillna(0).astype(int)
    panel["transfer_count"] = panel["transfer_count"].fillna(0).astype(int)
    panel["unique_days_active"] = panel["unique_days_active"].fillna(0).astype(int)
    panel["transfer_volume"] = panel["transfer_volume"].fillna(0.0)
    panel["active_month"] = (panel["transfer_volume"] > 0).astype(int)
    return panel.reset_index(drop=True)
