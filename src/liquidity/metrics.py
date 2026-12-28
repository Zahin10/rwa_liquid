"""
Liquidity metrics computed from a token's monthly panel + balance table.

Every metric here is a named, citable quantity from the methodology
synthesis:

  Mafrur (2026), "Tokenized but Illiquid?" arXiv:2606.01131
    - turnover = monthly transfer volume / total asset value
    - log(monthly active addresses)
    - active_address_ratio = active addresses / holders
    - active_month = 1[transfer_volume > 0]

  Mafrur (2025), "Tokenize Everything, But Can You Sell It?" arXiv:2508.11651
    - cumulative transfer count
    - active age (days since first on-chain activity)
    - unique days active
    - longest streak of consecutive active days

  Kreppmeier et al. (2023), JBF 154:106940
    - HHI ownership concentration = sum((balance_i / supply)^2)

  Amihud (2002), J. Financial Markets 5:31-56
    - ILLIQ = |daily return| / daily dollar volume
    (computed in amihud.py since it needs price + volume data)

Total asset value per month is taken as supply(end-of-month) * price if a
price series is supplied; otherwise we fall back to raw supply (units of
the underlying), which still makes turnover meaningful as a ratio.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


EPS: float = 1e-12


# ---------------------------------------------------------------------------
# Monthly supply table (from balances) for the turnover denominator
# ---------------------------------------------------------------------------
def monthly_supply(transfer_df: pd.DataFrame) -> pd.DataFrame:
    """Supply at the end of each month: cumulative mints minus burns."""
    if transfer_df.empty:
        return pd.DataFrame(columns=["month", "supply"])
    df = transfer_df.copy()
    df["month"] = (
        df["block_timestamp"]
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
        .dt.to_period("M")
        .dt.to_timestamp(how="start")
    )
    minted = df.loc[df["is_mint"]].groupby("month")["value"].sum()
    burned = df.loc[df["is_burn"]].groupby("month")["value"].sum()
    all_months = pd.Series(sorted(df["month"].unique()), name="month")
    net = (
        minted.reindex(all_months, fill_value=0.0)
        - burned.reindex(all_months, fill_value=0.0)
    )
    supply = net.cumsum().rename("supply")
    return supply.reset_index()


# ---------------------------------------------------------------------------
# Mafrur monthly metrics
# ---------------------------------------------------------------------------
def turnover(panel: pd.DataFrame, supply: pd.DataFrame) -> pd.Series:
    """turnover = monthly transfer volume / total asset value.

    If no price series is provided, 'total asset value' is taken as supply
    in native units; the ratio is still scale-free in month-to-month
    comparisons for the same token.
    """
    merged = panel.merge(supply, on="month", how="left")
    denom = merged["supply"].replace(0, np.nan)
    turn = (merged["transfer_volume"] / denom).fillna(0.0)
    turn.index = merged["month"].values
    turn.name = "turnover"
    return turn


def active_address_ratio(panel: pd.DataFrame) -> pd.Series:
    """active_addresses / holders. 0 when holders is 0."""
    denom = panel["holders"].replace(0, np.nan)
    r = (panel["active_addresses"] / denom).fillna(0.0)
    r.index = panel["month"].values
    r.name = "active_address_ratio"
    return r


def log_active_addresses(panel: pd.DataFrame) -> pd.Series:
    s = np.log1p(panel["active_addresses"].astype(float))
    s.index = panel["month"].values
    s.name = "log_active_addresses"
    return s


def log_holders(panel: pd.DataFrame) -> pd.Series:
    s = np.log1p(panel["holders"].astype(float))
    s.index = panel["month"].values
    s.name = "log_holders"
    return s


def active_month(panel: pd.DataFrame) -> pd.Series:
    s = panel["active_month"].astype(int)
    s.index = panel["month"].values
    s.name = "active_month"
    return s


# ---------------------------------------------------------------------------
# Temporal persistence (companion paper)
# ---------------------------------------------------------------------------
@dataclass
class TemporalStats:
    first_activity: pd.Timestamp | None
    last_activity: pd.Timestamp | None
    active_age_days: int
    cumulative_transfer_count: int
    unique_days_active_total: int
    longest_active_day_streak: int


def _day_series(transfer_df: pd.DataFrame) -> pd.Series:
    if transfer_df.empty:
        return pd.Series(dtype="datetime64[ns]")
    real = transfer_df[(~transfer_df["is_mint"]) & (~transfer_df["is_burn"])]
    if real.empty:
        return pd.Series(dtype="datetime64[ns]")
    return (
        real["block_timestamp"]
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
        .dt.normalize()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )


def _longest_consecutive_day_streak(days: pd.Series) -> int:
    if days.empty:
        return 0
    gaps = (days.diff() != pd.Timedelta(days=1)).cumsum()
    counts = days.groupby(gaps).size()
    return int(counts.max())


def temporal_stats(transfer_df: pd.DataFrame) -> TemporalStats:
    """Streak / age / cumulative-count signals."""
    days = _day_series(transfer_df)
    if transfer_df.empty:
        return TemporalStats(None, None, 0, 0, 0, 0)
    real_count = int(((~transfer_df["is_mint"]) & (~transfer_df["is_burn"])).sum())
    if days.empty:
        return TemporalStats(None, None, 0, real_count, 0, 0)
    first, last = days.iloc[0], days.iloc[-1]
    return TemporalStats(
        first_activity=first,
        last_activity=last,
        active_age_days=int((last - first).days),
        cumulative_transfer_count=real_count,
        unique_days_active_total=int(len(days)),
        longest_active_day_streak=_longest_consecutive_day_streak(days),
    )


# ---------------------------------------------------------------------------
# Ownership concentration — HHI and Gini on the final balance table
# ---------------------------------------------------------------------------
def herfindahl_hirschman(balances: pd.Series) -> float:
    """HHI = sum of squared shares (0,1]. 1 = one holder, ~0 = many equal."""
    pos = balances[balances > EPS]
    total = float(pos.sum())
    if total <= 0:
        return 0.0
    shares = pos / total
    return float((shares ** 2).sum())


def gini(balances: pd.Series) -> float:
    """Gini coefficient of the positive balances (0 = equal, 1 = one-wallet)."""
    pos = np.sort(balances[balances > EPS].to_numpy())
    n = pos.size
    if n == 0:
        return 0.0
    cum = np.cumsum(pos)
    total = cum[-1]
    if total <= 0:
        return 0.0
    # Standard discrete Gini formula.
    return float((2 * np.sum((np.arange(1, n + 1)) * pos) - (n + 1) * total) / (n * total))


# ---------------------------------------------------------------------------
# Helper: pack everything into one monthly metrics frame
# ---------------------------------------------------------------------------
def build_monthly_metrics(
    panel: pd.DataFrame, transfer_df: pd.DataFrame
) -> pd.DataFrame:
    """Return a per-month frame with every Mafrur raw metric, ready for
    cross-sectional normalization by the scoring layer."""
    if panel.empty:
        return pd.DataFrame(
            columns=[
                "month",
                "holders",
                "active_addresses",
                "transfer_count",
                "transfer_volume",
                "active_month",
                "unique_days_active",
                "supply",
                "turnover",
                "active_address_ratio",
                "log_active_addresses",
                "log_holders",
            ]
        )
    supply = monthly_supply(transfer_df)
    out = panel.merge(supply, on="month", how="left")
    out["supply"] = out["supply"].ffill().fillna(0.0)
    out["turnover"] = turnover(panel, supply).values
    out["active_address_ratio"] = active_address_ratio(panel).values
    out["log_active_addresses"] = log_active_addresses(panel).values
    out["log_holders"] = log_holders(panel).values
    return out
