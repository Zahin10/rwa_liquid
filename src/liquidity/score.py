"""
Composite liquidity score (0-100) and the liquidity-theater flag.

Design decisions (ranked by what matters most for defensibility):

1. Normalization is cross-sectional across the panel supplied. For the
   gold MVP with PAXG + XAUT across N months, that is 2*N observations
   pooled. Percentile-rank normalization is the default; it is robust
   to the skew every Mafrur sample shows. Min-max on the log is kept
   as an option because the paper uses logged covariates in the panel
   regressions.

2. The composite sums five normalized components with weights exactly
   matching the research synthesis: turnover 35, log active addresses 25,
   active-address ratio 15, active-month persistence 15, log holders 10.
   The persistence component blends the raw active_month flag with a
   normalized unique_days_active so a single-day spike does not look
   the same as a sustained-trading month.

3. The theater flag is per-row, not aggregated. A token can flip in and
   out of theater state month to month, and surfacing *which months*
   it tripped is more honest than a single verdict. Flag = top-quartile
   value AND bottom-quartile turnover AND bottom-quartile active share.

4. Scores and flags are returned in the metrics frame itself so every
   number traces back to the raw month it came from. No hidden state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .. import config


NormalizationMethod = Literal["rank", "minmax_log"]


def _pct_rank(s: pd.Series) -> pd.Series:
    """Percentile rank in [0, 1]. NaNs stay NaN. Flat vector -> 0.5 each."""
    non_null = s.dropna()
    if non_null.empty:
        return s.copy()
    if non_null.nunique() == 1:
        out = s.where(s.isna(), 0.5)
        return out
    return s.rank(method="average", pct=True)


def _minmax_log(s: pd.Series) -> pd.Series:
    """min-max on log1p. Robust to zero inputs; flat vector -> 0.5."""
    v = np.log1p(s.clip(lower=0))
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return pd.Series(0.5, index=s.index)
    return (v - lo) / (hi - lo)


def normalize(s: pd.Series, method: NormalizationMethod = "rank") -> pd.Series:
    if method == "rank":
        return _pct_rank(s)
    if method == "minmax_log":
        return _minmax_log(s)
    raise ValueError(f"Unknown normalization method: {method}")


def _persistence_component(m: pd.DataFrame, method: NormalizationMethod) -> pd.Series:
    """Blend active_month (binary) with normalized unique_days_active.

    A month with volume > 0 gets a floor of 0.5; months with 20+ unique
    active days reach 1.0. This separates one-day spikes from sustained
    activity, which is exactly the signal the companion paper's streak
    metric was introduced to capture."""
    days = normalize(m["unique_days_active"].astype(float), method=method)
    base = m["active_month"].astype(float) * 0.5
    return (base + 0.5 * days).clip(0.0, 1.0)


@dataclass
class ScoreConfig:
    normalization: NormalizationMethod = "rank"
    weights: config.LiquidityWeights = config.DEFAULT_LIQUIDITY_WEIGHTS
    value_column: str = "supply"  # swap in supply*price once a price series exists


def composite_liquidity_score(
    metrics_df: pd.DataFrame, cfg: ScoreConfig | None = None
) -> pd.DataFrame:
    """Return a copy of metrics_df with normalized components, a 0-100
    composite column, and a liquidity-theater boolean."""
    cfg = cfg or ScoreConfig()
    cfg.weights.validate()
    out = metrics_df.copy()
    if out.empty:
        for col in [
            "n_turnover",
            "n_log_active_addresses",
            "n_active_address_ratio",
            "n_persistence",
            "n_log_holders",
            "liquidity_score",
            "liquidity_theater",
        ]:
            out[col] = []
        return out

    out["n_turnover"] = normalize(out["turnover"], cfg.normalization)
    out["n_log_active_addresses"] = normalize(
        out["log_active_addresses"], cfg.normalization
    )
    out["n_active_address_ratio"] = normalize(
        out["active_address_ratio"], cfg.normalization
    )
    out["n_persistence"] = _persistence_component(out, cfg.normalization)
    out["n_log_holders"] = normalize(out["log_holders"], cfg.normalization)

    w = cfg.weights
    composite = (
        w.turnover * out["n_turnover"]
        + w.log_active_addresses * out["n_log_active_addresses"]
        + w.active_address_ratio * out["n_active_address_ratio"]
        + w.active_month_persistence * out["n_persistence"]
        + w.log_holders * out["n_log_holders"]
    )
    out["liquidity_score"] = (composite * 100.0).round(2)
    out["liquidity_theater"] = liquidity_theater_flag(out, cfg.value_column)
    return out


def liquidity_theater_flag(
    metrics_df: pd.DataFrame, value_column: str = "supply"
) -> pd.Series:
    """Per-row boolean: True when total value is top-quartile but turnover
    and active-address share are both bottom-quartile.

    The flag is the project's headline signal. If this trips and the score
    is still mediocre, your UI or report should call it out, because that
    is precisely the 'looks liquid, isn't' failure mode the papers document.
    """
    if metrics_df.empty:
        return pd.Series(dtype=bool)
    value = metrics_df[value_column].astype(float)
    turnover_series = metrics_df["turnover"].astype(float)
    active_share = metrics_df["active_address_ratio"].astype(float)
    value_q = value.quantile(config.LIQUIDITY_THEATER_VALUE_PERCENTILE)
    turnover_q = turnover_series.quantile(config.LIQUIDITY_THEATER_TURNOVER_PERCENTILE)
    active_q = active_share.quantile(config.LIQUIDITY_THEATER_ACTIVE_PERCENTILE)
    return (
        (value >= value_q)
        & (turnover_series <= turnover_q)
        & (active_share <= active_q)
    )
