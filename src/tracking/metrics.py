"""
Tracking-accuracy metrics for a tokenized asset vs. its real-world
benchmark. Exactly reproduces the statistical toolkit in Ashfaq/Gulum
et al. (2026, MDPI FinTech 5(1):19) and the canonical ETF tracking-
error standard.

Inputs: an aligned DataFrame with 'token' and 'benchmark' daily closes,
tz-naive date index. Produced by src.tracking.prices.align_pair.

Core outputs (all citable):

  Daily deviation D_t = P_token - P_benchmark
    - mean_abs_dev, median_abs_dev, std_abs_dev
    - mean_pct_dev, max_pct_dev

  Tracking error (ETF standard)
    - daily std of (token_return - benchmark_return) * sqrt(252) annualized

  Tracking difference
    - cumulative (token_return - benchmark_return) over the window

  Correlation
    - Pearson + Spearman, on levels AND on returns

  Fee-adjusted regression (Ashfaq et al. slope/intercept)
    - OLS P_token = alpha + beta * P_benchmark + eps, with fee variant
      P_token = (1 - fee) * benchmark + alpha

  Rolling volatility
    - rolling std of absolute deviation at user-chosen window
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


TRADING_DAYS_PER_YEAR = 252


@dataclass
class DeviationStats:
    mean_abs_dev: float
    median_abs_dev: float
    std_abs_dev: float
    max_abs_dev: float
    mean_pct_dev: float
    median_pct_dev: float
    std_pct_dev: float
    max_pct_dev: float


def deviation(pair: pd.DataFrame) -> pd.DataFrame:
    """Add absolute and percent daily deviation columns."""
    out = pair.copy()
    out["abs_dev"] = out["token"] - out["benchmark"]
    denom = out["benchmark"].replace(0, np.nan)
    out["pct_dev"] = (out["abs_dev"] / denom) * 100.0
    return out


def deviation_stats(pair: pd.DataFrame) -> DeviationStats:
    d = deviation(pair).dropna()
    if d.empty:
        return DeviationStats(*([float("nan")] * 8))
    a = d["abs_dev"]
    p = d["pct_dev"]
    return DeviationStats(
        mean_abs_dev=float(a.mean()),
        median_abs_dev=float(a.median()),
        std_abs_dev=float(a.std(ddof=1)) if len(a) > 1 else float("nan"),
        max_abs_dev=float(a.abs().max()),
        mean_pct_dev=float(p.mean()),
        median_pct_dev=float(p.median()),
        std_pct_dev=float(p.std(ddof=1)) if len(p) > 1 else float("nan"),
        max_pct_dev=float(p.abs().max()),
    )


def _returns(series: pd.Series) -> pd.Series:
    """Simple daily returns."""
    return series.pct_change().dropna()


def tracking_error(pair: pd.DataFrame, annualize: bool = True) -> float:
    """Annualized std of the daily return difference."""
    tr = _returns(pair["token"])
    br = _returns(pair["benchmark"])
    diff = (tr - br).dropna()
    if len(diff) < 2:
        return float("nan")
    daily_std = float(diff.std(ddof=1))
    if annualize:
        return daily_std * np.sqrt(TRADING_DAYS_PER_YEAR)
    return daily_std


def tracking_difference(pair: pd.DataFrame) -> float:
    """Cumulative return gap (token minus benchmark) over the full window."""
    if len(pair) < 2:
        return float("nan")
    t0, t1 = float(pair["token"].iloc[0]), float(pair["token"].iloc[-1])
    b0, b1 = float(pair["benchmark"].iloc[0]), float(pair["benchmark"].iloc[-1])
    if b0 <= 0 or t0 <= 0:
        return float("nan")
    return (t1 / t0 - 1.0) - (b1 / b0 - 1.0)


@dataclass
class CorrelationStats:
    pearson_levels: float
    spearman_levels: float
    pearson_returns: float
    spearman_returns: float


def correlations(pair: pd.DataFrame) -> CorrelationStats:
    """Four Ashfaq correlations: Pearson + Spearman on both levels and returns."""
    p = pair.dropna()
    if len(p) < 3:
        nan = float("nan")
        return CorrelationStats(nan, nan, nan, nan)
    pr_l, _ = stats.pearsonr(p["token"], p["benchmark"])
    sp_l, _ = stats.spearmanr(p["token"], p["benchmark"])
    tr = _returns(p["token"])
    br = _returns(p["benchmark"])
    joined = pd.concat([tr, br], axis=1, keys=["t", "b"]).dropna()
    if len(joined) < 3:
        pr_r = float("nan")
        sp_r = float("nan")
    else:
        pr_r, _ = stats.pearsonr(joined["t"], joined["b"])
        sp_r, _ = stats.spearmanr(joined["t"], joined["b"])
    return CorrelationStats(
        pearson_levels=float(pr_l),
        spearman_levels=float(sp_l),
        pearson_returns=float(pr_r),
        spearman_returns=float(sp_r),
    )


@dataclass
class RegressionFit:
    alpha: float
    beta: float
    r_squared: float
    fee_adjusted_alpha: float | None = None


def regression_fit(pair: pd.DataFrame, fee_pct: float | None = None) -> RegressionFit:
    """OLS of token price on benchmark price. Also returns the intercept
    under a fee-adjusted constraint beta = (1 - fee), matching the
    paper's fee-aware tracking test."""
    p = pair.dropna()
    if len(p) < 3:
        return RegressionFit(float("nan"), float("nan"), float("nan"))
    X = sm.add_constant(p["benchmark"].to_numpy())
    model = sm.OLS(p["token"].to_numpy(), X).fit()
    alpha, beta = float(model.params[0]), float(model.params[1])
    r2 = float(model.rsquared)
    fee_alpha = None
    if fee_pct is not None:
        coef = 1.0 - (fee_pct / 100.0)
        fee_alpha = float((p["token"] - coef * p["benchmark"]).mean())
    return RegressionFit(alpha=alpha, beta=beta, r_squared=r2, fee_adjusted_alpha=fee_alpha)


def rolling_volatility(pair: pd.DataFrame, window: int = 30) -> pd.Series:
    """Rolling std of the absolute deviation (illustrates divergence
    episodes over time)."""
    d = deviation(pair)["abs_dev"]
    return d.rolling(window, min_periods=max(2, window // 3)).std(ddof=1)


# ---------------------------------------------------------------------------
# Convenience: pack every scalar metric into one dict for reporting.
# ---------------------------------------------------------------------------
def summarize(pair: pd.DataFrame, fee_pct: float | None = None) -> dict:
    ds = deviation_stats(pair)
    cs = correlations(pair)
    rf = regression_fit(pair, fee_pct=fee_pct)
    return {
        "n_days": int(len(pair.dropna())),
        "mean_abs_dev": ds.mean_abs_dev,
        "median_abs_dev": ds.median_abs_dev,
        "std_abs_dev": ds.std_abs_dev,
        "max_abs_dev": ds.max_abs_dev,
        "mean_pct_dev": ds.mean_pct_dev,
        "median_pct_dev": ds.median_pct_dev,
        "std_pct_dev": ds.std_pct_dev,
        "max_pct_dev": ds.max_pct_dev,
        "tracking_error_annualized": tracking_error(pair, annualize=True),
        "tracking_error_daily": tracking_error(pair, annualize=False),
        "tracking_difference": tracking_difference(pair),
        "pearson_levels": cs.pearson_levels,
        "spearman_levels": cs.spearman_levels,
        "pearson_returns": cs.pearson_returns,
        "spearman_returns": cs.spearman_returns,
        "ols_alpha": rf.alpha,
        "ols_beta": rf.beta,
        "ols_r_squared": rf.r_squared,
        "fee_adjusted_alpha": rf.fee_adjusted_alpha,
    }
