"""
Composite tracking-accuracy score (0-100) for a tokenized asset vs. its
real-world benchmark.

Why absolute thresholds, not cross-sectional ranks:
  With a small Phase-1 cross-section (PAXG, XAUT only) a rank-based
  normalization produces trivial scores (half the universe gets 1.0,
  half gets 0.0). We use soft, calibrated curves instead so a single
  token can be judged on its own, and the ranking against another is
  preserved when both are available.

Components (higher score = better tracking):
  - absolute percent deviation: lower is better. Scaled to ~1.0 near
    zero and ~0 around 5% persistent deviation.
  - annualized tracking error: lower is better. Scaled against a cap of
    ~20% (anything worse is "poor").
  - Pearson returns correlation: closer to 1 is better. Maps linearly
    from [-1, 1] to [0, 1].
  - fee-adjusted premium: closer to zero is better. Scaled against a
    cap chosen as a fraction of the mean benchmark level so it works
    in any currency.

Each component is in [0, 1]; the weighted sum * 100 gives the 0-100
tracking-accuracy score.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import (
    correlations,
    deviation,
    deviation_stats,
    regression_fit,
    tracking_error,
)


@dataclass(frozen=True)
class TrackingWeights:
    pct_deviation: float = 0.30
    tracking_error: float = 0.30
    returns_correlation: float = 0.25
    fee_adjusted_alpha: float = 0.15

    def validate(self) -> None:
        total = (
            self.pct_deviation
            + self.tracking_error
            + self.returns_correlation
            + self.fee_adjusted_alpha
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Tracking weights must sum to 1.0, got {total}")


DEFAULT_TRACKING_WEIGHTS = TrackingWeights()
DEFAULT_TRACKING_WEIGHTS.validate()


# Scale calibrations (percent / fraction / absolute $). Tuned so that a
# well-tracked token (XAUT per the paper) lands near 90 and a drifting
# token lands below 50.
PCT_DEV_SCALE_PCT: float = 1.0  # where the curve hits 0.5
TRACKING_ERR_SCALE: float = 0.05  # 5% annualized is 0.5
FEE_ALPHA_SCALE_FRAC_OF_MEAN: float = 0.01  # 1% of mean benchmark


def _inverse_soft(x: float, scale: float) -> float:
    """Map |x| in [0, inf) to [0, 1]: 1 at zero, 0.5 at scale, -> 0 for large."""
    if np.isnan(x):
        return 0.0
    return float(1.0 / (1.0 + abs(x) / max(scale, 1e-12)))


def _corr_to_unit(c: float) -> float:
    """Map returns correlation in [-1, 1] to [0, 1]."""
    if np.isnan(c):
        return 0.0
    return float(max(0.0, min(1.0, (c + 1.0) / 2.0)))


@dataclass
class TrackingComponents:
    c_pct_deviation: float
    c_tracking_error: float
    c_returns_correlation: float
    c_fee_adjusted_alpha: float


def composite_tracking_score(
    pair: pd.DataFrame,
    fee_pct: float | None = None,
    weights: TrackingWeights | None = None,
) -> dict:
    """Return a dict with each normalized component, the composite score
    in [0, 100], and the raw metrics the score was computed from."""
    weights = weights or DEFAULT_TRACKING_WEIGHTS
    weights.validate()
    p = pair.dropna()
    if len(p) < 3:
        return {
            "score": float("nan"),
            "components": None,
            "raw": None,
            "n_days": len(p),
        }

    ds = deviation_stats(p)
    cs = correlations(p)
    te_ann = tracking_error(p, annualize=True)
    reg = regression_fit(p, fee_pct=fee_pct)
    mean_benchmark = float(p["benchmark"].mean())
    fee_alpha_scale = max(mean_benchmark * FEE_ALPHA_SCALE_FRAC_OF_MEAN, 1e-6)

    comps = TrackingComponents(
        c_pct_deviation=_inverse_soft(ds.mean_pct_dev, PCT_DEV_SCALE_PCT),
        c_tracking_error=_inverse_soft(te_ann, TRACKING_ERR_SCALE),
        c_returns_correlation=_corr_to_unit(cs.pearson_returns),
        c_fee_adjusted_alpha=_inverse_soft(
            reg.fee_adjusted_alpha if reg.fee_adjusted_alpha is not None else 0.0,
            fee_alpha_scale,
        ),
    )
    composite = (
        weights.pct_deviation * comps.c_pct_deviation
        + weights.tracking_error * comps.c_tracking_error
        + weights.returns_correlation * comps.c_returns_correlation
        + weights.fee_adjusted_alpha * comps.c_fee_adjusted_alpha
    )
    return {
        "score": round(composite * 100.0, 2),
        "components": comps,
        "raw": {
            "mean_pct_dev": ds.mean_pct_dev,
            "tracking_error_annualized": te_ann,
            "pearson_returns": cs.pearson_returns,
            "fee_adjusted_alpha": reg.fee_adjusted_alpha,
            "mean_benchmark": mean_benchmark,
        },
        "n_days": int(len(p)),
    }
