"""
Alternative scoring: within-month cross-sectional normalization.

Rationale:
  The pooled scoring in score.py mixes months — a quiet month for every
  token scores near the floor and an active month near the ceiling,
  which answers the question 'how liquid was this token overall?'.

  Within-month normalization answers a different question: 'of the
  tokens observed THIS MONTH, which was more liquid?'. This is the
  shape you want in a live dashboard that updates monthly, because
  a token's score doesn't drop just because the whole asset class had
  a slow month.

  Both views are legitimate. Pooled is the default (matches the
  academic panel treatment). This file keeps the alternative around
  for comparison and A/B testing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from . import score as base_score


def composite_liquidity_score_within_month(
    metrics_df: pd.DataFrame,
    cfg: base_score.ScoreConfig | None = None,
) -> pd.DataFrame:
    """Same shape as the pooled variant, but normalization is applied
    per-month (groupby month → normalize → recombine)."""
    cfg = cfg or base_score.ScoreConfig()
    cfg.weights.validate()
    if metrics_df.empty:
        return metrics_df.copy()

    normalize = base_score.normalize
    persistence = base_score._persistence_component

    def _score_month(sub: pd.DataFrame) -> pd.DataFrame:
        s = sub.copy()
        s["n_turnover"] = normalize(s["turnover"], cfg.normalization)
        s["n_log_active_addresses"] = normalize(
            s["log_active_addresses"], cfg.normalization
        )
        s["n_active_address_ratio"] = normalize(
            s["active_address_ratio"], cfg.normalization
        )
        s["n_persistence"] = persistence(s, cfg.normalization)
        s["n_log_holders"] = normalize(s["log_holders"], cfg.normalization)
        w = cfg.weights
        s["liquidity_score"] = (
            (
                w.turnover * s["n_turnover"]
                + w.log_active_addresses * s["n_log_active_addresses"]
                + w.active_address_ratio * s["n_active_address_ratio"]
                + w.active_month_persistence * s["n_persistence"]
                + w.log_holders * s["n_log_holders"]
            )
            * 100.0
        ).round(2)
        return s

    out = (
        metrics_df.groupby("month", group_keys=False)
        .apply(_score_month)
        .reset_index(drop=True)
    )
    out["liquidity_theater"] = base_score.liquidity_theater_flag(
        out, value_column=cfg.value_column
    )
    return out
