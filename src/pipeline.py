"""
End-to-end pipeline: transfers -> balances -> monthly panel -> metrics
-> scores -> tracking -> report.

Every step reads only the public contract on the modules it depends on;
no hidden state. Intermediate artifacts are persisted to parquet / csv
so a second run can pick up where the first left off without hitting
the network.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from . import balances, config, transfers
from .etherscan import EtherscanClient
from .liquidity import amihud, metrics as liq_metrics, score as liq_score
from .tracking import prices as track_prices, score as track_score, metrics as track_metrics


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes that package the outputs per token + the cross-token result.
# ---------------------------------------------------------------------------
@dataclass
class TokenArtifacts:
    symbol: str
    transfers_df: pd.DataFrame
    balances: pd.Series
    monthly_panel: pd.DataFrame
    monthly_metrics: pd.DataFrame
    temporal: liq_metrics.TemporalStats
    hhi: float
    gini: float
    amihud_illiq: float | None
    daily_prices: pd.DataFrame | None


@dataclass
class TrackingReport:
    symbol: str
    mode: str  # 'weekday' or '24_7'
    summary: dict
    composite: dict  # from composite_tracking_score


# ---------------------------------------------------------------------------
# Per-token pipeline
# ---------------------------------------------------------------------------
def load_or_fetch_transfers(
    token: config.TokenSpec,
    client: EtherscanClient | None = None,
    start_block: int = 0,
    end_block: int = 99_999_999,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load cached parquet if present (and refresh is False), else fetch
    from Etherscan and persist."""
    path = transfers.transfers_path(token)
    if path.exists() and not refresh:
        log.info("Loading cached transfers for %s from %s", token.symbol, path)
        return transfers.load_parquet(path)
    log.info("Fetching transfers for %s from Etherscan", token.symbol)
    client = client or EtherscanClient()
    df = transfers.fetch_all_transfers(
        token, client=client, start_block=start_block, end_block=end_block
    )
    transfers.save_parquet(df, path)
    return df


def load_or_fetch_prices(
    token: config.TokenSpec,
    client: track_prices.CoinGeckoClient | None = None,
    days: str | int = "max",
    refresh: bool = False,
) -> pd.DataFrame | None:
    """CoinGecko daily close for the token's coingecko_id, cached to parquet."""
    if token.coingecko_id is None:
        return None
    path = config.RAW_DIR / f"{token.symbol.lower()}_coingecko_daily.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    client = client or track_prices.CoinGeckoClient()
    df = client.daily_close(token.coingecko_id, days=days)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def build_token_artifacts(
    token: config.TokenSpec,
    client: EtherscanClient | None = None,
    cg_client: track_prices.CoinGeckoClient | None = None,
    start_block: int = 0,
    end_block: int = 99_999_999,
    refresh: bool = False,
) -> TokenArtifacts:
    df = load_or_fetch_transfers(
        token, client=client, start_block=start_block, end_block=end_block, refresh=refresh
    )
    bal = balances.final_balances(df)
    panel = balances.monthly_panel(df)
    monthly = liq_metrics.build_monthly_metrics(panel, df)
    temporal = liq_metrics.temporal_stats(df)
    hhi = liq_metrics.herfindahl_hirschman(bal)
    g = liq_metrics.gini(bal)
    prices = load_or_fetch_prices(token, client=cg_client, refresh=refresh)
    ill = (
        amihud.amihud_illiquidity(df, prices)
        if prices is not None and not prices.empty
        else None
    )
    monthly["token"] = token.symbol  # stamp for cross-token composite later
    return TokenArtifacts(
        symbol=token.symbol,
        transfers_df=df,
        balances=bal,
        monthly_panel=panel,
        monthly_metrics=monthly,
        temporal=temporal,
        hhi=hhi,
        gini=g,
        amihud_illiq=ill,
        daily_prices=prices,
    )


# ---------------------------------------------------------------------------
# Cross-token liquidity scoring
# ---------------------------------------------------------------------------
def score_all_liquidity(arts: Iterable[TokenArtifacts]) -> pd.DataFrame:
    """Pool every token's monthly metrics, score, return flat frame."""
    frames = [a.monthly_metrics for a in arts if not a.monthly_metrics.empty]
    if not frames:
        return pd.DataFrame()
    pooled = pd.concat(frames, ignore_index=True)
    return liq_score.composite_liquidity_score(pooled)


# ---------------------------------------------------------------------------
# Tracking (per-token, per-mode)
# ---------------------------------------------------------------------------
def run_tracking(
    token: config.TokenSpec,
    art: TokenArtifacts,
    xau: pd.DataFrame,
    modes: tuple[str, ...] = ("weekday", "24_7"),
) -> list[TrackingReport]:
    out: list[TrackingReport] = []
    if art.daily_prices is None or art.daily_prices.empty:
        return out
    for mode in modes:
        pair = track_prices.align_pair(art.daily_prices, xau, mode=mode)
        if pair.empty or len(pair) < 3:
            continue
        summary = track_metrics.summarize(pair, fee_pct=token.issuer_fee_pct)
        composite = track_score.composite_tracking_score(
            pair, fee_pct=token.issuer_fee_pct
        )
        out.append(
            TrackingReport(symbol=token.symbol, mode=mode, summary=summary, composite=composite)
        )
    return out


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
def write_outputs(
    arts: list[TokenArtifacts],
    liquidity_scored: pd.DataFrame,
    tracking_reports: list[TrackingReport],
    out_dir: Path | None = None,
) -> dict[str, Path]:
    out_dir = out_dir or config.PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    # Monthly metrics w/ scores + theater flag, pooled across tokens.
    p_mm = out_dir / "monthly_metrics_scored.csv"
    liquidity_scored.to_csv(p_mm, index=False)
    paths["monthly_metrics"] = p_mm

    # Per-token snapshot summary.
    snapshot_rows = []
    for a in arts:
        snapshot_rows.append(
            {
                "token": a.symbol,
                "transfers_total": int(len(a.transfers_df)),
                "real_transfers": int(
                    ((~a.transfers_df["is_mint"]) & (~a.transfers_df["is_burn"])).sum()
                )
                if not a.transfers_df.empty
                else 0,
                "holders_end": int((a.balances > liq_metrics.EPS).sum()),
                "supply_end": float(a.balances[a.balances > liq_metrics.EPS].sum()),
                "hhi": a.hhi,
                "gini": a.gini,
                "amihud_illiq": a.amihud_illiq,
                "first_activity": a.temporal.first_activity,
                "last_activity": a.temporal.last_activity,
                "active_age_days": a.temporal.active_age_days,
                "unique_days_active": a.temporal.unique_days_active_total,
                "longest_active_day_streak": a.temporal.longest_active_day_streak,
            }
        )
    p_snap = out_dir / "token_snapshot.csv"
    pd.DataFrame(snapshot_rows).to_csv(p_snap, index=False)
    paths["token_snapshot"] = p_snap

    # Tracking summary rows.
    track_rows = []
    for r in tracking_reports:
        row = {"token": r.symbol, "mode": r.mode, **r.summary}
        row["tracking_score"] = r.composite["score"]
        track_rows.append(row)
    p_track = out_dir / "tracking_summary.csv"
    pd.DataFrame(track_rows).to_csv(p_track, index=False)
    paths["tracking_summary"] = p_track

    return paths
