"""
CLI entry point for the Phase 1 MVP: PAXG + XAUT liquidity and tracking
accuracy against spot gold.

Usage:
  python scripts/run_gold_mvp.py --xau-csv path/to/xau.csv
  python scripts/run_gold_mvp.py --xau-csv xau.csv --refresh
  python scripts/run_gold_mvp.py --xau-csv xau.csv --token PAXG \
                                 --start-block 16000000 --end-block 20000000

Expects an Etherscan API key in .env. XAU CSV is the user-provided spot
gold file (Investing.com daily export preferred).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running this from the repo root as a plain script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config, pipeline
from src.etherscan import EtherscanClient
from src.tracking import prices as track_prices


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the gold MVP liquidity + tracking-accuracy pipeline."
    )
    p.add_argument(
        "--xau-csv",
        type=Path,
        required=True,
        help="Path to a spot-gold daily CSV (Investing.com format or simple date,close).",
    )
    p.add_argument(
        "--xau-format",
        choices=["investing", "simple"],
        default="investing",
        help="Spot-gold CSV format. Default: investing.",
    )
    p.add_argument("--start-block", type=int, default=0)
    p.add_argument("--end-block", type=int, default=99_999_999)
    p.add_argument(
        "--token",
        choices=["PAXG", "XAUT", "both"],
        default="both",
    )
    p.add_argument("--refresh", action="store_true", help="Ignore caches.")
    p.add_argument(
        "--output-dir", type=Path, default=None, help="Where to write CSV summaries."
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def _select_tokens(name: str):
    if name == "PAXG":
        return (config.PAXG,)
    if name == "XAUT":
        return (config.XAUT,)
    return config.GOLD_TOKENS


def _load_xau(args) -> "pd.DataFrame":  # noqa: F821
    if args.xau_format == "investing":
        return track_prices.load_xau_investing_csv(args.xau_csv)
    return track_prices.load_simple_csv(args.xau_csv)


def _print_report(arts, scored, trackings, paths) -> None:
    print()
    print("=" * 68)
    print("RWA LIQUIDITY MONITOR - GOLD MVP REPORT")
    print("=" * 68)
    for a in arts:
        print(f"\n[{a.symbol}]")
        print(f"  transfers total: {len(a.transfers_df):,}")
        real = int(
            ((~a.transfers_df["is_mint"]) & (~a.transfers_df["is_burn"])).sum()
        ) if not a.transfers_df.empty else 0
        print(f"  real transfers : {real:,}")
        holders_end = int((a.balances > 1e-12).sum())
        supply_end = float(a.balances[a.balances > 1e-12].sum())
        print(f"  holders end    : {holders_end:,}")
        print(f"  supply end     : {supply_end:,.4f}")
        print(f"  HHI            : {a.hhi:.4f}")
        print(f"  Gini           : {a.gini:.4f}")
        if a.amihud_illiq is not None:
            print(f"  Amihud ILLIQ   : {a.amihud_illiq:.4e}")
        print(
            f"  active age     : {a.temporal.active_age_days} days  "
            f"(first {a.temporal.first_activity} .. last {a.temporal.last_activity})"
        )
        print(
            f"  unique days    : {a.temporal.unique_days_active_total}  "
            f"longest streak {a.temporal.longest_active_day_streak}"
        )

    if not scored.empty:
        print("\nLiquidity score (per token per month, last 6 months):")
        tail = scored.tail(12)[
            ["token", "month", "supply", "turnover", "active_addresses",
             "liquidity_score", "liquidity_theater"]
        ]
        print(tail.to_string(index=False))
        flags = scored[scored["liquidity_theater"]][["token", "month"]]
        print(f"\nLiquidity-theater flags: {len(flags)} rows")
        if not flags.empty:
            print(flags.to_string(index=False))

    print("\nTracking-accuracy score:")
    for r in trackings:
        c = r.composite
        raw = c["raw"]
        print(
            f"  {r.symbol:6s} [{r.mode:7s}]  "
            f"score={c['score']:.2f}  "
            f"days={c['n_days']}  "
            f"mean_pct_dev={raw['mean_pct_dev']:.4f}  "
            f"TE_ann={raw['tracking_error_annualized']:.4f}  "
            f"pearson_ret={raw['pearson_returns']:.4f}"
        )

    print("\nFiles:")
    for k, p in paths.items():
        print(f"  {k:20s} {p}")


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config.require_etherscan_key()  # explicit early check

    tokens = _select_tokens(args.token)
    xau = _load_xau(args)
    print(f"Loaded XAU: {len(xau)} rows, {xau.index.min()} .. {xau.index.max()}")

    esc = EtherscanClient()
    cgc = track_prices.CoinGeckoClient()

    arts = []
    for tok in tokens:
        a = pipeline.build_token_artifacts(
            tok,
            client=esc,
            cg_client=cgc,
            start_block=args.start_block,
            end_block=args.end_block,
            refresh=args.refresh,
        )
        arts.append(a)

    scored = pipeline.score_all_liquidity(arts)

    trackings = []
    for tok, art in zip(tokens, arts):
        trackings.extend(pipeline.run_tracking(tok, art, xau))

    paths = pipeline.write_outputs(arts, scored, trackings, out_dir=args.output_dir)
    _print_report(arts, scored, trackings, paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
