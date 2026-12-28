"""
Price data loaders: CoinGecko for token market prices, CSV loaders for
spot gold (XAU) because XAU data has licensing restrictions that preclude
an automated fetch (per Ashfaq et al. 2026).

Two load paths for XAU:
  1. Investing.com CSV (the paper's primary source). Typical columns:
     "Date","Price","Open","High","Low","Vol.","Change %". The 'Price'
     column is the daily close. Dates are "MM/DD/YYYY" and numbers are
     thousands-separated.
  2. A simple "date,close" CSV as a fallback for any other provider.

Both return the same canonical schema: a DataFrame indexed by date
(UTC midnight, no tz) with a single 'close' column.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from .. import config

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CoinGecko token prices
# ---------------------------------------------------------------------------
class CoinGeckoError(RuntimeError):
    pass


class CoinGeckoClient:
    """Minimal CoinGecko client for daily close prices. Free tier only."""

    def __init__(
        self,
        base_url: str | None = None,
        cache_dir: Path | None = None,
        use_cache: bool = True,
        min_call_interval_sec: float = 2.4,  # ~25/min
    ) -> None:
        self.base_url = base_url or config.COINGECKO_BASE_URL
        self.cache_dir = cache_dir or config.CACHE_DIR / "coingecko"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache
        self.min_call_interval_sec = min_call_interval_sec
        self._last_call = 0.0
        self._session = requests.Session()

    def _wait(self) -> None:
        now = time.monotonic()
        gap = now - self._last_call
        if gap < self.min_call_interval_sec:
            time.sleep(self.min_call_interval_sec - gap)
        self._last_call = time.monotonic()

    def market_chart(
        self, coingecko_id: str, vs_currency: str = "usd", days: str | int = "max"
    ) -> dict:
        cache_path = self.cache_dir / f"{coingecko_id}_{vs_currency}_{days}.json"
        if self.use_cache and cache_path.exists():
            import json

            return json.loads(cache_path.read_text())
        self._wait()
        url = f"{self.base_url}/coins/{coingecko_id}/market_chart"
        resp = self._session.get(
            url, params={"vs_currency": vs_currency, "days": days}, timeout=30
        )
        if resp.status_code != 200:
            raise CoinGeckoError(f"CoinGecko {resp.status_code}: {resp.text[:200]}")
        import json

        payload = resp.json()
        if self.use_cache:
            cache_path.write_text(json.dumps(payload))
        return payload

    def daily_close(
        self, coingecko_id: str, vs_currency: str = "usd", days: str | int = "max"
    ) -> pd.DataFrame:
        """Return a DataFrame indexed by date (UTC midnight, tz-naive)
        with a 'close' column. CoinGecko's market_chart gives timestamped
        points; we take the last point per UTC day."""
        payload = self.market_chart(coingecko_id, vs_currency, days)
        pts = payload.get("prices") or []
        if not pts:
            return pd.DataFrame(columns=["close"])
        df = pd.DataFrame(pts, columns=["ms", "price"])
        df["ts"] = pd.to_datetime(df["ms"], unit="ms", utc=True).dt.tz_localize(None)
        df["date"] = df["ts"].dt.normalize()
        daily = df.groupby("date", sort=True)["price"].last().rename("close")
        return daily.to_frame()


# ---------------------------------------------------------------------------
# Spot gold (XAU) CSV loaders
# ---------------------------------------------------------------------------
def load_xau_investing_csv(path: Path | str) -> pd.DataFrame:
    """Load a spot-gold CSV in the Investing.com daily export format.
    Expected columns: Date, Price, Open, High, Low, Vol., Change %."""
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() == "date"), None)
    price_col = next(
        (c for c in df.columns if c.lower() in ("price", "close", "close*")), None
    )
    if date_col is None or price_col is None:
        raise ValueError(
            f"Investing.com CSV must have Date and Price columns; got {df.columns.tolist()}"
        )
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col], errors="coerce"),
            "close": pd.to_numeric(
                df[price_col].astype(str).str.replace(",", "", regex=False),
                errors="coerce",
            ),
        }
    )
    out = out.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
    out["date"] = out["date"].dt.tz_localize(None).dt.normalize()
    return out.set_index("date")[["close"]]


def load_simple_csv(path: Path | str, date_col: str = "date", close_col: str = "close") -> pd.DataFrame:
    """Fallback loader: any 'date,close' CSV."""
    df = pd.read_csv(path)
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col], errors="coerce"),
            "close": pd.to_numeric(df[close_col], errors="coerce"),
        }
    )
    out = out.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
    out["date"] = out["date"].dt.tz_localize(None).dt.normalize()
    return out.set_index("date")[["close"]]


# ---------------------------------------------------------------------------
# Aligning a token price series against XAU
# ---------------------------------------------------------------------------
def align_pair(
    token_daily: pd.DataFrame,
    benchmark_daily: pd.DataFrame,
    mode: str = "weekday",
) -> pd.DataFrame:
    """Join a token's daily close with a benchmark's daily close, two modes:

      mode='weekday' — inner join on dates where both have a price. Matches
                       Ashfaq et al.'s weekday-only dataset.
      mode='24_7'    — outer join on the union of dates; forward-fill the
                       benchmark across its non-trading days (weekends/holidays)
                       so crypto's 24/7 price has a benchmark to compare to.
                       This exposes the crypto-microstructure weekend effect.

    Returns a DataFrame indexed by date with columns 'token' and 'benchmark'.
    """
    t = token_daily.rename(columns={"close": "token"})
    b = benchmark_daily.rename(columns={"close": "benchmark"})
    if mode == "weekday":
        joined = t.join(b, how="inner").dropna()
    elif mode == "24_7":
        joined = t.join(b, how="outer").sort_index()
        joined["benchmark"] = joined["benchmark"].ffill()
        joined = joined.dropna()
    else:
        raise ValueError(f"Unknown align mode: {mode}")
    return joined
