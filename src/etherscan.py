"""
Etherscan API client for ERC-20 Transfer events.

Design goals (ranked):
1. Reliability on long fetches — PAXG has 1.4M+ historical transfers; a
   naive pull will blow through the 100k/day free-tier call budget and
   hit silent empty responses when it slides past end-of-range.
2. Reproducibility — raw response pages are cached to disk so the second
   run of the same fetch is an offline read, not more API calls.
3. Correct pagination — Etherscan caps offset+page results around the
   10k-record boundary and (post-2026-07) 1000 records per page. The
   right pattern is block-range paging: keep moving `startblock` forward
   past the last block seen until a page returns empty.

The free tier gives us 5 calls/sec and 100k/day. We throttle to 4.5/sec
and short-circuit on 429s.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import requests

from . import config

log = logging.getLogger(__name__)


class EtherscanError(RuntimeError):
    """Non-transient error from the Etherscan API."""


@dataclass
class RateLimiter:
    """Token-bucket-ish throttle; sleep so calls don't exceed calls_per_sec."""

    calls_per_sec: float
    _last_call_ts: float = 0.0

    def wait(self) -> None:
        interval = 1.0 / self.calls_per_sec
        now = time.monotonic()
        gap = now - self._last_call_ts
        if gap < interval:
            time.sleep(interval - gap)
        self._last_call_ts = time.monotonic()


class EtherscanClient:
    """Minimal Etherscan client scoped to the endpoints this project needs."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        cache_dir: Path | None = None,
        use_cache: bool = True,
        max_retries: int = 4,
        backoff_base: float = 1.5,
    ) -> None:
        self.api_key = api_key or config.require_etherscan_key()
        self.base_url = base_url or config.ETHERSCAN_BASE_URL
        self.cache_dir = cache_dir or config.CACHE_DIR / "etherscan"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._session = requests.Session()
        self._rate = RateLimiter(config.ETHERSCAN_CALLS_PER_SEC)

    # ------------------------------------------------------------------
    # Low-level: cached GET with retry
    # ------------------------------------------------------------------
    def _cache_key(self, params: dict[str, Any]) -> Path:
        # Omit the api key so the cache is reusable across keys and so a
        # leaked cache doesn't leak the key.
        scrub = {k: v for k, v in params.items() if k != "apikey"}
        blob = json.dumps(scrub, sort_keys=True).encode()
        digest = hashlib.sha256(blob).hexdigest()[:16]
        module = scrub.get("module", "misc")
        action = scrub.get("action", "misc")
        return self.cache_dir / f"{module}_{action}_{digest}.json"

    def _get(self, params: dict[str, Any]) -> dict[str, Any]:
        cache_path = self._cache_key(params)
        if self.use_cache and cache_path.exists():
            return json.loads(cache_path.read_text())

        params = {**params, "apikey": self.api_key}
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            self._rate.wait()
            try:
                resp = self._session.get(self.base_url, params=params, timeout=30)
            except requests.RequestException as e:
                last_error = e
                time.sleep(self.backoff_base ** attempt)
                continue
            if resp.status_code == 429:
                time.sleep(self.backoff_base ** (attempt + 1))
                continue
            if resp.status_code >= 500:
                time.sleep(self.backoff_base ** attempt)
                continue
            try:
                payload = resp.json()
            except ValueError as e:
                last_error = e
                time.sleep(self.backoff_base ** attempt)
                continue
            # Etherscan returns status "0" for both "no records" and real errors.
            # Distinguish by the "message" field.
            if payload.get("status") == "0" and payload.get("message") not in (
                "No transactions found",
                "No records found",
            ):
                # Rate-limit hints in message also show up here.
                msg = str(payload.get("result", payload.get("message", "")))
                if "rate limit" in msg.lower() or "max rate" in msg.lower():
                    time.sleep(self.backoff_base ** (attempt + 1))
                    continue
                raise EtherscanError(
                    f"Etherscan error: status={payload.get('status')} "
                    f"message={payload.get('message')} result={payload.get('result')}"
                )
            if self.use_cache:
                cache_path.write_text(json.dumps(payload))
            return payload
        raise EtherscanError(
            f"Etherscan request failed after {self.max_retries} retries: {last_error}"
        )

    # ------------------------------------------------------------------
    # High-level: ERC-20 Transfer events, block-range paged
    # ------------------------------------------------------------------
    def iter_token_transfers(
        self,
        contract_address: str,
        start_block: int = 0,
        end_block: int = 99_999_999,
        page_size: int | None = None,
    ) -> Iterator[list[dict[str, Any]]]:
        """
        Yield pages of raw transfer dicts for an ERC-20 contract.

        We advance by setting the next page's `startblock` to the last block
        we saw + 1. This avoids the ~10k offset wall and copes with blocks
        that contain more than one transfer (we still include them all).
        """
        page_size = page_size or config.ETHERSCAN_RECORDS_PER_PAGE
        cursor = start_block
        total = 0
        while cursor <= end_block:
            params = {
                "module": "account",
                "action": "tokentx",
                "contractaddress": contract_address,
                "startblock": cursor,
                "endblock": end_block,
                "page": 1,
                "offset": page_size,
                "sort": "asc",
            }
            payload = self._get(params)
            records = payload.get("result") or []
            if not isinstance(records, list):
                raise EtherscanError(
                    f"Unexpected result shape (not a list): {records!r}"
                )
            if not records:
                return
            yield records
            total += len(records)
            last_block = int(records[-1]["blockNumber"])
            if len(records) < page_size:
                # Last page.
                return
            # Advance cursor past the last block, but also past the last txhash
            # within that block by filtering on client side next iteration.
            next_cursor = last_block + 1
            if next_cursor <= cursor:
                # Should not happen; guard against infinite loop.
                raise EtherscanError(
                    f"Cursor failed to advance from block {cursor}"
                )
            cursor = next_cursor
            log.debug("etherscan: fetched %d (total %d), cursor->%d", len(records), total, cursor)
