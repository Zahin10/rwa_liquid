"""
Central configuration: token addresses, API endpoints, chain IDs, and
scoring weights.

All contract addresses verified against Etherscan and issuer documentation
(see README citations). Addresses are checksummed where possible but
Etherscan accepts lowercase, so we normalize on use.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"

for _d in (RAW_DIR, PROCESSED_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
load_dotenv(PROJECT_ROOT / ".env")

ETHERSCAN_API_KEY: str = os.environ.get("ETHERSCAN_API_KEY", "")
ETHERSCAN_BASE_URL: str = os.environ.get(
    "ETHERSCAN_BASE_URL", "https://api.etherscan.io/api"
)
COINGECKO_BASE_URL: str = os.environ.get(
    "COINGECKO_BASE_URL", "https://api.coingecko.com/api/v3"
)

# ---------------------------------------------------------------------------
# Rate limits (free tiers, conservative)
# ---------------------------------------------------------------------------
ETHERSCAN_CALLS_PER_SEC: float = 4.5  # slightly under the 5/sec free cap
ETHERSCAN_RECORDS_PER_PAGE: int = 1000  # post-2026-07 free-tier cap
COINGECKO_CALLS_PER_MIN: int = 25  # free tier is ~30/min; stay below


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TokenSpec:
    symbol: str
    name: str
    issuer: str
    contract_address: str
    decimals: int
    chain: str = "ethereum"
    coingecko_id: Optional[str] = None
    benchmark_symbol: Optional[str] = None  # e.g. "XAU" for gold tokens
    issuer_fee_pct: float = 0.0  # one-way redemption fee, for tracking regression


PAXG = TokenSpec(
    symbol="PAXG",
    name="PAX Gold",
    issuer="Paxos Trust Company",
    contract_address="0x45804880De22913dAFE09f4980848ECE6EcbAf78",
    decimals=18,
    coingecko_id="pax-gold",
    benchmark_symbol="XAU",
    issuer_fee_pct=1.0,
)

XAUT = TokenSpec(
    symbol="XAUT",
    name="Tether Gold",
    issuer="TG Commodities Limited",
    contract_address="0x68749665FF8D2d112Fa859AA293F07A622782F38",
    decimals=6,
    coingecko_id="tether-gold",
    benchmark_symbol="XAU",
    issuer_fee_pct=0.25,
)

GOLD_TOKENS: tuple[TokenSpec, ...] = (PAXG, XAUT)

# Phase-2 (treasuries) specs are kept here for extension but not run by
# the gold MVP. Addresses from the methodology research report.
BUIDL = TokenSpec(
    symbol="BUIDL",
    name="BlackRock USD Institutional Digital Liquidity Fund",
    issuer="BlackRock / Securitize",
    contract_address="0x7712c34205737192402172409a8F7ccef8aA2AEc",
    decimals=6,
)
OUSG = TokenSpec(
    symbol="OUSG",
    name="Ondo Short-Term US Government Bond Fund",
    issuer="Ondo Finance",
    contract_address="0x1B19C19393e2d034D8Ff31ff34c81252FcBbee92",
    decimals=18,
)

ZERO_ADDRESS: str = "0x0000000000000000000000000000000000000000"

# ---------------------------------------------------------------------------
# Scoring weights (Mafrur 2026 composite liquidity score)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LiquidityWeights:
    turnover: float = 0.35
    log_active_addresses: float = 0.25
    active_address_ratio: float = 0.15
    active_month_persistence: float = 0.15
    log_holders: float = 0.10

    def validate(self) -> None:
        total = (
            self.turnover
            + self.log_active_addresses
            + self.active_address_ratio
            + self.active_month_persistence
            + self.log_holders
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Liquidity weights must sum to 1.0, got {total}")


DEFAULT_LIQUIDITY_WEIGHTS = LiquidityWeights()
DEFAULT_LIQUIDITY_WEIGHTS.validate()

# Theater flag thresholds — value top quartile, turnover + participation bottom
LIQUIDITY_THEATER_VALUE_PERCENTILE: float = 0.75
LIQUIDITY_THEATER_TURNOVER_PERCENTILE: float = 0.25
LIQUIDITY_THEATER_ACTIVE_PERCENTILE: float = 0.25


def require_etherscan_key() -> str:
    """Raise with a helpful message if the Etherscan key is missing."""
    if not ETHERSCAN_API_KEY:
        raise RuntimeError(
            "ETHERSCAN_API_KEY is not set. Copy .env.example to .env and "
            "paste your key from https://etherscan.io/apis."
        )
    return ETHERSCAN_API_KEY
