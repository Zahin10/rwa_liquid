"""
Parse raw Etherscan ERC-20 Transfer records into a clean, typed DataFrame.

Every downstream metric reads this canonical schema. Mint / burn flagging
happens here because the zero-address rule is central to every holder,
supply, and turnover calculation that follows.
"""
from __future__ import annotations

import logging
from decimal import Decimal
from pathlib import Path
from typing import Iterable

import pandas as pd
from tqdm import tqdm

from . import config
from .etherscan import EtherscanClient

log = logging.getLogger(__name__)


TRANSFERS_SCHEMA: dict[str, str] = {
    "block_number": "int64",
    "block_timestamp": "datetime64[ns, UTC]",
    "tx_hash": "string",
    "log_index": "int64",
    "from_address": "string",
    "to_address": "string",
    "raw_value": "string",  # keep as string; decoded to scaled float separately
    "value": "float64",     # scaled by token decimals (human units)
    "is_mint": "bool",
    "is_burn": "bool",
}


def _scale(raw_value: str, decimals: int) -> float:
    """Convert integer raw value string to human-decimal float."""
    if not raw_value:
        return 0.0
    # Decimal avoids 64-bit float precision loss on wei-sized ints.
    return float(Decimal(raw_value) / (Decimal(10) ** decimals))


def transfers_to_dataframe(
    records: Iterable[dict], decimals: int
) -> pd.DataFrame:
    rows = []
    for r in records:
        from_a = (r.get("from") or "").lower()
        to_a = (r.get("to") or "").lower()
        raw = r.get("value", "0")
        rows.append(
            {
                "block_number": int(r["blockNumber"]),
                "block_timestamp": pd.to_datetime(
                    int(r["timeStamp"]), unit="s", utc=True
                ),
                "tx_hash": r.get("hash", ""),
                "log_index": int(r.get("logIndex", 0) or 0),
                "from_address": from_a,
                "to_address": to_a,
                "raw_value": raw,
                "value": _scale(raw, decimals),
                "is_mint": from_a == config.ZERO_ADDRESS,
                "is_burn": to_a == config.ZERO_ADDRESS,
            }
        )
    if not rows:
        # Return an empty frame with the expected columns/dtypes.
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in TRANSFERS_SCHEMA.items()})
    df = pd.DataFrame(rows)
    # Dedupe: (tx_hash, log_index) is the canonical event identity. The
    # paging cursor can revisit a block's remaining transfers if we weren't
    # careful, so this is belt-and-braces.
    df = df.drop_duplicates(subset=["tx_hash", "log_index"]).sort_values(
        ["block_number", "log_index"]
    ).reset_index(drop=True)
    return df


def fetch_all_transfers(
    token: config.TokenSpec,
    client: EtherscanClient | None = None,
    start_block: int = 0,
    end_block: int = 99_999_999,
    progress: bool = True,
) -> pd.DataFrame:
    """Fetch every transfer for a token in [start_block, end_block] and return
    a cleaned DataFrame."""
    client = client or EtherscanClient()
    all_rows: list[dict] = []
    pages = client.iter_token_transfers(
        contract_address=token.contract_address,
        start_block=start_block,
        end_block=end_block,
    )
    bar = tqdm(desc=f"{token.symbol} transfers", unit="rec") if progress else None
    for page in pages:
        all_rows.extend(page)
        if bar is not None:
            bar.update(len(page))
    if bar is not None:
        bar.close()
    return transfers_to_dataframe(all_rows, decimals=token.decimals)


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def transfers_path(token: config.TokenSpec) -> Path:
    return config.RAW_DIR / f"{token.symbol.lower()}_transfers.parquet"


def mint_burn_summary(df: pd.DataFrame) -> dict[str, float]:
    """Separate mints and burns from real transfers for sanity checks."""
    return {
        "total_transfers": int(len(df)),
        "mints": int(df["is_mint"].sum()),
        "burns": int(df["is_burn"].sum()),
        "real_transfers": int(((~df["is_mint"]) & (~df["is_burn"])).sum()),
        "total_minted": float(df.loc[df["is_mint"], "value"].sum()),
        "total_burned": float(df.loc[df["is_burn"], "value"].sum()),
        "net_supply": float(df.loc[df["is_mint"], "value"].sum()
                            - df.loc[df["is_burn"], "value"].sum()),
    }
