"""Shared fixtures."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest  # noqa: E402

from src import config  # noqa: E402


@pytest.fixture
def three_month_raw_18dec():
    """Hand-crafted stream: Jan mint 10 to A + 5 to B; Feb A->C 3 + B burn 2;
    Mar C->A 1 + C->B 0.5. 18 decimals."""
    return [
        {"blockNumber": "1", "timeStamp": "1704067200", "hash": "0x1",
         "logIndex": "0", "from": config.ZERO_ADDRESS, "to": "0xaaa",
         "value": "10000000000000000000"},
        {"blockNumber": "2", "timeStamp": "1704067260", "hash": "0x2",
         "logIndex": "0", "from": config.ZERO_ADDRESS, "to": "0xbbb",
         "value": "5000000000000000000"},
        {"blockNumber": "3", "timeStamp": "1706745600", "hash": "0x3",
         "logIndex": "0", "from": "0xaaa", "to": "0xccc",
         "value": "3000000000000000000"},
        {"blockNumber": "4", "timeStamp": "1706745660", "hash": "0x4",
         "logIndex": "0", "from": "0xbbb", "to": config.ZERO_ADDRESS,
         "value": "2000000000000000000"},
        {"blockNumber": "5", "timeStamp": "1709251200", "hash": "0x5",
         "logIndex": "0", "from": "0xccc", "to": "0xaaa",
         "value": "1000000000000000000"},
        {"blockNumber": "6", "timeStamp": "1709337600", "hash": "0x6",
         "logIndex": "0", "from": "0xccc", "to": "0xbbb",
         "value": "500000000000000000"},
    ]
