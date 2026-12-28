# RWA Liquidity Monitor

An open, reproducible monitor for the two questions that actually matter
about a tokenized real-world asset (RWA):

1. **Is it really being traded, or just sitting there?** (liquidity)
2. **Does its price actually track the real thing it claims to represent?** (tracking accuracy)

Phase 1 MVP: tokenized gold on Ethereum — **PAXG** and **XAUT** — benchmarked against
spot gold (XAU). Extensible to tokenized treasuries (BUIDL, OUSG, USDY, USTB) and real
estate (RealT on Gnosis Chain) in later phases.

## Why

Headline market cap is a terrible liquidity signal. A token can show billions in
on-chain value while almost no addresses actually transact in it — the "liquidity
theater" pattern documented across the academic RWA literature. RWA.xyz measures this
behind an enterprise paywall; the research papers that define the methodology publish
their findings once and freeze. This project turns that methodology into a free,
continuously-runnable tool with every formula and data source traceable in the code.

## Scoring

### Liquidity Score (0-100, per token per month)

Composite of on-chain activity proxies, weights per Mafrur 2026:

| Component | Weight | Formula |
|---|---|---|
| Turnover | 35% | monthly transfer volume / month-end supply |
| log(active addresses) | 25% | log1p(distinct addresses transacting that month) |
| Active-address ratio | 15% | active addresses / holders |
| Active-month persistence | 15% | active_month flag blended with unique_days_active |
| log(holders) | 10% | log1p(end-of-month holder count) |

Additional reported metrics (not in the composite, but surfaced):

- Herfindahl-Hirschman Index and Gini (ownership concentration)
- Amihud (2002) ILLIQ = |daily return| / daily dollar volume
- Temporal: first/last activity, active age, unique days, longest consecutive-day streak

**Liquidity-theater flag**: true when total value is top-quartile but turnover AND
active-address ratio are both bottom-quartile.

### Tracking-Accuracy Score (0-100, per token vs. benchmark)

Soft-threshold composite of:

| Component | Weight | Formula |
|---|---|---|
| Absolute percent deviation | 30% | 1 / (1 + mean(|P_token - P_bench| / P_bench) / 1%) |
| Annualized tracking error | 30% | 1 / (1 + std(daily return diff) * sqrt(252) / 5%) |
| Pearson returns correlation | 25% | (pearson(returns) + 1) / 2 |
| Fee-adjusted premium | 15% | 1 / (1 + |mean(P_token - (1-fee) * P_bench)| / 1% * mean benchmark) |

Also reported: Spearman correlations, OLS fit (alpha, beta, R^2), tracking difference
(cumulative return gap), rolling volatility. Runs in two modes: **weekday-only**
(matches the gold market) and **24/7** (benchmark forward-filled across weekends;
exposes crypto microstructure effect).

## Data sources (all free tier)

| Source | Purpose | Notes |
|---|---|---|
| Etherscan free API | ERC-20 Transfer event logs | 5 calls/sec, 100k/day; disk-cached |
| CoinGecko | Token market prices | ~25 req/min free; disk-cached |
| Spot gold (XAU) | Benchmark | User-provided CSV (Investing.com or LBMA); no free API |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env with your Etherscan key from https://etherscan.io/apis
```

## Running

```bash
# Default: both PAXG and XAUT, full history
python scripts/run_gold_mvp.py --xau-csv path/to/xau_daily.csv

# Scoped block range (faster for first-run testing)
python scripts/run_gold_mvp.py --xau-csv xau.csv \
    --token PAXG --start-block 19000000 --end-block 21000000

# Ignore caches (force a fresh pull)
python scripts/run_gold_mvp.py --xau-csv xau.csv --refresh
```

Outputs land in `data/processed/`:

- `monthly_metrics_scored.csv` — every token-month with raw metrics, normalized
  components, 0-100 liquidity score, and liquidity-theater flag
- `token_snapshot.csv` — per-token snapshot (holders, supply, HHI, Gini, Amihud,
  temporal stats)
- `tracking_summary.csv` — per-token-per-mode tracking stats + 0-100 score

Plus a human-readable summary printed to stdout.

## Project layout

```
src/
  config.py            constants, token specs, env loader, weights
  etherscan.py         paginated, rate-limited client with disk cache
  transfers.py         raw-record parser; mint/burn flagging; parquet IO
  balances.py          holder reconstruction + monthly panel
  liquidity/
    metrics.py         Mafrur monthly metrics, temporal, HHI, Gini
    amihud.py          Amihud (2002) price-impact ILLIQ
    score.py           pooled cross-sectional 0-100 + theater flag
    score_within_month.py  alternative within-month scoring (experiment branch)
  tracking/
    prices.py          CoinGecko client, XAU CSV loaders, pair alignment
    metrics.py         deviation, tracking error, correlation, OLS fit
    score.py           composite tracking-accuracy 0-100
  pipeline.py          end-to-end orchestration
scripts/
  run_gold_mvp.py      CLI entry point
tests/                 pytest suite (13 tests)
```

## Branches

| Branch | Purpose |
|---|---|
| `main` | default: pooled cross-sectional normalization |
| `experiment/within-month-normalization` | alternative: per-month cross-sectional normalization |

## Caveats (stated upfront)

- **Transfers are not trades.** On-chain transfer volume includes mints, redemptions,
  and custodial movements, not just secondary trading. Mafrur treats these as
  proxies, not measures of execution quality.
- **Holder counts are address counts.** One owner can hold many addresses;
  custodians/contracts hold on behalf of many.
- **Short histories, low statistical power.** The RWA literature uses
  non-parametric methods (Kruskal-Wallis, Spearman) and emphasizes medians for
  this reason.
- **Ethereum-only.** Multichain tokens (e.g. BENJI on Stellar) are under-counted
  if their primary chain isn't Ethereum.
- **XAU licensing.** Investing.com / LBMA raw XAU data has redistribution
  restrictions; compute with it, don't redistribute it.

## Citations

- Mafrur, R. (2026). *Tokenized but Illiquid? Evidence from Real-World Asset
  Markets.* arXiv:2606.01131.
- Mafrur, R. (2025). *Tokenize Everything, But Can You Sell It? RWA Liquidity
  Challenges and the Road Ahead.* arXiv:2508.11651.
- Gulum, Ashfaq, Pfeifer & Gürpinar (2026). *Tokenized Gold in Crypto Markets:
  Tracking Accuracy and Portfolio Performance.* MDPI FinTech 5(1):19.
- Swinkels, L. (2023). *Empirical evidence on the ownership and liquidity of
  real estate tokens.* Financial Innovation 9:45.
- Kreppmeier, J., Laschinger, R., Steininger, B. I., Dorfleitner, G. (2023).
  Journal of Banking & Finance 154:106940.
- Amihud, Y. (2002). *Illiquidity and Stock Returns: Cross-Section and
  Time-Series Effects.* Journal of Financial Markets 5(1):31-56.
