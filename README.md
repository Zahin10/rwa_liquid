# RWA Liquidity Monitor

An open, reproducible monitor for the two questions that actually matter about a
tokenized real-world asset (RWA): **is it really being traded, or just sitting
there?** and **does its price actually track the real thing it claims to
represent?**

MVP scope: tokenized gold on Ethereum (PAXG, XAUT) benchmarked against spot
gold (XAU). Extensible to tokenized treasuries and real estate.

## Why
Headline market cap is a terrible liquidity signal. A token can show billions
in on-chain value while almost no addresses actually transact in it — the
"liquidity theater" pattern documented across the academic RWA literature.
RWA.xyz measures this behind an enterprise paywall; the research papers that
define the methodology publish their findings once and freeze. This project
turns that methodology into a free, continuously-runnable tool with every
formula and data source traceable in the code.

## Methodology (two scoring engines)

### Liquidity Score (0-100, per token per month)
Composite of on-chain activity proxies:
- **Turnover** = monthly transfer volume / total asset value
- **log(monthly active addresses)** — participation breadth
- **Active-address / holder ratio** — participation intensity
- **ActiveMonth binary + persistence** (unique days active, longest streak)
- **log(holders)** — ownership breadth
- Optional: Amihud illiquidity (|return| / dollar volume), HHI concentration

Surfaces a **liquidity-theater flag** when total value is top-quartile but
turnover and active participation are both low.

### Tracking-Accuracy Score (0-100, per token vs. benchmark)
- Mean & std of daily deviation D_t = P_token - P_benchmark
- Annualized tracking error (std of daily return differences)
- Tracking difference (cumulative return gap)
- Pearson and Spearman correlation (on levels and returns)
- Both weekday-only and 24/7 (forward-filled) views to expose the crypto
  weekend microstructure effect

## Data sources (all free tier)
- Etherscan free API — raw ERC-20 Transfer event logs
- CoinGecko — token market prices
- Spot gold (XAU) — manual CSV from Investing.com or LBMA via DBnomics
  (licensing precludes an automated fetch)

## Caveats (stated upfront)
- Transfers include mints, redemptions, and custodial moves, not just real
  trades. On-chain activity is a proxy, not a measure of execution quality.
- Holder counts are address counts, not people counts.
- Short on-chain histories give low statistical power; non-parametric methods
  are preferred.
- Ethereum-only; multichain assets (e.g. BENJI on Stellar) are under-counted
  if their primary chain isn't Ethereum.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env with your Etherscan key
```

## Project layout
```
src/
  config.py          constants, token addresses, env loader
  etherscan.py       paginated, rate-limited client
  transfers.py       raw transfer parsing + zero-address handling
  balances.py        reconstructed holder balance table
  liquidity/         turnover, activity, temporal, concentration, Amihud, score
  tracking/          price fetch, deviation, tracking error, correlation, score
  pipeline.py        end-to-end orchestration
scripts/
  run_gold_mvp.py    CLI for the PAXG + XAUT MVP
```

## Citations (methodology)
- Mafrur, R. (2026). *Tokenized but Illiquid? Evidence from Real-World Asset
  Markets.* arXiv:2606.01131.
- Mafrur, R. (2025). *Tokenize Everything, But Can You Sell It?*
  arXiv:2508.11651.
- Gulum, Ashfaq, Pfeifer & Gürpinar (2026). *Tokenized Gold in Crypto Markets:
  Tracking Accuracy and Portfolio Performance.* MDPI FinTech 5(1):19.
- Amihud, Y. (2002). *Illiquidity and Stock Returns.* J. Financial Markets
  5(1):31-56.
