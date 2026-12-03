# Paper intelligence and trial diagnostics

## What runs in the paper engine

- A separate two-second open-position task rotates through up to five positions per poll and fetches fresh public order books. It calls the existing paper exit logic only; it has no order placement path. Kalshi's shared REST limiter remains in force, so a sufficiently large position set can take longer than five seconds to cycle.
- The main scanner continues to cache/discover markets independently. Market snapshots record best-level and top-five depth, bid/ask pressure, spread, microprice, 3/10-observation momentum, realized quote volatility, reversal flags, traded volume, freshness, and (when two public venues agree) a median underlying BTC/ETH spot price. A parseable contract threshold is compared with that spot price. Missing/crossed/very wide or thin books block entries; stale candle-based signals are blocked.
- The exit policy retains the existing fee-aware 20-cent net-profit activation and trailing protection. It does not automatically close at activation. Existing validated shadow learning may change the giveback threshold; risk sizing remains governed by the existing limits.
- The market-outcome learner stores the first reliable, open-market feature snapshot per ticker, labels it only when a public market result is known, and fits a small regularized logistic classifier in a worker thread. Initial activation uses a chronological 70/30 split and requires at least 100 labeled markets and 20 validation samples. Later candidates are evaluated on at least 20 newly resolved markets that follow the active model's validation period; a candidate must beat both the naive baseline and the current model on that fresh holdout. Validation accuracy must also be no worse than the majority-class baseline. The first sample is preserved per ticker; a rejected candidate never replaces a validated model. A validated model changes signal probability by at most 20%; it does not override quality, accounting, kill-switch, or financial-risk checks.
- `bot_status.paper_daily_report_latest` and `bot_status.paper_daily_report:YYYY-MM-DD` hold the daily JSON report. They include equity and net results after recorded fees, trade counts, drawdown, durations where entry timestamps are available, market/strategy breakdowns, exit outcomes, shadow results, learning status, accounting/risk state, source health, errors, and processing latency. Reports are local; no message or paid reporting service is used.

## Data and model limits

The model starts unvalidated and therefore does not influence trades until enough resolved, locally collected market samples pass the chronological holdout. It can seed training from verified legacy `bot_settlements` rows by deriving the YES price from the recorded signed contract quantity and exact cost basis, paired with the recorded market result. Legacy rows contribute only that observed price; missing book/candle features use fixed documented imputation defaults. No historical quote or result is guessed, and no ledger row is changed. It also uses persistent live feature snapshots collected after this upgrade; existing local Kalshi market/candle history remains available to the existing backtester. A failure or insufficient sample count leaves the current validated model intact (or no model active).

The execution client is intentionally public-REST-only and rejects Kalshi trading credentials. The separate WebSocket recorder in this repository requires authentication and is not wired into the engine, so the running engine uses fresh REST quotes with the existing shared 3-request/second limiter. This means one to five second position checks are achievable for a small set of positions, not guaranteed under rate limits, API backoff, or a large position backlog. The fast monitor exposes its poll count, quote count, errors, last poll, and observed quote age in `paper_position_monitor`.

Sportsbook requests remain subject to the existing 15-credit/day ceiling. This upgrade neither raises the cap nor buys credits. The model, data diagnostics, and performance report do not invent unavailable sportsbook lines, odds, payouts, or outcomes.

## Open-source design and license review

The implementation uses general design ideas only: event-driven separation and data-quality checks (NautilusTrader), background chronological retraining and retained models (FreqAI), explicit train/validation separation (FinRL), and reusable time-indexed feature records (Qlib). No upstream source code or pretrained model was copied, and no trading framework was added as a dependency.

- [NautilusTrader](https://github.com/nautechsystems/nautilus_trader): GNU LGPL v3.0.
- [Freqtrade / FreqAI](https://github.com/freqtrade/freqtrade): GNU GPL v3.0.
- [FinRL](https://github.com/AI4Finance-Foundation/FinRL): MIT.
- [Microsoft Qlib](https://github.com/microsoft/qlib): MIT.

Because no upstream code is vendored, those upstream license terms do not attach to copied files in this upgrade. Review was based on the upstream project README/license pages on 2026-12-02; upstream terms can change, so recheck before copying or adding code from any project.
