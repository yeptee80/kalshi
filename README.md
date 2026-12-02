# Kalshi paper trading bot

This project reads public Kalshi market data and runs a persistent, simulated
paper account. It is locked to paper mode: the engine accepts only
`PaperExecutor`, the API client rejects non-GET requests and credentials, and
the former demo/live executor now refuses construction. No Kalshi orders are
sent.

Requires Python 3.12+.

## Run locally

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m kalshi_bot.execution.engine --mode paper --interval 60
```

The default account starts at $1,000. The engine keeps scanning while the
process is running, once per minute by default. It automatically includes all
discoverable 15-minute markets across categories, including BTC and ETH, plus
supported sports markets: moneylines, spreads, alternative spreads, and
totals. Scan categories and completed trade performance are available at the
dashboard API endpoints `/api/status` and `/api/performance`.

Start the dashboard separately if desired:

```bash
.venv/bin/python -m kalshi_bot.ui.server --host 0.0.0.0 --port 8420
```

Run automated tests:

```bash
.venv/bin/python -m pytest -q
```

## Risk controls and learning

- Starting balance: $1,000.
- Protected reserve: 20% of current equity.
- Maximum per-trade exposure: 3% of available funds.
- Maximum combined open exposure: 10% of available funds. Resting paper orders count toward the caps.
- Daily loss stop: 10% of current paper equity, checked against daily P/L and reset on the next UTC day.
- Fees are included in simulated fills and fee-aware exit estimates.
- Open positions, paper cash movements, resting orders, trailing-profit peaks, settlements, and outcomes are persisted in SQLite. A restart resumes from that state.
- Recent settled/closed outcomes trim later strategy sizing after poor results. Learning can reduce risk but cannot raise the 3% or 10% caps.
- Live 1-minute quote candles are stored for the latest 20 minutes. The cross-market candle strategy uses same-event price movement only as an experimental paper signal; it is not a validated forecast.

The sports scanner recognizes moneylines, spreads, alternative spreads, and
totals. Bookmaker-derived sports signals require a matching stored odds
snapshot; the current built-in sportsbook strategy uses moneyline snapshots.
Spread and total contracts remain monitored until a suitable reference line
is available. No strategy can guarantee profit.

## Railway

The repository includes `railway.json` and the Dockerfile starts the paper
engine continuously with automatic restart after process failure. Keep a
single replica because the SQLite account is local to one process.

Railway persistence requires a service volume. In the Railway project, attach
a volume to the bot service at `/app/data`. The database is written to
`/app/data/kalshi.db`; set `KALSHI_DB_PATH=/app/data/kalshi.db` if you later
change the mount path. Do not run the bot without that volume if paper history
must survive container replacement.

To run the checks from GitHub, use the **Kalshi Bot Tests** workflow on the
`paper-upgrade` branch. The workflow also runs automatically on branch pushes.
