# Kalshi paper trading bot

This project reads public Kalshi market data and runs a persistent, simulated
paper account. It is locked to paper mode: the engine accepts only
`PaperExecutor`, the API client rejects non-GET requests and credentials, and
the former demo/live executor refuses construction. No Kalshi orders are sent.

Requires Python 3.12+.

## Run locally

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m kalshi_bot.execution.engine --mode paper --interval 60
```

The default paper balance is $1,000. The engine scans continuously while the
process runs, once per minute by default. It includes discoverable 15-minute
markets across categories, including BTC and ETH, plus supported sports
moneylines, spreads, alternative spreads, totals, and alternative totals.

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
- Maximum per-trade exposure: 3% of funds after the protected reserve.
- Maximum combined open exposure: 10% of funds after the reserve. Resting paper orders count toward caps.
- Daily loss stop: 10% of current paper equity, checked against daily P/L and reset on the next UTC day.
- Fees are included in simulated fills and fee-aware exit estimates.
- Open positions, paper cash movements, resting orders, trailing-profit peaks, settlements, outcomes, and combo history persist in SQLite and recover after restart.
- Adaptive learning only reduces risk after enough recorded outcomes; it never raises the configured risk caps.
- Live 1-minute quote candles are retained for 20 minutes. Cross-market candle analysis is an experimental paper signal, not a validated forecast.

## Sportsbook references and combo simulator

Sportsbook references use The Odds API v4 when `ODDS_API_KEY` is configured.
The engine sends public odds GET requests only, tracks usage in SQLite, and
defaults to a 15-credit UTC-day limit (450 credits in a 30-day month). Its
current free plan is limited to 25 requests/day, NBA and MLB, and moneylines.
Current published paid tiers are $29/month for broader sports with moneylines,
spreads and totals, and $99/month for player props and expanded coverage.
Those plans are not purchased or enabled automatically. An unset key disables
sportsbook snapshots, not the paper bot.

## Public reference feeds and source status

The engine polls public, read-only Coinbase, Kraken, Binance.US, and Polymarket
endpoints. Crypto spot candles are persisted and cross-venue aggregation is
only exposed when at least two exchanges provide fresh observations. These
feeds are contextual references; they do not submit orders or create trade
probabilities by themselves. `/api/data-sources` reports the last actual
connection checks and whether optional credentials are configured.

The Odds API remains the sportsbook reference source, with automatic refresh
on a 15-minute cadence and a persisted credit budget. If it is unconfigured,
rate-limited, stale, or does not return the exact event, selection, line and
two-book consensus, the bot leaves the sportsbook probability unavailable.
There is no complete free backup for multi-book spreads, alternative lines,
totals and player props. The optional `SPORTSDATAIO_API_KEY` is reported as
configured status only; its injury and lineup feeds are not yet wired into
signal recalculation. Its 30-day trial returns scrambled data and is unsuitable
for predictions. Real-time injuries, lineups, and multi-book coverage require
a separately licensed data subscription with quote-based pricing. No API
subscription is purchased or required to run the paper bot.

Injuries, confirmed lineups, availability/minutes restrictions, fatigue and
blowout risk are not inferred from price movement. Those factors remain
unavailable without an authorized, real data feed. The bot will not fill
missing values with estimated odds, probabilities or payouts. Alternative
lines and player props are requested only when supported by the configured
odds provider and are matched on the actual market line; unmatched markets
stay unmatched.

The market matcher fails closed: both teams must be named in the Kalshi
contract, the provider event must be unique, market type and exact numeric line
must match, and at least two bookmakers must quote that line. It removes each
book's overround and takes the median probability across books. The feed
supports moneylines, spreads, totals, and alternate lines when those markets
are available for that league. It does not interpolate missing alternate
lines or invent probabilities. Unmatched or ambiguous contracts have no
reference. Snapshots older than 15 minutes cannot be used for new combos.

Dashboard endpoints:

- `GET /api/sports/references` — fresh matched references and API usage.
- `GET /api/data-sources` — last provider connection checks and optional key status.
- `GET /api/sports/combos/listed` — observed public Kalshi combo listings.
- `GET /api/sports/combos/performance` — recorded results by strategy and leg count.
- `POST /api/sports/combos/simulate` — calculate an exact 2–25 leg combo.
- `POST /api/sports/combos/compare` — compare leg counts using 25,000 simulated trials and recorded outcomes.

The simulator uses the product of sourced marginal probabilities as an
independence baseline. It uses an empirical same-event correlation estimate
only when at least 30 historical matching leg pairs are recorded. Monte Carlo
comparisons are explicitly labeled as independent Bernoulli simulations.
Combo outcomes are observed from read-only Kalshi market results and stored
for reporting and cautious learning. Learning waits for 10 completed runs,
uses up to the latest 50, and only reduces simulated stake sizing.

Combos above 25 legs are accepted only when the read-only Kalshi multivariate
event feed has recently shown that exact listing; local calculations are
capped at 100 legs. Potential Kalshi payout, fees, and EV require a current
public listed combo ask or a user-entered scenario price. Without a quote,
those fields remain unavailable. A sportsbook parlay payout remains
unavailable because the stored per-leg consensus is not a same-book parlay
quote. No combo RFQ is requested and no combo order is placed. The simulator
is an analysis API, not an automated combo trading strategy.

Coverage depends on the sportsbook feed's current league, bookmaker, team-name,
and line availability. Unsupported aliases, ambiguous games, stale quotes,
and lines without two books are intentionally skipped. No strategy guarantees
profit.

## Railway

The repository includes `railway.json` and a Dockerfile that runs the paper
engine continuously with automatic restart after process failure. Use one
replica because the SQLite account is local to one process.

Attach a Railway volume to the bot service at `/app/data`. The database path is
`/app/data/kalshi.db`; set `KALSHI_DB_PATH=/app/data/kalshi.db` if you change
the mount path. New reference, credit-use, combo-listing, combo-history, and
learning tables are created additively at startup and persist on the same
volume. The existing Docker image and restart policy use this storage path.

The **Kalshi Bot Tests** workflow runs on pushes to `paper-upgrade`.
