"""Execution-state tables in data/kalshi.db.

This schema is a CONTRACT shared with the UI — do not rename columns.

Conventions:
  * bot_fills.side is the signal side ('yes'|'no'); contracts is positive;
    price is the price paid per contract for THAT side (no-side fills store
    the no price, i.e. 1 - yes_price).
  * bot_positions.contracts is SIGNED yes-contracts (+long YES / -long NO),
    matching the backtester's single-ledger convention; avg_price is the
    average YES price basis of the open position.
  * bot_status keys: engine_running, mode, kill_switch, last_heartbeat,
    daily_pnl, halt_reason.
"""

from __future__ import annotations

import sqlite3
import json
import datetime as dt
from pathlib import Path

from kalshi_bot.data.store import connect as _connect
from kalshi_bot.execution.util import now_iso

STATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS bot_fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT,
    mode TEXT,
    strategy TEXT,
    ticker TEXT,
    side TEXT,
    contracts REAL,
    price REAL,
    fee REAL,
    order_id TEXT
);

CREATE TABLE IF NOT EXISTS bot_positions (
    ticker TEXT,
    mode TEXT,
    contracts REAL,
    avg_price REAL,
    strategy TEXT,
    updated_at TEXT,
    entry_fee_remaining REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (ticker, mode)
);

CREATE TABLE IF NOT EXISTS bot_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT,
    strategy TEXT,
    ticker TEXT,
    side TEXT,
    contracts REAL,
    fair_value REAL,
    market_price REAL,
    reason TEXT,
    acted INTEGER
);

CREATE TABLE IF NOT EXISTS bot_equity (
    ts TEXT,
    mode TEXT,
    cash REAL,
    exposure REAL,
    equity REAL
);

CREATE TABLE IF NOT EXISTS bot_status (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS bot_settlements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT,
    mode TEXT,
    strategy TEXT,
    ticker TEXT,
    contracts REAL,
    result TEXT,
    payout REAL,
    cost_basis REAL,
    realized_pnl REAL
);

-- Additional paper-only recovery and learning state. These are additive so
-- an existing data/kalshi.db is upgraded safely on startup.
CREATE TABLE IF NOT EXISTS bot_cash_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'paper',
    ticker TEXT NOT NULL,
    kind TEXT NOT NULL,
    amount REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS bot_profit_peaks (
    ticker TEXT PRIMARY KEY,
    peak_profit_per_contract REAL NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bot_resting_orders (
    order_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL,
    contracts REAL NOT NULL,
    limit_price REAL NOT NULL,
    strategy TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bot_trade_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'paper',
    strategy TEXT NOT NULL,
    ticker TEXT NOT NULL,
    outcome TEXT NOT NULL,
    realized_pnl REAL NOT NULL,
    fees REAL NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_bot_outcomes_strategy_ts
    ON bot_trade_outcomes(mode, strategy, ts DESC);
CREATE TABLE IF NOT EXISTS bot_live_candles (
    ticker TEXT NOT NULL,
    event_ticker TEXT NOT NULL,
    series_ticker TEXT NOT NULL,
    end_ts INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    yes_bid REAL,
    yes_ask REAL,
    PRIMARY KEY(ticker, end_ts)
);
CREATE TABLE IF NOT EXISTS bot_market_feature_samples (
    ticker TEXT PRIMARY KEY,
    observed_at TEXT NOT NULL,
    features_json TEXT NOT NULL,
    result TEXT,
    resolved_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_bot_feature_sample_resolution
    ON bot_market_feature_samples(result,resolved_at);
CREATE INDEX IF NOT EXISTS idx_bot_live_candles_event_ts
    ON bot_live_candles(event_ticker, end_ts);
CREATE TABLE IF NOT EXISTS bot_sports_reference_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    observed_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    event_ticker TEXT NOT NULL,
    sport_key TEXT NOT NULL,
    market_key TEXT NOT NULL,
    line REAL,
    yes_probability REAL NOT NULL,
    yes_decimal_odds REAL,
    no_decimal_odds REAL,
    bookmaker_count INTEGER NOT NULL,
    bookmakers TEXT NOT NULL,
    source TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bot_sports_ref_latest
    ON bot_sports_reference_snapshots(ticker, observed_at DESC);
CREATE TABLE IF NOT EXISTS bot_sports_api_usage (
    usage_day TEXT PRIMARY KEY,
    credits_used INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bot_sports_combo_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    strategy TEXT NOT NULL,
    n_legs INTEGER NOT NULL,
    stake REAL NOT NULL,
    entry_price REAL,
    calc_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'analysis',
    outcome TEXT,
    realized_pnl REAL,
    fees REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS bot_sports_combo_legs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    combo_id INTEGER NOT NULL,
    leg_index INTEGER NOT NULL,
    ticker TEXT NOT NULL,
    event_ticker TEXT NOT NULL,
    sport_key TEXT NOT NULL,
    market_kind TEXT NOT NULL,
    selection TEXT NOT NULL,
    selection_role TEXT NOT NULL,
    probability REAL NOT NULL,
    decimal_odds REAL,
    bookmaker TEXT,
    won INTEGER,
    settled_result TEXT,
    FOREIGN KEY(combo_id) REFERENCES bot_sports_combo_runs(id)
);
CREATE INDEX IF NOT EXISTS idx_bot_sports_combo_performance
    ON bot_sports_combo_runs(n_legs, strategy, status, outcome);
CREATE INDEX IF NOT EXISTS idx_bot_sports_combo_leg_pair
    ON bot_sports_combo_legs(event_ticker, market_kind, selection_role, combo_id);
CREATE TABLE IF NOT EXISTS bot_kalshi_combo_markets (
    ticker TEXT PRIMARY KEY,
    selected_legs_json TEXT NOT NULL,
    yes_bid REAL,
    yes_ask REAL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bot_external_candles (
    source TEXT NOT NULL,
    asset TEXT NOT NULL,
    candle_ts INTEGER NOT NULL,
    observed_at TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL,
    PRIMARY KEY(source,asset,candle_ts)
);
CREATE INDEX IF NOT EXISTS idx_bot_external_candles_asset_ts
    ON bot_external_candles(asset,candle_ts DESC);
CREATE TABLE IF NOT EXISTS bot_external_source_health (
    source TEXT PRIMARY KEY,
    checked_at TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bot_external_markets (
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    slug TEXT,
    title TEXT NOT NULL,
    category TEXT,
    market_price REAL,
    volume REAL,
    observed_at TEXT NOT NULL,
    source_updated_at TEXT,
    payload_json TEXT NOT NULL,
    PRIMARY KEY(source,external_id)
);
CREATE INDEX IF NOT EXISTS idx_bot_external_markets_seen
    ON bot_external_markets(source,observed_at DESC);
CREATE TABLE IF NOT EXISTS bot_sports_availability_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    sport TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    event_id TEXT,
    payload_json TEXT NOT NULL,
    data_is_real INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_bot_sports_availability_latest
    ON bot_sports_availability_snapshots(sport,observed_at DESC);
CREATE TABLE IF NOT EXISTS bot_upcoming_markets (
    ticker TEXT PRIMARY KEY,
    event_ticker TEXT,
    series_ticker TEXT,
    title TEXT NOT NULL DEFAULT '',
    open_time TEXT,
    close_time TEXT,
    status TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    opened_at TEXT,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bot_upcoming_open_time
    ON bot_upcoming_markets(open_time,status);
CREATE TABLE IF NOT EXISTS bot_shadow_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL,
    fair_value REAL NOT NULL,
    entry_price REAL,
    entry_fee REAL NOT NULL DEFAULT 0,
    signal_bucket INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    acted INTEGER NOT NULL DEFAULT 0,
    skip_reason TEXT NOT NULL DEFAULT '',
    best_exit_pnl REAL,
    quick_exit_pnl REAL,
    trailing_exit_pnl REAL,
    market_result TEXT,
    close_time TEXT,
    hold_pnl REAL,
    status TEXT NOT NULL DEFAULT 'pending',
    settled_at TEXT,
    market_close_time TEXT,
    market_context_json TEXT NOT NULL DEFAULT '{}'
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_bot_shadow_signal_bucket
    ON bot_shadow_trades(strategy,ticker,side,signal_bucket);
CREATE INDEX IF NOT EXISTS idx_bot_shadow_pending
    ON bot_shadow_trades(status,ticker,strategy);
CREATE TABLE IF NOT EXISTS bot_external_signal_validation (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    ticker TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    metric TEXT NOT NULL,
    predicted_yes REAL,
    actual_result TEXT NOT NULL,
    score REAL NOT NULL,
    details TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(source,ticker,signal_at,metric)
);
CREATE INDEX IF NOT EXISTS idx_bot_external_validation_source
    ON bot_external_signal_validation(source,created_at DESC);

-- Bounded scanner telemetry. Trade and outcome history remains in its own
-- durable tables; this row only tracks active-market coverage and scan age.
CREATE TABLE IF NOT EXISTS bot_market_scan_state (
    ticker TEXT PRIMARY KEY,
    category TEXT NOT NULL DEFAULT 'Other',
    duration_bucket TEXT NOT NULL DEFAULT 'unknown',
    first_seen_at REAL NOT NULL,
    last_discovered_at REAL NOT NULL,
    last_eligible_at REAL,
    last_analyzed_at REAL,
    analysis_count INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    rejection_reason TEXT,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_market_scan_state_queue
    ON bot_market_scan_state(active,last_analyzed_at,last_eligible_at);
CREATE INDEX IF NOT EXISTS idx_market_scan_state_coverage
    ON bot_market_scan_state(active,category,duration_bucket);
CREATE TABLE IF NOT EXISTS bot_competition_accounts (
    engine TEXT PRIMARY KEY,
    starting_cash REAL NOT NULL DEFAULT 1000,
    cash REAL NOT NULL DEFAULT 1000,
    realized_net REAL NOT NULL DEFAULT 0,
    fees_paid REAL NOT NULL DEFAULT 0,
    high_water_equity REAL NOT NULL DEFAULT 1000,
    day_key TEXT NOT NULL DEFAULT '',
    day_start_equity REAL NOT NULL DEFAULT 1000,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bot_competition_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    engine TEXT NOT NULL,
    ticker TEXT NOT NULL,
    contract_name TEXT NOT NULL DEFAULT '',
    side TEXT NOT NULL,
    contracts REAL NOT NULL,
    entry_price REAL NOT NULL,
    entry_fee REAL NOT NULL,
    exit_price REAL,
    exit_fee REAL NOT NULL DEFAULT 0,
    realized_net REAL,
    strategy TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'Other',
    duration_bucket TEXT NOT NULL DEFAULT 'unknown',
    event_ticker TEXT NOT NULL DEFAULT '',
    fair_value_yes REAL NOT NULL,
    entry_market_yes REAL,
    market_result TEXT,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    close_reason TEXT NOT NULL DEFAULT '',
    peak_net_per_contract REAL NOT NULL DEFAULT 0,
    trail_activated INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'open'
);
CREATE INDEX IF NOT EXISTS idx_competition_trades_engine_status
    ON bot_competition_trades(engine,status,opened_at);
CREATE INDEX IF NOT EXISTS idx_competition_trades_event
    ON bot_competition_trades(engine,category,duration_bucket,status);
CREATE TABLE IF NOT EXISTS bot_adaptive_official_outcomes (
    ticker TEXT PRIMARY KEY,
    result TEXT NOT NULL DEFAULT '',
    settlement_value REAL,
    market_status TEXT NOT NULL DEFAULT '',
    fetched_at TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_retry_at TEXT NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_adaptive_official_retry
    ON bot_adaptive_official_outcomes(next_retry_at,ticker);
CREATE TABLE IF NOT EXISTS bot_competition_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    engine TEXT NOT NULL,
    ticker TEXT NOT NULL,
    time_bucket INTEGER NOT NULL,
    side TEXT NOT NULL,
    strategy TEXT NOT NULL,
    allowed INTEGER NOT NULL,
    reason TEXT NOT NULL,
    expected_net_per_contract REAL,
    fair_value_yes REAL,
    entry_market_yes REAL,
    created_at TEXT NOT NULL,
    predicted_side_probability REAL,
    executable_entry_price REAL,
    expected_profit_per_contract REAL,
    fee_per_contract REAL,
    slippage_buffer_per_contract REAL,
    decision_contracts INTEGER,
    quote_width REAL,
    UNIQUE(engine,ticker,time_bucket,side,strategy)
);
CREATE INDEX IF NOT EXISTS idx_competition_decisions_engine_time
    ON bot_competition_decisions(engine,created_at DESC);
CREATE TABLE IF NOT EXISTS bot_competition_experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    engine TEXT NOT NULL,
    ticker TEXT NOT NULL,
    contract_name TEXT NOT NULL DEFAULT '',
    side TEXT NOT NULL,
    strategy TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'Other',
    duration_bucket TEXT NOT NULL DEFAULT 'unknown',
    event_ticker TEXT NOT NULL DEFAULT '',
    time_bucket INTEGER NOT NULL,
    raw_fair_value_yes REAL NOT NULL,
    learned_fair_value_yes REAL NOT NULL,
    entry_quote REAL,
    entry_fill_price REAL,
    entry_fee REAL NOT NULL DEFAULT 0,
    entry_slippage REAL NOT NULL DEFAULT 0,
    visible_contracts REAL NOT NULL DEFAULT 0,
    filtered_reason TEXT NOT NULL DEFAULT '',
    best_net REAL,
    hold_net REAL,
    hold_exit_price REAL,
    quick_exit_net REAL,
    quick_exit_quote REAL,
    quick_exit_fill REAL,
    quick_exit_fee REAL,
    quick_exit_slippage REAL,
    trailing_exit_net REAL,
    trailing_exit_quote REAL,
    trailing_exit_fill REAL,
    trailing_exit_fee REAL,
    trailing_exit_slippage REAL,
    loss_exit_net REAL,
    loss_exit_quote REAL,
    loss_exit_fill REAL,
    loss_exit_fee REAL,
    loss_exit_slippage REAL,
    market_result TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    UNIQUE(engine,strategy,ticker,side,time_bucket)
);
CREATE INDEX IF NOT EXISTS idx_competition_experiments_group
    ON bot_competition_experiments(engine,strategy,category,status);
-- Cover pending-ticker discovery without reading historical exit JSON.
CREATE INDEX IF NOT EXISTS idx_competition_experiments_pending_ticker
    ON bot_competition_experiments(ticker,id,engine,market_result)
    WHERE status='pending' AND entry_fill_price IS NOT NULL;
"""


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the shared kalshi.db and ensure the execution tables exist."""
    conn = _connect(db_path)
    conn.executescript(STATE_SCHEMA)
    # Additive migration for a database created by an earlier paper-upgrade
    # build that already has combo history but predates per-leg result labels.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(bot_sports_combo_legs)")}
    if "settled_result" not in columns:
        conn.execute("ALTER TABLE bot_sports_combo_legs ADD COLUMN settled_result TEXT")
        conn.commit()
    outcome_columns = {row[1] for row in conn.execute("PRAGMA table_info(bot_trade_outcomes)")}
    if "details_json" not in outcome_columns:
        conn.execute("ALTER TABLE bot_trade_outcomes ADD COLUMN details_json TEXT NOT NULL DEFAULT '{}'")
        conn.commit()
    shadow_columns = {row[1] for row in conn.execute("PRAGMA table_info(bot_shadow_trades)")}
    if "market_close_time" not in shadow_columns:
        conn.execute("ALTER TABLE bot_shadow_trades ADD COLUMN market_close_time TEXT")
        conn.commit()
    if "market_context_json" not in shadow_columns:
        conn.execute("ALTER TABLE bot_shadow_trades ADD COLUMN market_context_json TEXT NOT NULL DEFAULT '{}'")
        conn.commit()
    competition_columns = {row[1] for row in conn.execute("PRAGMA table_info(bot_competition_trades)")}
    if "contract_name" not in competition_columns:
        conn.execute("ALTER TABLE bot_competition_trades ADD COLUMN contract_name TEXT NOT NULL DEFAULT ''")
    if "event_ticker" not in competition_columns:
        conn.execute("ALTER TABLE bot_competition_trades ADD COLUMN event_ticker TEXT NOT NULL DEFAULT ''")
    if "entry_market_yes" not in competition_columns:
        conn.execute("ALTER TABLE bot_competition_trades ADD COLUMN entry_market_yes REAL")
    if "market_result" not in competition_columns:
        conn.execute("ALTER TABLE bot_competition_trades ADD COLUMN market_result TEXT")
    if "close_time" not in competition_columns:
        conn.execute("ALTER TABLE bot_competition_trades ADD COLUMN close_time TEXT")
    for column, declaration in (
        ("entry_reason", "TEXT NOT NULL DEFAULT ''"),
        ("entry_context_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("hold_decision_count", "INTEGER NOT NULL DEFAULT 0"),
        ("hold_reason_counts_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("last_hold_reason", "TEXT NOT NULL DEFAULT ''"),
        ("last_decision_context_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("exit_reason_detail", "TEXT NOT NULL DEFAULT ''"),
    ):
        if column not in competition_columns:
            conn.execute(f"ALTER TABLE bot_competition_trades ADD COLUMN {column} {declaration}")
    if competition_columns:
        conn.commit()
    decision_columns = {row[1] for row in conn.execute("PRAGMA table_info(bot_competition_decisions)")}
    if "fair_value_yes" not in decision_columns:
        conn.execute("ALTER TABLE bot_competition_decisions ADD COLUMN fair_value_yes REAL")
    if "entry_market_yes" not in decision_columns:
        conn.execute("ALTER TABLE bot_competition_decisions ADD COLUMN entry_market_yes REAL")
    for column, declaration in (
        ("predicted_side_probability", "REAL"),
        ("executable_entry_price", "REAL"),
        ("expected_profit_per_contract", "REAL"),
        ("fee_per_contract", "REAL"),
        ("slippage_buffer_per_contract", "REAL"),
        ("decision_contracts", "INTEGER"),
        ("quote_width", "REAL"),
    ):
        if column not in decision_columns:
            conn.execute(f"ALTER TABLE bot_competition_decisions ADD COLUMN {column} {declaration}")
    if decision_columns:
        conn.commit()
    experiment_columns = {row[1] for row in conn.execute(
        "PRAGMA table_info(bot_competition_experiments)"
    )}
    # Shadow exit research is deliberately additive: prior trade observations
    # and all account/trade ledgers remain intact across upgrades.
    for column, declaration in (
        ("entry_reason", "TEXT NOT NULL DEFAULT ''"),
        ("entry_context_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("exit_variants_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("exit_observation_count", "INTEGER NOT NULL DEFAULT 0"),
        ("exit_hold_reasons_json", "TEXT NOT NULL DEFAULT '{}'"),
    ):
        if column not in experiment_columns:
            conn.execute(
                f"ALTER TABLE bot_competition_experiments ADD COLUMN {column} {declaration}"
            )
    if experiment_columns:
        conn.commit()
    competition_account_columns = {row[1] for row in conn.execute("PRAGMA table_info(bot_competition_accounts)")}
    if "day_key" not in competition_account_columns:
        conn.execute("ALTER TABLE bot_competition_accounts ADD COLUMN day_key TEXT NOT NULL DEFAULT ''")
    if "day_start_equity" not in competition_account_columns:
        conn.execute("ALTER TABLE bot_competition_accounts ADD COLUMN day_start_equity REAL NOT NULL DEFAULT 1000")
    if competition_account_columns:
        conn.commit()
    position_columns = {row[1] for row in conn.execute("PRAGMA table_info(bot_positions)")}
    if "entry_fee_remaining" not in position_columns:
        conn.execute("ALTER TABLE bot_positions ADD COLUMN entry_fee_remaining REAL NOT NULL DEFAULT 0")
        conn.commit()
    # Backfill fee basis only when the recorded fill history makes it exact:
    # there must be entry fills after the last settlement and no prior close
    # fill for that ticker in the same position epoch. Ambiguous legacy rows
    # are left untouched rather than guessed.
    for position in conn.execute(
        "SELECT ticker FROM bot_positions WHERE mode='paper' AND COALESCE(entry_fee_remaining,0)=0"
    ).fetchall():
        ticker = str(position["ticker"])
        last_settlement = conn.execute(
            "SELECT MAX(ts) AS ts FROM bot_settlements WHERE mode='paper' AND ticker=?",
            (ticker,),
        ).fetchone()["ts"]
        close_sql = (
            "SELECT COUNT(*) AS n FROM bot_fills WHERE mode='paper' AND ticker=? "
            "AND substr(strategy,-14)='_trailing_exit'" + (" AND ts>?" if last_settlement else "")
        )
        close_args = (ticker, last_settlement) if last_settlement else (ticker,)
        if int(conn.execute(close_sql, close_args).fetchone()["n"] or 0):
            continue
        entry_sql = (
            "SELECT COALESCE(SUM(fee),0) AS fees FROM bot_fills WHERE mode='paper' AND ticker=? "
            "AND substr(strategy,-14)<>'_trailing_exit'" + (" AND ts>?" if last_settlement else "")
        )
        entry_args = (ticker, last_settlement) if last_settlement else (ticker,)
        fees = float(conn.execute(entry_sql, entry_args).fetchone()["fees"] or 0.0)
        if fees > 0:
            conn.execute(
                "UPDATE bot_positions SET entry_fee_remaining=? WHERE ticker=? AND mode='paper'",
                (fees, ticker),
            )
    conn.commit()
    return conn


def ensure_cash_baseline(conn: sqlite3.Connection, starting_cash: float) -> float:
    """Keep the pre-upgrade balance as a baseline for recoverable cash flows."""
    row = conn.execute(
        "SELECT value FROM bot_status WHERE key='paper_cash_baseline'"
    ).fetchone()
    if row:
        return float(row["value"])
    last = latest_equity(conn, "paper")
    if last:
        included = conn.execute(
            "SELECT COALESCE(SUM(amount),0) AS amount FROM bot_cash_ledger "
            "WHERE mode='paper' AND ts<=?", (last["ts"],),
        ).fetchone()["amount"]
        baseline = float(last["cash"]) - float(included)
    else:
        baseline = float(starting_cash)
    set_status(conn, "paper_cash_baseline", f"{baseline:.8f}")
    return baseline


def recover_paper_cash(conn: sqlite3.Connection, starting_cash: float) -> float:
    baseline = ensure_cash_baseline(conn, starting_cash)
    delta = conn.execute(
        "SELECT COALESCE(SUM(amount), 0) AS amount FROM bot_cash_ledger WHERE mode='paper'"
    ).fetchone()["amount"]
    return float(baseline + delta)


def paper_accounting_diagnostics(
    conn: sqlite3.Connection, cash: float, marks: dict[str, float],
) -> dict:
    """Reconcile paper cash, live positions, outcomes, fees, and shadow P/L.

    Shadow strategies are deliberately reported in a separate, zero-cash-impact
    section. This is read-only except for the caller's normal status snapshot.
    Marks are YES-equivalent liquidation marks; NO holdings use 1 - mark.
    """
    baseline_row = conn.execute(
        "SELECT value FROM bot_status WHERE key='paper_cash_baseline'",
    ).fetchone()
    baseline = float(baseline_row["value"]) if baseline_row else 1000.0
    flow_rows = conn.execute(
        "SELECT kind,COALESCE(SUM(amount),0) AS amount,COUNT(*) AS rows "
        "FROM bot_cash_ledger WHERE mode='paper' GROUP BY kind ORDER BY kind",
    ).fetchall()
    flow_by_kind = {str(row["kind"]): float(row["amount"] or 0) for row in flow_rows}
    flow_count_by_kind = {str(row["kind"]): int(row["rows"] or 0) for row in flow_rows}
    flow_ticker_rows = conn.execute(
        "SELECT ticker,kind,COALESCE(SUM(amount),0) AS amount,COUNT(*) AS rows "
        "FROM bot_cash_ledger WHERE mode='paper' GROUP BY ticker,kind ORDER BY ticker,kind",
    ).fetchall()
    flow_by_ticker = {}
    for row in flow_ticker_rows:
        flow_by_ticker.setdefault(str(row["ticker"]), {})[str(row["kind"])] = {
            "amount": float(row["amount"] or 0), "rows": int(row["rows"] or 0),
        }
    flow_total = sum(flow_by_kind.values())
    expected_cash = baseline + flow_total

    # Independently rebuild cash flows from immutable fills and settlement
    # records. Comparing only runtime cash with the cash ledger would miss a
    # ledger row omitted or duplicated by a future execution bug.
    fill_rows = conn.execute(
        "SELECT ticker,strategy,contracts,price,fee FROM bot_fills "
        "WHERE mode='paper' ORDER BY id"
    ).fetchall()
    expected_fills: dict[str, dict[str, float]] = {}
    for row in fill_rows:
        ticker = str(row["ticker"])
        is_exit = str(row["strategy"] or "").endswith("_exit")
        bucket = "trailing_exit" if is_exit else "paper_fill"
        amount = (float(row["contracts"]) * float(row["price"]) - float(row["fee"])) if is_exit else -(float(row["contracts"]) * float(row["price"]) + float(row["fee"]))
        expected_fills.setdefault(ticker, {}).setdefault(bucket, 0.0)
        expected_fills[ticker][bucket] += amount
    expected_settlements = {
        str(row["ticker"]): float(row["amount"] or 0)
        for row in conn.execute(
            "SELECT ticker,COALESCE(SUM(payout),0) AS amount FROM bot_settlements "
            "WHERE mode='paper' GROUP BY ticker"
        ).fetchall()
    }
    cash_flow_audit = []
    cash_flow_mismatches = []
    for ticker in sorted(set(expected_fills) | set(expected_settlements) | set(flow_by_ticker)):
        ledger = flow_by_ticker.get(ticker, {})
        for kind in ("paper_fill", "trailing_exit"):
            expected = expected_fills.get(ticker, {}).get(kind, 0.0)
            recorded = float(ledger.get(kind, {}).get("amount", 0.0))
            row = {"ticker": ticker, "kind": kind, "expected": expected, "recorded": recorded, "difference": recorded - expected}
            cash_flow_audit.append(row)
            if abs(row["difference"]) >= 0.005:
                cash_flow_mismatches.append(row)
        expected = expected_settlements.get(ticker, 0.0)
        recorded = float(ledger.get("settlement", {}).get("amount", 0.0))
        row = {"ticker": ticker, "kind": "settlement", "expected": expected, "recorded": recorded, "difference": recorded - expected}
        cash_flow_audit.append(row)
        if abs(row["difference"]) >= 0.005:
            cash_flow_mismatches.append(row)

    settlement_cash_rows = conn.execute(
        "SELECT s.ticker,COALESCE(SUM(s.payout),0) AS recorded_payout,"
        "COALESCE((SELECT SUM(l.amount) FROM bot_cash_ledger l WHERE l.mode='paper' "
        "AND l.kind='settlement' AND l.ticker=s.ticker),0) AS ledger_payout,"
        "COUNT(*) AS settlement_rows FROM bot_settlements s WHERE s.mode='paper' "
        "GROUP BY s.ticker ORDER BY s.ticker",
    ).fetchall()
    settlement_cash_audit = [{
        "ticker": str(row["ticker"]),
        "settlement_rows": int(row["settlement_rows"] or 0),
        "settlement_payout_total": float(row["recorded_payout"] or 0),
        "ledger_payout_total": float(row["ledger_payout"] or 0),
        "difference": float(row["ledger_payout"] or 0) - float(row["recorded_payout"] or 0),
    } for row in settlement_cash_rows]

    # Compare past equity snapshots with the ledger as it stood at each time.
    # This shows when a discrepancy first appeared and whether it is growing,
    # without writing a balancing entry or changing cash.
    cash_history = conn.execute(
        "SELECT e.ts,e.cash,ROUND(e.cash-(?+COALESCE((SELECT SUM(l.amount) "
        "FROM bot_cash_ledger l WHERE l.mode=e.mode AND l.ts<=e.ts),0)),4) AS difference "
        "FROM bot_equity e WHERE e.mode='paper' ORDER BY e.ts,rowid",
        (baseline,),
    ).fetchall()
    first_cash_gap = next((dict(row) for row in cash_history if abs(float(row["difference"] or 0)) >= 0.005), None)
    latest_cash_gap = dict(cash_history[-1]) if cash_history else None

    open_basis = 0.0
    marked_value = 0.0
    unrealized = 0.0
    position_rows = []
    unmarked_positions = 0
    for ticker, position in get_positions(conn, "paper").items():
        qty = float(position["contracts"])
        avg = float(position["avg_price"])
        basis = qty * avg if qty >= 0 else -qty * (1.0 - avg)
        if ticker in marks and marks[ticker] is not None:
            yes_mark = float(marks[ticker])
        else:
            yes_mark = avg
            unmarked_positions += 1
        value = qty * yes_mark if qty >= 0 else -qty * (1.0 - yes_mark)
        open_basis += basis
        marked_value += value
        unrealized += value - basis
        position_rows.append({
            "ticker": ticker,
            "signed_contracts": qty,
            "avg_yes_price": avg,
            "yes_liquidation_mark": yes_mark,
            "cost_basis": basis,
            "marked_value": value,
            "unrealized_gross_pnl": value - basis,
            "mark_source": "orderbook" if ticker in marks else "cost_basis_fallback",
        })

    fees = float(conn.execute(
        "SELECT COALESCE(SUM(fee),0) AS fees FROM bot_fills WHERE mode='paper'",
    ).fetchone()["fees"] or 0)
    outcomes = conn.execute(
        "SELECT COUNT(*) AS n,COALESCE(SUM(realized_pnl),0) AS pnl,"
        "COALESCE(SUM(CASE WHEN realized_pnl>0 THEN realized_pnl ELSE 0 END),0) AS gains,"
        "COALESCE(SUM(CASE WHEN realized_pnl<0 THEN realized_pnl ELSE 0 END),0) AS losses,"
        "SUM(CASE WHEN realized_pnl>0 THEN 1 ELSE 0 END) AS wins_n,"
        "SUM(CASE WHEN realized_pnl<0 THEN 1 ELSE 0 END) AS losses_n "
        "FROM bot_trade_outcomes WHERE mode='paper'",
    ).fetchone()
    settlements = conn.execute(
        "SELECT COUNT(*) AS n,COALESCE(SUM(realized_pnl),0) AS pnl "
        "FROM bot_settlements WHERE mode='paper'",
    ).fetchone()
    shadows = conn.execute(
        "SELECT COUNT(*) AS n,"
        "SUM(CASE WHEN status='settled' THEN 1 ELSE 0 END) AS settled,"
        "SUM(CASE WHEN status='pending' THEN 1 ELSE 0 END) AS pending,"
        "COALESCE(SUM(CASE WHEN status='settled' THEN hold_pnl ELSE 0 END),0) AS hold_pnl,"
        "COALESCE(SUM(CASE WHEN status='settled' THEN quick_exit_pnl ELSE 0 END),0) AS quick_pnl,"
        "COALESCE(SUM(CASE WHEN status='settled' THEN trailing_exit_pnl ELSE 0 END),0) AS trailing_pnl "
        "FROM bot_shadow_trades",
    ).fetchone()
    equity = float(cash) + marked_value
    previous = latest_equity(conn, "paper")
    previous_equity = float(previous["equity"]) if previous else None
    previous_cash = float(previous["cash"]) if previous else None
    previous_open_mark = previous_equity - previous_cash if previous_equity is not None and previous_cash is not None else None
    return {
        "mode": "paper",
        "starting_cash_baseline": baseline,
        "cash": float(cash),
        "cash_ledger_net_flow": flow_total,
        "cash_ledger_by_kind": flow_by_kind,
        "cash_ledger_rows_by_kind": flow_count_by_kind,
        "cash_ledger_by_ticker_and_kind": flow_by_ticker,
        "cash_reconstructed_from_ledger": expected_cash,
        "cash_reconciliation_difference": float(cash) - expected_cash,
        "cash_flow_reconciliation": {
            "ok": abs(float(cash) - expected_cash) < 0.005 and not cash_flow_mismatches,
            "fill_and_settlement_rows": cash_flow_audit,
            "mismatches": cash_flow_mismatches,
        },
        "cash_reconciliation_history": {
            "first_snapshot_with_gap": first_cash_gap,
            "latest_snapshot": latest_cash_gap,
            "classification": (
                "no historical gap in equity snapshots" if first_cash_gap is None else
                "historical and currently stable" if latest_cash_gap and
                abs(float(latest_cash_gap["difference"] or 0) - (float(cash) - expected_cash)) < 0.005 else
                "historical gap changed since the last equity snapshot"
            ),
        },
        "settlement_cash_reconciliation_by_ticker": settlement_cash_audit,
        "open_position_count": len(position_rows),
        "open_cost_basis": open_basis,
        "open_marked_value": marked_value,
        "unrealized_gross_pnl": unrealized,
        "unmarked_position_count": unmarked_positions,
        "open_positions": position_rows,
        "equity": equity,
        "equity_change_from_baseline": equity - baseline,
        "previous_equity": previous_equity,
        "equity_change_since_previous_snapshot": equity - previous_equity if previous_equity is not None else None,
        "cash_change_since_previous_snapshot": float(cash) - previous_cash if previous_cash is not None else None,
        "open_mark_change_since_previous_snapshot": marked_value - previous_open_mark if previous_open_mark is not None else None,
        "realized_trade_outcome_count": int(outcomes["n"] or 0),
        "realized_trade_net_pnl": float(outcomes["pnl"] or 0),
        "realized_trade_gains": float(outcomes["gains"] or 0),
        "realized_trade_losses": float(outcomes["losses"] or 0),
        "realized_trade_wins_count": int(outcomes["wins_n"] or 0),
        "realized_trade_losses_count": int(outcomes["losses_n"] or 0),
        "settlement_count": int(settlements["n"] or 0),
        "settlement_gross_pnl": float(settlements["pnl"] or 0),
        "fees_recorded_in_fills": fees,
        "shadow": {
            "observations": int(shadows["n"] or 0),
            "settled": int(shadows["settled"] or 0),
            "pending": int(shadows["pending"] or 0),
            "hold_pnl": float(shadows["hold_pnl"] or 0),
            "quick_exit_pnl": float(shadows["quick_pnl"] or 0),
            "trailing_exit_pnl": float(shadows["trailing_pnl"] or 0),
            "cash_impact": 0.0,
        },
        "reconciliation_note": "Equity = cash + open position liquidation marks; shadow P/L is observational only.",
    }


def accounting_false_daily_loss_evidence(
    conn: sqlite3.Connection, halt_day: str, loss_fraction: float = 0.10,
    trigger_at: str | None = None,
) -> dict:
    """Check whether a legacy daily halt was caused by a ledger-mismatch mark.

    Rebuild each same-day snapshot's cash from the immutable baseline and the
    ledger as it existed at that snapshot. Evidence is positive only when a
    displayed snapshot crossed the dynamic loss floor, correcting that
    snapshot with the ledger removes the breach, and the correction changes
    the measured day P/L. This is read-only and never posts a balance entry.
    """
    baseline_row = conn.execute(
        "SELECT value FROM bot_status WHERE key='paper_cash_baseline'",
    ).fetchone()
    if baseline_row is None:
        return {"proven": False, "reason": "paper cash baseline is unavailable"}
    baseline = float(baseline_row["value"])
    rows = conn.execute(
        "SELECT ts,cash,equity FROM bot_equity WHERE mode='paper' "
        "AND substr(ts,1,10)=? ORDER BY ts,rowid", (halt_day,),
    ).fetchall()
    if len(rows) < 2:
        return {"proven": False, "reason": "fewer than two same-day equity snapshots"}

    rebuilt = []
    for row in rows:
        ledger_amount = conn.execute(
            "SELECT COALESCE(SUM(amount),0) AS amount FROM bot_cash_ledger "
            "WHERE mode='paper' AND ts<=?", (row["ts"],),
        ).fetchone()["amount"]
        actual_cash = float(row["cash"])
        expected_cash = baseline + float(ledger_amount or 0)
        correction = expected_cash - actual_cash
        rebuilt.append({
            "ts": str(row["ts"]),
            "reported_cash": actual_cash,
            "ledger_cash": expected_cash,
            "cash_correction": correction,
            "reported_equity": float(row["equity"]),
            "reconstructed_equity": float(row["equity"]) + correction,
        })

    reported_day_start = rebuilt[0]["reported_equity"]
    reconstructed_day_start = rebuilt[0]["reconstructed_equity"]
    reported_breaches = []
    reconstructed_breaches = []
    for item in rebuilt:
        reported_daily_pnl = item["reported_equity"] - reported_day_start
        reconstructed_daily_pnl = item["reconstructed_equity"] - reconstructed_day_start
        reported_limit = -max(0.0, item["reported_equity"]) * loss_fraction
        reconstructed_limit = -max(0.0, item["reconstructed_equity"]) * loss_fraction
        item.update({
            "reported_daily_pnl": reported_daily_pnl,
            "reported_daily_limit": reported_limit,
            "reconstructed_daily_pnl": reconstructed_daily_pnl,
            "reconstructed_daily_limit": reconstructed_limit,
        })
        if reported_daily_pnl <= reported_limit:
            reported_breaches.append(item)
        if reconstructed_daily_pnl <= reconstructed_limit:
            reconstructed_breaches.append(item)

    first_reported_breach = reported_breaches[0] if reported_breaches else None
    corrected_day_start_diff = (
        rebuilt[0]["reconstructed_equity"] - rebuilt[0]["reported_equity"]
    )
    breach_measurement_diff = (
        first_reported_breach["reported_daily_pnl"] -
        first_reported_breach["reconstructed_daily_pnl"]
        if first_reported_breach else 0.0
    )
    trigger_snapshot = first_reported_breach
    if trigger_at:
        try:
            trigger_dt = dt.datetime.fromisoformat(str(trigger_at).replace("Z", "+00:00"))
            if trigger_dt.tzinfo is None:
                trigger_dt = trigger_dt.replace(tzinfo=dt.UTC)
            prior = []
            for item in rebuilt:
                ts = dt.datetime.fromisoformat(item["ts"].replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=dt.UTC)
                if ts <= trigger_dt:
                    prior.append((ts, item))
            trigger_snapshot = max(prior, key=lambda pair: pair[0])[1] if prior else None
            trigger_snapshot_age = (
                (trigger_dt - max(prior, key=lambda pair: pair[0])[0]).total_seconds()
                if prior else None
            )
            if trigger_dt.date().isoformat() != halt_day or trigger_snapshot_age is None or trigger_snapshot_age > 180:
                trigger_snapshot = None
        except (TypeError, ValueError, OverflowError):
            trigger_snapshot = None
            trigger_snapshot_age = None
    else:
        trigger_snapshot_age = None

    accounting_changed_trigger = bool(trigger_snapshot) and (
        abs(trigger_snapshot["cash_correction"]) >= 0.005 or
        (not trigger_at and abs(corrected_day_start_diff) >= 0.005)
    ) and (
        trigger_snapshot["reported_daily_pnl"] <= trigger_snapshot["reported_daily_limit"]
        and trigger_snapshot["reconstructed_daily_pnl"] > trigger_snapshot["reconstructed_daily_limit"]
    )
    proven = bool(
        trigger_snapshot and not reconstructed_breaches and accounting_changed_trigger
    )
    return {
        "proven": proven,
        "reason": (
            "same-day ledger reconstruction removes the recorded loss-limit breach"
            if proven else
            "snapshot history does not prove the halt was caused by a ledger mismatch"
        ),
        "halt_day": halt_day,
        "reported_breach_count": len(reported_breaches),
        "reconstructed_breach_count": len(reconstructed_breaches),
        "first_reported_breach": first_reported_breach,
        "trigger_snapshot": trigger_snapshot,
        "trigger_snapshot_age_seconds": trigger_snapshot_age,
        "first_reconstructed_breach": reconstructed_breaches[0] if reconstructed_breaches else None,
        "same_day_snapshot_count": len(rebuilt),
    }


def record_cash_flow(
    conn: sqlite3.Connection, ticker: str, kind: str, amount: float,
    mode: str = "paper", ts: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
        (ts or now_iso(), mode, ticker, kind, float(amount)),
    )
    conn.commit()


def record_paper_fill_and_cash(
    conn: sqlite3.Connection, *, ticker: str, strategy: str, side: str,
    contracts: float, price: float, fee: float, order_id: str,
    cash_delta: float, signed_yes_contracts: float, yes_price: float,
    trade_outcome: dict | None = None,
    resting_remaining_contracts: float | None = None,
) -> None:
    """Atomically persist a paper fill, its cash flow, and position change.

    The caller updates its in-memory cash only after this transaction commits.
    This prevents a SQLite write/commit exception from changing runtime cash
    without a matching durable ledger entry.
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        duplicate = conn.execute(
            "SELECT id FROM bot_fills WHERE mode='paper' AND order_id=? LIMIT 1",
            (order_id,),
        ).fetchone()
        if duplicate is not None:
            raise ValueError(f"paper fill already recorded for order {order_id}")
        conn.execute(
            "INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
            (now_iso(), "paper", ticker, "paper_fill" if cash_delta < 0 else "trailing_exit", float(cash_delta)),
        )
        conn.execute(
            "INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (now_iso(), "paper", strategy, ticker, side, float(contracts), float(price), float(fee), order_id),
        )
        row = conn.execute(
            "SELECT contracts,avg_price,entry_fee_remaining FROM bot_positions WHERE ticker=? AND mode='paper'",
            (ticker,),
        ).fetchone()
        old_qty = float(row["contracts"]) if row else 0.0
        old_avg = float(row["avg_price"]) if row else 0.0
        old_entry_fees = float(row["entry_fee_remaining"] or 0.0) if row else 0.0
        fill_qty = abs(float(signed_yes_contracts))
        closes_existing = bool(old_qty and signed_yes_contracts and ((old_qty > 0) != (signed_yes_contracts > 0)))
        closed_qty = min(abs(old_qty), fill_qty) if closes_existing else 0.0
        allocated_entry_fee = old_entry_fees * closed_qty / abs(old_qty) if old_qty and closed_qty else 0.0
        allocated_exit_fee = float(fee) * closed_qty / fill_qty if fill_qty and closed_qty else 0.0
        gross_realized = ((float(yes_price) - old_avg) if old_qty > 0 else (old_avg - float(yes_price))) * closed_qty if closed_qty else 0.0
        realized_net = gross_realized - allocated_entry_fee - allocated_exit_fee
        new_qty = old_qty + float(signed_yes_contracts)
        if abs(new_qty) < 1e-9:
            conn.execute("DELETE FROM bot_positions WHERE ticker=? AND mode='paper'", (ticker,))
            remaining_entry_fees = 0.0
        else:
            same_direction = old_qty == 0 or (old_qty > 0) == (signed_yes_contracts > 0)
            if same_direction:
                avg = (abs(old_qty) * old_avg + abs(signed_yes_contracts) * yes_price) / abs(new_qty)
                remaining_entry_fees = old_entry_fees + float(fee)
            elif (new_qty > 0) == (old_qty > 0):
                avg = old_avg
                remaining_entry_fees = max(0.0, old_entry_fees - allocated_entry_fee)
            else:
                avg = yes_price
                residual = abs(new_qty)
                remaining_entry_fees = float(fee) * residual / fill_qty if fill_qty else 0.0
            conn.execute(
                "INSERT INTO bot_positions(ticker,mode,contracts,avg_price,strategy,updated_at,entry_fee_remaining) "
                "VALUES(?,?,?,?,?,?,?) ON CONFLICT(ticker,mode) DO UPDATE SET "
                "contracts=excluded.contracts,avg_price=excluded.avg_price,"
                "strategy=excluded.strategy,updated_at=excluded.updated_at,"
                "entry_fee_remaining=excluded.entry_fee_remaining",
                (ticker, "paper", new_qty, avg, strategy, now_iso(), remaining_entry_fees),
            )
        conn.execute("DELETE FROM bot_profit_peaks WHERE ticker=?", (ticker,))
        # A resting order's fill and its consumed quantity are one durable
        # operation. This closes the restart window that previously replayed
        # a just-filled order after a crash.
        if resting_remaining_contracts is not None:
            if float(resting_remaining_contracts) >= 1.0:
                conn.execute(
                    "UPDATE bot_resting_orders SET contracts=? WHERE order_id=?",
                    (float(resting_remaining_contracts), order_id),
                )
            else:
                conn.execute("DELETE FROM bot_resting_orders WHERE order_id=?", (order_id,))
        if closed_qty > 0:
            outcome_strategy = (trade_outcome or {}).get("strategy") or strategy.removesuffix("_trailing_exit")
            outcome_name = (trade_outcome or {}).get("outcome") or ("trailing_exit" if strategy.endswith("_trailing_exit") else "closed_by_fill")
            details = dict((trade_outcome or {}).get("details") or {})
            details.update({
                "entry_yes_price_basis": old_avg,
                "position_side": "yes" if old_qty > 0 else "no",
                "entry_contract_price": old_avg if old_qty > 0 else 1.0 - old_avg,
                "exit_yes_price": float(yes_price),
                "exit_contract_price": float(yes_price) if old_qty > 0 else 1.0 - float(yes_price),
                "closed_contracts": closed_qty,
                "gross_realized_pnl": gross_realized,
                "entry_fees_allocated": allocated_entry_fee,
                "exit_fees_allocated": allocated_exit_fee,
                "fees": allocated_entry_fee + allocated_exit_fee,
                "net_realized_pnl_after_fees": realized_net,
                "loss_analysis": (
                    "fees_eroded_gross_profit" if realized_net < 0 <= gross_realized
                    else "adverse_exit_price" if realized_net < 0
                    else "profitable_close"
                ),
            })
            conn.execute(
                "INSERT INTO bot_trade_outcomes(ts,mode,strategy,ticker,outcome,realized_pnl,fees,details_json) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (now_iso(), "paper", str(outcome_strategy), ticker, str(outcome_name),
                 float(realized_net), float(allocated_entry_fee + allocated_exit_fee),
                 json.dumps(details, sort_keys=True)),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def save_profit_peak(conn: sqlite3.Connection, ticker: str, peak: float) -> None:
    conn.execute(
        "INSERT INTO bot_profit_peaks(ticker,peak_profit_per_contract,updated_at) "
        "VALUES(?,?,?) ON CONFLICT(ticker) DO UPDATE SET "
        "peak_profit_per_contract=excluded.peak_profit_per_contract,updated_at=excluded.updated_at",
        (ticker, float(peak), now_iso()),
    )
    conn.commit()


def load_profit_peaks(conn: sqlite3.Connection) -> dict[str, float]:
    return {
        r["ticker"]: float(r["peak_profit_per_contract"])
        for r in conn.execute("SELECT ticker,peak_profit_per_contract FROM bot_profit_peaks")
    }


def delete_profit_peak(conn: sqlite3.Connection, ticker: str) -> None:
    conn.execute("DELETE FROM bot_profit_peaks WHERE ticker=?", (ticker,))
    conn.commit()


def save_resting_order(conn: sqlite3.Connection, order: dict) -> None:
    conn.execute(
        "INSERT INTO bot_resting_orders(order_id,ticker,side,contracts,limit_price,strategy,created_at) "
        "VALUES(?,?,?,?,?,?,?) ON CONFLICT(order_id) DO UPDATE SET "
        "contracts=excluded.contracts,limit_price=excluded.limit_price",
        (order["order_id"], order["ticker"], order["side"], float(order["contracts"]),
         float(order["limit_price"]), order["strategy"], order.get("created_at") or now_iso()),
    )
    conn.commit()


def load_resting_orders(conn: sqlite3.Connection) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM bot_resting_orders ORDER BY created_at,order_id")]


def delete_resting_order(conn: sqlite3.Connection, order_id: str) -> None:
    conn.execute("DELETE FROM bot_resting_orders WHERE order_id=?", (order_id,))
    conn.commit()


def record_trade_outcome(
    conn: sqlite3.Connection, strategy: str, ticker: str, outcome: str,
    realized_pnl: float, fees: float = 0.0, mode: str = "paper",
    details: dict | None = None,
) -> None:
    conn.execute(
        "INSERT INTO bot_trade_outcomes(ts,mode,strategy,ticker,outcome,realized_pnl,fees,details_json) "
        "VALUES(?,?,?,?,?,?,?,?)",
        (now_iso(), mode, strategy, ticker, outcome, float(realized_pnl), float(fees),
         json.dumps(details or {}, sort_keys=True)),
    )
    conn.commit()


def strategy_learning(conn: sqlite3.Connection, strategy: str, lookback: int = 100) -> dict:
    """Walk-forward learning from distinct executed markets.

    Older outcomes are the training sample and newer, disjoint outcomes are
    the validation sample. A strategy can only be down-sized, never boosted;
    both samples must show poor net performance after fees. Shadow records are
    reported separately and never leak into the executed-trade adjustment.
    """
    actual = conn.execute(
        "SELECT ticker,SUM(realized_pnl) AS pnl,MAX(id) AS latest_id "
        "FROM bot_trade_outcomes WHERE mode='paper' AND strategy=? "
        "GROUP BY ticker ORDER BY latest_id DESC LIMIT ?",
        (strategy, int(lookback)),
    ).fetchall()
    # Chronological order ensures the validation rows were not used to select
    # the training threshold or parameter adjustment.
    ordered = list(reversed(actual))
    n = len(ordered)
    split = int(n * 0.70)
    training = ordered[:split]
    validation = ordered[split:]
    train_values = [float(row["pnl"] or 0.0) for row in training]
    validation_values = [float(row["pnl"] or 0.0) for row in validation]

    def posterior(values: list[float]) -> float | None:
        if not values:
            return None
        return (sum(value > 0 for value in values) + 10.0) / (len(values) + 20.0)

    train_wr = posterior(train_values)
    validation_wr = posterior(validation_values)
    multiplier = 1.0
    min_training = 20
    min_validation = 10
    validated_bad = (
        len(training) >= min_training and len(validation) >= min_validation
        and sum(train_values) < 0 and sum(validation_values) < 0
    )
    if validated_bad:
        if validation_wr is not None and validation_wr < 0.42:
            multiplier = 0.50
        elif validation_wr is not None and validation_wr < 0.48:
            multiplier = 0.75
    shadow = conn.execute(
        "SELECT COUNT(DISTINCT ticker) AS n,COALESCE(SUM(hold_pnl),0) AS pnl "
        "FROM bot_shadow_trades WHERE strategy=? AND status='settled' AND acted=0 AND hold_pnl IS NOT NULL",
        (strategy,),
    ).fetchone()
    return {
        "samples": n,
        "actual_market_samples": n,
        "training_samples": len(training),
        "validation_samples": len(validation),
        "training_net_pnl_after_fees": sum(train_values),
        "validation_net_pnl_after_fees": sum(validation_values),
        "training_posterior_win_rate": train_wr,
        "validation_posterior_win_rate": validation_wr,
        "shadow_market_samples": int(shadow["n"] or 0),
        "shadow_net_pnl": float(shadow["pnl"] or 0.0),
        "validation_passed": bool(validated_bad),
        "entry_minimum_fee_multiple": 1.0 if validated_bad and validation_wr is not None and validation_wr < 0.42 else 0.0,
        "net_pnl": sum(train_values + validation_values),
        "risk_multiplier": multiplier,
        "minimum_samples": min_training + min_validation,
        "overfit_guard": "70/30 chronological holdout; minimum 20 train and 10 validation markets; shrink-only; fees included",
    }


def exit_policy_learning(conn: sqlite3.Connection, strategy: str, lookback: int = 100) -> dict:
    """Select a more patient trailing exit only when shadow holdout data earns it.

    The trailing activation remains 20 cents. We compare fee-aware simulated
    trailing exits against holding to settlement on distinct markets using a
    chronological holdout. Insufficient or ambiguous results retain the
    existing five-cent giveback.
    """
    rows = conn.execute(
        "SELECT s.* FROM bot_shadow_trades s JOIN ("
        "SELECT ticker,MAX(id) AS latest_id FROM bot_shadow_trades "
        "WHERE strategy=? AND status='settled' AND trailing_exit_pnl IS NOT NULL "
        "AND hold_pnl IS NOT NULL GROUP BY ticker) latest ON latest.latest_id=s.id "
        "ORDER BY s.id DESC LIMIT ?",
        (strategy, int(lookback)),
    ).fetchall()
    ordered = list(reversed(rows))
    split = int(len(ordered) * 0.70)
    train, validation = ordered[:split], ordered[split:]
    train_delta = [float(r["hold_pnl"]) - float(r["trailing_exit_pnl"]) for r in train]
    validation_delta = [float(r["hold_pnl"]) - float(r["trailing_exit_pnl"]) for r in validation]
    def method_metrics(rows, field):
        values = [float(row[field]) for row in rows if row[field] is not None]
        mean_value = sum(values) / len(values) if values else None
        variance = (sum((value - mean_value) ** 2 for value in values) / len(values)
                    if len(values) > 1 else 0.0) if mean_value is not None else None
        deviation = variance ** 0.5 if variance is not None else None
        return {
            "samples": len(values),
            "average_net_after_fees": mean_value,
            "win_rate": sum(value > 0 for value in values) / len(values) if values else None,
            "risk_adjusted_net_return": mean_value / deviation if deviation else None,
        }
    method_comparison = {
        "training": {
            "quick": method_metrics(train, "quick_exit_pnl"),
            "trailing": method_metrics(train, "trailing_exit_pnl"),
            "hold_to_settlement": method_metrics(train, "hold_pnl"),
        },
        "validation": {
            "quick": method_metrics(validation, "quick_exit_pnl"),
            "trailing": method_metrics(validation, "trailing_exit_pnl"),
            "hold_to_settlement": method_metrics(validation, "hold_pnl"),
        },
    }
    valid_method_scores = {
        name: metrics["risk_adjusted_net_return"]
        for name, metrics in method_comparison["validation"].items()
        if metrics["samples"] >= 10 and metrics["risk_adjusted_net_return"] is not None
    }
    extend = (
        len(train) >= 20 and len(validation) >= 10
        and sum(train_delta) / len(train_delta) >= 0.02
        and sum(validation_delta) / len(validation_delta) >= 0.02
    )
    return {
        "samples": len(ordered),
        "training_samples": len(train),
        "validation_samples": len(validation),
        "training_hold_minus_trailing_per_trade": sum(train_delta) / len(train_delta) if train_delta else None,
        "validation_hold_minus_trailing_per_trade": sum(validation_delta) / len(validation_delta) if validation_delta else None,
        "validation_passed": bool(extend),
        "policy": "patient_trailing" if extend else "standard_trailing",
        "shadow_exit_method_comparison": method_comparison,
        "best_risk_adjusted_validation_method": (
            max(valid_method_scores, key=valid_method_scores.get) if valid_method_scores else None
        ),
        "method_comparison_activates_policy": False,
        "activation_net_per_contract": 0.20,
        "giveback_net_per_contract": 0.10 if extend else 0.05,
        "overfit_guard": "distinct market; chronological 70/30 split; min 20 train and 10 validation; both periods must favor hold by 2 cents net",
    }


def record_upcoming_market(conn: sqlite3.Connection, market: dict, observed_at: str | None = None) -> bool:
    """Persist a pre-open watchlist row; do not create an executable order."""
    observed_at = observed_at or now_iso()
    ticker = str(market.get("ticker") or "")
    if not ticker:
        return False
    first_seen = conn.execute(
        "SELECT 1 FROM bot_upcoming_markets WHERE ticker=?", (ticker,),
    ).fetchone() is None
    # The upcoming list is a watchlist, not a full-fidelity market archive.
    # Keep only fields used by the scanner/UI and write an unchanged row at
    # most once per hour while still persisting meaningful state transitions.
    compact_payload = json.dumps({
        key: market.get(key) for key in (
            "ticker", "event_ticker", "series_ticker", "title", "subtitle",
            "open_time", "close_time", "status", "category",
        ) if market.get(key) is not None
    }, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    observed_dt = dt.datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
    if observed_dt.tzinfo is None:
        observed_dt = observed_dt.replace(tzinfo=dt.UTC)
    stale_seen_before = (observed_dt - dt.timedelta(hours=1)).isoformat()
    conn.execute(
        "INSERT INTO bot_upcoming_markets(ticker,event_ticker,series_ticker,title,open_time,close_time,status,first_seen_at,last_seen_at,opened_at,payload_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,NULL,?) ON CONFLICT(ticker) DO UPDATE SET "
        "event_ticker=excluded.event_ticker,series_ticker=excluded.series_ticker,title=excluded.title,"
        "open_time=excluded.open_time,close_time=excluded.close_time,status=excluded.status,"
        "last_seen_at=excluded.last_seen_at,payload_json=excluded.payload_json "
        "WHERE bot_upcoming_markets.event_ticker IS NOT excluded.event_ticker "
        "OR bot_upcoming_markets.series_ticker IS NOT excluded.series_ticker "
        "OR bot_upcoming_markets.title IS NOT excluded.title "
        "OR bot_upcoming_markets.open_time IS NOT excluded.open_time "
        "OR bot_upcoming_markets.close_time IS NOT excluded.close_time "
        "OR bot_upcoming_markets.status IS NOT excluded.status "
        "OR bot_upcoming_markets.payload_json IS NOT excluded.payload_json "
        "OR bot_upcoming_markets.last_seen_at < ?",
        (ticker, market.get("event_ticker"), market.get("series_ticker"),
         str(market.get("title") or market.get("subtitle") or ""), market.get("open_time"),
         market.get("close_time"), str(market.get("status") or "unopened"), observed_at,
         observed_at, compact_payload, stale_seen_before),
    )
    conn.commit()
    return first_seen


def mark_upcoming_market_open(conn: sqlite3.Connection, ticker: str, observed_at: str | None = None) -> bool:
    """Mark the first observed opening after pre-open monitoring."""
    observed_at = observed_at or now_iso()
    row = conn.execute(
        "SELECT opened_at FROM bot_upcoming_markets WHERE ticker=?", (ticker,)
    ).fetchone()
    if row is None or row["opened_at"]:
        return False
    conn.execute(
        "UPDATE bot_upcoming_markets SET status='open',opened_at=?,last_seen_at=? WHERE ticker=?",
        (observed_at, observed_at, ticker),
    )
    conn.commit()
    return True


def record_live_candle(conn: sqlite3.Connection, market: dict, ts: int, bid: float | None,
                       ask: float | None) -> None:
    if bid is None and ask is None:
        return
    mid = (bid + ask) / 2 if bid is not None and ask is not None else (bid if bid is not None else ask)
    end_ts = int(ts // 60 * 60)
    ticker = market["ticker"]
    event = market.get("event_ticker") or ""
    series = market.get("series_ticker") or ticker.split("-", 1)[0]
    row = conn.execute(
        "SELECT open,high,low FROM bot_live_candles WHERE ticker=? AND end_ts=?",
        (ticker, end_ts),
    ).fetchone()
    opened = float(row["open"]) if row else float(mid)
    high = max(float(row["high"]), float(mid)) if row else float(mid)
    low = min(float(row["low"]), float(mid)) if row else float(mid)
    conn.execute(
        "INSERT INTO bot_live_candles(ticker,event_ticker,series_ticker,end_ts,open,high,low,close,yes_bid,yes_ask) "
        "VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(ticker,end_ts) DO UPDATE SET "
        "high=excluded.high,low=excluded.low,close=excluded.close,yes_bid=excluded.yes_bid,yes_ask=excluded.yes_ask",
        (ticker, event, series, end_ts, opened, high, low, float(mid), bid, ask),
    )


def recent_live_candles(conn: sqlite3.Connection, since_ts: int,
                        ticker: str | None = None) -> dict[str, list[dict]]:
    query = (
        "SELECT ticker,event_ticker,series_ticker,end_ts,open,high,low,close,yes_bid,yes_ask "
        "FROM bot_live_candles WHERE end_ts>=?"
    )
    params: tuple = (int(since_ts),)
    if ticker is not None:
        query += " AND ticker=?"
        params += (ticker,)
    query += " ORDER BY event_ticker,end_ts,ticker"
    rows = conn.execute(query, params)
    out: dict[str, list[dict]] = {}
    for row in rows:
        out.setdefault(row["ticker"], []).append(dict(row))
    # The long-running collector stores historical market candles in the
    # original ``candles`` table (with end-of-interval timestamps), while the
    # paper worker writes minute snapshots to ``bot_live_candles`` (minute
    # bucket starts). Prefer the finest stored history and merge live 1m rows
    # into it. Without this bridge the analyzer sees only a single live bar
    # after restart, even when thousands of verified candles are already in
    # the same database.
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='candles'"
    ).fetchone()
    if exists:
        query = (
            "SELECT market_ticker,period_minutes,end_ts,open,high,low,close,"
            "yes_bid_close,yes_ask_close,volume FROM candles WHERE end_ts>=?"
        )
        legacy_params: tuple = (int(since_ts),)
        if ticker is not None:
            query += " AND market_ticker=?"
            legacy_params += (ticker,)
        query += " ORDER BY market_ticker,period_minutes,end_ts"
        legacy_rows = conn.execute(query, legacy_params).fetchall()
        legacy: dict[str, list[dict]] = {}
        for row in legacy_rows:
            try:
                period = max(1, int(row["period_minutes"] or 1))
                values = {key: float(row[key]) for key in ("open", "high", "low", "close")}
                stamp = int(row["end_ts"]) - period * 60
            except (TypeError, ValueError):
                continue
            legacy.setdefault(str(row["market_ticker"]), []).append({
                **values, "ticker": str(row["market_ticker"]), "end_ts": stamp,
                "period_minutes": period, "volume": float(row["volume"] or 0.0),
                "yes_bid": row["yes_bid_close"], "yes_ask": row["yes_ask_close"],
                "_legacy": True,
            })
        for key, history in legacy.items():
            live = out.get(key, [])
            # Keep a consistent cadence. Fine-grained live rows join 1m
            # history; otherwise fall back to the finest historic interval.
            historical_periods = [row["period_minutes"] for row in history]
            period = min(historical_periods) if historical_periods else 1
            selected = [row for row in history if row["period_minutes"] == period]
            if period == 1:
                # Historical and live 1m bars have the same cadence; merge
                # them and let the live snapshot replace any overlapping bar.
                selected.extend({**row, "period_minutes": 1} for row in live)
            elif live:
                # Never mix hourly bars with minute bars in the timeframe
                # aggregator. Fresh live bars provide coherent 1m/5m/15m
                # inputs; hourly history would otherwise suppress them and
                # make the analysis stale. If live bars have not arrived yet,
                # keep the finest historical cadence as the fallback.
                selected = [{**row, "period_minutes": 1} for row in live]
                period = 1
            # Use bucket-start timestamps for the common analyzer interface.
            unique = {int(row["end_ts"]): row for row in selected}
            if unique:
                out[key] = [unique[stamp] for stamp in sorted(unique)]
    return out


def init_state(conn: sqlite3.Connection) -> None:
    conn.executescript(STATE_SCHEMA)
    conn.commit()


# -- bot_status -------------------------------------------------------------

def set_status(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO bot_status (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )
    conn.commit()


def get_status(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM bot_status WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def position_opened_at(conn: sqlite3.Connection, ticker: str, mode: str = "paper") -> str | None:
    """Reconstruct the start of the currently open position from immutable fills.

    ``bot_positions.updated_at`` changes on adds/reductions, so it is not a
    reliable holding-duration clock. Legacy positions without a complete fill
    history return ``None`` and callers can use the position timestamp fallback.
    """
    try:
        rows = conn.execute(
            "SELECT ts,side,contracts FROM bot_fills WHERE ticker=? AND mode=? ORDER BY id",
            (ticker, mode),
        ).fetchall()
    except sqlite3.Error:
        return None
    signed = 0.0
    opened: str | None = None
    for row in rows:
        try:
            quantity = abs(float(row["contracts"] or 0))
        except (TypeError, ValueError):
            continue
        delta = quantity if str(row["side"] or "").lower() == "yes" else -quantity
        before = signed
        signed += delta
        if abs(before) <= 1e-9 and abs(signed) > 1e-9:
            opened = str(row["ts"] or "") or None
        elif before * signed < 0:
            opened = str(row["ts"] or "") or None
        elif abs(signed) <= 1e-9:
            opened = None
    current = conn.execute(
        "SELECT contracts FROM bot_positions WHERE ticker=? AND mode=?", (ticker, mode),
    ).fetchone()
    if current is None or abs(float(current["contracts"] or 0) - signed) > 1e-6:
        return None
    return opened


# -- writes -----------------------------------------------------------------

def record_fill(
    conn: sqlite3.Connection,
    mode: str,
    strategy: str,
    ticker: str,
    side: str,
    contracts: float,
    price: float,
    fee: float,
    order_id: str = "",
    ts: str | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO bot_fills (ts, mode, strategy, ticker, side, contracts, price, fee, order_id)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (ts or now_iso(), mode, strategy, ticker, side, contracts, price, fee, order_id),
    )
    conn.commit()
    return int(cur.lastrowid)


def record_signal(
    conn: sqlite3.Connection,
    strategy: str,
    ticker: str,
    side: str,
    contracts: float,
    fair_value: float,
    market_price: float | None,
    reason: str,
    acted: bool,
    ts: str | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO bot_signals (ts, strategy, ticker, side, contracts, fair_value,"
        " market_price, reason, acted) VALUES (?,?,?,?,?,?,?,?,?)",
        (ts or now_iso(), strategy, ticker, side, contracts, fair_value,
         market_price, reason, int(acted)),
    )
    conn.commit()
    return int(cur.lastrowid)


def record_equity(
    conn: sqlite3.Connection, mode: str, cash: float, exposure: float, equity: float,
) -> None:
    conn.execute(
        "INSERT INTO bot_equity (ts, mode, cash, exposure, equity) VALUES (?,?,?,?,?)",
        (now_iso(), mode, cash, exposure, equity),
    )
    conn.commit()


def record_settlement(
    conn: sqlite3.Connection,
    mode: str,
    strategy: str,
    ticker: str,
    contracts: float,
    result: str,
    payout: float,
    cost_basis: float,
    realized_pnl: float,
    ts: str | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO bot_settlements (ts, mode, strategy, ticker, contracts,"
        " result, payout, cost_basis, realized_pnl) VALUES (?,?,?,?,?,?,?,?,?)",
        (ts or now_iso(), mode, strategy, ticker, contracts, result,
         payout, cost_basis, realized_pnl),
    )
    conn.commit()
    return int(cur.lastrowid)


def apply_fill_to_position(
    conn: sqlite3.Connection,
    mode: str,
    ticker: str,
    signed_yes_contracts: float,
    yes_price: float,
    strategy: str,
) -> None:
    """Merge a fill (signed yes-contracts at a yes price) into bot_positions."""
    row = conn.execute(
        "SELECT contracts, avg_price FROM bot_positions WHERE ticker=? AND mode=?",
        (ticker, mode),
    ).fetchone()
    old_qty = row["contracts"] if row else 0.0
    old_avg = row["avg_price"] if row else 0.0
    new_qty = old_qty + signed_yes_contracts
    if abs(new_qty) < 1e-9:
        conn.execute(
            "DELETE FROM bot_positions WHERE ticker=? AND mode=?", (ticker, mode)
        )
        conn.commit()
        return
    same_direction = old_qty == 0 or (old_qty > 0) == (signed_yes_contracts > 0)
    if same_direction:
        avg = (abs(old_qty) * old_avg + abs(signed_yes_contracts) * yes_price) / abs(new_qty)
    elif (new_qty > 0) == (old_qty > 0):
        avg = old_avg  # partial close keeps original basis
    else:
        avg = yes_price  # flipped through zero: new basis
    conn.execute(
        "INSERT INTO bot_positions (ticker, mode, contracts, avg_price, strategy, updated_at)"
        " VALUES (?,?,?,?,?,?)"
        " ON CONFLICT(ticker, mode) DO UPDATE SET contracts=excluded.contracts,"
        " avg_price=excluded.avg_price, strategy=excluded.strategy,"
        " updated_at=excluded.updated_at",
        (ticker, mode, new_qty, avg, strategy, now_iso()),
    )
    conn.commit()


# -- reads ------------------------------------------------------------------

def get_positions(conn: sqlite3.Connection, mode: str) -> dict[str, dict]:
    """ticker -> {contracts (signed yes), avg_price, strategy}."""
    return {
        r["ticker"]: dict(r)
        for r in conn.execute("SELECT * FROM bot_positions WHERE mode=?", (mode,))
    }


def total_exposure(conn: sqlite3.Connection, mode: str) -> float:
    """Dollars of cost basis committed across all open positions.

    Long YES costs avg_price per contract; long NO (negative yes-contracts)
    costs (1 - avg_price) per contract.
    """
    exp = 0.0
    for r in conn.execute(
        "SELECT contracts, avg_price FROM bot_positions WHERE mode=?", (mode,)
    ):
        qty, avg = r["contracts"], r["avg_price"]
        exp += qty * avg if qty >= 0 else -qty * (1.0 - avg)
    if mode == "paper":
        exp += sum(
            float(r["contracts"]) * (
                float(r["limit_price"]) if r["side"] == "yes"
                else 1.0 - float(r["limit_price"])
            )
            for r in conn.execute("SELECT contracts,side,limit_price FROM bot_resting_orders")
        )
    return exp


def market_exposure(conn: sqlite3.Connection, mode: str, ticker: str) -> float:
    row = conn.execute(
        "SELECT contracts, avg_price FROM bot_positions WHERE mode=? AND ticker=?",
        (mode, ticker),
    ).fetchone()
    exposure = 0.0
    if row:
        qty, avg = row["contracts"], row["avg_price"]
        exposure = qty * avg if qty >= 0 else -qty * (1.0 - avg)
    if mode == "paper":
        exposure += sum(
            float(r["contracts"]) * (
                float(r["limit_price"]) if r["side"] == "yes"
                else 1.0 - float(r["limit_price"])
            )
            for r in conn.execute(
                "SELECT contracts,side,limit_price FROM bot_resting_orders WHERE ticker=?",
                (ticker,),
            )
        )
    return exposure


def latest_equity(conn: sqlite3.Connection, mode: str) -> dict | None:
    row = conn.execute(
        "SELECT * FROM bot_equity WHERE mode=? ORDER BY ts DESC, rowid DESC LIMIT 1",
        (mode,),
    ).fetchone()
    return dict(row) if row else None


def equity_at_day_start(conn: sqlite3.Connection, mode: str, day_iso: str) -> float | None:
    """First equity snapshot recorded on `day_iso` (UTC date), if any."""
    row = conn.execute(
        "SELECT equity FROM bot_equity WHERE mode=? AND ts >= ? ORDER BY ts, rowid LIMIT 1",
        (mode, day_iso),
    ).fetchone()
    return row["equity"] if row else None
