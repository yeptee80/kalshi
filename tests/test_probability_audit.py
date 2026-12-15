import datetime as dt
import sqlite3

from kalshi_bot.execution.probability_audit import analyze_original_probability_history


def database(path):
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE bot_competition_trades (
        id INTEGER PRIMARY KEY, engine TEXT, ticker TEXT, event_ticker TEXT,
        strategy TEXT, side TEXT, contracts REAL, entry_price REAL,
        entry_fee REAL, exit_fee REAL, realized_net REAL, fair_value_yes REAL,
        opened_at TEXT, closed_at TEXT, close_reason TEXT, entry_context_json TEXT,
        status TEXT, market_result TEXT)""")
    conn.execute("""CREATE TABLE bot_competition_decisions (
        engine TEXT, allowed INTEGER, reason TEXT)""")
    conn.execute("""CREATE TABLE bot_competition_experiments (
        id INTEGER PRIMARY KEY, engine TEXT, strategy TEXT, status TEXT,
        hold_net REAL, quick_exit_net REAL, trailing_exit_net REAL,
        resolved_at TEXT)""")
    return conn


def test_audit_is_read_only_bounded_and_uses_chronological_paired_holdout(tmp_path):
    conn = database(tmp_path / "audit.sqlite")
    base = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    for i in range(60):
        opened = base + dt.timedelta(days=i, minutes=1)
        closed = opened + dt.timedelta(minutes=1)
        side = "yes" if i % 2 == 0 else "no"
        result = side if i % 4 == 0 else ("no" if side == "yes" else "yes")
        fair = 0.72 if side == "yes" else 0.28
        conn.execute(
            "INSERT INTO bot_competition_trades VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (i + 1, "original_champion", f"T{i}", f"E{i}", "cross_market_candles",
             side, 2, .25, .01, .01, .20 if result == side else -.52, fair,
             opened.isoformat(), closed.isoformat(), "official_settlement",
             '{"momentum_3":0.01,"candlestick_pattern":"uptrend_continuation"}',
             "closed", result),
        )
    conn.execute("INSERT INTO bot_competition_decisions VALUES('original_champion',0,'fee gate')")
    before = conn.total_changes

    report = analyze_original_probability_history(conn, limit=100)

    assert conn.total_changes == before
    assert report["distinct_strategy_events"] == 60
    assert report["training_events"] == 42
    assert report["holdout_events"] == 18
    assert report["probability_comparison"]["paired_holdout_events"] == 18
    assert report["promotion"] == "not_promoted"
    assert report["candle_context"]["pattern:uptrend_continuation"] == 18
    assert report["rejection_reasons"] == [{"reason": "fee gate", "count": 1}]
    conn.close()


def test_insufficient_history_never_promotes(tmp_path):
    conn = database(tmp_path / "small.sqlite")
    report = analyze_original_probability_history(conn)
    assert report["status"] == "insufficient_chronological_samples"
    assert report["promotion"] == "not_promoted"
    assert conn.total_changes == 0
    conn.close()
