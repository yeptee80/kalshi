import sqlite3

from kalshi_bot.execution import state


def test_recent_live_candles_prefer_fresh_minutes_over_hourly_history():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    state.init_state(conn)
    conn.execute(
        """CREATE TABLE candles (
            market_ticker TEXT, period_minutes INTEGER, end_ts INTEGER,
            open REAL, high REAL, low REAL, close REAL, mean REAL,
            yes_bid_close REAL, yes_ask_close REAL, volume REAL,
            open_interest REAL
        )"""
    )
    base = 1_800_000_000
    conn.execute(
        "INSERT INTO candles VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        ("KXTEST", 60, base + 3600, 0.40, 0.50, 0.30, 0.45,
         0.42, 0.44, 0.46, 0.0, 0.0),
    )
    market = {"ticker": "KXTEST", "event_ticker": "EVENT", "series_ticker": "SERIES"}
    state.record_live_candle(conn, market, base, 0.40, 0.42)
    state.record_live_candle(conn, market, base + 60, 0.41, 0.43)

    rows = state.recent_live_candles(conn, base - 7200, ticker="KXTEST")["KXTEST"]

    assert [row["end_ts"] for row in rows] == [base, base + 60]
    assert all(row["period_minutes"] == 1 for row in rows)
