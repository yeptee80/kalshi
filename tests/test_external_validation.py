from __future__ import annotations

import datetime as dt

import pytest

from kalshi_bot.execution import state
from kalshi_bot.execution.external_validation import validate_resolved_market


def test_exact_sportsbook_reference_is_scored_at_or_before_close(tmp_path):
    conn = state.connect(tmp_path / "external-validation.db")
    conn.execute(
        "INSERT INTO bot_sports_reference_snapshots(observed_at,ticker,event_ticker,sport_key,market_key,line,"
        "yes_probability,yes_decimal_odds,no_decimal_odds,bookmaker_count,bookmakers,source,raw_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("2026-12-01T19:00:00+00:00", "GAME-YES", "GAME", "basketball_nba", "h2h", None,
         0.70, 1.43, 3.33, 3, "[]", "The Odds API", "{}"),
    )
    # A later snapshot must not leak information into close-time validation.
    conn.execute(
        "INSERT INTO bot_sports_reference_snapshots(observed_at,ticker,event_ticker,sport_key,market_key,line,"
        "yes_probability,no_decimal_odds,bookmaker_count,bookmakers,source,raw_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        ("2026-12-01T20:01:00+00:00", "GAME-YES", "GAME", "basketball_nba", "h2h", None,
         0.99, 1.01, 3, "[]", "The Odds API", "{}"),
    )
    conn.commit()
    market = {"ticker": "GAME-YES", "close_time": "2026-12-01T20:00:00Z"}
    assert validate_resolved_market(conn, market, "yes") == 1
    row = conn.execute("SELECT * FROM bot_external_signal_validation").fetchone()
    assert row["source"] == "the_odds_api"
    assert row["predicted_yes"] == 0.70
    assert row["score"] == pytest.approx(0.09)
    assert validate_resolved_market(conn, market, "yes") == 0
    conn.close()


def test_crypto_venue_close_prices_are_compared_without_probability_invention(tmp_path):
    conn = state.connect(tmp_path / "crypto-validation.db")
    close = dt.datetime.now(dt.UTC).replace(microsecond=0)
    candle_ts = int(close.timestamp()) - 30
    conn.executemany(
        "INSERT INTO bot_external_candles(source,asset,candle_ts,observed_at,open,high,low,close,volume) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        [(source, "BTC", candle_ts, close.isoformat(), 100100, 100200, 100000, 100150, 1)
         for source in ("coinbase", "kraken", "binance_us")],
    )
    market = {
        "ticker": "KXBTC15M-TEST", "series_ticker": "KXBTC15M",
        "title": "Bitcoin price above $100,000", "floor_strike": 100000,
        "close_time": close.isoformat(),
    }
    assert validate_resolved_market(conn, market, "yes") == 3
    rows = conn.execute("SELECT source,metric,predicted_yes,score FROM bot_external_signal_validation ORDER BY source").fetchall()
    assert len(rows) == 3
    assert {row["source"] for row in rows} == {"coinbase", "kraken", "binance_us"}
    assert all(row["metric"] == "accuracy" and row["predicted_yes"] == 1 and row["score"] == 1 for row in rows)
    conn.close()


def test_unmatched_market_text_is_not_scored(tmp_path):
    conn = state.connect(tmp_path / "no-guess.db")
    assert validate_resolved_market(conn, {"ticker": "KXBTC15M-TEST", "title": "Bitcoin price"}, "yes") == 0
    conn.close()
