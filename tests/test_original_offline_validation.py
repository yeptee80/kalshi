from __future__ import annotations
import datetime as dt
import hashlib
import sqlite3

import pytest

from kalshi_bot.execution import state
from kalshi_bot.execution.competition import CompetitionArena
from scripts.validate_original_offline import audit_backup, replay_candles


def test_backup_audit_preserves_original_file(tmp_path):
    path = tmp_path / "original.db"
    conn = state.connect(path)
    CompetitionArena(conn)
    conn.execute("UPDATE bot_competition_accounts SET cash=1076.89 WHERE engine='original_champion'")
    conn.commit()
    conn.close()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    result = audit_backup(path)
    assert result["account"]["cash"] == pytest.approx(1076.89)
    assert result["mode"] == "offline_copy_read_only_source"
    assert result["tail_seller_recovery"]["positive_holdout"] is False
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_backup_audit_refuses_unrelated_database(tmp_path):
    path = tmp_path / "unrelated.db"
    sqlite3.connect(path).close()
    with pytest.raises(ValueError, match="Not an Original"):
        audit_backup(path)


def test_candle_replay_uses_completed_bars_and_deduplicates_window():
    close = 1200
    def capture(series, prices, result):
        ticker = f"{series}-26DEC060700-00"
        return {
            "series": series,
            "market": {"ticker": ticker, "event_ticker": series+"-E",
                       "close_time": dt.datetime.fromtimestamp(close, dt.UTC).isoformat(),
                       "result": result, "settlement_ts": dt.datetime.fromtimestamp(close+60, dt.UTC).isoformat()},
            "candlesticks": [
                {"end_period_ts": stamp, "price": {"close_dollars": price},
                 "yes_bid": {"close_dollars": .049}, "yes_ask": {"close_dollars": .05}}
                for stamp, price in prices
            ],
        }
    data = [
        capture("KXBTC15M", [(360,.05),(480,.06),(600,.10),(1200,.99)], "yes"),
        capture("KXETH15M", [(360,.05),(480,.06),(600,.07),(1200,.01)], "no"),
    ]
    report = replay_candles(data)
    assert report["windows_with_sibling_bars"] == 1
    # The quote-only candidate is selected at the pre-close completed bar.
    assert report["total"]["events"] == 1
    assert report["examples"][0]["entry_time"] == 600
    assert report["examples"][0]["side"] == "yes"
    assert report["examples"][0]["hold_net"] > 0
    assert report["promotion"].startswith("none")
