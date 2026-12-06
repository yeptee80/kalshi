from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

from kalshi_bot.execution import state
from kalshi_bot.storage import apply_retention, startup_recovery


def test_retention_preserves_paper_accounting_and_learning(tmp_path: Path):
    conn = state.connect(tmp_path / "retention.db")
    old = "2020-01-01T00:00:00+00:00"
    conn.execute("INSERT INTO bot_positions(ticker,mode,contracts,avg_price,strategy,updated_at) VALUES(?,?,?,?,?,?)",
                 ("KXZEC-OPEN", "paper", 2, 0.4, "test", old))
    conn.execute("INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) VALUES(?,?,?,?,?,?,?,?,?)",
                 (old, "paper", "test", "KXZEC-OPEN", "yes", 2, 0.4, 0.02, "fill-1"))
    conn.execute("INSERT INTO bot_settlements(ts,mode,strategy,ticker,contracts,result,payout,cost_basis,realized_pnl) VALUES(?,?,?,?,?,?,?,?,?)",
                 (old, "paper", "test", "KXZEC-SETTLED", 2, "yes", 2, 0.8, 1.2))
    conn.execute("INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
                 (old, "paper", "KXZEC-SETTLED", "settlement_payout", 2.0))
    conn.execute("INSERT INTO bot_trade_outcomes(ts,mode,strategy,ticker,outcome,realized_pnl,fees,details_json) VALUES(?,?,?,?,?,?,?,?)",
                 (old, "paper", "test", "KXZEC-SETTLED", "win", 1.2, 0.02, "{}"))
    conn.execute("INSERT INTO bot_shadow_trades(strategy,ticker,side,fair_value,entry_price,signal_bucket,created_at,status,market_result,hold_pnl,settled_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                 ("test", "KXZEC-SHADOW", "yes", 0.8, 0.5, 123, old, "settled", "yes", 0.5, old))
    conn.execute("INSERT INTO markets(ticker,status,expiration_time,raw) VALUES(?,?,?,?)",
                 ("KXOLD-CACHE", "closed", old, '{"unused":"cache"}'))
    conn.commit()

    removed = apply_retention(conn)
    assert removed["markets:stale_unreferenced"] == 1
    for table in ("bot_positions", "bot_fills", "bot_settlements", "bot_cash_ledger", "bot_trade_outcomes", "bot_shadow_trades"):
        assert conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] == 1
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()


def test_startup_recovery_backs_up_compacts_and_preserves_ledger(tmp_path: Path):
    db_path = tmp_path / "data" / "kalshi.db"
    db_path.parent.mkdir()
    conn = state.connect(db_path)
    conn.execute("INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
                 (dt.datetime.now(dt.UTC).isoformat(), "paper", "KXTEST", "entry", -4.25))
    conn.execute("INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) VALUES(?,?,?,?,?,?,?,?,?)",
                 (dt.datetime.now(dt.UTC).isoformat(), "paper", "test", "KXTEST", "yes", 5, 0.85, 0.05, "f1"))
    conn.commit()
    conn.close()

    report = startup_recovery(db_path, force=True)
    assert report["status"] == "recovered"
    assert report["database_after"]["tables"]["bot_cash_ledger"]["rows"] == 1
    assert report["database_after"]["tables"]["bot_fills"]["rows"] == 1
    assert report["backup_bytes"] > 0
    assert Path(report["backup_location"]).exists()
    check = sqlite3.connect(db_path)
    try:
        assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert check.execute("SELECT amount FROM bot_cash_ledger").fetchone()[0] == -4.25
    finally:
        check.close()
