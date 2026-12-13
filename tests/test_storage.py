from __future__ import annotations

import datetime as dt
import gzip
import json
import sqlite3
from pathlib import Path

from kalshi_bot.execution import state
from kalshi_bot.data.store import decode_market_payload, encode_market_payload
from kalshi_bot.storage import (
    MARKET_CACHE_LIMIT, apply_retention, compact_upcoming_payloads, compress_market_cache, daily_maintenance, database_inventory,
    inventory_growth, startup_health_check, startup_recovery, StorageMonitor,
)


def test_market_payload_compression_preserves_full_payload_and_is_idempotent(tmp_path: Path):
    conn = state.connect(tmp_path / "market-compression.db")
    payload = {
        "ticker": "KXBTC15M-TEST",
        "title": "Bitcoin above threshold",
        "close_time": "2030-01-01T00:15:00Z",
        "category": "Crypto",
        "long_rules": "settlement rules " * 500,
        "nested": {"provider": "kalshi", "price": "0.92"},
    }
    conn.execute("INSERT INTO markets(ticker,status,raw) VALUES(?,?,?)",
                 (payload["ticker"], "open", json.dumps(payload)))
    conn.commit()

    report = compress_market_cache(conn, batch_size=1)
    stored = conn.execute("SELECT raw FROM markets WHERE ticker=?", (payload["ticker"],)).fetchone()[0]
    assert report["rows_compressed"] == 1
    assert report["raw_bytes_saved"] > 0
    assert decode_market_payload(stored) == payload
    assert compress_market_cache(conn, batch_size=1)["rows_compressed"] == 0
    assert decode_market_payload(encode_market_payload(payload)) == payload
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()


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
    conn.execute("INSERT INTO markets(ticker,status,result,expiration_time,raw) VALUES(?,?,?,?,?)",
                 ("KXOLD-CACHE", "closed", "yes", old, '{"unused":"cache"}'))
    conn.commit()

    removed = apply_retention(conn)
    assert removed["markets:stale_unreferenced"] == 1
    for table in ("bot_positions", "bot_fills", "bot_settlements", "bot_cash_ledger", "bot_trade_outcomes", "bot_shadow_trades"):
        assert conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] == 1
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()


def test_retention_uses_requested_raw_windows_and_summarizes_before_pruning(tmp_path: Path):
    conn = state.connect(tmp_path / "windows.db")
    from kalshi_bot.data.store import SCHEMA
    conn.executescript(SCHEMA)
    now = int(dt.datetime.now(dt.UTC).timestamp())
    old_3d = now - 3 * 86400
    conn.execute("INSERT INTO candles VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                 ("KXOLD", 1, old_3d, .3, .4, .2, .35, .32, .3, .4, 5, 10))
    conn.execute("INSERT INTO trades VALUES(?,?,?,?,?,?)",
                 ("t-old", "KXOLD", dt.datetime.fromtimestamp(old_3d, dt.UTC).isoformat(), .35, 3, "yes"))
    conn.execute("""CREATE TABLE orderbook_log (
        id INTEGER PRIMARY KEY, recv_ts_ms INTEGER, channel TEXT, ticker TEXT,
        seq INTEGER, payload TEXT
    )""")
    conn.execute("INSERT INTO orderbook_log VALUES(1,?,?,?,?,?)",
                 ((now - 2 * 86400) * 1000, "orderbook_delta", "KXOLD", 1, "{}"))
    conn.execute("INSERT INTO markets(ticker,series_ticker,status,result,expiration_time) VALUES(?,?,?,?,?)",
                 ("KXOLD", "KX", "closed", "yes", dt.datetime.fromtimestamp(now - 2 * 86400, dt.UTC).isoformat()))
    conn.commit()

    removed = apply_retention(conn)
    assert removed["candles:age"] == 1
    assert removed["trades:retention"] == 1
    assert removed["orderbook_log:retention"] == 1
    summary = conn.execute(
        "SELECT open,high,low,close,candle_volume,candle_count,trade_count,trade_volume "
        "FROM bot_market_daily_summary WHERE ticker='KXOLD'"
    ).fetchone()
    assert tuple(summary)[:4] == (.3, .4, .2, .35)
    assert tuple(summary)[4:] == (5.0, 1, 1, 3.0)
    assert conn.execute("SELECT COUNT(*) FROM markets WHERE ticker='KXOLD'").fetchone()[0] == 0
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()


def test_market_cache_requires_confirmed_settlement_and_no_open_dependency(tmp_path: Path):
    conn = state.connect(tmp_path / "market_dependencies.db")
    from kalshi_bot.data.store import SCHEMA
    conn.executescript(SCHEMA)
    old = "2020-01-01T00:00:00+00:00"
    conn.execute("INSERT INTO markets(ticker,status,result,expiration_time) VALUES(?,?,?,?)",
                 ("KX-UNSETTLED", "closed", None, old))
    conn.execute("INSERT INTO markets(ticker,status,result,expiration_time) VALUES(?,?,?,?)",
                 ("KX-OPENPOS", "closed", "yes", old))
    conn.execute("INSERT INTO bot_positions(ticker,mode,contracts,avg_price,strategy,updated_at) VALUES(?,?,?,?,?,?)",
                 ("KX-OPENPOS", "paper", 1, .4, "test", old))
    conn.execute("INSERT INTO markets(ticker,status,result,expiration_time) VALUES(?,?,?,?)",
                 ("KX-READY", "settled", "no", old))
    conn.execute("INSERT INTO bot_upcoming_markets(ticker,status,first_seen_at,last_seen_at,payload_json) VALUES(?,?,?,?,?)",
                 ("KX-READY", "open", old, old, "{}"))
    conn.execute("INSERT INTO bot_upcoming_markets(ticker,status,first_seen_at,last_seen_at,payload_json) VALUES(?,?,?,?,?)",
                 ("KX-OPENPOS", "open", old, old, "{}"))
    conn.commit()

    removed = apply_retention(conn)
    remaining = {row[0] for row in conn.execute("SELECT ticker FROM markets")}
    assert remaining == {"KX-OPENPOS"}
    assert removed["markets:expired_unneeded"] == 1
    assert removed["bot_upcoming_markets:settled_cache"] == 1
    assert conn.execute("SELECT COUNT(*) FROM bot_upcoming_markets WHERE ticker='KX-OPENPOS'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM bot_positions").fetchone()[0] == 1
    conn.close()


def test_market_cache_limit_keeps_15m_and_all_accounting_or_learning_dependencies(tmp_path: Path):
    conn = state.connect(tmp_path / "cache-limit.db")
    now = dt.datetime.now(dt.UTC).isoformat()
    for index in range(12):
        series = "KXBTC15M" if index in {8, 9, 10, 11} else "KXOTHER"
        conn.execute(
            "INSERT INTO markets(ticker,series_ticker,status,fetched_at,volume) VALUES(?,?,?,?,?)",
            (f"KX-CACHE-{index:02d}", series, "open", now, float(index)),
        )
    conn.execute(
        "INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (now, "paper", "test", "KX-CACHE-00", "yes", 1, .4, .01, "keep-history"),
    )
    conn.execute(
        "INSERT INTO bot_positions(ticker,mode,contracts,avg_price,strategy,updated_at) VALUES(?,?,?,?,?,?)",
        ("KX-CACHE-01", "paper", 1, .4, "test", now),
    )
    conn.execute(
        "INSERT INTO bot_market_feature_samples(ticker,observed_at,result,features_json) VALUES(?,?,?,?)",
        ("KX-CACHE-02", now, None, "{}"),
    )
    conn.commit()

    from kalshi_bot.storage import _prune_market_cache

    existing = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    removed = _prune_market_cache(conn, existing, keep=3)
    remaining = {row[0] for row in conn.execute("SELECT ticker FROM markets")}
    assert removed == 6
    assert {"KX-CACHE-00", "KX-CACHE-01", "KX-CACHE-02"}.issubset(remaining)
    # The 15-minute lanes outrank otherwise newer/higher-volume cache rows.
    assert {"KX-CACHE-09", "KX-CACHE-10", "KX-CACHE-11"}.issubset(remaining)
    assert len(remaining) == 6  # three cache rows plus three protected references
    assert MARKET_CACHE_LIMIT == 20_000
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()


def test_market_cache_pruning_uses_batched_eviction_for_legacy_catalog(tmp_path: Path):
    conn = state.connect(tmp_path / "large-cache.db")
    now = dt.datetime.now(dt.UTC).isoformat()
    conn.executemany(
        "INSERT INTO markets(ticker,series_ticker,status,fetched_at,volume) VALUES(?,?,?,?,?)",
        ((f"KX-LEGACY-{index:05d}", "KXOTHER", "open", now, float(index))
         for index in range(2_250)),
    )
    conn.commit()
    from kalshi_bot.storage import _prune_market_cache

    existing = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    removed = _prune_market_cache(conn, existing, keep=1_000)

    assert removed == 1_250
    assert conn.execute("SELECT COUNT(*) FROM markets").fetchone()[0] == 1_000
    assert conn.execute("SELECT COUNT(*) FROM sqlite_temp_master WHERE name LIKE 'market_cache_%'").fetchone()[0] == 0
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()


def test_verified_recovery_archive_rotation_keeps_only_selected_backup(tmp_path: Path):
    from kalshi_bot.storage import _rotate_verified_archives

    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    keep = backup_dir / "kalshi-pre-maintenance-current.sqlite3.gz"
    older = backup_dir / "kalshi-pre-maintenance-older.sqlite3.gz"
    interrupted = backup_dir / "kalshi-daily-maintenance-interrupted.sqlite3.gz.partial"
    for path in (keep, older, interrupted):
        path.write_bytes(b"archive")

    _rotate_verified_archives(backup_dir, keep)

    assert keep.exists()
    assert not older.exists()
    assert not interrupted.exists()


def test_storage_monitor_thresholds_and_disk_full_latch(tmp_path: Path, monkeypatch):
    import kalshi_bot.storage as storage

    usages = {"used_percent": 84.0, "free_bytes": 100, "total_bytes": 1000, "used_bytes": 840}
    monkeypatch.setattr(storage, "volume_usage", lambda _path: dict(usages))
    monitor = storage.StorageMonitor(tmp_path / "db.sqlite")
    assert monitor.observe()["entries_blocked"] is False
    usages.update(used_percent=85.0, used_bytes=850)
    assert monitor.observe()["entries_blocked"] is False
    assert monitor.collection_throttled is True
    monitor.last_usage = dict(usages)
    monitor.last_pressure_maintenance = 0.0
    assert monitor.maintenance_due(now=30 * 60) == (True, False)
    usages.update(used_percent=90.0, used_bytes=900)
    assert monitor.observe()["entries_blocked"] is True
    full = sqlite3.OperationalError("database or disk is full")
    assert monitor.note_write_failure(full) is True
    usages.update(used_percent=84.0, used_bytes=840)
    monitor.note_write_success()
    assert monitor.observe()["entries_blocked"] is False
    assert monitor.write_failed is False


def test_upcoming_watchlist_payload_is_compact_and_unchanged_rows_are_throttled(tmp_path: Path):
    conn = state.connect(tmp_path / "upcoming.db")
    market = {
        "ticker": "KXBTC15M-UPCOMING", "event_ticker": "EV1",
        "series_ticker": "KXBTC15M", "title": "Bitcoin 15m",
        "open_time": "2026-12-07T00:00:00Z", "close_time": "2026-12-07T00:15:00Z",
        "status": "unopened", "category": "Crypto", "huge_unused_blob": "x" * 100_000,
    }
    first = "2026-12-06T00:00:00+00:00"
    assert state.record_upcoming_market(conn, market, first) is True
    before = conn.total_changes
    assert state.record_upcoming_market(conn, market, "2026-12-06T00:05:00+00:00") is False
    assert conn.total_changes == before
    payload = conn.execute("SELECT payload_json FROM bot_upcoming_markets").fetchone()[0]
    assert "huge_unused_blob" not in payload
    assert len(payload) < 500
    assert state.record_upcoming_market(
        conn, {**market, "status": "open"}, "2026-12-06T00:06:00+00:00",
    ) is False
    assert conn.execute("SELECT status FROM bot_upcoming_markets").fetchone()[0] == "open"
    conn.close()


def test_legacy_upcoming_payloads_compact_without_changing_indexed_watchlist(tmp_path: Path):
    conn = state.connect(tmp_path / "legacy-upcoming.db")
    payload = json.dumps({"ticker": "KXOLD", "unneeded": "x" * 5000})
    conn.execute(
        "INSERT INTO bot_upcoming_markets(ticker,event_ticker,series_ticker,title,open_time,close_time,status,first_seen_at,last_seen_at,payload_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)",
        ("KXOLD", "EV", "SER", "title", "2030-01-01", "2030-01-02", "unopened", "2026-01-01", "2026-01-01", payload),
    )
    conn.commit()
    report = compact_upcoming_payloads(conn)
    assert report["rows_compacted"] == 1
    assert report["bytes_saved"] > 4000
    row = conn.execute("SELECT ticker,title,status,payload_json FROM bot_upcoming_markets").fetchone()
    assert tuple(row[:3]) == ("KXOLD", "title", "unopened")
    assert "unneeded" not in row["payload_json"]
    conn.close()


def test_sqlite_connections_bound_lock_wait_and_wal_growth(tmp_path: Path):
    conn = state.connect(tmp_path / "pragmas.db")
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == 16 * 1024 * 1024
    assert conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 1000
    conn.close()


def test_database_inventory_read_failure_is_reported_without_blocking_recovery(tmp_path: Path):
    class BrokenMetadataConnection:
        def execute(self, _sql):
            raise sqlite3.OperationalError("disk I/O error")

    db_path = tmp_path / "unreadable.sqlite"
    db_path.write_bytes(b"preserve me")
    report = database_inventory(BrokenMetadataConnection(), db_path)
    assert report["inventory_error"] == "OperationalError: disk I/O error"
    assert report["database_bytes"] == len(b"preserve me")
    assert db_path.read_bytes() == b"preserve me"


def test_inventory_growth_reports_table_and_file_deltas_without_history_rows():
    previous = {
        "tables": {"markets": {"rows": 100, "allocated_bytes": 4096}},
        "files": [{"path": "/data/kalshi.db", "bytes": 8192}],
    }
    current = {
        "tables": {"markets": {"rows": 120, "allocated_bytes": 8192}},
        "files": [{"path": "/data/kalshi.db", "bytes": 12288}],
    }

    delta = inventory_growth(current, previous)

    assert delta == {
        "tables": [{"name": "markets", "allocated_bytes_delta": 4096, "rows": 120}],
        "files": [{"path": "/data/kalshi.db", "bytes_delta": 4096}],
    }
    assert inventory_growth(current, None) is None


def test_startup_backup_falls_back_to_verified_offline_wal_copy(tmp_path: Path, monkeypatch):
    import kalshi_bot.storage as storage

    db_path = tmp_path / "offline-copy.db"
    conn = state.connect(db_path)
    conn.execute(
        "INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
        (dt.datetime.now(dt.UTC).isoformat(), "paper", "KXTEST", "entry", -2.5),
    )
    conn.commit()
    conn.close()

    real_connect = sqlite3.connect

    class BrokenOnlineBackup:
        def backup(self, _target):
            raise sqlite3.OperationalError("disk I/O error")

        def close(self):
            pass

    def connect(database, *args, **kwargs):
        if isinstance(database, str) and "mode=ro" in database:
            return BrokenOnlineBackup()
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(storage.sqlite3, "connect", connect)
    backup_db, archive, backup_bytes = storage._backup_to_temp(
        db_path, allow_raw_copy_fallback=True
    )
    check = real_connect(backup_db)
    try:
        assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert check.execute("SELECT amount FROM bot_cash_ledger").fetchone()[0] == -2.5
    finally:
        check.close()
    assert archive.exists()
    assert backup_bytes >= db_path.stat().st_size


def test_startup_recovery_backs_up_compacts_and_preserves_ledger(tmp_path: Path):
    db_path = tmp_path / "data" / "kalshi.db"
    db_path.parent.mkdir()
    conn = state.connect(db_path)
    conn.execute("INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
                 (dt.datetime.now(dt.UTC).isoformat(), "paper", "KXTEST", "entry", -4.25))
    conn.execute("INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) VALUES(?,?,?,?,?,?,?,?,?)",
                 (dt.datetime.now(dt.UTC).isoformat(), "paper", "test", "KXTEST", "yes", 5, 0.85, 0.05, "f1"))
    market_payload = {"ticker": "KXTEST", "status": "open", "rules": "market details " * 200}
    conn.execute("INSERT INTO markets(ticker,status,raw) VALUES(?,?,?)",
                 ("KXTEST", "open", json.dumps(market_payload)))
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
        assert check.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
        assert decode_market_payload(check.execute(
            "SELECT raw FROM markets WHERE ticker='KXTEST'").fetchone()[0]) == market_payload
    finally:
        check.close()


def test_startup_health_check_is_read_only_and_reconciles_cash(tmp_path: Path):
    db_path = tmp_path / "health" / "kalshi.db"
    db_path.parent.mkdir()
    conn = state.connect(db_path)
    state.set_status(conn, "paper_cash_baseline", "1000.00000000")
    conn.execute(
        "INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
        (dt.datetime.now(dt.UTC).isoformat(), "paper", "KXHEALTH", "paper_fill", -1.01),
    )
    conn.execute(
        "INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (dt.datetime.now(dt.UTC).isoformat(), "paper", "test", "KXHEALTH", "yes", 1, 1.0, .01, "health-1"),
    )
    conn.commit()
    before_status = conn.execute("SELECT COUNT(*) FROM bot_status").fetchone()[0]
    conn.close()
    before_bytes = db_path.stat().st_size

    report = startup_health_check(db_path)

    assert report["integrity"] == "ok"
    assert report["cash_flow_reconciled"] is True
    assert report["paper_cash"] == 998.99
    assert report["counts"]["bot_fills"] == 1
    assert "markets" in report["database_inventory"]["tables"]
    assert any(row["path"].endswith("kalshi.db") for row in report["files"])
    check = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        assert check.execute("SELECT COUNT(*) FROM bot_status").fetchone()[0] == before_status
        assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        check.close()
    assert db_path.stat().st_size == before_bytes


def test_storage_monitor_schedules_verified_daily_maintenance(tmp_path: Path):
    monitor = StorageMonitor(tmp_path / "not-created.db")
    assert monitor.maintenance_due(now=monitor.last_maintenance + 24 * 3600 - 1) == (False, False)
    assert monitor.maintenance_due(now=monitor.last_maintenance + 24 * 3600) == (False, True)


def test_startup_health_check_refuses_missing_database(tmp_path: Path):
    try:
        startup_health_check(tmp_path / "missing.db")
    except sqlite3.DatabaseError as exc:
        assert "refusing to create an empty database" in str(exc)
    else:
        raise AssertionError("missing database must fail startup closed")


def test_startup_recovers_malformed_interrupted_swap_from_verified_volume_backup(tmp_path: Path):
    data_dir = tmp_path / "swap-recovery"
    backups = data_dir / "backups"
    backups.mkdir(parents=True)
    db_path = data_dir / "kalshi.db"
    source = data_dir / "verified-source.sqlite3"
    conn = state.connect(source)
    conn.execute(
        "INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
        (dt.datetime.now(dt.UTC).isoformat(), "paper", "KXRECOVER", "settlement", 7.25),
    )
    conn.execute(
        "INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) VALUES(?,?,?,?,?,?,?,?,?)",
        (dt.datetime.now(dt.UTC).isoformat(), "paper", "test", "KXRECOVER", "yes", 1, .4, .01, "restore-fill"),
    )
    conn.execute(
        "INSERT INTO bot_settlements(ts,mode,strategy,ticker,contracts,result,payout,cost_basis,realized_pnl) VALUES(?,?,?,?,?,?,?,?,?)",
        (dt.datetime.now(dt.UTC).isoformat(), "paper", "test", "KXRECOVER", 1, "yes", 1, .4, .6),
    )
    conn.commit()
    conn.close()
    archive = backups / "kalshi-pre-maintenance-known-good.sqlite3.gz"
    with source.open("rb") as reader, gzip.open(archive, "wb", compresslevel=3) as writer:
        writer.write(reader.read())
    source.unlink()
    db_path.with_name(db_path.name + ".recovered.tmp").write_bytes(b"truncated interrupted swap")

    report = startup_recovery(db_path)
    assert report["status"] == "recovered"
    check = sqlite3.connect(db_path)
    try:
        assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert check.execute("SELECT amount FROM bot_cash_ledger WHERE ticker='KXRECOVER'").fetchone()[0] == 7.25
        assert check.execute("SELECT COUNT(*) FROM bot_fills WHERE order_id='restore-fill'").fetchone()[0] == 1
        assert check.execute("SELECT COUNT(*) FROM bot_settlements WHERE ticker='KXRECOVER'").fetchone()[0] == 1
    finally:
        check.close()


def test_daily_maintenance_verifies_backup_before_pruning_and_keeps_accounting(tmp_path: Path):
    db_path = tmp_path / "daily" / "kalshi.db"
    db_path.parent.mkdir()
    conn = state.connect(db_path)
    from kalshi_bot.data.store import SCHEMA
    conn.executescript(SCHEMA)
    old = dt.datetime.now(dt.UTC) - dt.timedelta(days=4)
    conn.execute("INSERT INTO candles VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                 ("KXRAW", 1, int(old.timestamp()), .3, .4, .2, .35, .32, .3, .4, 5, 10))
    conn.execute("INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
                 (old.isoformat(), "paper", "KXHISTORY", "settlement", 12.5))
    conn.commit()
    conn.close()

    report = daily_maintenance(db_path)
    assert report["status"] == "maintained"
    assert report["removed"]["candles:age"] == 1
    assert Path(report["backup_location"]).exists()
    check = sqlite3.connect(db_path)
    try:
        assert check.execute("SELECT amount FROM bot_cash_ledger").fetchone()[0] == 12.5
        assert check.execute("SELECT COUNT(*) FROM candles").fetchone()[0] == 0
        assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        check.close()


def test_competition_decision_audit_fields_are_added_without_losing_existing_rows(tmp_path: Path):
    conn = state.connect(tmp_path / "decision-audit.db")
    columns = {row[1] for row in conn.execute("PRAGMA table_info(bot_competition_decisions)")}
    assert {
        "predicted_side_probability", "executable_entry_price",
        "expected_profit_per_contract", "fee_per_contract",
        "slippage_buffer_per_contract", "decision_contracts", "quote_width",
    } <= columns
    conn.execute(
        "INSERT INTO bot_competition_decisions"
        "(engine,ticker,time_bucket,side,strategy,allowed,reason,created_at,"
        "predicted_side_probability,executable_entry_price,expected_profit_per_contract,"
        "fee_per_contract,slippage_buffer_per_contract,decision_contracts,quote_width) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("original_champion","TEST-AUDIT",1,"yes","test",0,"fees", "2026-12-13T00:00:00Z",
         0.65,0.60,0.04,0.01,0.01,1,0.02),
    )
    row=conn.execute(
        "SELECT predicted_side_probability,executable_entry_price,expected_profit_per_contract "
        "FROM bot_competition_decisions WHERE ticker='TEST-AUDIT'"
    ).fetchone()
    assert tuple(row) == (0.65,0.60,0.04)
    conn.close()
