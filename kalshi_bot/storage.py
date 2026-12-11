"""Disk-aware SQLite diagnostics, retention, and safe paper-entry gating.

Cash, fills, settlements, position history, outcomes, and shadow learning rows
are intentionally outside the retention policy.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

from kalshi_bot.data.store import (
    decode_market_payload,
    encode_market_payload,
    is_compressed_market_payload,
)

log = logging.getLogger("kalshi_bot.storage")

CRITICAL_TABLES = {
    "bot_fills", "bot_positions", "bot_settlements", "bot_cash_ledger",
    "bot_trade_outcomes", "bot_shadow_trades", "bot_equity",
}

# Market discovery is refreshed continuously from the venue. Persisting every
# catalog page adds no durable trading value once the small set of active and
# historically referenced tickers is retained.
MARKET_CACHE_LIMIT = 20_000
MIN_STARTUP_FREE_BYTES = 512 * 1024 * 1024


def _iso_days_ago(days: int) -> str:
    return (dt.datetime.now(dt.UTC) - dt.timedelta(days=days)).isoformat()


def volume_usage(path: Path) -> dict:
    """Return filesystem usage for the volume containing path."""
    usage = shutil.disk_usage(path if path.exists() else path.parent)
    return {
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "used_percent": round(usage.used * 100.0 / max(1, usage.total), 2),
    }


def file_inventory(db_path: Path, limit: int = 20) -> list[dict]:
    """Largest files under the mounted data directory, including SQLite WAL."""
    root = db_path.parent
    rows = []
    if root.exists():
        for path in root.rglob("*"):
            try:
                if path.is_file():
                    rows.append({"path": str(path), "bytes": path.stat().st_size})
            except OSError:
                continue
    return sorted(rows, key=lambda row: row["bytes"], reverse=True)[:limit]


def database_inventory(conn: sqlite3.Connection, db_path: Path) -> dict:
    """Report page-level table sizes and row counts without mutating data."""
    tables = {}
    try:
        names = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )]
    except sqlite3.Error as exc:
        # A full or unhealthy volume can make a metadata read fail. Diagnostics
        # must not be the gate that prevents startup recovery from backing up
        # and rebuilding a readable SQLite copy.
        return {
            "database_bytes": db_path.stat().st_size if db_path.exists() else 0,
            "wal_bytes": Path(str(db_path) + "-wal").stat().st_size if Path(str(db_path) + "-wal").exists() else 0,
            "shm_bytes": Path(str(db_path) + "-shm").stat().st_size if Path(str(db_path) + "-shm").exists() else 0,
            "page_count": None, "page_size": None, "freelist_pages": None,
            "freelist_bytes": None, "tables": {},
            "inventory_error": f"{type(exc).__name__}: {str(exc)[:180]}",
        }
    page_sizes = {}
    try:
        for row in conn.execute(
            "SELECT name, SUM(pgsize) FROM dbstat GROUP BY name ORDER BY SUM(pgsize) DESC"
        ):
            page_sizes[str(row[0])] = int(row[1] or 0)
    except sqlite3.OperationalError:
        pass
    for name in names:
        safe_name = '"' + name.replace('"', '""') + '"'
        try:
            count = int(conn.execute(f"SELECT COUNT(*) FROM {safe_name}").fetchone()[0])
        except sqlite3.Error:
            count = -1
        tables[name] = {"rows": count, "allocated_bytes": page_sizes.get(name, 0)}
    page_count = int(conn.execute("PRAGMA page_count").fetchone()[0])
    page_size = int(conn.execute("PRAGMA page_size").fetchone()[0])
    free_pages = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
    wal_path = Path(str(db_path) + "-wal")
    shm_path = Path(str(db_path) + "-shm")
    return {
        "database_bytes": db_path.stat().st_size if db_path.exists() else 0,
        "wal_bytes": wal_path.stat().st_size if wal_path.exists() else 0,
        "shm_bytes": shm_path.stat().st_size if shm_path.exists() else 0,
        "page_count": page_count,
        "page_size": page_size,
        "freelist_pages": free_pages,
        "freelist_bytes": free_pages * page_size,
        "tables": tables,
    }


def inventory_growth(current: dict, previous: dict | None) -> dict | None:
    """Compare one read-only table/file inventory with its prior snapshot."""
    if not isinstance(previous, dict):
        return None
    prior_tables = previous.get("tables") or {}
    table_deltas = []
    for name, row in (current.get("tables") or {}).items():
        prior = prior_tables.get(name) or {}
        delta = int(row.get("allocated_bytes") or 0) - int(prior.get("allocated_bytes") or 0)
        if delta:
            table_deltas.append({"name": name, "allocated_bytes_delta": delta,
                                 "rows": row.get("rows")})
    prior_files = {row.get("path"): int(row.get("bytes") or 0)
                   for row in previous.get("files") or [] if row.get("path")}
    file_deltas = []
    for row in current.get("files") or []:
        path = row.get("path")
        if not path:
            continue
        delta = int(row.get("bytes") or 0) - prior_files.get(path, 0)
        if delta:
            file_deltas.append({"path": path, "bytes_delta": delta})
    table_deltas.sort(key=lambda item: abs(item["allocated_bytes_delta"]), reverse=True)
    file_deltas.sort(key=lambda item: abs(item["bytes_delta"]), reverse=True)
    return {"tables": table_deltas[:10], "files": file_deltas[:10]}


def _accounting_fingerprint(conn: sqlite3.Connection) -> dict:
    """Values that must survive cache maintenance and database compaction."""
    tables = (
        "bot_positions", "bot_fills", "bot_settlements", "bot_cash_ledger",
        "bot_trade_outcomes", "bot_shadow_trades", "bot_equity",
        "bot_market_feature_samples", "bot_external_signal_validation",
        "bot_status", "bot_profit_peaks", "bot_resting_orders",
    )
    result = {}
    for table in tables:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if exists:
            digest = hashlib.sha256()
            count = 0
            for row in conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid'):
                digest.update(json.dumps(tuple(row), sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=False, default=str).encode("utf-8"))
                digest.update(b"\n")
                count += 1
            result[table] = (count, digest.hexdigest())
    return result


def _delete_rows(conn: sqlite3.Connection, sql: str, args: tuple = ()) -> int:
    cur = conn.execute(sql, args)
    return max(0, int(cur.rowcount or 0))


def _prune_market_cache(conn: sqlite3.Connection, existing: set[str], *, keep: int = MARKET_CACHE_LIMIT) -> int:
    """Bound disposable market metadata while protecting paper and learning dependencies."""
    if "markets" not in existing:
        return 0
    protected_queries = {
        "bot_positions": "SELECT ticker FROM bot_positions WHERE mode='paper' AND contracts!=0",
        "bot_resting_orders": "SELECT ticker FROM bot_resting_orders",
        # These tables are durable histories; retaining their small set of
        # market descriptions supports category and trade-analysis reports.
        "bot_fills": "SELECT ticker FROM bot_fills",
        "bot_settlements": "SELECT ticker FROM bot_settlements",
        "bot_trade_outcomes": "SELECT ticker FROM bot_trade_outcomes",
        "bot_shadow_trades": "SELECT ticker FROM bot_shadow_trades",
        "bot_signals": "SELECT ticker FROM bot_signals",
        "bot_market_feature_samples": "SELECT ticker FROM bot_market_feature_samples",
        "bot_external_signal_validation": "SELECT ticker FROM bot_external_signal_validation",
    }
    protected: set[str] = set()
    for table, query in protected_queries.items():
        if table in existing:
            protected.update(str(row[0]) for row in conn.execute(query).fetchall() if row[0])
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS market_cache_protected (ticker TEXT PRIMARY KEY)")
    conn.execute("DELETE FROM market_cache_protected")
    conn.executemany("INSERT OR IGNORE INTO market_cache_protected(ticker) VALUES(?)",
                     ((ticker,) for ticker in protected))
    # Compute the ranked keep-set and eviction list once. Re-running a full
    # ORDER BY over a legacy 800k+ row cache for every 500 deletes can make
    # startup appear hung due to excessive repeated full-table work.
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS market_cache_keep (ticker TEXT PRIMARY KEY)")
    conn.execute("DELETE FROM market_cache_keep")
    conn.execute(
        "INSERT OR IGNORE INTO market_cache_keep(ticker) "
        "SELECT ticker FROM markets ORDER BY "
        "CASE WHEN upper(COALESCE(series_ticker,'')) LIKE '%15M' THEN 0 ELSE 1 END, "
        "COALESCE(fetched_at,'') DESC, COALESCE(volume,0) DESC, ticker LIMIT ?",
        (max(1, int(keep)),),
    )
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS market_cache_evict (ticker TEXT PRIMARY KEY)")
    conn.execute("DELETE FROM market_cache_evict")
    conn.execute(
        "INSERT OR IGNORE INTO market_cache_evict(ticker) "
        "SELECT ticker FROM markets WHERE ticker NOT IN (SELECT ticker FROM market_cache_keep) "
        "AND ticker NOT IN (SELECT ticker FROM market_cache_protected)"
    )
    # Prune in bounded transactions so even a legacy cache with hundreds of
    # thousands of rows cannot create a second volume-sized WAL file.
    removed = 0
    while True:
        rows = conn.execute("SELECT ticker FROM market_cache_evict LIMIT 500").fetchall()
        if not rows:
            break
        tickers = [str(row[0]) for row in rows]
        placeholders = ",".join("?" for _ in tickers)
        removed += _delete_rows(conn, f"DELETE FROM markets WHERE ticker IN ({placeholders})", tuple(tickers))
        conn.executemany("DELETE FROM market_cache_evict WHERE ticker=?", ((ticker,) for ticker in tickers))
        conn.commit()
    conn.execute("DROP TABLE market_cache_evict")
    conn.execute("DROP TABLE market_cache_keep")
    conn.execute("DROP TABLE market_cache_protected")
    return removed


def compact_upcoming_payloads(conn: sqlite3.Connection, *, batch_size: int = 1000) -> dict:
    """Shrink legacy watchlist JSON to the columns the watchlist actually uses."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bot_upcoming_markets'"
    ).fetchone()
    if not exists:
        return {"rows_compacted": 0, "bytes_before": 0, "bytes_after": 0, "bytes_saved": 0}
    compacted = before = after = 0
    last_ticker = ""
    while True:
        rows = conn.execute(
            "SELECT ticker,event_ticker,series_ticker,title,open_time,close_time,status,payload_json "
            "FROM bot_upcoming_markets WHERE ticker>? AND length(COALESCE(payload_json,''))>512 "
            "ORDER BY ticker LIMIT ?", (last_ticker, max(1, int(batch_size))),
        ).fetchall()
        if not rows:
            break
        for row in rows:
            last_ticker = str(row["ticker"])
            compact = json.dumps({key: row[key] for key in (
                "ticker", "event_ticker", "series_ticker", "title", "open_time", "close_time", "status",
            ) if row[key] is not None}, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            old = str(row["payload_json"] or "")
            before += len(old.encode("utf-8"))
            after += len(compact.encode("utf-8"))
            conn.execute("UPDATE bot_upcoming_markets SET payload_json=? WHERE ticker=?", (compact, last_ticker))
            compacted += 1
        conn.commit()
    return {"rows_compacted": compacted, "bytes_before": before, "bytes_after": after,
            "bytes_saved": max(0, before - after)}


def compress_market_cache(conn: sqlite3.Connection, *, batch_size: int = 1000) -> dict:
    """Compress all legacy markets.raw payloads without dropping any fields.

    This runs only on the verified offline startup-recovery copy, before
    VACUUM. Bounded batches keep memory low if the market catalog is large.
    """
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='markets'").fetchone():
        return {"rows_compressed": 0, "raw_bytes_before": 0, "raw_bytes_after": 0, "raw_bytes_saved": 0}
    last_rowid = 0
    rows = before_bytes = after_bytes = 0
    while True:
        batch = conn.execute(
            "SELECT rowid,raw FROM markets WHERE raw IS NOT NULL AND rowid>? ORDER BY rowid LIMIT ?",
            (last_rowid, max(1, int(batch_size))),
        ).fetchall()
        if not batch:
            break
        for row in batch:
            last_rowid = int(row["rowid"])
            raw = row["raw"]
            if is_compressed_market_payload(raw):
                continue
            encoded = encode_market_payload(decode_market_payload(raw))
            old_size = len(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else len(str(raw).encode("utf-8"))
            before_bytes += old_size
            after_bytes += len(encoded)
            conn.execute("UPDATE markets SET raw=? WHERE rowid=?", (encoded, last_rowid))
            rows += 1
        conn.commit()
    return {
        "rows_compressed": rows,
        "raw_bytes_before": before_bytes,
        "raw_bytes_after": after_bytes,
        "raw_bytes_saved": max(0, before_bytes - after_bytes),
    }


def apply_retention(conn: sqlite3.Connection) -> dict:
    """Summarize then prune raw/cache data; preserve durable trade/account rows."""
    removed = {}
    existing = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}

    def run(key: str, sql: str, args: tuple = ()) -> None:
        if key.split(":", 1)[0] in existing:
            removed[key] = _delete_rows(conn, sql, args)
            conn.commit()

    # Keep one compact daily market bar/trade summary before raw price data ages
    # out. The summary is keyed by market/day and is safe to upsert repeatedly.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bot_market_daily_summary (
            ticker TEXT NOT NULL,
            day_utc TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'unknown',
            open REAL, high REAL, low REAL, close REAL,
            candle_volume REAL NOT NULL DEFAULT 0,
            candle_count INTEGER NOT NULL DEFAULT 0,
            trade_count INTEGER NOT NULL DEFAULT 0,
            trade_volume REAL NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            PRIMARY KEY(ticker, day_utc)
        )
    """)
    existing.add("bot_market_daily_summary")
    candle_exists = "candles" in existing
    trades_exists = "trades" in existing
    if candle_exists:
        conn.execute("""
            WITH ranked AS (
                SELECT market_ticker, date(end_ts,'unixepoch') AS day_utc,
                       end_ts, open, high, low, close, COALESCE(volume,0) AS volume,
                       ROW_NUMBER() OVER (
                           PARTITION BY market_ticker,date(end_ts,'unixepoch') ORDER BY end_ts
                       ) AS first_row,
                       ROW_NUMBER() OVER (
                           PARTITION BY market_ticker,date(end_ts,'unixepoch') ORDER BY end_ts DESC
                       ) AS last_row
                FROM candles WHERE end_ts < ?
            ), agg AS (
                SELECT market_ticker,day_utc,
                    MAX(CASE WHEN first_row=1 THEN open END) AS open,
                    MAX(high) AS high, MIN(low) AS low,
                    MAX(CASE WHEN last_row=1 THEN close END) AS close,
                    SUM(volume) AS candle_volume,COUNT(*) AS candle_count
                FROM ranked GROUP BY market_ticker,day_utc
            )
            INSERT INTO bot_market_daily_summary(
                ticker,day_utc,category,open,high,low,close,candle_volume,candle_count,updated_at
            )
            SELECT agg.market_ticker,agg.day_utc,COALESCE(markets.series_ticker,'unknown'),
                   agg.open,agg.high,agg.low,agg.close,agg.candle_volume,agg.candle_count,?
            FROM agg LEFT JOIN markets ON markets.ticker=agg.market_ticker
            WHERE 1
            ON CONFLICT(ticker,day_utc) DO UPDATE SET
                category=excluded.category,open=COALESCE(bot_market_daily_summary.open,excluded.open),
                high=CASE WHEN bot_market_daily_summary.high IS NULL THEN excluded.high
                          ELSE MAX(bot_market_daily_summary.high,excluded.high) END,
                low=CASE WHEN bot_market_daily_summary.low IS NULL THEN excluded.low
                         ELSE MIN(bot_market_daily_summary.low,excluded.low) END,
                close=excluded.close,
                candle_volume=MAX(bot_market_daily_summary.candle_volume,excluded.candle_volume),
                candle_count=MAX(bot_market_daily_summary.candle_count,excluded.candle_count),
                updated_at=excluded.updated_at
        """, (int(time.time()) - 24 * 3600,
              dt.datetime.now(dt.UTC).isoformat()))
        conn.commit()
    if trades_exists:
        conn.execute("""
            INSERT INTO bot_market_daily_summary(
                ticker,day_utc,category,trade_count,trade_volume,updated_at
            )
            SELECT t.market_ticker,date(t.created_time),COALESCE(m.series_ticker,'unknown'),
                   COUNT(*),SUM(COALESCE(t.count,0)),?
            FROM trades t LEFT JOIN markets m ON m.ticker=t.market_ticker
            WHERE t.created_time < ?
            GROUP BY t.market_ticker,date(t.created_time)
            ON CONFLICT(ticker,day_utc) DO UPDATE SET
                trade_count=MAX(bot_market_daily_summary.trade_count,excluded.trade_count),
                trade_volume=MAX(bot_market_daily_summary.trade_volume,excluded.trade_volume),
                category=excluded.category,updated_at=excluded.updated_at
        """, (dt.datetime.now(dt.UTC).isoformat(), _iso_days_ago(1)))
        conn.commit()

    # High-volume raw order book messages have no dependency from paper fills.
    run("orderbook_log:retention", "DELETE FROM orderbook_log WHERE recv_ts_ms < ?",
        (int((time.time() - 12 * 3600) * 1000),))
    run("trades:retention", "DELETE FROM trades WHERE created_time < ?", (_iso_days_ago(1),))
    run("candles:age", "DELETE FROM candles WHERE end_ts < ?", (int(time.time()) - 24 * 3600,))
    run("bot_external_candles:age", "DELETE FROM bot_external_candles WHERE candle_ts < ?",
        (int(time.time()) - 24 * 3600,))
    run("bot_live_candles:age", "DELETE FROM bot_live_candles WHERE end_ts < ?",
        (int(time.time()) - 4 * 3600,))
    run("bot_sports_availability_snapshots:age",
        "DELETE FROM bot_sports_availability_snapshots WHERE observed_at < ?", (_iso_days_ago(7),))
    run("bot_sports_reference_snapshots:age",
        "DELETE FROM bot_sports_reference_snapshots WHERE observed_at < ?", (_iso_days_ago(7),))
    run("bot_external_markets:age", "DELETE FROM bot_external_markets WHERE observed_at < ?", (_iso_days_ago(7),))
    run("bot_kalshi_combo_markets:age", "DELETE FROM bot_kalshi_combo_markets WHERE updated_at < ?", (_iso_days_ago(7),))
    if "bot_upcoming_markets" in existing:
        # Expired watchlist entries no longer need to survive merely because
        # the venue left their status as unopened. Keep any row depended on by
        # an open position/order, pending shadow label, or unresolved feature.
        upcoming_dependencies = [
            "NOT EXISTS (SELECT 1 FROM bot_positions p WHERE p.ticker=u.ticker AND p.mode='paper' AND p.contracts!=0)",
        ]
        if "bot_resting_orders" in existing:
            upcoming_dependencies.append("NOT EXISTS (SELECT 1 FROM bot_resting_orders o WHERE o.ticker=u.ticker)")
        if "bot_shadow_trades" in existing:
            upcoming_dependencies.append("NOT EXISTS (SELECT 1 FROM bot_shadow_trades s WHERE s.ticker=u.ticker AND s.status='pending')")
        if "bot_market_feature_samples" in existing:
            upcoming_dependencies.append("NOT EXISTS (SELECT 1 FROM bot_market_feature_samples f WHERE f.ticker=u.ticker AND f.result IS NULL)")
        removed["bot_upcoming_markets:age"] = _delete_rows(conn, """
            DELETE FROM bot_upcoming_markets AS u WHERE (
                u.last_seen_at < ? AND u.status NOT IN ('open','active','unopened','initialized','pending')
                OR COALESCE(NULLIF(u.close_time,''),NULLIF(u.open_time,'')) < ?
            ) AND """ + " AND ".join(upcoming_dependencies),
            (_iso_days_ago(7), _iso_days_ago(1)))
        conn.commit()
    if "bot_upcoming_markets" in existing and "markets" in existing:
        dependency_checks = [
            "NOT EXISTS (SELECT 1 FROM bot_positions p WHERE p.ticker=u.ticker AND p.mode='paper' AND p.contracts!=0)",
        ]
        if "bot_resting_orders" in existing:
            dependency_checks.append("NOT EXISTS (SELECT 1 FROM bot_resting_orders o WHERE o.ticker=u.ticker)")
        if "bot_shadow_trades" in existing:
            dependency_checks.append("NOT EXISTS (SELECT 1 FROM bot_shadow_trades s WHERE s.ticker=u.ticker AND s.status='pending')")
        removed["bot_upcoming_markets:settled_cache"] = _delete_rows(conn, """
            DELETE FROM bot_upcoming_markets AS u
            WHERE EXISTS (
                SELECT 1 FROM markets m WHERE m.ticker=u.ticker
                    AND lower(COALESCE(m.status,'')) IN ('closed','settled','finalized','determined','resolved')
                    AND lower(COALESCE(m.result,'')) IN ('yes','no','void')
                    AND COALESCE(m.expiration_time,m.close_time,m.fetched_at) < ?
            ) AND """ + " AND ".join(dependency_checks), (_iso_days_ago(1),))
        conn.commit()
    # De-duplicate replayed orderbook updates by venue sequence number. Keep
    # all distinct deltas; only byte-identical duplicate observations collapse.
    if "orderbook_log" in existing:
        removed["orderbook_log:duplicates"] = _delete_rows(conn, """
            DELETE FROM orderbook_log WHERE id IN (
                SELECT id FROM (
                    SELECT id,ROW_NUMBER() OVER (
                        PARTITION BY ticker,channel,seq ORDER BY recv_ts_ms DESC,id DESC
                    ) AS n FROM orderbook_log WHERE seq IS NOT NULL
                ) WHERE n>1
            )
        """)
        conn.commit()
        removed["orderbook_log:identical_second_duplicates"] = _delete_rows(conn, """
            DELETE FROM orderbook_log WHERE id IN (
                SELECT id FROM (
                    SELECT id,ROW_NUMBER() OVER (
                        PARTITION BY ticker,channel,CAST(recv_ts_ms/1000 AS INTEGER),payload
                        ORDER BY recv_ts_ms DESC,id DESC
                    ) AS n FROM orderbook_log WHERE seq IS NULL
                ) WHERE n>1
            )
        """)
        conn.commit()
    # Keep current market catalog and all tickers referenced by positions or durable history.
    if "markets" in existing:
        # Only evict terminal cache rows with a confirmed outcome, after 24h,
        # and only when no live paper position/order or unresolved shadow label
        # still needs the market. Durable fills, settlements, outcomes, and
        # daily summaries intentionally remain.
        clauses = [
            "lower(COALESCE(m.status,'')) IN ('closed','settled','finalized','determined','resolved')",
            "lower(COALESCE(m.result,'')) IN ('yes','no','void')",
            "COALESCE(NULLIF(m.expiration_time,''),NULLIF(m.close_time,''),NULLIF(m.fetched_at,'')) < ?",
            "NOT EXISTS (SELECT 1 FROM bot_positions p WHERE p.ticker=m.ticker AND p.mode='paper' AND p.contracts!=0)",
        ]
        args = [_iso_days_ago(1)]
        if "bot_resting_orders" in existing:
            clauses.append("NOT EXISTS (SELECT 1 FROM bot_resting_orders o WHERE o.ticker=m.ticker)")
        if "bot_shadow_trades" in existing:
            clauses.append("NOT EXISTS (SELECT 1 FROM bot_shadow_trades s WHERE s.ticker=m.ticker AND s.status='pending')")
        if "bot_market_feature_samples" in existing:
            clauses.append("NOT EXISTS (SELECT 1 FROM bot_market_feature_samples f WHERE f.ticker=m.ticker AND f.result IS NULL)")
        removed["markets:stale_unreferenced"] = _delete_rows(
            conn, "DELETE FROM markets AS m WHERE " + " AND ".join(clauses), tuple(args))
        conn.commit()
        # Some terminal/expired catalog rows never receive a final result.
        # Retain them for seven days, then discard the cache only when no
        # accounting, pending-learning, or execution state still depends on it.
        old_unneeded = [
            "COALESCE(m.expiration_time,m.close_time,m.fetched_at) < ?",
            "NOT EXISTS (SELECT 1 FROM bot_positions p WHERE p.ticker=m.ticker AND p.mode='paper' AND p.contracts!=0)",
        ]
        if "bot_resting_orders" in existing:
            old_unneeded.append("NOT EXISTS (SELECT 1 FROM bot_resting_orders o WHERE o.ticker=m.ticker)")
        if "bot_shadow_trades" in existing:
            old_unneeded.append("NOT EXISTS (SELECT 1 FROM bot_shadow_trades s WHERE s.ticker=m.ticker AND s.status='pending')")
        if "bot_market_feature_samples" in existing:
            old_unneeded.append("NOT EXISTS (SELECT 1 FROM bot_market_feature_samples f WHERE f.ticker=m.ticker AND f.result IS NULL)")
        removed["markets:expired_unneeded"] = _delete_rows(
            conn, "DELETE FROM markets AS m WHERE " + " AND ".join(old_unneeded),
            (_iso_days_ago(7),))
        conn.commit()
        removed["markets:cache_limit"] = _prune_market_cache(conn, existing)

    # Collapse duplicate sports snapshots within a 15-minute interval, keeping
    # the newest observation for each ticker/source or provider/sport/event.
    if "bot_sports_reference_snapshots" in existing:
        removed["bot_sports_reference_snapshots:duplicates"] = _delete_rows(conn, """
            DELETE FROM bot_sports_reference_snapshots
            WHERE id IN (
                SELECT id FROM (
                    SELECT id, ROW_NUMBER() OVER (
                        PARTITION BY ticker,source,CAST(strftime('%s',observed_at)/900 AS INTEGER)
                        ORDER BY observed_at DESC,id DESC
                    ) AS n FROM bot_sports_reference_snapshots
                ) WHERE n > 1
            )
        """)
        conn.commit()
    if "bot_sports_availability_snapshots" in existing:
        removed["bot_sports_availability_snapshots:duplicates"] = _delete_rows(conn, """
            DELETE FROM bot_sports_availability_snapshots
            WHERE id IN (
                SELECT id FROM (
                    SELECT id, ROW_NUMBER() OVER (
                        PARTITION BY provider,sport,COALESCE(event_id,''),
                            CAST(strftime('%s',observed_at)/3600 AS INTEGER)
                        ORDER BY observed_at DESC,id DESC
                    ) AS n FROM bot_sports_availability_snapshots
                ) WHERE n > 1
            )
        """)
        conn.commit()
    # Old, unacted signals are redundant with the persistent shadow evaluation.
    run("bot_signals:old_unacted", "DELETE FROM bot_signals WHERE acted=0 AND ts < ?", (_iso_days_ago(7),))

    # A full checkpoint releases WAL pages before opening the long-running engine connection.
    try:
        checkpoint = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        removed["wal_checkpoint_busy"] = int(checkpoint[0]) if checkpoint else 0
    except sqlite3.Error as exc:
        removed["wal_checkpoint_error"] = type(exc).__name__
    return removed


def _backup_to_temp(
    db_path: Path, *, label: str = "pre-maintenance", allow_raw_copy_fallback: bool = False
) -> tuple[Path, Path, int]:
    """Create and integrity-check a compressed pre-maintenance SQLite backup."""
    db_bytes = db_path.stat().st_size
    wal_path = Path(str(db_path) + "-wal")
    shm_path = Path(str(db_path) + "-shm")
    source_bytes = db_bytes + (wal_path.stat().st_size if wal_path.exists() else 0)
    temp_root = Path(tempfile.gettempdir())
    free_bytes = shutil.disk_usage(temp_root).free
    required_temp_bytes = max(64 * 1024 * 1024, int(db_bytes * 2.5))
    if free_bytes < required_temp_bytes:
        raise OSError(
            f"insufficient temporary space for offline database maintenance "
            f"({free_bytes} free, {required_temp_bytes} required for a {db_bytes}-byte database)"
        )
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S") + f"-{time.time_ns() % 1_000_000_000:09d}"
    raw = temp_root / f"kalshi-{label}-{stamp}.sqlite3"
    archive = temp_root / f"kalshi-{label}-{stamp}.sqlite3.gz"
    try:
        source = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
        target = sqlite3.connect(raw, timeout=30)
        try:
            source.backup(target)
            integrity = target.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise sqlite3.DatabaseError(f"pre-maintenance backup integrity check failed: {integrity}")
        finally:
            target.close()
            source.close()
    except (sqlite3.Error, OSError):
        raw.unlink(missing_ok=True)
        if not allow_raw_copy_fallback:
            raise
        # Startup recovery runs before engine workers and with the old deployment
        # stopped. If SQLite's online backup fails against a full volume, first
        # take a byte-for-byte snapshot of the DB and WAL, then validate/recover
        # only that copy on the container's temporary filesystem. Never use
        # this snapshot method while daily-maintenance writers may be active.
        free_bytes = shutil.disk_usage(temp_root).free
        if free_bytes < source_bytes + max(64 * 1024 * 1024, int(db_bytes * 0.2)):
            raise OSError(
                f"insufficient temporary space for offline database snapshot "
                f"({free_bytes} free, {source_bytes} database plus WAL)"
            )
        try:
            shutil.copy2(db_path, raw)
            if wal_path.exists():
                shutil.copy2(wal_path, Path(str(raw) + "-wal"))
            if shm_path.exists():
                shutil.copy2(shm_path, Path(str(raw) + "-shm"))
            snapshot = sqlite3.connect(raw, timeout=30)
            try:
                integrity = snapshot.execute("PRAGMA integrity_check").fetchone()[0]
                if integrity != "ok":
                    raise sqlite3.DatabaseError(f"offline database snapshot integrity check failed: {integrity}")
                snapshot.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                snapshot.execute("PRAGMA journal_mode=DELETE")
                final_integrity = snapshot.execute("PRAGMA integrity_check").fetchone()[0]
                if final_integrity != "ok":
                    raise sqlite3.DatabaseError(
                        f"offline database snapshot failed post-recovery integrity check: {final_integrity}"
                    )
            finally:
                snapshot.close()
        except Exception:
            raw.unlink(missing_ok=True)
            Path(str(raw) + "-wal").unlink(missing_ok=True)
            Path(str(raw) + "-shm").unlink(missing_ok=True)
            raise
    try:
        with raw.open("rb") as reader, gzip.open(archive, "wb", compresslevel=3) as writer:
            shutil.copyfileobj(reader, writer, length=4 * 1024 * 1024)
        # The SQLite backup was integrity-checked before compression; reading
        # the complete gzip stream verifies its CRC without allocating another
        # uncompressed database copy.
        with gzip.open(archive, "rb") as reader:
            while reader.read(4 * 1024 * 1024):
                pass
    except Exception:
        raw.unlink(missing_ok=True)
        archive.unlink(missing_ok=True)
        raise
    return raw, archive, db_bytes


def _persist_verified_archive(archive: Path, backup_dir: Path) -> Path:
    """Copy a gzip backup atomically and verify the full compressed stream."""
    backup_dir.mkdir(exist_ok=True)
    persistent = backup_dir / archive.name
    staged = backup_dir / (archive.name + ".partial")
    try:
        shutil.copy2(archive, staged)
        with gzip.open(staged, "rb") as reader:
            while reader.read(4 * 1024 * 1024):
                pass
        os.replace(staged, persistent)
    except Exception:
        staged.unlink(missing_ok=True)
        raise
    return persistent


def _rotate_verified_archives(backup_dir: Path, keep: Path) -> None:
    """Keep one durable verified database snapshot after its replacement verifies."""
    for pattern in ("kalshi-pre-maintenance-*.sqlite3.gz",
                    "kalshi-daily-maintenance-*.sqlite3.gz",
                    "kalshi-pre-maintenance-*.sqlite3.gz.partial",
                    "kalshi-daily-maintenance-*.sqlite3.gz.partial"):
        for previous in backup_dir.glob(pattern):
            if previous != keep:
                previous.unlink(missing_ok=True)


def _restore_from_verified_volume_archive(db_path: Path, recovered_pending: Path) -> dict | None:
    """Restore an interrupted swap from a complete, integrity-checked volume archive.

    A process can be stopped after the original database has been removed for
    an ENOSPC swap but before the verified replacement finishes copying. Never
    accept the partial swap file in that case; validate a durable gzip backup
    first, then replace only the corrupt temporary candidate.
    """
    backup_dir = db_path.parent / "backups"
    candidates = sorted(
        [*backup_dir.glob("kalshi-pre-maintenance-*.sqlite3.gz"),
         *backup_dir.glob("kalshi-daily-maintenance-*.sqlite3.gz"),
         *backup_dir.glob("kalshi-pre-maintenance-*.sqlite3.gz.partial"),
         *backup_dir.glob("kalshi-daily-maintenance-*.sqlite3.gz.partial")],
        key=lambda path: path.stat().st_mtime if path.exists() else 0,
        reverse=True,
    )
    for archive in candidates:
        restored = Path(tempfile.gettempdir()) / f"kalshi-restore-{time.time_ns()}.sqlite3"
        try:
            with gzip.open(archive, "rb") as src, restored.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            check = sqlite3.connect(restored, timeout=30)
            try:
                integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
                if integrity != "ok":
                    raise sqlite3.DatabaseError(f"volume recovery archive integrity check failed: {integrity}")
                tables = {row[0] for row in check.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )}
                if not {"bot_cash_ledger", "bot_fills", "bot_settlements"}.issubset(tables):
                    raise sqlite3.DatabaseError("recovery archive is missing critical paper-accounting tables")
                ledger_count = int(check.execute("SELECT COUNT(*) FROM bot_cash_ledger").fetchone()[0])
                fill_count = int(check.execute("SELECT COUNT(*) FROM bot_fills").fetchone()[0])
                settlement_count = int(check.execute("SELECT COUNT(*) FROM bot_settlements").fetchone()[0])
            finally:
                check.close()

            restored_bytes = restored.stat().st_size
            # Only discard the malformed interrupted candidate after a durable
            # archive has been fully decompressed and passed SQLite checks.
            recovered_pending.unlink(missing_ok=True)
            for suffix in ("-wal", "-shm"):
                Path(str(recovered_pending) + suffix).unlink(missing_ok=True)
            free = shutil.disk_usage(db_path.parent).free
            if free < restored_bytes + 32 * 1024 * 1024:
                raise OSError(
                    f"insufficient volume space to restore verified archive "
                    f"({free} free, {restored_bytes} database)"
                )
            staged = db_path.with_name(db_path.name + ".restore.tmp")
            with restored.open("rb") as src, staged.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            final_check = sqlite3.connect(staged, timeout=30)
            try:
                if final_check.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise sqlite3.DatabaseError("restored volume copy failed integrity check")
            finally:
                final_check.close()
            os.replace(staged, db_path)
            result = {"archive": str(archive), "restored_bytes": restored_bytes,
                      "cash_ledger_rows": ledger_count, "fill_rows": fill_count,
                      "settlement_rows": settlement_count}
            log.warning("restored interrupted database swap from verified volume backup: %s", result)
            return result
        except (OSError, EOFError, gzip.BadGzipFile, sqlite3.Error) as exc:
            log.error("volume recovery archive rejected: %s (%s)", archive.name, type(exc).__name__)
        finally:
            restored.unlink(missing_ok=True)
    return None


def daily_maintenance(db_path: Path) -> dict:
    """Verify a backup, then apply daily retention and checkpoint the live DB."""
    if not db_path.exists():
        return {"status": "no_database", "removed": {}}
    raw, archive, backed_up_bytes = _backup_to_temp(db_path, label="daily-maintenance")
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        removed = apply_retention(conn)
        upcoming_compaction = compact_upcoming_payloads(conn)
        check = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if check != "ok":
            raise sqlite3.DatabaseError(f"database integrity check failed after retention: {check}")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        freelist_before = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        vacuum_mode = int(conn.execute("PRAGMA auto_vacuum").fetchone()[0])
        if vacuum_mode == 2 and freelist_before:
            conn.execute(f"PRAGMA incremental_vacuum({freelist_before})")
        freelist_after = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
    except Exception:
        # Keep the verified archive in /tmp so an operator can recover it if
        # daily maintenance fails after any cache deletion has committed.
        raise
    finally:
        conn.close()

    backup_location = "temporary_only"
    persistent = None
    usage = volume_usage(db_path)
    if usage["free_bytes"] > archive.stat().st_size + int(usage["total_bytes"] * 0.10):
        backup_dir = db_path.parent / "backups"
        try:
            persistent = _persist_verified_archive(archive, backup_dir)
            backup_location = str(persistent)
        except OSError:
            backup_location = "temporary_only"
        if persistent is not None:
            _rotate_verified_archives(backup_dir, persistent)
        archive.unlink(missing_ok=True)
    for previous in Path(tempfile.gettempdir()).glob("kalshi-daily-maintenance-*.sqlite3.gz"):
        if previous != archive:
            previous.unlink(missing_ok=True)
    raw.unlink(missing_ok=True)
    return {
        "status": "maintained", "database_bytes_backed_up": backed_up_bytes,
        "backup_archive_bytes": archive.stat().st_size if archive.exists() else 0,
        "backup_location": backup_location, "removed": removed,
        "upcoming_payloads_compacted": upcoming_compaction,
        "vacuum_mode": vacuum_mode, "freelist_pages_before": freelist_before,
        "freelist_pages_after": freelist_after,
        "usage_after": volume_usage(db_path),
    }


def _verify_critical_rows(conn: sqlite3.Connection, expected: dict) -> None:
    if _accounting_fingerprint(conn) != expected:
        raise sqlite3.DatabaseError("paper accounting/learning rows changed during storage compaction")


def _daily_summary_fingerprint(conn: sqlite3.Connection) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    for row in conn.execute("SELECT * FROM bot_market_daily_summary ORDER BY ticker,day_utc"):
        digest.update(json.dumps(tuple(row), sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False, default=str).encode("utf-8"))
        digest.update(b"\n")
        count += 1
    return count, digest.hexdigest()


def startup_health_check(db_path: Path, *, min_free_bytes: int = MIN_STARTUP_FREE_BYTES) -> dict:
    """Read-only startup gate. Never restores, prunes, compacts, or creates a DB."""
    if not db_path.is_file():
        raise sqlite3.DatabaseError(
            f"paper database is missing at {db_path}; refusing to create an empty database during recovery"
        )

    usage = volume_usage(db_path)
    if int(usage["free_bytes"]) < int(min_free_bytes):
        raise OSError(
            f"insufficient free storage for paper trading startup "
            f"({usage['free_bytes']} bytes free; require {min_free_bytes})"
        )

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise sqlite3.DatabaseError(f"database integrity check failed at startup: {integrity}")
        tables = {str(row[0]) for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        required = {"bot_cash_ledger", "bot_fills", "bot_settlements", "bot_positions",
                    "bot_trade_outcomes", "bot_shadow_trades", "bot_equity", "bot_status"}
        missing = sorted(required - tables)
        if missing:
            raise sqlite3.DatabaseError("paper database is missing critical tables: " + ", ".join(missing))

        baseline_row = conn.execute(
            "SELECT value FROM bot_status WHERE key='paper_cash_baseline'"
        ).fetchone()
        if baseline_row:
            baseline = float(baseline_row["value"])
        else:
            latest = conn.execute(
                "SELECT ts,cash FROM bot_equity WHERE mode='paper' ORDER BY ts DESC,rowid DESC LIMIT 1"
            ).fetchone()
            if latest:
                included = conn.execute(
                    "SELECT COALESCE(SUM(amount),0) FROM bot_cash_ledger "
                    "WHERE mode='paper' AND ts<=?", (latest["ts"],),
                ).fetchone()[0]
                baseline = float(latest["cash"]) - float(included or 0)
            else:
                baseline = 1000.0
        ledger_flow = float(conn.execute(
            "SELECT COALESCE(SUM(amount),0) FROM bot_cash_ledger WHERE mode='paper'"
        ).fetchone()[0] or 0)
        cash = baseline + ledger_flow

        # Import locally to avoid a module cycle. This routine only reads rows;
        # it does not create a baseline or write reconciliation adjustments.
        from kalshi_bot.execution.state import paper_accounting_diagnostics
        accounting = paper_accounting_diagnostics(conn, cash, marks={})
        cash_flow = accounting["cash_flow_reconciliation"]
        if not cash_flow["ok"]:
            raise sqlite3.DatabaseError(
                "paper cash ledger does not reconcile with fills and settlements; refusing startup"
            )
        counts = {
            table: int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            for table in ("bot_cash_ledger", "bot_fills", "bot_settlements", "bot_positions",
                          "bot_trade_outcomes", "bot_shadow_trades", "bot_market_feature_samples")
            if table in tables
        }
        report = {
            "status": "healthy", "integrity": integrity,
            "usage": usage, "database_bytes": db_path.stat().st_size,
            "required_free_bytes": int(min_free_bytes), "paper_cash": cash,
            "paper_equity": accounting["equity"],
            "cash_reconciliation_difference": accounting["cash_reconciliation_difference"],
            "cash_flow_reconciled": bool(cash_flow["ok"]),
            "cash_flow_mismatch_count": len(cash_flow["mismatches"]),
            "counts": counts,
            "database_inventory": database_inventory(conn, db_path),
            "files": file_inventory(db_path, limit=10),
        }
    finally:
        conn.close()

    log.warning("read-only startup database health check passed: %s", report)
    return report


def startup_recovery(db_path: Path, *, force: bool = False) -> dict:
    """Audit and recover a high-usage volume before regular engine writes."""
    recovered_pending = db_path.with_name(db_path.name + ".recovered.tmp")
    durable_recovery_archive: Path | None = None
    if not db_path.exists():
        pending_valid = False
        if recovered_pending.exists():
            candidate_check = sqlite3.connect(recovered_pending)
            integrity_error = None
            try:
                integrity = candidate_check.execute("PRAGMA integrity_check").fetchone()[0]
                pending_valid = integrity == "ok"
            except sqlite3.Error as exc:
                integrity_error = type(exc).__name__
            finally:
                candidate_check.close()
            if pending_valid:
                os.replace(recovered_pending, db_path)
                log.warning("restored fully verified database from interrupted storage swap")
            else:
                log.error("interrupted storage swap candidate failed integrity check (%s); checking durable backups",
                          integrity_error or "integrity_check")
        if not pending_valid:
            backup_dir = db_path.parent / "backups"
            has_archives = any(backup_dir.glob("kalshi-*-maintenance-*.sqlite3.gz*"))
            restore = _restore_from_verified_volume_archive(db_path, recovered_pending)
            if restore is not None:
                durable_recovery_archive = Path(str(restore["archive"]))
            if restore is None and (recovered_pending.exists() or has_archives):
                raise sqlite3.DatabaseError(
                    "database is missing or interrupted and no verified volume backup could be restored"
                )
    if not db_path.exists():
        return {"status": "new_database", "used_percent": volume_usage(db_path)["used_percent"]}
    usage_before = volume_usage(db_path)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        before = database_inventory(conn, db_path)
        log.warning("storage audit before maintenance: usage=%s files=%s sqlite=%s",
                    usage_before, file_inventory(db_path), before)
        inventory_failed = bool(before.get("inventory_error"))
        auto_vacuum_mode = int(conn.execute("PRAGMA auto_vacuum").fetchone()[0])
        if (not force and not inventory_failed and usage_before["used_percent"] < 75.0
                and auto_vacuum_mode == 2):
            conn.close()
            conn = None
            return {"status": "healthy", "usage_before": usage_before, "database_before": before}
        # Never perform destructive retention without a verified pre-maintenance copy.
        backup_db, archive, backed_up_bytes = _backup_to_temp(
            db_path, allow_raw_copy_fallback=True
        )
        backup_check = sqlite3.connect(backup_db)
        backup_check.row_factory = sqlite3.Row
        try:
            backup_integrity = backup_check.execute("PRAGMA integrity_check").fetchone()[0]
            if backup_integrity != "ok":
                raise sqlite3.DatabaseError(f"verified database backup failed integrity check: {backup_integrity}")
            # Use the verified snapshot as the preservation baseline. Avoid a
            # second read of the source volume, which may be returning I/O
            # errors precisely because startup recovery is needed.
            expected_critical = _accounting_fingerprint(backup_check)
        finally:
            backup_check.close()
        temp_removed = []
        for pattern in ("*.tmp", "*.part", "*.temp"):
            for path in db_path.parent.glob(pattern):
                if path.is_file() and path not in (db_path,):
                    try:
                        size = path.stat().st_size
                        path.unlink()
                        temp_removed.append({"path": str(path), "bytes": size})
                    except OSError:
                        log.warning("could not remove stale temporary data file %s", path)
        conn.close()
        conn = None

        # Apply retention to the verified backup copy. The full volume's
        # original database remains untouched until the replacement passes
        # integrity and critical-ledger checks.
        work = sqlite3.connect(backup_db, timeout=30)
        work.row_factory = sqlite3.Row
        try:
            try:
                work.execute("PRAGMA journal_mode=DELETE")
            except sqlite3.Error:
                pass
            removed = apply_retention(work)
            upcoming_compaction = compact_upcoming_payloads(work)
            market_compression = compress_market_cache(work)
            work.commit()
            after_prune = database_inventory(work, backup_db)
            _verify_critical_rows(work, expected_critical)
            expected_summaries = _daily_summary_fingerprint(work)
            # VACUUM INTO carries this setting into the replacement database;
            # later routine retention can then return freed pages to the file.
            work.execute("PRAGMA auto_vacuum=INCREMENTAL")
            escaped = str(backup_db.with_name(f"kalshi-compacted-{int(time.time())}.sqlite3")).replace("'", "''")
            candidate = Path(escaped.replace("''", "'"))
            work.execute(f"VACUUM INTO '{escaped}'")
        finally:
            work.close()

        check = sqlite3.connect(candidate)
        try:
            integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise sqlite3.DatabaseError(f"compacted database integrity check failed: {integrity}")
            if int(check.execute("PRAGMA auto_vacuum").fetchone()[0]) != 2:
                raise sqlite3.DatabaseError("compacted database did not enable incremental auto-vacuum")
            _verify_critical_rows(check, expected_critical)
            if _daily_summary_fingerprint(check) != expected_summaries:
                raise sqlite3.DatabaseError("daily market learning summaries changed during compaction")
        finally:
            check.close()

        # Keep the old data on the Railway volume until the compacted candidate
        # is ready and validated. A compressed, verified copy remains in /tmp
        # throughout the swap and is copied onto the volume after space is free.
        def copy_and_sync(source: Path, target: Path) -> None:
            with source.open("rb") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())

        required_swap_space = candidate.stat().st_size + 64 * 1024 * 1024
        available_swap_space = shutil.disk_usage(db_path.parent).free
        if available_swap_space < required_swap_space:
            raise OSError(
                f"insufficient volume space for verified atomic replacement "
                f"({available_swap_space} free, {required_swap_space} required); "
                "the current database was left untouched"
            )
        try:
            copy_and_sync(candidate, recovered_pending)
        except OSError:
            # Never unlink the source database to make room. Keep it intact and
            # abort so maintenance can be retried later with enough volume space.
            recovered_pending.unlink(missing_ok=True)
            raise
        pending_check = sqlite3.connect(recovered_pending)
        try:
            if pending_check.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("copied compacted database failed integrity check")
            _verify_critical_rows(pending_check, expected_critical)
            if _daily_summary_fingerprint(pending_check) != expected_summaries:
                raise sqlite3.DatabaseError("copied daily learning summaries failed verification")
        finally:
            pending_check.close()
        os.replace(recovered_pending, db_path)
        candidate.unlink(missing_ok=True)
        backup_db.unlink(missing_ok=True)
        final = sqlite3.connect(db_path)
        try:
            final_integrity = final.execute("PRAGMA integrity_check").fetchone()[0]
            if final_integrity != "ok":
                raise sqlite3.DatabaseError("final database verification failed after compaction")
            if int(final.execute("PRAGMA auto_vacuum").fetchone()[0]) != 2:
                raise sqlite3.DatabaseError("final database lost incremental auto-vacuum mode")
            _verify_critical_rows(final, expected_critical)
            if _daily_summary_fingerprint(final) != expected_summaries:
                raise sqlite3.DatabaseError("final daily learning summaries failed verification")
            final.execute("PRAGMA journal_mode=WAL")
        finally:
            final.close()

        # Archive the verified pre-cleanup copy on the persistent volume when
        # there is room for it and a 10% safety margin; otherwise leave it in
        # the running container's temp area and make that limitation explicit.
        archive_status = "temporary_only"
        final_usage = volume_usage(db_path)
        if final_usage["free_bytes"] > archive.stat().st_size + int(final_usage["total_bytes"] * 0.10):
            backup_dir = db_path.parent / "backups"
            try:
                persistent = _persist_verified_archive(archive, backup_dir)
                archive_status = str(persistent)
                _rotate_verified_archives(backup_dir, persistent)
            except OSError as exc:
                log.error("could not retain verified recovery archive on Railway volume (%s); keeping ephemeral backup", type(exc).__name__)
        # If the source archive was the verified recovery copy and the new
        # backup cannot fit, promote that recovery copy out of its interrupted
        # .partial name, then rotate older copies only after the final database
        # has passed integrity and accounting fingerprints.
        if archive_status == "temporary_only" and durable_recovery_archive is not None:
            backup_dir = db_path.parent / "backups"
            durable_recovery_archive = durable_recovery_archive.resolve()
            if durable_recovery_archive.exists() and durable_recovery_archive.parent.resolve() == backup_dir.resolve():
                durable_keep = durable_recovery_archive
                if durable_keep.name.endswith(".gz.partial"):
                    promoted = durable_keep.with_name(durable_keep.name.removesuffix(".partial"))
                    os.replace(durable_keep, promoted)
                    durable_keep = promoted
                _rotate_verified_archives(backup_dir, durable_keep)
                archive_status = str(durable_keep)
        usage_after = volume_usage(db_path)
        final_conn = sqlite3.connect(db_path)
        try:
            after = database_inventory(final_conn, db_path)
            final_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            final_conn.close()
        report = {
            "status": "recovered", "usage_before": usage_before,
            "usage_after": usage_after, "database_before": before,
            "database_after_prune": after_prune, "database_after": after,
            "files_after": file_inventory(db_path), "removed": removed,
            "market_cache_compression": market_compression,
            "upcoming_payloads_compacted": upcoming_compaction,
            "temporary_files_removed": temp_removed,
            "backup_bytes": backed_up_bytes, "backup_archive_bytes": archive.stat().st_size,
            "backup_location": archive_status,
        }
        log.warning("storage recovery completed: %s", report)
        if archive_status == "temporary_only":
            log.error("verified pre-maintenance backup remains in ephemeral storage at %s; volume had insufficient space to retain a copy", archive)
        return report
    except Exception:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        log.exception("storage recovery failed closed; database content was not reset")
        raise


class StorageMonitor:
    """In-memory disk/write-failure gate that does not depend on SQLite writes."""

    def __init__(self, db_path: Path, critical_percent: float = 90.0):
        self.db_path = db_path
        self.critical_percent = critical_percent
        self.entries_blocked = False
        self.write_failed = False
        self.last_error_log = 0.0
        self.last_report_log = 0.0
        self.last_maintenance = time.monotonic()
        self.last_pressure_maintenance = 0.0
        self.maintenance_retry_after = 0.0
        # Run verified cache retention/compaction once a day.  Pressure
        # maintenance remains gated at 75% volume use, and daily_maintenance
        # validates an archived copy and critical accounting rows before its
        # atomic replacement; a failure backs off for 24 hours.
        self.maintenance_enabled = True
        self.last_usage = volume_usage(db_path)
        self.preventive_threshold = 75.0
        self.collection_throttle_threshold = 85.0
        self.pressure_interval_seconds = 30 * 60
        self.throttled_interval_seconds = 15 * 60
        self.critical_interval_seconds = 5 * 60
        self.critical_percent = min(90.0, float(critical_percent))
        self.collection_throttled = self.last_usage["used_percent"] >= self.collection_throttle_threshold

    def maintenance_due(self, now: float | None = None) -> tuple[bool, bool]:
        """Return (pressure_due, daily_due) using shorter intervals at high use."""
        now = time.monotonic() if now is None else float(now)
        if not self.maintenance_enabled or now < self.maintenance_retry_after:
            return False, False
        usage = float(self.last_usage["used_percent"])
        interval = (self.critical_interval_seconds if usage >= self.critical_percent
                    else self.throttled_interval_seconds if usage >= self.collection_throttle_threshold
                    else self.pressure_interval_seconds)
        pressure_due = (
            usage >= self.preventive_threshold
            and now - self.last_pressure_maintenance >= interval
        )
        daily_due = now - self.last_maintenance >= 24 * 3600
        return pressure_due, daily_due

    def note_maintenance_failure(self) -> None:
        """Pause automatic maintenance attempts for 24 hours after a failure."""
        self.maintenance_retry_after = time.monotonic() + 24 * 3600

    def note_maintenance_success(self) -> None:
        self.maintenance_retry_after = 0.0

    def observe(self) -> dict:
        self.last_usage = volume_usage(self.db_path)
        self.collection_throttled = self.last_usage["used_percent"] >= self.collection_throttle_threshold
        self.entries_blocked = self.write_failed or self.last_usage["used_percent"] >= self.critical_percent
        now = time.monotonic()
        if self.entries_blocked and now - self.last_report_log >= 60:
            log.error("paper entries blocked: storage usage=%.2f%% write_failed=%s",
                      self.last_usage["used_percent"], self.write_failed)
            self.last_report_log = now
        return {**self.last_usage, "entries_blocked": self.entries_blocked,
                "write_failed": self.write_failed}

    def note_write_success(self) -> None:
        """Only clear a disk-full latch after verified headroom is restored."""
        usage = volume_usage(self.db_path)
        self.last_usage = usage
        self.collection_throttled = usage["used_percent"] >= self.collection_throttle_threshold
        if usage["used_percent"] < self.collection_throttle_threshold:
            self.write_failed = False
        self.entries_blocked = self.write_failed or usage["used_percent"] >= self.critical_percent

    def note_write_failure(self, exc: BaseException) -> bool:
        message = str(exc).lower()
        if not isinstance(exc, sqlite3.OperationalError) or not any(
            token in message for token in ("database or disk is full", "disk is full", "no space left")
        ):
            return False
        self.write_failed = True
        self.entries_blocked = True
        now = time.monotonic()
        if now - self.last_error_log >= 60:
            log.error("SQLite disk-full write failure; paper entries blocked; repeat errors are rate-limited")
            self.last_error_log = now
        return True
