"""Disk-aware SQLite diagnostics, retention, and safe paper-entry gating.

Cash, fills, settlements, position history, outcomes, and shadow learning rows
are intentionally outside the retention policy.
"""

from __future__ import annotations

import datetime as dt
import errno
import gzip
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

log = logging.getLogger("kalshi_bot.storage")

CRITICAL_TABLES = {
    "bot_fills", "bot_positions", "bot_settlements", "bot_cash_ledger",
    "bot_trade_outcomes", "bot_shadow_trades", "bot_equity",
}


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
    names = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )]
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


def _accounting_fingerprint(conn: sqlite3.Connection) -> dict:
    """Values that must survive cache maintenance and database compaction."""
    expressions = {
        "bot_positions": "COUNT(*), COALESCE(SUM(contracts),0), COALESCE(SUM(contracts*avg_price),0)",
        "bot_fills": "COUNT(*), COALESCE(SUM(contracts),0), COALESCE(SUM(price*contracts),0), COALESCE(SUM(fee),0)",
        "bot_settlements": "COUNT(*), COALESCE(SUM(payout),0), COALESCE(SUM(cost_basis),0), COALESCE(SUM(realized_pnl),0)",
        "bot_cash_ledger": "COUNT(*), COALESCE(SUM(amount),0)",
        "bot_trade_outcomes": "COUNT(*), COALESCE(SUM(realized_pnl),0), COALESCE(SUM(fees),0)",
        "bot_shadow_trades": "COUNT(*), COALESCE(SUM(hold_pnl),0)",
        "bot_equity": "COUNT(*), COALESCE(SUM(cash),0), COALESCE(SUM(equity),0)",
    }
    result = {}
    for table, fields in expressions.items():
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if exists:
            result[table] = tuple(conn.execute(f'SELECT {fields} FROM "{table}"').fetchone())
    return result


def _delete_rows(conn: sqlite3.Connection, sql: str, args: tuple = ()) -> int:
    cur = conn.execute(sql, args)
    return max(0, int(cur.rowcount or 0))


def apply_retention(conn: sqlite3.Connection) -> dict:
    """Prune only old raw/cache data; preserve all core accounting and learning."""
    removed = {}
    existing = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}

    def run(key: str, sql: str, args: tuple = ()) -> None:
        if key.split(":", 1)[0] in existing:
            removed[key] = _delete_rows(conn, sql, args)
            conn.commit()

    # High-volume raw order book messages have no dependency from paper fills.
    run("orderbook_log:retention", "DELETE FROM orderbook_log WHERE recv_ts_ms < ?",
        (int((time.time() - 2 * 86400) * 1000),))
    # Keep raw exchange trade tape for 30 days; normalized paper accounting is untouched.
    run("trades:retention", "DELETE FROM trades WHERE created_time < ?", (_iso_days_ago(30),))
    # Keep historical candles for one year, but discard data for old closed markets.
    run("candles:age", "DELETE FROM candles WHERE end_ts < ?", (int(time.time()) - 365 * 86400,))
    run("bot_external_candles:age", "DELETE FROM bot_external_candles WHERE candle_ts < ?",
        (int(time.time()) - 400 * 86400,))
    run("bot_live_candles:age", "DELETE FROM bot_live_candles WHERE end_ts < ?",
        (int(time.time()) - 2 * 3600,))
    run("bot_sports_availability_snapshots:age",
        "DELETE FROM bot_sports_availability_snapshots WHERE observed_at < ?", (_iso_days_ago(30),))
    run("bot_sports_reference_snapshots:age",
        "DELETE FROM bot_sports_reference_snapshots WHERE observed_at < ?", (_iso_days_ago(30),))
    run("bot_external_markets:age", "DELETE FROM bot_external_markets WHERE observed_at < ?", (_iso_days_ago(14),))
    run("bot_kalshi_combo_markets:age", "DELETE FROM bot_kalshi_combo_markets WHERE updated_at < ?", (_iso_days_ago(30),))
    run("bot_upcoming_markets:age",
        "DELETE FROM bot_upcoming_markets WHERE last_seen_at < ? AND status NOT IN ('open','unopened')",
        (_iso_days_ago(30),))
    # Keep current market catalog and all tickers referenced by positions or durable history.
    if "markets" in existing:
        old_tickers = [row[0] for row in conn.execute(
            "SELECT ticker FROM markets WHERE status NOT IN ('open','unopened') "
            "AND COALESCE(expiration_time,close_time,fetched_at) < ? "
            "AND ticker NOT IN (SELECT ticker FROM bot_positions WHERE mode='paper') "
            "AND ticker NOT IN (SELECT ticker FROM bot_fills) "
            "AND ticker NOT IN (SELECT ticker FROM bot_settlements) "
            "AND ticker NOT IN (SELECT ticker FROM bot_shadow_trades) "
            "AND ticker NOT IN (SELECT ticker FROM bot_trade_outcomes)", (_iso_days_ago(30),)
        )]
        if old_tickers:
            marks = ",".join("?" for _ in old_tickers)
            if "candles" in existing:
                removed["candles:stale_markets"] = _delete_rows(
                    conn, f"DELETE FROM candles WHERE market_ticker IN ({marks})", tuple(old_tickers))
            if "trades" in existing:
                removed["trades:stale_markets"] = _delete_rows(
                    conn, f"DELETE FROM trades WHERE market_ticker IN ({marks})", tuple(old_tickers))
            removed["markets:stale_unreferenced"] = _delete_rows(
                conn, f"DELETE FROM markets WHERE ticker IN ({marks})", tuple(old_tickers))
            conn.commit()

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
    run("bot_signals:old_unacted", "DELETE FROM bot_signals WHERE acted=0 AND ts < ?", (_iso_days_ago(90),))

    # A full checkpoint releases WAL pages before opening the long-running engine connection.
    try:
        checkpoint = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        removed["wal_checkpoint_busy"] = int(checkpoint[0]) if checkpoint else 0
    except sqlite3.Error as exc:
        removed["wal_checkpoint_error"] = type(exc).__name__
    return removed


def _backup_to_temp(db_path: Path) -> tuple[Path, Path, int]:
    """Create and integrity-check a compressed pre-maintenance SQLite backup."""
    db_bytes = db_path.stat().st_size
    temp_root = Path(tempfile.gettempdir())
    free_bytes = shutil.disk_usage(temp_root).free
    if free_bytes < max(64 * 1024 * 1024, int(db_bytes * 1.2)):
        raise OSError(f"insufficient temporary space for verified database backup ({free_bytes} free, {db_bytes} database)")
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    raw = temp_root / f"kalshi-pre-maintenance-{stamp}.sqlite3"
    archive = temp_root / f"kalshi-pre-maintenance-{stamp}.sqlite3.gz"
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
    try:
        with raw.open("rb") as reader, gzip.open(archive, "wb", compresslevel=3) as writer:
            shutil.copyfileobj(reader, writer, length=4 * 1024 * 1024)
        # The SQLite backup was integrity-checked before compression; reading
        # the complete gzip stream verifies its CRC without allocating a
        # second uncompressed database copy.
        with gzip.open(archive, "rb") as reader:
            while reader.read(4 * 1024 * 1024):
                pass
    except Exception:
        raw.unlink(missing_ok=True)
        archive.unlink(missing_ok=True)
        raise
    return raw, archive, db_bytes


def _verify_critical_rows(conn: sqlite3.Connection, expected: dict) -> None:
    if _accounting_fingerprint(conn) != expected:
        raise sqlite3.DatabaseError("paper accounting/learning rows changed during storage compaction")


def startup_recovery(db_path: Path, *, force: bool = False) -> dict:
    """Audit and recover a high-usage volume before regular engine writes."""
    recovered_pending = db_path.with_name(db_path.name + ".recovered.tmp")
    if not db_path.exists() and recovered_pending.exists():
        candidate_check = sqlite3.connect(recovered_pending)
        try:
            integrity = candidate_check.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity == "ok":
                os.replace(recovered_pending, db_path)
                log.warning("restored fully verified database from interrupted storage swap")
            else:
                raise sqlite3.DatabaseError("interrupted storage swap file failed integrity check")
        finally:
            candidate_check.close()
    if not db_path.exists():
        return {"status": "new_database", "used_percent": volume_usage(db_path)["used_percent"]}
    usage_before = volume_usage(db_path)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # This only checkpoints committed WAL frames; it does not remove or
        # rewrite database rows. It can return reclaimed sidecar space first.
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        before = database_inventory(conn, db_path)
        log.warning("storage audit before maintenance: usage=%s files=%s sqlite=%s",
                    usage_before, file_inventory(db_path), before)
        if not force and usage_before["used_percent"] < 75.0:
            conn.close()
            conn = None
            return {"status": "healthy", "usage_before": usage_before, "database_before": before}
        # Never perform destructive retention without a verified pre-maintenance copy.
        backup_db, archive, backed_up_bytes = _backup_to_temp(db_path)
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
        expected_critical = _accounting_fingerprint(conn)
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
            work.commit()
            after_prune = database_inventory(work, backup_db)
            _verify_critical_rows(work, expected_critical)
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
            _verify_critical_rows(check, expected_critical)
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

        try:
            copy_and_sync(candidate, recovered_pending)
        except OSError as exc:
            recovered_pending.unlink(missing_ok=True)
            if exc.errno != errno.ENOSPC:
                raise
            # At a full volume, a second full-sized database may not fit.
            # The source database and all required paper history have already
            # been copied, integrity-checked, and fingerprinted in /tmp.
            # Free only the original SQLite files, then write the smaller,
            # verified compacted candidate. If that fails, restore the exact
            # pre-maintenance backup before raising.
            log.warning("volume has no room for an atomic database copy; using verified backup for space-recovery swap")
            for sidecar in (Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")):
                sidecar.unlink(missing_ok=True)
            db_path.unlink(missing_ok=True)
            try:
                copy_and_sync(candidate, recovered_pending)
            except Exception:
                recovered_pending.unlink(missing_ok=True)
                copy_and_sync(backup_db, db_path)
                restored = sqlite3.connect(db_path)
                try:
                    if restored.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                        raise sqlite3.DatabaseError("failed to restore verified pre-maintenance database")
                    _verify_critical_rows(restored, expected_critical)
                finally:
                    restored.close()
                raise
        pending_check = sqlite3.connect(recovered_pending)
        try:
            if pending_check.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("copied compacted database failed integrity check")
            _verify_critical_rows(pending_check, expected_critical)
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
            _verify_critical_rows(final, expected_critical)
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
            backup_dir.mkdir(exist_ok=True)
            persistent = backup_dir / archive.name
            shutil.copy2(archive, persistent)
            archive_status = str(persistent)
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

    def __init__(self, db_path: Path, critical_percent: float = 95.0):
        self.db_path = db_path
        self.critical_percent = critical_percent
        self.entries_blocked = False
        self.write_failed = False
        self.last_error_log = 0.0
        self.last_report_log = 0.0
        self.last_maintenance = 0.0
        self.last_usage = volume_usage(db_path)

    def observe(self) -> dict:
        self.last_usage = volume_usage(self.db_path)
        self.entries_blocked = self.write_failed or self.last_usage["used_percent"] >= self.critical_percent
        now = time.monotonic()
        if self.entries_blocked and now - self.last_report_log >= 60:
            log.error("paper entries blocked: storage usage=%.2f%% write_failed=%s",
                      self.last_usage["used_percent"], self.write_failed)
            self.last_report_log = now
        return {**self.last_usage, "entries_blocked": self.entries_blocked,
                "write_failed": self.write_failed}

    def note_write_success(self) -> None:
        self.write_failed = False
        self.observe()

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
