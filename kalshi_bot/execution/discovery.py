"""Incremental, paper-only market discovery cache.

The execution loop reads this cache without awaiting a catalog scan. Discovery
refreshes the highest-priority 15-minute series first, then rotates through
the broad market catalog. Sports contracts are excluded from new discovery;
held contracts remain available through the position-only execution lane.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import time
from collections import Counter
from itertools import zip_longest

from kalshi_bot.data.collector import (
    REQUIRED_FIFTEEN_MINUTE_SERIES,
    SPORTS_SERIES_PREFIXES,
    _duration_minutes,
    _iso_to_ts,
    is_fifteen_minute_market,
    is_fifteen_minute_series,
    sports_market_kind,
    upsert_market,
)
from kalshi_bot.data.store import decode_market_payload
from kalshi_bot.execution import state
from kalshi_bot.execution.competition import _market_domain
from kalshi_bot.strategies.base import MarketState
from kalshi_bot.execution.util import market_accepts_entries, market_close_time
from kalshi_bot.storage import MARKET_CACHE_LIMIT

log = logging.getLogger("kalshi_bot.discovery")


def _market_page(response, lane: str) -> tuple[list, str | None]:
    """Validate the public API page envelope before reading it.

    Railway occasionally reports AttributeError when a transient/changed
    response shape (including null or list payloads) reaches ``.get`` calls.
    Convert that into a lane-specific schema error so the caller can continue
    BTC/ETH scans and retain cached markets.
    """
    if not isinstance(response, dict):
        raise TypeError(f"{lane} page must be an object, got {type(response).__name__}")
    markets = response.get("markets")
    if markets is None:
        markets = []
    if not isinstance(markets, list):
        raise TypeError(f"{lane} markets must be a list, got {type(markets).__name__}")
    cursor = response.get("cursor")
    if cursor is not None and not isinstance(cursor, str):
        raise TypeError(f"{lane} cursor must be text, got {type(cursor).__name__}")
    return markets, cursor


def _safe_volume(market: dict) -> float:
    try:
        value = float(market.get("volume_fp") or market.get("volume") or 0.0)
        return value if value >= 0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def _duration_bucket(market: dict, *, short: bool = False) -> str:
    if short:
        return "15m"
    duration = _duration_minutes(market)
    if duration is None:
        return "unknown"
    if duration <= 60:
        return "under_1h"
    if duration <= 24 * 60:
        return "1h_to_1d"
    if duration <= 7 * 24 * 60:
        return "1d_to_7d"
    return "over_7d"


def _financial_priority_market(market: dict) -> bool:
    category = str(market.get("_paper_category") or market.get("category") or "").strip().casefold()
    return category in {"crypto", "cryptocurrency", "commodities", "financials", "finance", "financial", "stocks", "stock", "equities", "currency", "currencies", "foreign exchange", "fx", "economics", "economic indicators"} or market.get("_paper_market_type") == "15_minute"


class IncrementalMarketDiscovery:
    # API pages may expose six figures of simultaneously open long-dated
    # contracts. Keeping every decoded object in RAM is unnecessary: pages
    # continue rotating and position tickers are loaded independently.
    MAX_MARKET_CACHE = 20_000
    MAX_DURABLE_MARKET_CACHE = MARKET_CACHE_LIMIT
    MAX_SCAN_STATE_ROWS = 25_000

    def __init__(
        self, client, conn, *, short_batch: int = 8, sports_batch: int = 8,
        additional_series: list[str] | None = None, storage_monitor=None,
    ):
        self.client = client
        self.conn = conn
        self.storage_monitor = storage_monitor
        self.short_batch = max(1, int(short_batch))
        self.sports_batch = max(1, int(sports_batch))
        self.market_cache: dict[str, dict] = {}
        self._seen_at: dict[str, float] = {}
        self._series: dict[str, dict] = {}
        self._series_cursors: dict[tuple[str, str], str | None] = {}
        self._sports_cursors: dict[str, str | None] = {}
        self._additional_series = {str(ticker).upper() for ticker in (additional_series or []) if ticker and ticker != "AUTO"}
        self._short_series: list[str] = sorted(REQUIRED_FIFTEEN_MINUTE_SERIES)
        self._sports_series: list[str] = []
        self._financial_series: list[str] = []
        self._financial_offset = 0
        self._short_offset = 0
        self._sports_offset = 0
        self._global_cursor = state.get_status(conn, "market_discovery_non_mve_cursor", "") or None
        self._upcoming_cursor = state.get_status(conn, "market_discovery_upcoming_cursor", "") or None
        self._series_cursors = self._load_cursor_map("market_discovery_series_cursors", tuple_key=True)
        self._sports_cursors = self._load_cursor_map("market_discovery_sports_cursors")
        self._series_next_due: dict[tuple[str, str], float] = {}
        self._sports_next_due: dict[str, float] = {}
        self._global_next_due = 0.0
        try:
            self._short_offset = max(0, int(state.get_status(conn, "market_discovery_short_offset", "0") or 0))
            self._sports_offset = max(0, int(state.get_status(conn, "market_discovery_sports_offset", "0") or 0))
        except (TypeError, ValueError):
            self._short_offset = self._sports_offset = 0
        self._last_upcoming_scan = 0.0
        self._last_catalog_refresh = 0.0
        self._catalog_retry_at = 0.0
        self._catalog_failures = 0
        self._last_successful_page_at: str | None = None
        self._consecutive_page_failures = 0
        self._iteration = 0
        self._iteration_seen_tickers: set[str] = set()
        self._iteration_eligible_tickers: set[str] = set()
        self._iteration_upcoming_tickers: set[str] = set()
        self._iteration_ticker_meta: dict[str, dict] = {}
        self._analysis_times: dict[str, float | None] = {}
        self._durable_market_count_checked = 0.0
        self._durable_market_count: int | None = None
        self._refresh_durable_market_count(force=True)
        self._load_analysis_times()
        self._required_offset = 0
        self._urgent_offset = 0
        self._slow_offset = 0
        self._announced_upcoming: set[str] = set()
        self._last_error_log: dict[str, float] = {}
        self.report: dict = {"cache_markets": 0, "short_series": 0, "sports_series": 0}
        self.seed_from_storage()

    def _log_error_once_per_minute(self, key: str, level: str, message: str,
                                   *args, exc_info: bool = False) -> None:
        now = time.monotonic()
        if now - self._last_error_log.get(key, 0.0) < 60:
            return
        self._last_error_log[key] = now
        getattr(log, level)(message, *args, exc_info=exc_info)

    def _load_cursor_map(self, key: str, *, tuple_key: bool = False) -> dict:
        try:
            payload = json.loads(state.get_status(self.conn, key, "{}") or "{}")
            if not isinstance(payload, dict):
                return {}
            if tuple_key:
                return {
                    tuple(name.split("\u001f", 1)): cursor
                    for name, cursor in payload.items()
                    if isinstance(name, str) and "\u001f" in name
                    and (cursor is None or isinstance(cursor, str))
                }
            return {name: cursor for name, cursor in payload.items()
                    if isinstance(name, str) and (cursor is None or isinstance(cursor, str))}
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}

    def _save_cursors(self) -> None:
        series = {"\u001f".join(key): value for key, value in self._series_cursors.items()}
        state.set_status(self.conn, "market_discovery_series_cursors", json.dumps(series, sort_keys=True))
        state.set_status(self.conn, "market_discovery_sports_cursors", json.dumps(self._sports_cursors, sort_keys=True))
        state.set_status(self.conn, "market_discovery_short_offset", str(self._short_offset))
        state.set_status(self.conn, "market_discovery_sports_offset", str(self._sports_offset))
        state.set_status(self.conn, "market_discovery_upcoming_cursor", self._upcoming_cursor or "")

    def _refresh_durable_market_count(self, *, force: bool = False) -> int | None:
        """Refresh the on-disk catalog count at a low cadence.

        The scanner keeps the broad rotating feed in memory; the durable table
        is only a bounded cache. A failed count read fails closed for new cache
        writes, while existing rows can still receive status/result updates.
        """
        now = time.monotonic()
        if not force and self._durable_market_count is not None and now - self._durable_market_count_checked < 300:
            return self._durable_market_count
        self._durable_market_count_checked = now
        try:
            self._durable_market_count = int(
                self.conn.execute("SELECT COUNT(*) FROM markets").fetchone()[0]
            )
        except Exception:
            self._durable_market_count = None
        return self._durable_market_count

    def seed_from_storage(self, limit: int = 5000) -> int:
        """Warm the cache after a restart from already persisted open markets."""
        try:
            rows = self.conn.execute(
                "SELECT raw FROM markets WHERE status IN ('open','active') "
                "ORDER BY fetched_at DESC LIMIT ?", (max(1, int(limit)),),
            ).fetchall()
        except Exception:
            return 0
        now_ts = int(time.time())
        loaded = 0
        for row in rows:
            try:
                market = decode_market_payload(row["raw"])
                ticker = str(market.get("ticker") or "")
                if self._is_sports_market(market) and not self._is_open_position(ticker):
                    self._deactivate_sports_scan_row(ticker)
                    continue
                market, reason = self._prepare_market(market)
                ticker = str(market.get("ticker") or "") if market else ""
                if not ticker:
                    continue
                market["_paper_newly_opened"] = False
                self.market_cache[ticker] = market
                self._seen_at[ticker] = time.time()
                self._record_scan_state(ticker, market, reason="eligible", now=now_ts)
                loaded += 1
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        self.report["cache_markets"] = len(self.market_cache)
        return loaded

    def _is_sports_market(self, market: dict) -> bool:
        ticker = str(market.get("ticker") or "")
        series_ticker = str(market.get("series_ticker") or ticker.split("-", 1)[0])
        series = self._series.get(series_ticker, {})
        category = str(series.get("category") or market.get("_paper_category")
                       or market.get("category") or "").strip().lower()
        return (
            category in {"sport", "sports"}
            or series_ticker.upper().startswith(SPORTS_SERIES_PREFIXES)
            or sports_market_kind(market, series) is not None
        )

    def _deactivate_sports_scan_row(self, ticker: str) -> None:
        if not ticker:
            return
        try:
            self.conn.execute(
                "UPDATE bot_market_scan_state SET active=0,rejection_reason='sports_entries_disabled',"
                "updated_at=? WHERE ticker=?", (time.time(), ticker),
            )
        except Exception:
            pass

    def _purge_cached_sports_entries(self) -> int:
        """Drop cached sports opportunities while retaining held positions."""
        removed = 0
        for ticker, market in tuple(self.market_cache.items()):
            if not self._is_sports_market(market) or self._is_open_position(ticker):
                continue
            self.market_cache.pop(ticker, None)
            self._seen_at.pop(ticker, None)
            self._analysis_times.pop(ticker, None)
            self._deactivate_sports_scan_row(ticker)
            removed += 1
        # Scan-state rows may outlive the bounded in-memory catalog. They are
        # observational metadata only, so deactivate stale sports candidates
        # without deleting history or changing any position/settlement row.
        try:
            rows = self.conn.execute(
                "SELECT ticker FROM bot_market_scan_state WHERE active=1 "
                "AND lower(category) IN ('sport','sports')"
            ).fetchall()
            for row in rows:
                ticker = str(row[0])
                if not self._is_open_position(ticker):
                    self._deactivate_sports_scan_row(ticker)
        except Exception:
            pass
        return removed

    def _load_analysis_times(self) -> None:
        try:
            self._analysis_times = {
                str(row["ticker"]): (float(row["last_analyzed_at"])
                                     if row["last_analyzed_at"] is not None else None)
                for row in self.conn.execute(
                    "SELECT ticker,last_analyzed_at FROM bot_market_scan_state WHERE active=1"
                ).fetchall()
            }
        except Exception:
            self._analysis_times = {}

    def _record_scan_state(self, ticker: str, market: dict, *, reason: str, now: float) -> None:
        category = str(market.get("_paper_category") or market.get("category") or "Other")[:80]
        duration = str(market.get("_paper_duration_bucket") or "unknown")
        eligible = reason == "eligible"
        self.conn.execute(
            "INSERT INTO bot_market_scan_state(ticker,category,duration_bucket,first_seen_at,"
            "last_discovered_at,last_eligible_at,last_analyzed_at,analysis_count,active,"
            "rejection_reason,updated_at) VALUES(?,?,?,?,?,?,NULL,0,?,?,?) "
            "ON CONFLICT(ticker) DO UPDATE SET category=excluded.category,"
            "duration_bucket=excluded.duration_bucket,last_discovered_at=excluded.last_discovered_at,"
            "last_eligible_at=CASE WHEN excluded.active=1 THEN excluded.last_eligible_at "
            "ELSE bot_market_scan_state.last_eligible_at END,active=excluded.active,"
            "rejection_reason=excluded.rejection_reason,updated_at=excluded.updated_at "
            "WHERE excluded.last_discovered_at-bot_market_scan_state.last_discovered_at>=60 "
            "OR excluded.active!=bot_market_scan_state.active "
            "OR excluded.category!=bot_market_scan_state.category "
            "OR excluded.duration_bucket!=bot_market_scan_state.duration_bucket "
            "OR COALESCE(excluded.rejection_reason,'')!=COALESCE(bot_market_scan_state.rejection_reason,'')",
            (ticker, category, duration, now, now, now if eligible else None,
             1 if eligible else 0, None if eligible else reason, now),
        )
        if eligible:
            self._analysis_times.setdefault(ticker, None)

    def mark_analyzed(self, ticker: str, at: float | None = None) -> None:
        stamp = float(at if at is not None else time.time())
        self.conn.execute(
            "UPDATE bot_market_scan_state SET last_analyzed_at=?,analysis_count=analysis_count+1,"
            "updated_at=? WHERE ticker=? AND active=1",
            (stamp, stamp, str(ticker)),
        )
        self._analysis_times[str(ticker)] = stamp

    def _coverage_report(self, now: float) -> dict:
        try:
            rows = self.conn.execute(
                "SELECT category,duration_bucket,COUNT(*) AS eligible,"
                "SUM(CASE WHEN last_analyzed_at IS NOT NULL THEN 1 ELSE 0 END) AS analyzed,"
                "SUM(CASE WHEN last_analyzed_at IS NULL THEN 1 ELSE 0 END) AS never_analyzed,"
                "MAX(? - COALESCE(last_analyzed_at,last_eligible_at,first_seen_at)) AS max_unanalyzed_seconds "
                "FROM bot_market_scan_state WHERE active=1 GROUP BY category,duration_bucket",
                (now,),
            ).fetchall()
            return {
                f"{row['category']}|{row['duration_bucket']}": {
                    "eligible": int(row["eligible"] or 0),
                    "analyzed": int(row["analyzed"] or 0),
                    "never_analyzed": int(row["never_analyzed"] or 0),
                    "max_unanalyzed_seconds": round(float(row["max_unanalyzed_seconds"] or 0), 1),
                }
                for row in rows
            }
        except Exception:
            return {}

    def _prune_scan_state(self) -> int:
        try:
            count = int(self.conn.execute("SELECT COUNT(*) FROM bot_market_scan_state").fetchone()[0])
            excess = count - self.MAX_SCAN_STATE_ROWS
            if excess <= 0:
                return 0
            cur = self.conn.execute(
                "DELETE FROM bot_market_scan_state WHERE ticker IN ("
                "SELECT ticker FROM bot_market_scan_state WHERE active=0 "
                "ORDER BY updated_at ASC LIMIT ?)" , (excess,),
            )
            removed = max(0, cur.rowcount)
            excess -= removed
            if excess > 0:
                cur = self.conn.execute(
                    "DELETE FROM bot_market_scan_state WHERE ticker IN ("
                    "SELECT ticker FROM bot_market_scan_state WHERE active=1 AND ticker NOT IN ("
                    "SELECT ticker FROM bot_positions WHERE mode='paper' AND contracts!=0) "
                    "ORDER BY COALESCE(last_analyzed_at,0) ASC,updated_at ASC LIMIT ?)",
                    (excess,),
                )
                removed += max(0, cur.rowcount)
            return removed
        except Exception:
            return 0

    def snapshot(self) -> list[dict]:
        return [dict(market) for market in self.market_cache.values()]

    async def _refresh_series_catalog(self, force: bool = False) -> None:
        if time.monotonic() < self._catalog_retry_at:
            return
        if (
            not force and self._last_catalog_refresh > 0
            and time.monotonic() - self._last_catalog_refresh < 6 * 60 * 60
        ):
            return
        await self._wait_for_execution_window()
        series = await self.client.get_series_list()
        if not isinstance(series, list):
            raise TypeError("series catalog response must be a list")
        malformed = sum(not isinstance(row, dict) for row in series)
        self._series = {
            str(row.get("ticker")): row for row in series
            if isinstance(row, dict) and row.get("ticker")
        }
        # The durable-market cache is seeded before this public series catalog
        # is available. Reclassify those warm rows now so legacy sports markets
        # cannot leak back into new-opportunity scanning after a restart.
        self._purge_cached_sports_entries()
        short = set(REQUIRED_FIFTEEN_MINUTE_SERIES)
        for ticker, row in self._series.items():
            if is_fifteen_minute_series(row):
                short.add(ticker)
        short.update(self._additional_series)
        self._short_series = sorted(short)
        # Global pagination can spend many iterations in unrelated categories.
        # Give the existing financial specialists a bounded, category-balanced
        # catalog lane, without modifying their entry qualifications.
        financial_groups: dict[str, list[str]] = {}
        now = dt.datetime.now(dt.UTC)
        for ticker, row in self._series.items():
            if ticker in short or self._is_sports_market(row):
                continue
            candidate = MarketState(ticker=ticker, ts=now, yes_bid=None,
                                    yes_ask=None, last=None,
                                    meta={**row, "series_ticker": ticker})
            if _market_domain(candidate) != "financial":
                continue
            category = str(row.get("category") or "Financials").casefold()
            financial_groups.setdefault(category, []).append(ticker)
        for group in financial_groups.values():
            group.sort(key=lambda ticker: (
                not any(word in str(self._series[ticker].get("frequency") or "").lower()
                        for word in ("hour", "day", "daily", "intraday")),
                ticker,
            ))
        self._financial_series = [
            ticker for row in zip_longest(*(financial_groups[k] for k in sorted(financial_groups)))
            for ticker in row if ticker is not None
        ]
        self.report["financial_series"] = len(self._financial_series)
        # Existing sports positions remain monitored through the required
        # position lane; sports are not scanned for new opportunities.
        self._sports_series = []
        self._last_catalog_refresh = time.monotonic()
        self._catalog_retry_at = 0.0
        self._catalog_failures = 0
        self.report["short_series"] = len(self._short_series)
        self.report["sports_series"] = 0
        self.report["malformed_series_rows"] = malformed
        self.report.pop("catalog_error", None)

    def _page_succeeded(self) -> None:
        self._last_successful_page_at = dt.datetime.now(dt.UTC).isoformat()
        self._consecutive_page_failures = 0

    def _page_failed(self, error: Exception) -> None:
        self._consecutive_page_failures += 1
        self.report["last_page_error"] = type(error).__name__

    def _prepare_market(self, market: dict) -> tuple[dict | None, str]:
        ticker = str(market.get("ticker") or "")
        if not ticker:
            return None, "missing_ticker"
        series_ticker = str(market.get("series_ticker") or ticker.split("-", 1)[0])
        series = self._series.get(series_ticker, {})
        market["series_ticker"] = series_ticker
        short = (
            series_ticker.upper() in REQUIRED_FIFTEEN_MINUTE_SERIES
            or is_fifteen_minute_market(market, series)
            or _duration_minutes(market) == 15
        )
        configured = series_ticker.upper() in self._additional_series
        sports_kind = sports_market_kind(market, series)
        category = series.get("category") or market.get("category") or "Other"
        market["_paper_category"] = str(category)
        market["_paper_market_type"] = sports_kind or ("15_minute" if short else "general")
        market["_paper_duration_bucket"] = _duration_bucket(market, short=short)
        now_ts = int(time.time())
        status = str(market.get("status") or "open").lower()
        open_ts = _iso_to_ts(market.get("open_time"))
        close_ts = _iso_to_ts(market_close_time(market))
        preopen = status in ("unopened", "initialized", "pending") or (
            status in ("open", "active") and open_ts is not None and open_ts > now_ts
        )
        if preopen and (close_ts is None or close_ts > now_ts):
            first_seen = False
            if not (self.storage_monitor and self.storage_monitor.collection_throttled):
                first_seen = state.record_upcoming_market(self.conn, market)
            if first_seen and ticker not in self._announced_upcoming:
                log.info(
                    "PREMARKET candidate ticker=%s category=%s name=%s open_time=%s close_time=%s "
                    "source=Kalshi public catalog external_futures_news_context=unavailable reason=upcoming market watch only",
                    ticker, market["_paper_category"],
                    str(market.get("title") or market.get("subtitle") or ticker)[:120],
                    market.get("open_time") or "unknown", market.get("close_time") or "unknown",
                )
                self._announced_upcoming.add(ticker)
            return None, "upcoming"
        if status not in ("open", "active"):
            return None, "not_open"
        if close_ts is not None and close_ts <= now_ts:
            return None, "expired"
        market["_paper_newly_opened"] = bool(
            state.mark_upcoming_market_open(self.conn, ticker)
            or (open_ts is not None and 0 <= now_ts - open_ts <= 10 * 60)
        )
        return market, "eligible"

    def _ingest(self, markets: list[dict]) -> Counter:
        counts = Counter()
        execution_tickers: set[str] = set()
        if self._durable_market_count is not None and self._durable_market_count >= self.MAX_DURABLE_MARKET_CACHE:
            try:
                execution_tickers.update(str(row[0]) for row in self.conn.execute(
                    "SELECT ticker FROM bot_positions WHERE mode='paper' AND contracts!=0"
                ).fetchall())
                execution_tickers.update(str(row[0]) for row in self.conn.execute(
                    "SELECT ticker FROM bot_resting_orders"
                ).fetchall())
            except Exception:
                # If the dependency inventory cannot be read, remain fail-closed
                # for ordinary metadata while retaining the in-memory market.
                execution_tickers.clear()
        for raw in markets:
            if not isinstance(raw, dict):
                counts["malformed_market_row"] += 1
                continue
            ticker = str(raw.get("ticker") or "")
            if ticker:
                self._iteration_seen_tickers.add(ticker)
            candidate = dict(raw)
            if self._is_sports_market(candidate) and not self._is_open_position(ticker):
                counts["sports_disabled"] += 1
                self.market_cache.pop(ticker, None)
                self._seen_at.pop(ticker, None)
                self._analysis_times.pop(ticker, None)
                self._deactivate_sports_scan_row(ticker)
                # Do not cache, announce, persist, or promote sports discovery
                # rows. Existing positions are loaded from durable state below.
                continue
            market, reason = self._prepare_market(candidate)
            counts[reason] += 1
            if ticker:
                details = market if market is not None else candidate
                category = str(details.get("_paper_category") or details.get("category") or "Other")[:80]
                duration = str(details.get("_paper_duration_bucket") or "unknown")
                self._record_scan_state(ticker, details, reason=reason, now=time.time())
                previous = self._iteration_ticker_meta.get(ticker)
                rank = {"eligible": 3, "upcoming": 2}
                if previous is None or rank.get(reason, 1) >= rank.get(previous.get("status"), 1):
                    self._iteration_ticker_meta[ticker] = {
                        "category": category, "duration_bucket": duration,
                        "status": reason, "reason": reason if reason != "eligible" else None,
                    }
            if ticker and reason == "upcoming":
                self._iteration_upcoming_tickers.add(ticker)
            if ticker and market is not None:
                self._iteration_eligible_tickers.add(ticker)
            if market is None:
                if reason in ("expired", "not_open") and ticker:
                    self.market_cache.pop(ticker, None)
                    self._seen_at.pop(ticker, None)
                    self._analysis_times.pop(ticker, None)
                continue
            self.market_cache[ticker] = market
            self._seen_at[ticker] = time.time()
            # At 85% volume use fresh pages in-memory and stop raw cache
            # writes. Independently cap the durable catalog: the public feed
            # can rotate through far more markets than paper trading can use,
            # and raw descriptions are not learning/accounting records.
            if not (self.storage_monitor and self.storage_monitor.collection_throttled):
                stored = self.conn.execute(
                    "SELECT status,result,fetched_at FROM markets WHERE ticker=?", (ticker,),
                ).fetchone()
                persist_due = stored is None
                if stored is not None:
                    # Preserve status/result changes immediately; otherwise
                    # market pages stay fresh in memory and disk cache refreshes
                    # at most every six hours to avoid quote-churn writes.
                    stale_before = (dt.datetime.now(dt.UTC) - dt.timedelta(hours=6)).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                    persist_due = (
                        str(stored["status"] or "") != str(market.get("status") or "")
                        or str(stored["result"] or "") != str(market.get("result") or "")
                        or not stored["fetched_at"]
                        or str(stored["fetched_at"]) < stale_before
                    )
                if persist_due and stored is None:
                    durable_count = self._refresh_durable_market_count()
                    if (durable_count is None or durable_count >= self.MAX_DURABLE_MARKET_CACHE) \
                            and ticker not in execution_tickers:
                        counts["market_cache_write_skipped_capacity"] += 1
                        continue
                    if ticker in execution_tickers:
                        counts["market_cache_persisted_for_execution_dependency"] += 1
                if persist_due:
                    upsert_market(self.conn, market, market["series_ticker"])
                    if stored is None and self._durable_market_count is not None:
                        self._durable_market_count += 1
                    counts["market_cache_persisted"] += 1
                else:
                    counts["market_cache_write_skipped_unchanged"] += 1
        self.conn.commit()
        self._prune_scan_state()
        self.conn.commit()
        return counts

    async def _get_series_page(self, ticker: str, status: str) -> Counter:
        key = (ticker, status)
        now = time.monotonic()
        if now < self._series_next_due.get(key, 0.0):
            return Counter()
        await self._wait_for_execution_window()
        response = await self.client.get_markets(
            series_ticker=ticker, status=status, limit=1000,
            cursor=self._series_cursors.get(key),
        )
        markets, cursor = _market_page(response, f"series:{ticker}:{status}")
        self._page_succeeded()
        self._series_cursors[key] = cursor or None
        # Continue paginating immediately, but do not poll a completed series
        # page every five-second scanner loop. New short contracts are still
        # discovered within this bounded refresh interval.
        self._series_next_due[key] = 0.0 if cursor else time.monotonic() + 15.0
        self._save_cursors()
        return self._ingest(markets)

    async def _scan_priority(self) -> Counter:
        counts = Counter()
        # BTC and ETH are always refreshed before any slower discovery lane.
        for ticker in sorted(REQUIRED_FIFTEEN_MINUTE_SERIES):
            for status in ("open", "unopened"):
                try:
                    counts.update(await self._get_series_page(ticker, status))
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    counts[f"request_error:{type(exc).__name__}"] += 1
                    self._page_failed(exc)
                    # A cursor rejected by the API must not pin BTC/ETH or a
                    # rotating series on the same failing page forever.
                    self._series_cursors.pop((ticker, status), None)
                    self._log_error_once_per_minute(f"priority:{ticker}", "warning",
                                                    "priority series scan failed for %s (%s)",
                                                    ticker, type(exc).__name__)

        others = [ticker for ticker in self._short_series if ticker not in REQUIRED_FIFTEEN_MINUTE_SERIES]
        if others:
            start = self._short_offset % len(others)
            batch = [others[(start + i) % len(others)] for i in range(min(self.short_batch, len(others)))]
            self._short_offset = (start + len(batch)) % len(others)
            for ticker in batch:
                for status in ("open", "unopened"):
                    try:
                        counts.update(await self._get_series_page(ticker, status))
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        counts[f"request_error:{type(exc).__name__}"] += 1
                        self._page_failed(exc)
                        self._series_cursors.pop((ticker, status), None)
                        self._log_error_once_per_minute(f"short:{ticker}", "warning",
                                                        "15-minute series scan failed for %s (%s)",
                                                        ticker, type(exc).__name__)
        self._save_cursors()
        return counts

    async def _scan_financial_rotation(self) -> Counter:
        """Bound targeted financial discovery to four public pages per pass."""
        counts = Counter()
        rows = self._financial_series
        if not rows:
            return counts
        for _ in range(min(4, len(rows))):
            ticker = rows[self._financial_offset % len(rows)]
            self._financial_offset = (self._financial_offset + 1) % len(rows)
            try:
                counts.update(await self._get_series_page(ticker, "open"))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                counts[f"request_error:{type(exc).__name__}"] += 1
                self._page_failed(exc)
                self._series_cursors.pop((ticker, "open"), None)
                self._log_error_once_per_minute(f"financial:{ticker}", "warning",
                                                "financial series discovery failed for %s (%s)",
                                                ticker, type(exc).__name__)
        return counts

    async def _scan_sports_rotation(self) -> Counter:
        counts = Counter()
        if not self._sports_series:
            return counts
        start = self._sports_offset % len(self._sports_series)
        batch = [self._sports_series[(start + i) % len(self._sports_series)]
                 for i in range(min(self.sports_batch, len(self._sports_series)))]
        self._sports_offset = (start + len(batch)) % len(self._sports_series)
        for ticker in batch:
            if time.monotonic() < self._sports_next_due.get(ticker, 0.0):
                continue
            try:
                await self._wait_for_execution_window()
                response = await self.client.get_markets(
                    series_ticker=ticker, status="open", limit=1000,
                    cursor=self._sports_cursors.get(ticker),
                )
                markets, next_cursor = _market_page(response, f"sports:{ticker}")
                self._page_succeeded()
                self._sports_cursors[ticker] = next_cursor
                if not next_cursor:
                    self._sports_cursors[ticker] = None
                    self._sports_next_due[ticker] = time.monotonic() + 15.0
                else:
                    self._sports_next_due[ticker] = 0.0
                self._save_cursors()
                counts.update(self._ingest(markets))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                counts[f"request_error:{type(exc).__name__}"] += 1
                self._page_failed(exc)
                self._sports_cursors.pop(ticker, None)
                self._log_error_once_per_minute(f"sports:{ticker}", "warning",
                                                "rotating sports scan failed for %s (%s)",
                                                ticker, type(exc).__name__)
        self._save_cursors()
        return counts

    async def _scan_global_page(self) -> Counter:
        counts = Counter()
        if time.monotonic() < self._global_next_due:
            return counts
        try:
            await self._wait_for_execution_window()
            response = await self.client.get_markets(
                status="open", limit=1000, cursor=self._global_cursor, mve_filter="exclude",
            )
            markets, cursor = _market_page(response, "global")
            self._page_succeeded()
            self._global_cursor = cursor or None
            self._global_next_due = 0.0 if cursor else time.monotonic() + 10.0
            state.set_status(self.conn, "market_discovery_non_mve_cursor", self._global_cursor or "")
            counts.update(self._ingest(markets))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A stale cursor is recoverable. Retry from the first page later.
            self._global_cursor = None
            self._global_next_due = time.monotonic() + 5.0
            self._page_failed(exc)
            state.set_status(self.conn, "market_discovery_non_mve_cursor", "")
            counts[f"request_error:{type(exc).__name__}"] += 1
            self._log_error_once_per_minute("broad", "warning",
                                            "rotating broad market scan failed (%s); cursor reset",
                                            type(exc).__name__)
        return counts

    async def _scan_global_upcoming(self) -> Counter:
        counts = Counter()
        now = time.monotonic()
        if now - self._last_upcoming_scan < 300:
            return counts
        self._last_upcoming_scan = now
        try:
            await self._wait_for_execution_window()
            response = await self.client.get_markets(
                status="unopened", limit=1000, cursor=self._upcoming_cursor,
            )
            markets, cursor = _market_page(response, "upcoming")
            self._page_succeeded()
            counts.update(self._ingest(markets))
            self._upcoming_cursor = cursor or None
            state.set_status(self.conn, "market_discovery_upcoming_cursor", self._upcoming_cursor or "")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._upcoming_cursor = None
            self._page_failed(exc)
            state.set_status(self.conn, "market_discovery_upcoming_cursor", "")
            counts[f"request_error:{type(exc).__name__}"] += 1
            self._log_error_once_per_minute("upcoming", "warning",
                                            "upcoming market scan failed (%s)", type(exc).__name__)
        return counts

    def _prune(self) -> None:
        now = time.time()
        inactive = []
        for ticker, market in list(self.market_cache.items()):
            close_ts = _iso_to_ts(market_close_time(market))
            age = now - self._seen_at.get(ticker, 0.0)
            if (close_ts is not None and close_ts <= int(now)) or age > 6 * 60 * 60:
                self.market_cache.pop(ticker, None)
                self._seen_at.pop(ticker, None)
                inactive.append(("expired" if close_ts is not None and close_ts <= int(now)
                                 else "stale_cache", now, ticker))
        if inactive:
            self.conn.executemany(
                "UPDATE bot_market_scan_state SET active=0,rejection_reason=?,updated_at=? WHERE ticker=?",
                inactive,
            )
            for _, _, ticker in inactive:
                self._analysis_times.pop(ticker, None)
        evicted = 0
        evicted_tickers = []
        if len(self.market_cache) > self.MAX_MARKET_CACHE:
            protected = set()
            try:
                protected.update(str(row[0]) for row in self.conn.execute(
                    "SELECT ticker FROM bot_positions WHERE mode='paper' AND contracts!=0"
                ).fetchall())
                if self.conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bot_resting_orders'"
                ).fetchone():
                    protected.update(str(row[0]) for row in self.conn.execute(
                        "SELECT ticker FROM bot_resting_orders"
                    ).fetchall())
            except Exception:
                # Existing positions are still returned by cycle_batch from
                # durable state even if cache pruning cannot read this helper.
                pass

            def priority(item):
                ticker, market = item
                kind = str(market.get("_paper_market_type") or "")
                return (
                    0 if ticker in protected else 1,
                    0 if kind == "15_minute" else 1,
                    0 if _financial_priority_market(market) else 1,
                    1 if str(market.get("_paper_category") or market.get("category") or "").strip().lower() == "exotics" else 0,
                    0 if market.get("_paper_newly_opened") else 1,
                    -self._seen_at.get(ticker, 0.0),
                    -_safe_volume(market),
                )

            keep = {ticker for ticker, _ in sorted(self.market_cache.items(), key=priority)
                    [:self.MAX_MARKET_CACHE]}
            for ticker in tuple(self.market_cache):
                if ticker not in keep:
                    self.market_cache.pop(ticker, None)
                    self._seen_at.pop(ticker, None)
                    self._analysis_times.pop(ticker, None)
                    evicted_tickers.append(ticker)
                    evicted += 1
        if evicted_tickers:
            # Keep the in-memory freshness index aligned with the bounded market
            # cache; otherwise every rotated-out ticker remains resident until
            # process restart and is reloaded from active scan-state rows.
            self.conn.executemany(
                "UPDATE bot_market_scan_state SET active=0,rejection_reason='memory_cache_evicted',"
                "updated_at=? WHERE ticker=?",
                ((now, ticker) for ticker in evicted_tickers),
            )
        self.report["cache_evicted_over_limit"] = evicted
        self.report["cache_markets"] = len(self.market_cache)

    async def run(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            started = time.monotonic()
            counts = Counter()
            self._iteration_seen_tickers.clear()
            self._iteration_eligible_tickers.clear()
            self._iteration_upcoming_tickers.clear()
            self._iteration_ticker_meta.clear()
            try:
                try:
                    await self._refresh_series_catalog()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # A bad/inaccessible broad series catalog must not disable
                    # the hard-coded BTC/ETH priority lane or cached markets.
                    self.report["catalog_error"] = type(exc).__name__
                    self._catalog_failures = min(10, self._catalog_failures + 1)
                    self._catalog_retry_at = time.monotonic() + min(
                        15 * 60, 15 * (2 ** (self._catalog_failures - 1)),
                    )
                    self._log_error_once_per_minute("catalog", "exception",
                                                    "market series catalog refresh failed; continuing priority scans",
                                                    exc_info=True)
                counts.update(await self._scan_priority())
                counts.update(await self._scan_financial_rotation())
                counts.update(await self._scan_global_page())
                counts.update(await self._scan_global_upcoming())
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._log_error_once_per_minute("iteration", "exception",
                                                "incremental market discovery iteration failed",
                                                exc_info=True)
                self.report["last_error"] = type(exc).__name__
                counts[f"iteration_error:{type(exc).__name__}"] += 1
            self._prune()
            self._iteration += 1
            self._save_cursors()
            try:
                upcoming_count = int(self.conn.execute(
                    "SELECT COUNT(*) FROM bot_upcoming_markets WHERE opened_at IS NULL AND status IN ('unopened','initialized','pending')"
                ).fetchone()[0])
            except Exception:
                upcoming_count = None
            lane_coverage: dict[str, dict[str, int]] = {}
            for item in self._iteration_ticker_meta.values():
                key = f"{item['category']}|{item['duration_bucket']}"
                slot = lane_coverage.setdefault(key, {
                    "discovered": 0, "eligible": 0, "upcoming": 0, "rejected": 0,
                })
                slot["discovered"] += 1
                slot[item["status"] if item["status"] in ("eligible", "upcoming") else "rejected"] += 1
            now_ts = time.time()
            self.report.update({
                "iteration": self._iteration,
                "cache_markets": len(self.market_cache),
                "eligible_cached_markets": len(self.market_cache),
                "category_counts": dict(Counter(
                    str(market.get("_paper_category") or "Other")
                    for market in self.market_cache.values()
                )),
                "market_type_counts": dict(Counter(
                    str(market.get("_paper_market_type") or "general")
                    for market in self.market_cache.values()
                )),
                "duration_counts": dict(Counter(
                    str(market.get("_paper_duration_bucket") or "unknown")
                    for market in self.market_cache.values()
                )),
                "market_coverage_last_iteration": lane_coverage,
                "market_scan_coverage": self._coverage_report(now_ts),
                "rows_seen_last_iteration": sum(counts[key] for key in (
                    "eligible", "upcoming", "unsupported_market_type", "not_open", "expired",
                    "missing_ticker", "malformed_market_row",
                )),
                "unique_discovered_last_iteration": len(self._iteration_seen_tickers),
                "total_discovered_last_iteration": len(self._iteration_seen_tickers),
                "filtered_last_iteration": sum(counts[key] for key in (
                    "upcoming", "unsupported_market_type", "not_open", "expired",
                    "missing_ticker", "malformed_market_row", "sports_disabled",
                )),
                "sports_disabled_last_iteration": counts["sports_disabled"],
                "eligible_last_iteration": len(self._iteration_eligible_tickers),
                "upcoming_last_iteration": len(self._iteration_upcoming_tickers),
                "upcoming_watchlist_count": upcoming_count,
                "short_series": len(self._short_series),
                "sports_series": len(self._sports_series),
                "priority_offset": self._short_offset,
                "sports_offset": self._sports_offset,
                "last_scan_counts": dict(counts),
                "last_scan_seconds": round(time.monotonic() - started, 3),
                "last_scan_at": dt.datetime.now(dt.UTC).isoformat(),
                "last_successful_page_at": self._last_successful_page_at,
                "consecutive_page_failures": self._consecutive_page_failures,
                "health": (
                    "healthy" if self._last_successful_page_at and self._consecutive_page_failures == 0
                    else "degraded" if self._last_successful_page_at
                    else "stale"
                ),
                "api_requests": dict(getattr(self.client, "request_stats", {})),
            })
            state.set_status(self.conn, "incremental_market_discovery", json.dumps(self.report, sort_keys=True))
            self.conn.commit()
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                pass

    async def _wait_for_execution_window(self) -> None:
        while getattr(self.client, "discovery_paused", False):
            await asyncio.sleep(0.1)

    def cycle_batch(self, required_tickers: set[str], limit: int = 40) -> list[dict]:
        """Interleave required position books with rotating entry candidates.

        A bounded quote window must not be consumed by a large held portfolio.
        The independent position monitor continues to cover every held ticker.
        """
        required = []
        for ticker in sorted(required_tickers):
            market = self.market_cache.get(ticker)
            if market is None:
                row = self.conn.execute("SELECT raw FROM markets WHERE ticker=?", (ticker,)).fetchone()
                try:
                    market = decode_market_payload(row["raw"]) if row and row["raw"] else {"ticker": ticker}
                except (TypeError, ValueError):
                    market = {"ticker": ticker}
                market["_paper_position_only"] = True
            elif self._is_open_position(ticker):
                self._persist_position_market(ticker, market)
            required.append(dict(market))

        now = dt.datetime.now(dt.UTC)
        rest = [m for ticker, m in self.market_cache.items()
                if ticker not in required_tickers and market_accepts_entries(m, now)]
        urgent = [m for m in rest if m.get("_paper_market_type") == "15_minute"]
        slow = [m for m in rest if m.get("_paper_market_type") != "15_minute"]
        # Exotic listings are not entry candidates for the financial competition.
        # Required position quotes remain untouched above.
        financial_slow = [m for m in slow if _financial_priority_market(m)]
        if financial_slow or urgent:
            slow = financial_slow
        urgent.sort(key=lambda m: (
            not bool(m.get("_paper_newly_opened")),
            m.get("_paper_market_type") != "15_minute",
            not str(m.get("series_ticker", "")).upper().startswith(("KXBTC15M", "KXETH15M")),
            self._analysis_times.get(str(m.get("ticker") or "")) or 0.0,
            -_safe_volume(m),
        ))
        slow.sort(key=lambda m: (
            self._analysis_times.get(str(m.get("ticker") or "")) or 0.0,
            -_safe_volume(m),
        ))
        new_limit = max(1, int(limit))
        urgent_n = min(len(urgent), max(1, int(new_limit * 0.75), new_limit - len(slow)))
        # Reserve the front of the bounded quote window for actual short-duration
        # contracts. Newly discovered long-dated listings must not crowd them out.
        urgent_chosen = self._rotating_slice(urgent, urgent_n, "_urgent_offset")
        urgent_chosen.sort(key=lambda m: (
            not str(m.get("series_ticker") or m.get("ticker") or "").upper().startswith(("KXBTC15M", "KXETH15M", "KXSOL15M", "KXZEC15M")),
            self._analysis_times.get(str(m.get("ticker") or "")) or 0.0,
        ))
        slow_chosen = self._rotating_slice(slow, new_limit - len(urgent_chosen), "_slow_offset")
        # Keep slower categories represented within a truncated quote window,
        # without sacrificing the short-duration priority at the front.
        chosen = []
        for i in range(max((len(urgent_chosen) + 2) // 3, len(slow_chosen))):
            chosen.extend(urgent_chosen[3*i:3*i+3])
            if i < len(slow_chosen):
                chosen.append(slow_chosen[i])
        # Keep a required quote first, but give fresh opportunities a guaranteed
        # early slot even when dozens of positions are open. Rotate the held
        # prefix as well so a truncated cycle does not quote the same holdings.
        if required:
            offset = self._required_offset % len(required)
            required = required[offset:] + required[:offset]
            self._required_offset = (offset + 1) % len(required)
        batch = []
        for i in range(max(len(required), (len(chosen) + 1) // 2)):
            if i < len(required):
                batch.append(required[i])
            batch.extend(chosen[2*i:2*i+2])
        return [dict(market) for market in batch]

    def _is_open_position(self, ticker: str) -> bool:
        try:
            return self.conn.execute(
                "SELECT 1 FROM bot_positions WHERE ticker=? AND mode='paper' AND contracts!=0 "
                "UNION ALL SELECT 1 FROM bot_competition_trades WHERE ticker=? AND status='open' LIMIT 1",
                (ticker, ticker),
            ).fetchone() is not None
        except Exception:
            return False

    def _persist_position_market(self, ticker: str, market: dict) -> bool:
        """Keep actionable close-time metadata for an open paper position.

        The ordinary catalog is deliberately bounded, but its cap must not
        remove metadata needed by position monitoring and time-based decisions.
        Only insert/update when the market row is absent or its close metadata
        is stale/missing, so this does not reintroduce quote-churn writes.
        """
        close_time = market.get("close_time") or market_close_time(market)
        expiration_time = market.get("expiration_time") or market.get("latest_expiration_time")
        try:
            stored = self.conn.execute(
                "SELECT close_time,expiration_time,raw FROM markets WHERE ticker=?", (ticker,),
            ).fetchone()
            stored_payload = {}
            if stored is not None:
                try:
                    stored_payload = decode_market_payload(stored["raw"]) or {}
                except (TypeError, ValueError, json.JSONDecodeError):
                    stored_payload = {}
            has_category = bool(
                stored_payload.get("_paper_category") or stored_payload.get("category")
            )
            incoming_category = market.get("_paper_category") or market.get("category")
            if stored is not None and (
                (not close_time or str(stored["close_time"] or "") == str(close_time))
                and (not expiration_time or str(stored["expiration_time"] or "") == str(expiration_time))
                and (has_category or not incoming_category)
            ):
                return False
            from kalshi_bot.data.collector import upsert_market

            payload = dict(market)
            if close_time:
                payload["close_time"] = close_time
            if expiration_time:
                payload["expiration_time"] = expiration_time
            series_ticker = str(payload.get("series_ticker") or ticker.split("-", 1)[0])
            upsert_market(self.conn, payload, series_ticker)
            self.conn.commit()
            return True
        except Exception as exc:
            self._log_error_once_per_minute(
                f"position-metadata:{ticker}", "warning",
                "could not persist active paper position market metadata for %s (%s)",
                ticker, type(exc).__name__,
            )
            return False

    def _rotating_slice(self, rows: list[dict], count: int, cursor_name: str) -> list[dict]:
        if not rows or count <= 0:
            return []
        offset = getattr(self, cursor_name) % len(rows)
        n = min(count, len(rows))
        out = [rows[(offset + i) % len(rows)] for i in range(n)]
        setattr(self, cursor_name, (offset + n) % len(rows))
        return out

