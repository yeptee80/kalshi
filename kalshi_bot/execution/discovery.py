"""Incremental, paper-only market discovery cache.

The execution loop reads this cache without awaiting a catalog scan. Discovery
refreshes the highest-priority 15-minute series first, then rotates through
sports series and one page of the broad market catalog at a time.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import time
from collections import Counter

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
from kalshi_bot.execution.util import market_close_time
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


class IncrementalMarketDiscovery:
    # API pages may expose six figures of simultaneously open long-dated
    # contracts. Keeping every decoded object in RAM is unnecessary: pages
    # continue rotating and position tickers are loaded independently.
    MAX_MARKET_CACHE = 20_000
    MAX_DURABLE_MARKET_CACHE = MARKET_CACHE_LIMIT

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
        self._short_offset = 0
        self._sports_offset = 0
        self._global_cursor = state.get_status(conn, "market_discovery_cursor", "") or None
        self._upcoming_cursor = state.get_status(conn, "market_discovery_upcoming_cursor", "") or None
        self._series_cursors = self._load_cursor_map("market_discovery_series_cursors", tuple_key=True)
        self._sports_cursors = self._load_cursor_map("market_discovery_sports_cursors")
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
        self._durable_market_count_checked = 0.0
        self._durable_market_count: int | None = None
        self._refresh_durable_market_count(force=True)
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
                if not ticker:
                    continue
                close_ts = _iso_to_ts(market_close_time(market))
                if close_ts is not None and close_ts <= now_ts:
                    continue
                market["_paper_newly_opened"] = False
                self.market_cache[ticker] = market
                self._seen_at[ticker] = time.time()
                loaded += 1
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        self.report["cache_markets"] = len(self.market_cache)
        return loaded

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
        short = set(REQUIRED_FIFTEEN_MINUTE_SERIES)
        sports = set()
        for ticker, row in self._series.items():
            if is_fifteen_minute_series(row):
                short.add(ticker)
            category = str(row.get("category") or "").lower()
            if category == "sports" or ticker.upper().startswith(SPORTS_SERIES_PREFIXES):
                sports.add(ticker)
        short.update(self._additional_series)
        self._short_series = sorted(short)
        self._sports_series = sorted(sports)
        self._last_catalog_refresh = time.monotonic()
        self._catalog_retry_at = 0.0
        self._catalog_failures = 0
        self.report["short_series"] = len(self._short_series)
        self.report["sports_series"] = len(self._sports_series)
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
            market, reason = self._prepare_market(dict(raw))
            counts[reason] += 1
            if ticker and reason == "upcoming":
                self._iteration_upcoming_tickers.add(ticker)
            if ticker and market is not None:
                self._iteration_eligible_tickers.add(ticker)
            if market is None:
                if reason in ("expired", "not_open") and ticker:
                    self.market_cache.pop(ticker, None)
                    self._seen_at.pop(ticker, None)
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
        return counts

    async def _get_series_page(self, ticker: str, status: str) -> Counter:
        await self._wait_for_execution_window()
        key = (ticker, status)
        response = await self.client.get_markets(
            series_ticker=ticker, status=status, limit=1000,
            cursor=self._series_cursors.get(key),
        )
        markets, cursor = _market_page(response, f"series:{ticker}:{status}")
        self._page_succeeded()
        self._series_cursors[key] = cursor or None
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

    async def _scan_sports_rotation(self) -> Counter:
        counts = Counter()
        if not self._sports_series:
            return counts
        start = self._sports_offset % len(self._sports_series)
        batch = [self._sports_series[(start + i) % len(self._sports_series)]
                 for i in range(min(self.sports_batch, len(self._sports_series)))]
        self._sports_offset = (start + len(batch)) % len(self._sports_series)
        for ticker in batch:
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
        try:
            await self._wait_for_execution_window()
            response = await self.client.get_markets(
                status="open", limit=1000, cursor=self._global_cursor,
            )
            markets, cursor = _market_page(response, "global")
            self._page_succeeded()
            self._global_cursor = cursor or None
            state.set_status(self.conn, "market_discovery_cursor", self._global_cursor or "")
            counts.update(self._ingest(markets))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A stale cursor is recoverable. Retry from the first page later.
            self._global_cursor = None
            self._page_failed(exc)
            state.set_status(self.conn, "market_discovery_cursor", "")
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
        for ticker, market in list(self.market_cache.items()):
            close_ts = _iso_to_ts(market_close_time(market))
            age = now - self._seen_at.get(ticker, 0.0)
            if (close_ts is not None and close_ts <= int(now)) or age > 6 * 60 * 60:
                self.market_cache.pop(ticker, None)
                self._seen_at.pop(ticker, None)
        evicted = 0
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
                    evicted += 1
        self.report["cache_evicted_over_limit"] = evicted
        self.report["cache_markets"] = len(self.market_cache)

    async def run(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            started = time.monotonic()
            counts = Counter()
            self._iteration_seen_tickers.clear()
            self._iteration_eligible_tickers.clear()
            self._iteration_upcoming_tickers.clear()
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
                counts.update(await self._scan_sports_rotation())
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
                "rows_seen_last_iteration": sum(counts[key] for key in (
                    "eligible", "upcoming", "unsupported_market_type", "not_open", "expired",
                    "missing_ticker", "malformed_market_row",
                )),
                "unique_discovered_last_iteration": len(self._iteration_seen_tickers),
                "total_discovered_last_iteration": len(self._iteration_seen_tickers),
                "filtered_last_iteration": sum(counts[key] for key in (
                    "upcoming", "unsupported_market_type", "not_open", "expired",
                    "missing_ticker", "malformed_market_row",
                )),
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
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                pass

    async def _wait_for_execution_window(self) -> None:
        while getattr(self.client, "discovery_paused", False):
            await asyncio.sleep(0.1)

    def cycle_batch(self, required_tickers: set[str], limit: int = 40) -> list[dict]:
        """Return required position books first, then rotating discovery batches."""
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

        rest = [dict(m) for ticker, m in self.market_cache.items() if ticker not in required_tickers]
        urgent = [m for m in rest if m.get("_paper_newly_opened") or m.get("_paper_market_type") == "15_minute"]
        slow = [m for m in rest if m not in urgent]
        urgent.sort(key=lambda m: (
            not bool(m.get("_paper_newly_opened")),
            m.get("_paper_market_type") != "15_minute",
            not str(m.get("series_ticker", "")).upper().startswith(("KXBTC15M", "KXETH15M")),
            -float(m.get("volume_fp") or m.get("volume") or 0),
        ))
        slow.sort(key=lambda m: -float(m.get("volume_fp") or m.get("volume") or 0))
        new_limit = max(1, int(limit))
        urgent_n = min(len(urgent), max(1, int(new_limit * 0.75)))
        chosen = self._rotating_slice(urgent, urgent_n, "_urgent_offset")
        chosen.extend(self._rotating_slice(slow, new_limit - len(chosen), "_slow_offset"))
        return required + chosen

    def _is_open_position(self, ticker: str) -> bool:
        try:
            return self.conn.execute(
                "SELECT 1 FROM bot_positions WHERE ticker=? AND mode='paper' AND contracts!=0 LIMIT 1",
                (ticker,),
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

