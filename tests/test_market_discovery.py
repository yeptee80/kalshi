from __future__ import annotations

import datetime as dt
from collections import Counter

import pytest

from kalshi_bot.data.collector import discover_fifteen_minute_markets, is_fifteen_minute_series
from kalshi_bot.execution import state


class PagedMarketClient:
    def __init__(self):
        self.last_market_discovery_report = None
        self.requests = []

    async def get_series_list(self):
        return [
            {"ticker": "KXBTC15M", "title": "Bitcoin 15 Minute", "category": "Crypto"},
            {"ticker": "KXETH15M", "frequency": "15m", "category": "Crypto"},
            {"ticker": "KXNFLGAME", "category": "Sports"},
        ]

    async def get_markets(self, *, series_ticker=None, status=None, min_close_ts=None,
                          max_close_ts=None, limit=1000, cursor=None, mve_filter=None):
        self.requests.append((series_ticker, cursor))
        if series_ticker == "KXBTC15M":
            return {"markets": [market("KXBTC15M-BTC-YES"), market("KXBTC15M-BTC-NO")], "cursor": None}
        if series_ticker == "KXETH15M":
            return {"markets": [market("KXETH15M-ETH-YES")], "cursor": None}
        if cursor is None:
            return {"markets": [market("KXOTHER-EVENT", "General open market")], "cursor": "page-2"}
        return {"markets": [market("KXBTC15M-BTC-YES"), market("KXNFLGAME-EVENT", "Football game winner")], "cursor": None}


def market(ticker, title="Bitcoin price in 15 minutes"):
    return {"ticker": ticker, "series_ticker": ticker.split("-", 1)[0],
            "title": title, "status": "open", "close_time": "2099-01-01T00:00:00Z",
            "volume_fp": "100"}


@pytest.mark.asyncio
async def test_discovery_paginates_and_restores_targeted_btc_eth_series():
    client = PagedMarketClient()
    results = await discover_fifteen_minute_markets(client, include_supported_sports=True)
    by_ticker = {item["ticker"]: item for item in results}
    report = client.last_market_discovery_report

    assert report["total_discovered"] == 5
    assert report["filtered"] == 4
    assert report["eligible"] == 4
    assert report["rejection_reasons"]["not_short_interval_or_supported_sports"] == 1
    assert by_ticker["KXBTC15M-BTC-NO"]["_paper_market_type"] == "15_minute"
    assert by_ticker["KXETH15M-ETH-YES"]["_paper_market_type"] == "15_minute"
    assert by_ticker["KXNFLGAME-EVENT"]["_paper_market_type"] == "moneyline"
    assert report["global_pages"] == 2
    assert report["targeted_series_pages"] == 8
    assert report["targeted_series_count"] == 5
    assert report["close_window_pages"] == 2
    assert report["close_window_page_limit_hit"] is False
    assert ("KXBTC15M", None) in client.requests
    assert ("KXETH15M", None) in client.requests
    assert ("KXNFLGAME", None) in client.requests


def test_series_detection_uses_original_series_ticker_and_frequency_metadata():
    assert is_fifteen_minute_series({"ticker": "KXBTC15M"})
    assert is_fifteen_minute_series({"ticker": "KXTEST", "frequency": "Every 15 minutes"})
    assert not is_fifteen_minute_series({"ticker": "KXTEST", "frequency": "Daily"})


def test_incremental_discovery_keeps_all_categories_and_premarket_rows(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "all-categories.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), conn)
    categories = {
        "KXSTOCK": "Financial", "KXINDEX": "Financial", "KXCOM": "Commodities",
        "KXWEATHER": "Climate and Weather", "KXECON": "Economics", "KXBTC15M": "Crypto",
    }
    discovery._series = {ticker: {"ticker": ticker, "category": category}
                        for ticker, category in categories.items()}
    rows = [market(f"{ticker}-OPEN", f"{category} contract") | {"series_ticker": ticker}
            for ticker, category in categories.items()]
    counts = discovery._ingest(rows)

    assert counts["eligible"] == len(categories)
    assert {item["_paper_category"] for item in discovery.market_cache.values()} == set(categories.values())
    assert all(item["_paper_market_type"] == "general" for item in discovery.market_cache.values()
               if item["series_ticker"] != "KXBTC15M")
    assert discovery.market_cache["KXBTC15M-OPEN"]["_paper_market_type"] == "15_minute"

    upcoming = market("KXSTOCK-NEXT", "Upcoming stock market") | {
        "series_ticker": "KXSTOCK", "status": "unopened",
        "open_time": "2099-01-01T09:30:00Z", "close_time": "2099-01-01T16:00:00Z",
    }
    prepared, reason = discovery._prepare_market(upcoming)
    assert prepared is None and reason == "upcoming"
    assert conn.execute("SELECT COUNT(*) FROM bot_upcoming_markets WHERE ticker='KXSTOCK-NEXT'").fetchone()[0] == 1
    conn.close()


def test_incremental_discovery_bounds_large_in_memory_cache_and_preserves_positions(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "bounded-discovery.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), conn)
    discovery.MAX_MARKET_CACHE = 3
    discovery.market_cache = {
        "KXGENERAL-1": {"ticker": "KXGENERAL-1", "_paper_market_type": "general"},
        "KXBTC15M-1": {"ticker": "KXBTC15M-1", "_paper_market_type": "15_minute"},
        "KXSPORTS-1": {"ticker": "KXSPORTS-1", "_paper_market_type": "moneyline"},
        "KXGENERAL-2": {"ticker": "KXGENERAL-2", "_paper_market_type": "general"},
    }
    now = __import__("time").time()
    discovery._seen_at = {ticker: now - i for i, ticker in enumerate(discovery.market_cache)}
    conn.execute(
        "INSERT INTO bot_positions(ticker,mode,contracts,avg_price,strategy,updated_at) VALUES(?,?,?,?,?,?)",
        ("KXGENERAL-1", "paper", 1, .5, "test", dt.datetime.now(dt.UTC).isoformat()),
    )
    conn.commit()
    discovery._prune()
    assert len(discovery.market_cache) == 3
    assert "KXGENERAL-1" in discovery.market_cache
    assert "KXBTC15M-1" in discovery.market_cache
    assert discovery.report["cache_evicted_over_limit"] == 1
    conn.close()


def test_incremental_discovery_keeps_routine_market_refreshes_in_memory(tmp_path):
    from kalshi_bot.data.store import decode_market_payload
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "memory-market-refresh.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), conn)
    original = market("KXBTC15M-FRESH")
    assert discovery._ingest([original])["market_cache_persisted"] == 1
    persisted = conn.execute("SELECT raw FROM markets WHERE ticker=?", (original["ticker"],)).fetchone()[0]
    updated = {**original, "title": "Fresh in-memory quote metadata"}
    counts = discovery._ingest([updated])
    assert counts["market_cache_write_skipped_unchanged"] == 1
    assert decode_market_payload(conn.execute(
        "SELECT raw FROM markets WHERE ticker=?", (original["ticker"],),
    ).fetchone()[0]) == decode_market_payload(persisted)
    assert discovery.market_cache[original["ticker"]]["title"] == "Fresh in-memory quote metadata"
    changed_result = {**updated, "result": "no"}
    assert discovery._ingest([changed_result])["market_cache_persisted"] == 1
    conn.close()


@pytest.mark.asyncio
async def test_catalog_attribute_error_does_not_block_all_crypto_priority_scans(tmp_path):
    conn = state.connect(tmp_path / "catalog-error.db")

    class BrokenCatalogClient:
        def __init__(self):
            self.market_requests = []

        async def get_series_list(self):
            raise AttributeError("catalog shape changed")

        async def get_markets(self, *, series_ticker=None, status=None, limit=1000, cursor=None, mve_filter=None):
            self.market_requests.append((series_ticker, status))
            return {"markets": [], "cursor": None}

    client = BrokenCatalogClient()
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    discovery = IncrementalMarketDiscovery(client, conn)
    assert discovery._sports_cursors == {}
    stop = __import__("asyncio").Event()

    async def stop_after_one_iteration():
        stop.set()
        return Counter()

    discovery._scan_global_upcoming = stop_after_one_iteration
    await discovery.run(stop)

    assert {(ticker, "open") for ticker in ("KXBTC15M", "KXETH15M", "KXSOL15M", "KXZEC15M")} <= set(client.market_requests)
    assert discovery.report["catalog_error"] == "AttributeError"
    conn.close()


@pytest.mark.asyncio
async def test_incremental_scan_report_counts_unique_tickers_across_lanes(tmp_path):
    import asyncio

    conn = state.connect(tmp_path / "unique-discovery.db")

    class Client:
        pass

    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    discovery = IncrementalMarketDiscovery(Client(), conn)
    row = market("KXBTC15M-ONE")
    row["series_ticker"] = "KXBTC15M"
    stop = asyncio.Event()

    async def refresh_catalog():
        return None

    async def duplicate_priority_rows():
        return discovery._ingest([row, row])

    async def duplicate_other_lane():
        return discovery._ingest([row])

    async def finish_iteration():
        stop.set()
        return Counter()

    discovery._refresh_series_catalog = refresh_catalog
    discovery._scan_priority = duplicate_priority_rows
    discovery._scan_sports_rotation = duplicate_other_lane
    discovery._scan_global_page = duplicate_other_lane
    discovery._scan_global_upcoming = finish_iteration

    await discovery.run(stop)

    assert discovery.report["rows_seen_last_iteration"] == 3
    assert discovery.report["unique_discovered_last_iteration"] == 1
    assert discovery.report["eligible_last_iteration"] == 1
    conn.close()


def test_new_sports_markets_are_filtered_but_held_sports_positions_remain_monitored(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "sports-discovery-disabled.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), conn)
    discovery._series["KXNFLGAME"] = {"ticker": "KXNFLGAME", "category": "Sports"}
    sports = market("KXNFLGAME-EXAMPLE", "Football game winner") | {
        "series_ticker": "KXNFLGAME", "category": "Sports",
    }

    counts = discovery._ingest([sports])
    assert counts["sports_disabled"] == 1
    assert sports["ticker"] not in discovery.market_cache
    assert conn.execute("SELECT 1 FROM markets WHERE ticker=?", (sports["ticker"],)).fetchone() is None
    assert conn.execute("SELECT 1 FROM bot_upcoming_markets WHERE ticker=?", (sports["ticker"],)).fetchone() is None

    conn.execute(
        "INSERT INTO bot_positions(ticker,mode,contracts,avg_price,strategy,updated_at) "
        "VALUES(?,?,?,?,?,?)",
        (sports["ticker"], "paper", 2, 0.5, "legacy_sports_position", dt.datetime.now(dt.UTC).isoformat()),
    )
    conn.commit()
    counts = discovery._ingest([sports])
    assert counts["eligible"] == 1
    assert sports["ticker"] in discovery.market_cache
    assert discovery.cycle_batch({sports["ticker"]}, limit=1)[0]["ticker"] == sports["ticker"]
    conn.close()


@pytest.mark.asyncio
async def test_malformed_catalog_rows_are_ignored_not_raised(tmp_path):
    conn = state.connect(tmp_path / "malformed-catalog.db")

    class MalformedCatalogClient:
        async def get_series_list(self):
            return [None, "not-a-series", {"ticker": "KXBTC15M", "category": "Crypto"}]

    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    discovery = IncrementalMarketDiscovery(MalformedCatalogClient(), conn)
    await discovery._refresh_series_catalog()
    assert discovery.report["malformed_series_rows"] == 2
    assert "KXBTC15M" in discovery._short_series
    conn.close()


@pytest.mark.asyncio
async def test_series_catalog_purges_warm_sports_candidates_but_keeps_held_sports(tmp_path):
    import json

    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "warm-sports-cache.db")
    stale = market("KXBUNDESLIGASCORE-EVENT", "Bundesliga match")
    held = market("KXNFLGAME-EVENT", "Football game winner")
    conn.execute(
        "INSERT INTO markets(ticker,status,raw) VALUES(?,?,?)",
        (stale["ticker"], "open", json.dumps(stale)),
    )
    conn.execute(
        "INSERT INTO markets(ticker,status,raw) VALUES(?,?,?)",
        (held["ticker"], "open", json.dumps(held)),
    )
    conn.execute(
        "INSERT INTO bot_positions(ticker,mode,contracts,avg_price,strategy,updated_at) "
        "VALUES(?,?,?,?,?,?)",
        (held["ticker"], "paper", 2, 0.5, "legacy_sports_position", dt.datetime.now(dt.UTC).isoformat()),
    )
    conn.commit()

    class Client:
        async def get_series_list(self):
            return [
                {"ticker": "KXBUNDESLIGASCORE", "category": "Sports"},
                {"ticker": "KXNFLGAME", "category": "Sports"},
            ]

    discovery = IncrementalMarketDiscovery(Client(), conn)
    assert stale["ticker"] in discovery.market_cache  # warmed before category metadata
    await discovery._refresh_series_catalog()

    assert stale["ticker"] not in discovery.market_cache
    assert held["ticker"] in discovery.market_cache
    state_row = conn.execute(
        "SELECT active,rejection_reason FROM bot_market_scan_state WHERE ticker=?",
        (stale["ticker"],),
    ).fetchone()
    assert tuple(state_row) == (0, "sports_entries_disabled")
    assert conn.execute(
        "SELECT contracts FROM bot_positions WHERE ticker=? AND mode='paper'",
        (held["ticker"],),
    ).fetchone()[0] == 2
    conn.close()


@pytest.mark.asyncio
async def test_malformed_market_page_does_not_raise_attribute_error_or_stop_eth_scan(tmp_path):
    conn = state.connect(tmp_path / "malformed-page.db")

    class ShapeChangingClient:
        def __init__(self):
            self.calls = []

        async def get_markets(self, *, series_ticker=None, status=None, limit=1000, cursor=None, mve_filter=None):
            self.calls.append((series_ticker, status))
            if series_ticker == "KXBTC15M":
                return None
            return {"markets": [], "cursor": None}

    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    client = ShapeChangingClient()
    discovery = IncrementalMarketDiscovery(client, conn)
    counts = await discovery._scan_priority()
    assert counts["request_error:TypeError"] >= 2
    assert ("KXETH15M", "open") in client.calls
    assert not any("AttributeError" in key for key in counts)
    conn.close()


@pytest.mark.asyncio
async def test_failed_priority_cursor_resets_and_market_discovery_recovers(tmp_path):
    """A stale BTC pagination cursor cannot strand the 15-minute lane."""
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "stale-cursor-recovery.db")

    class CursorClient:
        def __init__(self):
            self.calls = []
            self.failed_stale_cursor = False

        async def get_markets(self, *, series_ticker=None, status=None, limit=1000, cursor=None, mve_filter=None):
            self.calls.append((series_ticker, status, cursor))
            if series_ticker == "KXBTC15M" and status == "open" and cursor == "stale" and not self.failed_stale_cursor:
                self.failed_stale_cursor = True
                raise TimeoutError("old cursor request timed out")
            if series_ticker == "KXBTC15M" and status == "open" and cursor is None:
                return {"markets": [market("KXBTC15M-RECOVERED")], "cursor": None}
            return {"markets": [], "cursor": None}

    client = CursorClient()
    discovery = IncrementalMarketDiscovery(client, conn)
    discovery._series_cursors[("KXBTC15M", "open")] = "stale"
    await discovery._scan_priority()
    assert ("KXBTC15M", "open") not in discovery._series_cursors
    await discovery._scan_priority()
    assert "KXBTC15M-RECOVERED" in discovery.market_cache
    assert ("KXBTC15M", "open", None) in client.calls
    conn.close()


def test_expired_cache_entries_are_removed_and_fresh_markets_remain(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "expired-cache-prune.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), conn)
    expired = market("KXZEC15M-EXPIRED") | {"close_time": "2000-01-01T00:00:00Z"}
    fresh = market("KXZEC15M-FRESH")
    discovery.market_cache = {expired["ticker"]: expired, fresh["ticker"]: fresh}
    discovery._seen_at = {ticker: 1e20 for ticker in discovery.market_cache}
    discovery._prune()
    assert set(discovery.market_cache) == {fresh["ticker"]}
    conn.close()


@pytest.mark.asyncio
async def test_preopen_market_is_persisted_then_prioritized_when_it_opens(tmp_path):
    class LifecycleClient:
        def __init__(self):
            self.phase = "preopen"

        async def get_series_list(self):
            return [{"ticker": "KXBTC15M", "title": "Bitcoin 15 minute", "category": "Crypto"}]

        async def get_markets(self, *, series_ticker=None, status=None, min_close_ts=None,
                              max_close_ts=None, limit=1000, cursor=None, mve_filter=None):
            if min_close_ts is not None:
                return {"markets": [], "cursor": None}
            if status == "unopened":
                if self.phase == "preopen":
                    return {"markets": [upcoming_market()], "cursor": None}
                return {"markets": [], "cursor": None}
            if self.phase == "preopen":
                return {"markets": [], "cursor": None}
            return {"markets": [old_open_market(), newly_open_market()], "cursor": None}

    conn = state.connect(tmp_path / "lifecycle.db")
    client = LifecycleClient()
    assert await discover_fifteen_minute_markets(client, conn, max_pages=2) == []
    assert client.last_market_discovery_report["upcoming_markets"] == 1
    assert conn.execute("SELECT opened_at FROM bot_upcoming_markets WHERE ticker='KXBTC15M-NEXT'").fetchone()["opened_at"] is None

    client.phase = "live"
    live = await discover_fifteen_minute_markets(client, conn, max_pages=2)
    assert live[0]["ticker"] == "KXBTC15M-NEXT"
    assert live[0]["_paper_newly_opened"] is True
    assert client.last_market_discovery_report["newly_opened_markets"] == 1
    assert conn.execute("SELECT opened_at FROM bot_upcoming_markets WHERE ticker='KXBTC15M-NEXT'").fetchone()["opened_at"]
    conn.close()


def upcoming_market():
    return {"ticker": "KXBTC15M-NEXT", "series_ticker": "KXBTC15M", "title": "Bitcoin 15 minute", 
            "status": "unopened", "open_time": "2099-01-01T00:00:00Z", "close_time": "2099-01-01T00:15:00Z"}


def old_open_market():
    now = dt.datetime.now(dt.UTC)
    opened = now - dt.timedelta(minutes=20)
    closes = now + dt.timedelta(minutes=10)
    return {"ticker": "KXBTC15M-OLD", "series_ticker": "KXBTC15M", "title": "Bitcoin 15 minute",
            "status": "open", "open_time": opened.isoformat(), "close_time": closes.isoformat()}


def newly_open_market():
    recent = dt.datetime.now(dt.UTC) - dt.timedelta(minutes=1)
    return {"ticker": "KXBTC15M-NEXT", "series_ticker": "KXBTC15M", "title": "Bitcoin 15 minute",
            "status": "open", "open_time": recent.isoformat(), "close_time": (recent+dt.timedelta(minutes=15)).isoformat()}


def test_catalog_pagination_cursors_survive_discovery_restart(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "cursor-persistence.db")
    discovery = IncrementalMarketDiscovery(object(), conn)
    discovery._series_cursors[("KXBTC15M", "open")] = "btc-next-page"
    discovery._sports_cursors["KXNFLGAME"] = "sports-next-page"
    discovery._upcoming_cursor = "upcoming-next-page"
    discovery._short_offset = 3
    discovery._sports_offset = 2
    discovery._save_cursors()

    restarted = IncrementalMarketDiscovery(object(), conn)
    assert restarted._series_cursors[("KXBTC15M", "open")] == "btc-next-page"
    assert restarted._sports_cursors["KXNFLGAME"] == "sports-next-page"
    assert restarted._upcoming_cursor == "upcoming-next-page"
    assert restarted._short_offset == 3
    assert restarted._sports_offset == 2
    conn.close()


def test_durable_market_catalog_stops_new_raw_cache_writes_at_capacity(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "durable-market-cap.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), conn)
    discovery.MAX_DURABLE_MARKET_CACHE = 2

    first = market("KXBTC15M-CAP-1") | {"series_ticker": "KXBTC15M"}
    second = market("KXETH15M-CAP-2") | {"series_ticker": "KXETH15M"}
    third = market("KXWEATHER-CAP-3") | {"series_ticker": "KXWEATHER"}

    assert discovery._ingest([first, second])["market_cache_persisted"] == 2
    counts = discovery._ingest([third])
    assert counts["market_cache_write_skipped_capacity"] == 1
    assert third["ticker"] in discovery.market_cache
    assert conn.execute("SELECT COUNT(*) FROM markets").fetchone()[0] == 2
    assert conn.execute(
        "SELECT 1 FROM markets WHERE ticker=?", (third["ticker"],)
    ).fetchone() is None

    # Existing rows still persist meaningful final result/status changes.
    updated_first = {**first, "result": "yes"}
    assert discovery._ingest([updated_first])["market_cache_persisted"] == 1
    assert conn.execute(
        "SELECT result FROM markets WHERE ticker=?", (first["ticker"],)
    ).fetchone()[0] == "yes"
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()


def test_execution_market_metadata_bypasses_catalog_cap_for_open_position(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "position-market-metadata.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), conn)
    discovery.MAX_DURABLE_MARKET_CACHE = 1
    first = market("KXGENERAL-CAP") | {"series_ticker": "KXGENERAL"}
    assert discovery._ingest([first])["market_cache_persisted"] == 1

    held = market("KXWTI-26DEC0714-T82.49", "WTI above $82.49") | {
        "series_ticker": "KXWTI", "close_time": None,
        "expected_expiration_time": "2099-01-02T00:00:00Z",
        "category": "Commodities",
    }
    discovery._series["KXWTI"] = {"ticker": "KXWTI", "category": "Commodities"}
    conn.execute(
        "INSERT INTO bot_positions(ticker,mode,contracts,avg_price,strategy,updated_at) "
        "VALUES(?,?,?,?,?,?)",
        (held["ticker"], "paper", 10, 0.88, "test", dt.datetime.now(dt.UTC).isoformat()),
    )
    conn.commit()

    counts = discovery._ingest([held])
    assert counts["market_cache_persisted_for_execution_dependency"] == 1
    row = conn.execute(
        "SELECT close_time,raw FROM markets WHERE ticker=?", (held["ticker"],),
    ).fetchone()
    assert row["close_time"] == "2099-01-02T00:00:00Z"
    batch = discovery.cycle_batch({held["ticker"]}, limit=1)
    assert batch[0]["category"] == "Commodities"
    conn.close()


def test_market_upsert_refreshes_close_and_expiration_columns(tmp_path):
    from kalshi_bot.data.collector import upsert_market

    conn = state.connect(tmp_path / "market-times.db")
    row = market("KXWTI-26DEC0714-T82.49", "WTI above $82.49")
    row.update({"series_ticker": "KXWTI", "close_time": "2099-01-01T00:00:00Z",
                "expiration_time": "2099-01-01T00:05:00Z"})
    upsert_market(conn, row, "KXWTI")
    row.update({"close_time": "2099-01-02T00:00:00Z",
                "expiration_time": "2099-01-02T00:05:00Z"})
    upsert_market(conn, row, "KXWTI")
    saved = conn.execute(
        "SELECT close_time,expiration_time FROM markets WHERE ticker=?", (row["ticker"],),
    ).fetchone()
    assert saved["close_time"] == row["close_time"]
    assert saved["expiration_time"] == row["expiration_time"]
    conn.close()


def test_expiration_aliases_filter_closed_markets_and_refresh_position_category(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery
    from kalshi_bot.data.collector import upsert_market

    conn = state.connect(tmp_path / "market-aliases.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), conn)
    closed = market("KXALIAS-CLOSED") | {
        "status": "active", "close_time": None,
        "expected_expiration_time": "2000-01-01T00:00:00Z",
    }
    prepared, reason = discovery._prepare_market(closed)
    assert prepared is None and reason == "expired"

    ticker = "KXWTI-26DEC0714-T82.49"
    stale = market(ticker) | {
        "series_ticker": "KXWTI", "close_time": "2099-01-02T00:00:00Z",
        "expiration_time": "2099-01-02T00:05:00Z",
    }
    upsert_market(conn, stale, "KXWTI")
    held = stale | {"_paper_category": "Commodities"}
    assert discovery._persist_position_market(ticker, held)
    saved = conn.execute("SELECT raw FROM markets WHERE ticker=?", (ticker,)).fetchone()
    from kalshi_bot.data.store import decode_market_payload
    assert decode_market_payload(saved["raw"])["_paper_category"] == "Commodities"
    conn.close()


def test_scanner_persists_category_duration_and_unanalyzed_age(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "market-scan-state.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), conn)
    discovery._series = {
        "KXBTC15M": {"ticker": "KXBTC15M", "category": "Crypto"},
        "KXWEATHER": {"ticker": "KXWEATHER", "category": "Climate and Weather"},
    }
    now = dt.datetime.now(dt.UTC)
    short = market("KXBTC15M-STATE", "Bitcoin 15 minute") | {"series_ticker": "KXBTC15M"}
    general = market("KXWEATHER-STATE", "Dallas high temperature") | {
        "series_ticker": "KXWEATHER",
        "open_time": (now - dt.timedelta(hours=2)).isoformat(),
        "close_time": (now + dt.timedelta(hours=2)).isoformat(),
    }
    assert discovery._ingest([short, general])["eligible"] == 2
    discovery.mark_analyzed(short["ticker"], now.timestamp())
    report = discovery._coverage_report(now.timestamp() + 120)

    assert report["Crypto|15m"]["eligible"] == 1
    assert report["Crypto|15m"]["analyzed"] == 1
    assert report["Climate and Weather|1h_to_1d"]["never_analyzed"] == 1
    assert report["Climate and Weather|1h_to_1d"]["max_unanalyzed_seconds"] >= 120
    conn.close()


def test_market_batches_rotate_across_financial_inventory_and_prioritize_unseen(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "market-rotation.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), conn)
    discovery.market_cache = {}
    for number in range(6):
        ticker = f"KXBTC15M-URGENT-{number}"
        discovery.market_cache[ticker] = {
            "ticker": ticker, "series_ticker": "KXBTC15M",
            "_paper_market_type": "15_minute", "_paper_newly_opened": False,
            "volume_fp": "100",
        }
        ticker = f"KXSTOCK-SLOW-{number}"
        discovery.market_cache[ticker] = {
            "ticker": ticker, "series_ticker": "KXSTOCK",
            "_paper_category": "Financials",
            "_paper_market_type": "general", "_paper_newly_opened": False,
            "volume_fp": "100",
        }
    eligible = set(discovery.market_cache)
    # Keep the financial-only policy explicit: no new exotic quotes while
    # rotating the financial inventory.
    discovery.market_cache["KXNONFINANCIAL"] = {
        "ticker": "KXNONFINANCIAL", "series_ticker": "KXNONFINANCIAL",
        "_paper_category": "Entertainment", "_paper_market_type": "general",
    }
    for ticker in discovery.market_cache:
        discovery._analysis_times[ticker] = None

    seen = set()
    for _ in range(6):
        batch = discovery.cycle_batch(set(), limit=4)
        assert len(batch) == 4
        assert len({row["ticker"] for row in batch}) == 4
        seen.update(row["ticker"] for row in batch)

    assert seen == eligible
    assert "KXNONFINANCIAL" not in seen
    conn.close()


def test_large_held_portfolio_cannot_starve_new_market_quotes(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "portfolio-starvation.db")
    discovery = IncrementalMarketDiscovery(object(), conn)
    required = {f"HELD-{i:02}" for i in range(41)}
    discovery.market_cache = {
        f"KXBTC15M-NEW-{i}": {
            "ticker": f"KXBTC15M-NEW-{i}", "series_ticker": "KXBTC15M",
            "_paper_market_type": "15_minute", "_paper_newly_opened": True,
        } for i in range(12)
    }

    first = discovery.cycle_batch(required, limit=12)
    second = discovery.cycle_batch(required, limit=12)
    for batch in (first, second):
        tickers = [row["ticker"] for row in batch]
        assert len(tickers) == len(set(tickers)) == 53
        assert set(tickers) == required | set(discovery.market_cache)
        # An exhausted 30-second quote budget can leave only a few attempts.
        assert tickers[0] in required
        assert tickers[1] in discovery.market_cache
        assert tickers[2] in discovery.market_cache
        assert sum(t in discovery.market_cache for t in tickers[:9]) == 6
        assert all(row.get("_paper_position_only") for row in batch if row["ticker"] in required)
    assert first[0]["ticker"] != second[0]["ticker"]
    conn.close()


def test_quote_batch_skips_expired_candidates_but_retains_held_markets(tmp_path):
    import datetime as dt
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "expired-batch.db")
    discovery = IncrementalMarketDiscovery(object(), conn)
    now = dt.datetime.now(dt.UTC)
    discovery.market_cache = {
        "EXPIRED": {"ticker": "EXPIRED", "close_time": (now - dt.timedelta(seconds=1)).isoformat()},
        "OPEN": {"ticker": "OPEN", "close_time": (now + dt.timedelta(minutes=1)).isoformat(),
                 "volume_fp": "unavailable"},
    }
    assert [row["ticker"] for row in discovery.cycle_batch(set(), limit=2)] == ["OPEN"]
    assert [row["ticker"] for row in discovery.cycle_batch({"EXPIRED"}, limit=2)] == ["EXPIRED", "OPEN"]
    conn.close()


async def test_broad_discovery_excludes_multivariate_listings_and_uses_new_cursor(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    conn = state.connect(tmp_path / "non-mve-cursor.db")
    state.set_status(conn, "market_discovery_cursor", "old-unfiltered-cursor")
    calls = []

    class Client:
        async def get_markets(self, **params):
            calls.append(params)
            return {"markets": [], "cursor": "filtered-next-page"}

    discovery = IncrementalMarketDiscovery(Client(), conn)
    await discovery._scan_global_page()
    await discovery._scan_global_page()

    assert [call["cursor"] for call in calls] == [None, "filtered-next-page"]
    assert all(call["mve_filter"] == "exclude" for call in calls)
    conn.close()

@pytest.mark.asyncio
async def test_financial_discovery_rotates_targeted_categories_without_sports(tmp_path):
    from kalshi_bot.execution.discovery import IncrementalMarketDiscovery

    class Client:
        def __init__(self):
            self.calls = []

        async def get_series_list(self):
            return [
                {"ticker": "KXBTC15M", "category": "Crypto"},
                {"ticker": "KXXRP15M", "category": "Crypto"},
                {"ticker": "KXGOLDH", "category": "Commodities", "frequency": "hourly"},
                {"ticker": "KXBTC", "category": "Crypto", "frequency": "daily"},
                {"ticker": "KXCPI", "category": "Economics", "frequency": "monthly"},
                {"ticker": "KXSTOCK", "category": "Financials", "frequency": "daily"},
                {"ticker": "KXNASDAQ", "category": "Financials", "frequency": "daily"},
                {"ticker": "KXNBA", "category": "Sports"},
                {"ticker": "KXNEWS", "category": "Politics"},
            ]

        async def get_markets(self, *, series_ticker, status, limit, cursor):
            self.calls.append((series_ticker, status))
            return {"markets": [market(series_ticker + "-ONE", "Test market")], "cursor": None}

    db = state.connect(tmp_path / "financial-rotation.db")
    client = Client()
    discovery = IncrementalMarketDiscovery(client, db)
    await discovery._refresh_series_catalog()
    assert "KXXRP15M" in discovery._short_series
    assert len(discovery._financial_series) == 5
    await discovery._scan_financial_rotation()
    assert {t for t, _ in client.calls} == {"KXGOLDH", "KXBTC", "KXCPI", "KXNASDAQ"}
    assert all(status == "open" for _, status in client.calls)
    await discovery._scan_financial_rotation()
    assert "KXSTOCK-ONE" in discovery.market_cache
    assert not any("KXNBA" in t or "KXNEWS" in t for t in discovery.market_cache)
    db.close()
