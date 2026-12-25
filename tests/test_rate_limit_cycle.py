from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from kalshi_bot.api.client import KalshiAPIError, KalshiClient
from kalshi_bot.config import Settings
from kalshi_bot.execution import state
from kalshi_bot.execution.discovery import IncrementalMarketDiscovery
from kalshi_bot.execution.engine import (
    ExecutionEngine,
    _copy_b_market_number,
    _refresh_public_sources_best_effort,
)
from kalshi_bot.execution.paper import PaperExecutor


def test_copy_b_market_numeric_fields_reject_malformed_values_safely():
    assert _copy_b_market_number("12.5") == 12.5
    assert _copy_b_market_number(None) == 0.0
    assert _copy_b_market_number({"unexpected": "shape"}) == 0.0
    assert _copy_b_market_number([1, 2]) == 0.0
    assert _copy_b_market_number(float("nan")) == 0.0
    assert _copy_b_market_number(-3) == 0.0


@pytest.mark.asyncio
async def test_slow_optional_public_feed_is_cooled_down_without_error_traceback(tmp_path, monkeypatch, caplog):
    conn = state.connect(tmp_path / "public-feed-timeout.db")

    async def timeout(_conn):
        raise asyncio.TimeoutError

    monkeypatch.setattr("kalshi_bot.execution.engine.refresh_public_market_sources", timeout)
    caplog.set_level("WARNING", logger="kalshi_bot.engine")
    result = await _refresh_public_sources_best_effort(conn)

    assert result == {"updated": False, "reason": "refresh timeout"}
    assert state.get_status(conn, "external_last_refresh")
    assert any("retry_after_seconds=60" in record.message for record in caplog.records)
    assert not any(record.exc_info for record in caplog.records)
    conn.close()


@pytest.mark.asyncio
async def test_copy_b_scanner_records_empty_catalog_without_failing(tmp_path):
    conn = state.connect(tmp_path / "copy-b-empty-catalog.db")

    class Client:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}

    client = Client()
    engine = ExecutionEngine(
        Settings(_env_file=None, trading_mode="paper"), "paper", [], ["AUTO"],
        client, PaperExecutor(client, conn, starting_cash=1000), conn=conn,
    )
    engine.discovery.market_cache.clear()

    assert await engine._scan_champion_copy_b_once() == 0
    metrics = json.loads(state.get_status(conn, "champion_copy_b_fast_scan"))
    assert metrics["runs"] == 1
    assert metrics["empty_catalog_scans"] == 1
    assert metrics["target_interval_seconds"] == 30.0
    assert metrics["paper_only"] is True
    conn.close()


@pytest.mark.asyncio
async def test_aggressive_champion_scanner_has_isolated_15_second_status(tmp_path):
    conn = state.connect(tmp_path / "aggressive-empty-catalog.db")

    class Client:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}

    client = Client()
    engine = ExecutionEngine(
        Settings(_env_file=None, trading_mode="paper"), "paper", [], ["AUTO"],
        client, PaperExecutor(client, conn, starting_cash=1000), conn=conn,
    )
    engine.discovery.market_cache.clear()

    assert await engine._scan_aggressive_champion_once() == 0
    metrics = json.loads(state.get_status(conn, "aggressive_champion_fast_scan"))
    assert metrics["runs"] == 1
    assert metrics["empty_catalog_scans"] == 1
    assert metrics["target_interval_seconds"] == 15.0
    assert metrics["paper_only"] is True
    # Copy B keeps its independent cadence and metrics key.
    assert state.get_status(conn, "champion_copy_b_fast_scan", "") == ""
    conn.close()


@pytest.mark.asyncio
async def test_copy_b_scanner_ignores_malformed_market_numeric_metadata(monkeypatch, tmp_path):
    conn = state.connect(tmp_path / "copy-b-malformed-metadata.db")

    class Client:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}

        async def get_orderbook(self, ticker, depth=20):
            return {"orderbook_fp": {
                "yes_dollars": [["0.35", "20"]],
                "no_dollars": [["0.64", "20"]],
            }}

    client = Client()
    engine = ExecutionEngine(
        Settings(_env_file=None, trading_mode="paper"), "paper", [], ["AUTO"],
        client, PaperExecutor(client, conn, starting_cash=1000), conn=conn,
    )
    ticker = "KXBTC15M-MALFORMED"
    engine.discovery.market_cache[ticker] = {
        "ticker": ticker, "series_ticker": "KXBTC15M",
        "_paper_category": "Financials", "_paper_market_type": "15_minute",
        "volume_fp": {"not": "numeric"}, "volume_24h_fp": ["bad"],
        "open_interest_fp": ["bad"],
    }
    observed = {}
    calls = []

    class Competition:
        def run(self, markets, books, context, strategies, model, *, engine_names, include_audits):
            observed["market"] = markets[0]
            observed["engine_names"] = engine_names
            calls.append(engine_names)
            assert include_audits is False
            return {"engines": {
                engine_names[0]: {"entries": 0, "signals": 0, "rejected": 0}
            }}

    engine.competition = Competition()
    monkeypatch.setattr("kalshi_bot.execution.engine._fresh_crypto_spot", lambda *args: (None, None))
    monkeypatch.setattr("kalshi_bot.execution.engine.extract_market_features", lambda *args, **kwargs: {})
    monkeypatch.setattr("kalshi_bot.execution.engine.predict_yes", lambda *args: None)

    assert await engine._scan_champion_copy_b_once() == 0
    assert observed["market"].volume == 0.0
    assert observed["market"].open_interest == 0.0
    assert calls == [("champion_copy_b",), ("original_champion",)]
    original_metrics = json.loads(state.get_status(conn, "original_supplemental_scan"))
    assert original_metrics["additional_market_reviews"] == 1
    assert original_metrics["additional_api_requests"] == 0
    metrics = json.loads(state.get_status(conn, "champion_copy_b_fast_scan"))
    assert metrics["runs"] == 1
    assert metrics["markets_evaluated"] == 1
    assert metrics["target_interval_seconds"] == 30.0
    assert metrics["paper_only"] is True

    assert await engine._scan_aggressive_champion_once() == 0
    assert observed["engine_names"] == ("aggressive_champion",)
    aggressive_metrics = json.loads(state.get_status(conn, "aggressive_champion_fast_scan"))
    assert aggressive_metrics["runs"] == 1
    assert aggressive_metrics["target_interval_seconds"] == 15.0
    assert aggressive_metrics["paper_only"] is True
    assert aggressive_metrics["shared_quotes_reused"] == 1
    conn.close()


@pytest.mark.asyncio
async def test_competition_fast_scanner_reuses_underlying_analysis_per_asset(monkeypatch, tmp_path):
    conn = state.connect(tmp_path / "asset-cache-fast-scan.db")

    class Client:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}

        async def get_orderbook(self, ticker, depth=20):
            return {"orderbook_fp": {
                "yes_dollars": [["0.35", "20"]],
                "no_dollars": [["0.64", "20"]],
            }}

    client = Client()
    engine = ExecutionEngine(
        Settings(_env_file=None, trading_mode="paper"), "paper", [], ["AUTO"],
        client, PaperExecutor(client, conn, starting_cash=1000), conn=conn,
    )
    for suffix in ("A", "B"):
        ticker = f"KXBTC15M-CACHE-{suffix}"
        engine.discovery.market_cache[ticker] = {
            "ticker": ticker, "series_ticker": "KXBTC15M",
            "_paper_category": "Crypto", "_paper_market_type": "15_minute",
            "volume_fp": "20",
        }

    calls = {"candles": 0, "spot": 0, "analysis": 0}
    def candles(*args, **kwargs):
        calls["candles"] += 1
        return []
    def spot(*args, **kwargs):
        calls["spot"] += 1
        return 100.0
    def analysis(*args, **kwargs):
        calls["analysis"] += 1
        return {}
    monkeypatch.setattr("kalshi_bot.execution.engine._historical_crypto_candles", candles)
    monkeypatch.setattr("kalshi_bot.execution.engine._fresh_crypto_spot_for_asset", spot)
    monkeypatch.setattr("kalshi_bot.execution.engine.analyze_candles", analysis)
    monkeypatch.setattr("kalshi_bot.execution.engine.extract_market_features", lambda *a, **k: {})
    monkeypatch.setattr("kalshi_bot.execution.engine.predict_yes", lambda *a: None)

    class Competition:
        def run(self, *args, engine_names, **kwargs):
            return {"engines": {engine_names[0]: {"entries": 0, "signals": 0, "rejected": 0}}}
    engine.competition = Competition()

    assert await engine._scan_champion_copy_b_once() == 0
    assert calls == {"candles": 1, "spot": 1, "analysis": 1}
    metrics = json.loads(state.get_status(conn, "champion_copy_b_fast_scan"))
    assert metrics["underlying_assets_refreshed"] == 1
    assert metrics["underlying_asset_cache_hits"] == 1
    conn.close()


@pytest.mark.asyncio
async def test_429_retries_honor_shared_backoff_and_recover():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "slow down"})
        return httpx.Response(200, json={"ok": True})

    client = KalshiClient(requests_per_second=1000, retry_base_seconds=0.001)
    await client._client.aclose()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=1)
    try:
        assert await client._request("GET", "/test") == {"ok": True}
        assert calls == 2
        assert client.request_stats == {
            "requests": 2, "successful_responses": 1, "rate_limited": 1,
            "retries": 1, "timeouts": 0,
        }
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_transport_timeout_is_counted_and_retried():
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("transient read timeout", request=request)
        return httpx.Response(200, json={"ok": True})

    client = KalshiClient(requests_per_second=1000, retry_base_seconds=0.001)
    await client._client.aclose()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=1)
    try:
        assert await client._request("GET", "/test") == {"ok": True}
        assert calls == 2
        assert client.request_stats["timeouts"] == 1
        assert client.request_stats["retries"] == 1
        assert client.request_stats["successful_responses"] == 1
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_cycle_completes_while_background_discovery_is_slow(monkeypatch, tmp_path):
    conn = state.connect(tmp_path / "cycle.db")

    class Client:
        base_url = "paper"
        request_stats = {"requests": 1, "rate_limited": 1, "retries": 3}

        async def get_orderbook(self, ticker, depth=20):
            raise KalshiAPIError(429, "rate limited")

    client = Client()
    executor = PaperExecutor(client, conn, starting_cash=1000.0)
    settings = Settings(_env_file=None, trading_mode="paper", live_trading_ack="no")
    engine = ExecutionEngine(settings, "paper", [], ["AUTO"], client, executor, conn=conn)
    engine.discovery.market_cache["KXBTC15M-TEST"] = {
        "ticker": "KXBTC15M-TEST", "series_ticker": "KXBTC15M",
        "status": "open", "close_time": "2099-01-01T00:15:00Z",
        "_paper_market_type": "15_minute",
    }

    async def slow_settle(*args):
        return []

    async def no_source(*args):
        return {"updated": False, "sources": []}

    async def no_combos(*args):
        return {"resolved_legs": 0}

    async def never_finishing_discovery(stop):
        await asyncio.sleep(60)

    monkeypatch.setattr("kalshi_bot.execution.engine.settle.settle_open_positions", slow_settle)
    monkeypatch.setattr("kalshi_bot.execution.engine.refresh_public_market_sources", no_source)
    monkeypatch.setattr("kalshi_bot.execution.engine.settle_simulated_combos", no_combos)
    monkeypatch.setattr(engine, "_refresh_listed_combo_markets", no_combos)
    monkeypatch.setattr(engine.discovery, "run", never_finishing_discovery)

    task = asyncio.create_task(engine.discovery.run(asyncio.Event()))
    started = time.monotonic()
    await asyncio.wait_for(engine.cycle(), timeout=2.0)
    elapsed = time.monotonic() - started
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert elapsed < 2.0
    assert state.get_status(conn, "paper_cycle_count") == "1"
    assert state.get_status(conn, "paper_last_completed_cycle")
    assert engine.client.discovery_paused is False
    import json
    report = json.loads(state.get_status(conn, "paper_last_completed_cycle"))
    assert report["orderbook_failures"] == {"KalshiAPIError": 1}
    assert report["cycle_duration_seconds"] >= 0
    assert report["position_monitor"]["polls"] == 0
    daily = json.loads(state.get_status(conn, "paper_daily_report_latest"))
    assert daily["current_equity"] == 1000.0
    assert daily["accounting"]["reconciliation_difference"] == 0.0
    conn.close()


@pytest.mark.asyncio
async def test_cycle_accepts_orderbook_response_slower_than_old_1_5_second_deadline(monkeypatch, tmp_path):
    """Slow public quotes remain usable without waiting for catalog discovery."""
    import json

    conn = state.connect(tmp_path / "slow-orderbook.db")

    class DelayedBookClient:
        base_url = "paper"
        request_stats = {"requests": 1, "successful_responses": 1, "rate_limited": 0, "retries": 0, "timeouts": 0}

        async def get_orderbook(self, ticker, depth=20):
            await asyncio.sleep(1.6)
            return {"orderbook_fp": {
                "yes_dollars": [["0.49", "20"]],
                "no_dollars": [["0.49", "20"]],
            }}

    client = DelayedBookClient()
    executor = PaperExecutor(client, conn, starting_cash=1000.0)
    settings = Settings(_env_file=None, trading_mode="paper")
    engine = ExecutionEngine(settings, "paper", [], ["AUTO"], client, executor, conn=conn)
    engine.discovery.market_cache["KXBTC15M-SLOW"] = {
        "ticker": "KXBTC15M-SLOW", "series_ticker": "KXBTC15M",
        "status": "open", "close_time": "2099-01-01T00:15:00Z",
        "_paper_market_type": "15_minute",
    }

    async def no_source(*args):
        return {"updated": False, "sources": []}

    async def no_combos(*args):
        return {"resolved_legs": 0}

    async def no_settlement(*args):
        return []

    monkeypatch.setattr("kalshi_bot.execution.engine.refresh_public_market_sources", no_source)
    monkeypatch.setattr("kalshi_bot.execution.engine.settle_simulated_combos", no_combos)
    monkeypatch.setattr("kalshi_bot.execution.engine.settle.settle_open_positions", no_settlement)
    monkeypatch.setattr(engine, "_refresh_listed_combo_markets", no_combos)

    await asyncio.wait_for(engine.cycle(), timeout=3.0)
    report = json.loads(state.get_status(conn, "paper_cycle_diagnostics"))
    assert report["books"] == 1
    assert report["orderbook_failures"] == {}
    conn.close()


@pytest.mark.asyncio
async def test_independent_settlement_worker_applies_committed_cash_before_trade_cycle(monkeypatch, tmp_path):
    """Settlement runs outside the observation cycle and releases only committed cash."""
    conn = state.connect(tmp_path / "settlement-cash-cycle.db")

    class Client:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}

        async def get_market(self, ticker):
            if hasattr(self, "engine"):
                self.engine.request_stop()
            return {"ticker": ticker, "status": "settled", "result": "yes"}

    client = Client()
    executor = PaperExecutor(client, conn, starting_cash=1000.0)
    executor._fill("KX-SETTLE-CREDIT", "yes", 10, 0.50, "settle_test", taker=True)
    settings = Settings(_env_file=None, trading_mode="paper", live_trading_ack="no")
    engine = ExecutionEngine(settings, "paper", [], ["AUTO"], client, executor, conn=conn)
    client.engine = engine

    async def no_source(*args):
        return {"updated": False, "sources": []}

    async def no_combos(*args):
        return {"resolved_legs": 0}

    monkeypatch.setattr("kalshi_bot.execution.engine.refresh_public_market_sources", no_source)
    monkeypatch.setattr("kalshi_bot.execution.engine.settle_simulated_combos", no_combos)
    monkeypatch.setattr(engine, "_refresh_listed_combo_markets", no_combos)

    await asyncio.wait_for(engine._settlement_monitor(), timeout=2.0)
    await asyncio.wait_for(engine.cycle(), timeout=2.0)

    assert state.get_positions(conn, "paper") == {}
    assert executor.cash == pytest.approx(state.recover_paper_cash(conn, 1000.0))
    assert state.get_status(conn, "paper_cash_recovery_count", "0") == "0"
    diagnostics = __import__("json").loads(state.get_status(conn, "paper_cycle_diagnostics"))
    assert diagnostics["close_timing"]["expiration_settlement_events"] == 1
    assert diagnostics["close_timing"]["early_close_events"] == 0
    conn.close()


@pytest.mark.asyncio
async def test_cached_btc_15m_position_is_monitored_and_trails_while_discovery_waits(monkeypatch, tmp_path):
    conn = state.connect(tmp_path / "fast-15m-exit.db")

    class QuoteClient:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}
        price = 0.75
        calls = 0

        async def get_orderbook(self, ticker, depth=20):
            self.calls += 1
            return {"orderbook_fp": {
                "yes_dollars": [[str(self.price), "10"]],
                "no_dollars": [[str(round(0.98 - self.price, 2)), "10"]],
            }}

    client = QuoteClient()
    executor = PaperExecutor(client, conn, starting_cash=1000.0)
    executor._fill("KXBTC15M-FAST", "yes", 10, 0.50, "fast_test", taker=True)
    settings = Settings(_env_file=None, trading_mode="paper")
    engine = ExecutionEngine(settings, "paper", [], ["AUTO"], client, executor, conn=conn)
    engine.discovery.market_cache["KXBTC15M-FAST"] = {
        "ticker": "KXBTC15M-FAST", "series_ticker": "KXBTC15M",
        "status": "open", "close_time": "2099-01-01T00:15:00Z",
        "_paper_market_type": "15_minute",
    }

    async def no_settle(*args):
        return []

    async def no_source(*args):
        return {"updated": False, "sources": []}

    async def no_combos(*args):
        return {"resolved_legs": 0}

    async def blocked_discovery(stop):
        await asyncio.sleep(60)

    monkeypatch.setattr("kalshi_bot.execution.engine.settle.settle_open_positions", no_settle)
    monkeypatch.setattr("kalshi_bot.execution.engine.refresh_public_market_sources", no_source)
    monkeypatch.setattr("kalshi_bot.execution.engine.settle_simulated_combos", no_combos)
    monkeypatch.setattr(engine, "_refresh_listed_combo_markets", no_combos)
    monkeypatch.setattr(engine.discovery, "run", blocked_discovery)

    discovery_task = asyncio.create_task(engine.discovery.run(asyncio.Event()))
    await asyncio.wait_for(engine.cycle(), timeout=2.0)
    assert "KXBTC15M-FAST" in state.get_positions(conn, "paper")
    # Passing 20 cents net activates the peak; it does not immediately sell.
    assert state.load_profit_peaks(conn)["KXBTC15M-FAST"] >= 0.20
    client.price = 0.86
    await asyncio.wait_for(engine.cycle(), timeout=2.0)
    assert "KXBTC15M-FAST" in state.get_positions(conn, "paper")
    client.price = 0.78
    await asyncio.wait_for(engine.cycle(), timeout=2.0)
    assert state.get_positions(conn, "paper") == {}
    assert client.calls == 3
    discovery_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await discovery_task
    conn.close()


@pytest.mark.asyncio
async def test_independent_position_monitor_refreshes_and_trails_without_catalog_cycle(tmp_path, caplog):
    conn = state.connect(tmp_path / "independent-position-monitor.db")

    class QuoteClient:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}
        price = 0.75
        calls = 0

        async def get_orderbook(self, ticker, depth=20):
            self.calls += 1
            return {"orderbook_fp": {
                "yes_dollars": [[str(self.price), "20"]],
                "no_dollars": [[str(round(0.98 - self.price, 2)), "20"]],
            }}

    client = QuoteClient()
    caplog.set_level("INFO", logger="kalshi_bot.paper")
    executor = PaperExecutor(client, conn, starting_cash=1000)
    executor._fill("KXBTC15M-MONITOR", "yes", 10, 0.50, "monitor_test", taker=True)
    settings = Settings(_env_file=None, trading_mode="paper")
    engine = ExecutionEngine(settings, "paper", [], ["AUTO"], client, executor, conn=conn)
    assert engine.position_monitor_interval == 2.0

    # Peak protection is armed on the first independent quote, then a later
    # adverse move closes it without running discovery or a full cycle.
    await engine.monitor_positions_once()
    client.price = 0.87
    await engine.monitor_positions_once()
    assert "KXBTC15M-MONITOR" in state.get_positions(conn, "paper")
    client.price = 0.75
    report = await engine.monitor_positions_once()
    assert state.get_positions(conn, "paper") == {}
    assert client.calls == 3
    assert report["quotes"] == 3
    assert report["last_closed_positions"] == ["KXBTC15M-MONITOR"]
    assert state.get_status(conn, "paper_cycle_count", "0") == "0"
    assert any("PAPER HOLD contract=KXBTC15M-MONITOR" in record.message
               and "entry_price=" in record.message and "reason=" in record.message
               for record in caplog.records)
    assert any("PAPER SELL contract=KXBTC15M-MONITOR" in record.message
               and "current_price=" in record.message and "net_pnl_after_fees=" in record.message
               for record in caplog.records)
    conn.close()


@pytest.mark.asyncio
async def test_competition_only_monitor_failure_does_not_call_paper_hold_logger(tmp_path):
    conn = state.connect(tmp_path / "competition-monitor-failure.db")

    class QuoteClient:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}

        async def get_orderbook(self, ticker, depth=20):
            raise TimeoutError("paper quote timeout")

    client = QuoteClient()
    executor = PaperExecutor(client, conn, starting_cash=1000)
    settings = Settings(_env_file=None, trading_mode="paper")
    engine = ExecutionEngine(settings, "paper", [], ["AUTO"], client, executor, conn=conn)
    conn.execute(
        "INSERT INTO bot_competition_trades"
        "(engine,ticker,side,contracts,entry_price,entry_fee,strategy,fair_value_yes,opened_at) "
        "VALUES('technical_quant','KXCOMP-MONITOR','yes',1,0.50,0,'test',0.7,'2026-12-06T00:00:00Z')"
    )
    conn.commit()

    report = await engine.monitor_positions_once()
    assert report["errors"] == 1
    assert report["last_position_count"] == 1
    assert engine.competition.open_tickers() == {"KXCOMP-MONITOR"}
    conn.close()


def test_discovery_prioritizes_btc_eth_then_rotates_other_markets(tmp_path):
    # In-memory DB keeps this test independent of any existing Railway state.
    from kalshi_bot.execution import state as execution_state

    db = execution_state.connect(tmp_path / "discovery.db")

    class Client:
        pass

    discovery = IncrementalMarketDiscovery(Client(), db)
    discovery.market_cache = {
        "KXOTHER-OLD": {"ticker": "KXOTHER-OLD", "_paper_market_type": "15_minute", "volume": 1},
        "KXBTC15M-NEW": {"ticker": "KXBTC15M-NEW", "series_ticker": "KXBTC15M", "_paper_market_type": "15_minute", "_paper_newly_opened": True, "volume": 1},
        "KXSPORTS-1": {"ticker": "KXSPORTS-1", "_paper_market_type": "moneyline", "volume": 100},
        "KXETH15M-NEW": {"ticker": "KXETH15M-NEW", "series_ticker": "KXETH15M", "_paper_market_type": "15_minute", "_paper_newly_opened": True, "volume": 1},
    }
    picked = discovery.cycle_batch(set(), limit=3)
    assert [row["ticker"] for row in picked[:2]] == ["KXBTC15M-NEW", "KXETH15M-NEW"]
    assert len(picked) == 3
    db.close()


def test_original_supplemental_uses_fresh_new_executable_financial_quotes(tmp_path):
    import datetime as dt
    from kalshi_bot.execution.util import Book
    from kalshi_bot.strategies.base import Context, MarketState

    conn = state.connect(tmp_path / "original-coverage.db")
    class Client:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}
    client = Client()
    engine = ExecutionEngine(
        Settings(_env_file=None, trading_mode="paper"), "paper", [], ["AUTO"],
        client, PaperExecutor(client, conn, starting_cash=1000), conn=conn,
    )
    now = dt.datetime.now(dt.UTC)
    def market(name, category="Crypto"):
        return MarketState(ticker=name, ts=now, yes_bid=.35, yes_ask=.36, last=.35,
                           meta={"_paper_category": category,
                                 "close_time": (now + dt.timedelta(minutes=15)).isoformat()})
    candidates = [market("KXBTC15M-NEW"), market("KXBTC15M-RECENT"),
                  market("KXBTC15M-STALE"), market("KXBTC15M-ONE-SIDED"),
                  market("KXNBA-SPORT", "Sports")]
    books = {m.ticker: Book(bids=[(.35, 10)], asks=[(.36, 10)]) for m in candidates}
    books["KXBTC15M-ONE-SIDED"] = Book(bids=[], asks=[(.36, 10)])
    engine._copy_b_shared_quotes = {ticker: (book, time.monotonic()) for ticker, book in books.items()}
    engine._copy_b_shared_quotes["KXBTC15M-STALE"] = (books["KXBTC15M-STALE"], time.monotonic() - 60)
    engine._mark_original_reviewed([candidates[1]])
    calls = []
    class Competition:
        def run(self, states, books, context, strategies, model, *, engine_names, include_audits):
            calls.append((engine_names, [m.ticker for m in states], include_audits))
            return {"engines": {"original_champion": {"entries": 0}}}
    engine.competition = Competition()
    engine._review_original_supplemental(candidates, books, Context(), None)
    engine._review_original_supplemental(candidates, books, Context(), None)
    assert calls == [(("original_champion",), ["KXBTC15M-NEW", "KXBTC15M-ONE-SIDED"], False)]
    metrics = json.loads(state.get_status(conn, "original_supplemental_scan"))
    assert metrics["additional_market_reviews"] == 2
    assert metrics["last_markets_evaluated"] == 0
    assert metrics["additional_api_requests"] == 0
    assert metrics["paper_only"]
    conn.close()

@pytest.mark.asyncio
async def test_original_coverage_rotates_200_unique_financial_markets_without_touching_others(tmp_path, monkeypatch):
    import datetime as dt
    conn = state.connect(tmp_path / "original-wide-coverage.db")

    class Client:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}
        async def get_orderbook(self, ticker, depth=20):
            return {"orderbook_fp": {"yes_dollars": [["0.35", "20"]],
                                      "no_dollars": [["0.64", "20"]]}}

    client = Client()
    engine = ExecutionEngine(
        Settings(_env_file=None, trading_mode="paper"), "paper", [], ["AUTO"],
        client, PaperExecutor(client, conn, starting_cash=1000), conn=conn,
    )
    for i in range(200):
        ticker = f"KXSTOCK-COVERAGE-{i:03}"
        engine.discovery.market_cache[ticker] = {
            "ticker": ticker, "_paper_category": "Financials", "_paper_market_type": "general",
        }
    engine.discovery.market_cache["KXNBA-EXCLUDED"] = {
        "ticker": "KXNBA-EXCLUDED", "_paper_category": "Sports"}
    engine.discovery.market_cache["KXBTC15M-EXPIRED"] = {
        "ticker": "KXBTC15M-EXPIRED", "_paper_market_type": "15_minute",
        "close_time": (dt.datetime.now(dt.UTC) - dt.timedelta(minutes=1)).isoformat()}
    seen = []
    class Competition:
        def run(self, markets, books, *args, engine_names, include_audits):
            assert engine_names == ("original_champion",)
            assert include_audits is False
            assert all(m.yes_bid is not None and m.yes_ask is not None for m in markets)
            seen.extend(m.ticker for m in markets)
            return {"engines": {"original_champion": {"entries": 0}}}

    engine.competition = Competition()
    monkeypatch.setattr("kalshi_bot.execution.engine.extract_market_features", lambda *a, **k: {})
    monkeypatch.setattr("kalshi_bot.execution.engine.predict_yes", lambda *a: None)
    for _ in range(41):
        assert await engine._scan_competition_engine_once("original_champion") == 0
    assert len(seen) == len(set(seen)) == 200
    metrics = json.loads(state.get_status(conn, "original_coverage_scan"))
    assert metrics["unique_two_sided_markets_last_5m"] == 200
    assert metrics["markets_selected"] == 0
    assert metrics["paper_only"] is True
    assert engine._copy_b_scan_metrics["runs"] == engine._aggressive_scan_metrics["runs"] == 0
    conn.close()


@pytest.mark.asyncio
async def test_entry_scanners_share_inflight_and_fresh_quotes_without_extending_age(tmp_path):
    conn = state.connect(tmp_path / "shared-entry-quote.db")

    class Client:
        base_url = "paper"
        calls = 0

        async def get_orderbook(self, ticker, depth=20):
            self.calls += 1
            await asyncio.sleep(0.01)
            return {"orderbook_fp": {
                "yes_dollars": [["0.35", "20"]],
                "no_dollars": [["0.64", "20"]],
            }}

    client = Client()
    engine = ExecutionEngine(Settings(_env_file=None, trading_mode="paper"), "paper", [],
                             ["AUTO"], client, PaperExecutor(client, conn, starting_cash=1000),
                             conn=conn)
    ticker = "KXBTC15M-SHARED"
    first, second = await asyncio.gather(
        engine._shared_entry_quote(ticker, 1),
        engine._shared_entry_quote(ticker, 1),
    )
    assert client.calls == 1
    assert first[0] is second[0]
    assert sorted([first[1], second[1]]) == [False, True]
    received = engine._copy_b_shared_quotes[ticker][1]
    third = await engine._shared_entry_quote(ticker, 1)
    assert third == (first[0], True)
    assert engine._copy_b_shared_quotes[ticker][1] == received
    engine._copy_b_shared_quotes[ticker] = (first[0], time.monotonic() - 60)
    await engine._shared_entry_quote(ticker, 1)
    assert client.calls == 2
    # Required-position cycle path does not reuse the entry cache.
    await engine._shared_entry_quote(ticker, 1, use_cache=False)
    assert client.calls == 3
    conn.close()
