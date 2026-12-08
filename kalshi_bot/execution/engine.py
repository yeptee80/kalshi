
"""Paper-only Kalshi execution engine.

Polls markets, evaluates strategies, checks risk, and records
simulated orders. Real-money and exchange-demo order execution
are disabled in this engine.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import json
import logging
import math
import re
import signal as _signal
import sqlite3
import time
import httpx
from collections import Counter
from statistics import median, pstdev

from kalshi_bot.api.client import PROD_BASE, KalshiClient
from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.backtest.runner import load_context
from kalshi_bot.config import DB_PATH, Settings, get_settings
from kalshi_bot.data.external.sports_reference import update_market_references
from kalshi_bot.data.external.market_sources import refresh_public_market_sources
from kalshi_bot.data.store import decode_market_payload, dollars
from kalshi_bot.execution import state
from kalshi_bot.execution.discovery import IncrementalMarketDiscovery
from kalshi_bot.execution.audit import trade_outcome_audit
from kalshi_bot.execution.competition import CompetitionArena
from kalshi_bot.execution.paper import PaperExecutor
from kalshi_bot.execution.risk import RiskManager
from kalshi_bot.execution import settle
from kalshi_bot.execution.decision_review import review_candidate
from kalshi_bot import storage
from kalshi_bot.execution.intelligence import (
    extract_market_features, market_feature_report, market_supports_learning_observation,
    predict_yes, record_feature_sample, resolve_feature_sample,
    training_samples_from_database, MODEL_MIN_SAMPLES,
)
from kalshi_bot.execution.shadow import (
    observe_shadow_quotes,
    record_shadow_signal,
    shadow_performance,
    shadow_research_report,
)
from kalshi_bot.execution.util import (
    Book,
    now_iso,
    parse_orderbook,
    today_utc,
)
from kalshi_bot.strategies import STRATEGIES
from kalshi_bot.strategies.base import MarketState, Strategy
from kalshi_bot.strategies.candle_analysis import analyze_candles
from kalshi_bot.strategies.sports_combo import settle_simulated_combos

log = logging.getLogger("kalshi_bot.engine")

# The previous 1.5-second wrapper routinely cancelled public GETs before the
# shared 3-rps limiter or a transient Railway/network delay could complete.
# Keep this bounded, but let the HTTP client's own connect/read deadlines do
# the primary timeout work.
ORDERBOOK_REQUEST_TIMEOUT_SECONDS = 8.0

DEFAULT_SERIES = ["AUTO"]
DEFAULT_STRATEGIES = [
    "cross_market_candles", "sports_devig", "inplay_favorite",
]
HIGH_PRICE_ENTRY_THRESHOLD = 0.85
HIGH_PRICE_MIN_EXPECTED_NET = 0.01
HIGH_PRICE_MIN_RETURN_ON_RISK = 0.10
HIGH_PRICE_MAX_MODEL_DISAGREEMENT = 0.10
MODEL_ENTRY_MIN_NET_EXPECTED = 0.01
MODEL_ENTRY_SLIPPAGE_BUFFER = 0.01


def review_high_price_entry(
    side: str, side_price: float, strategy_side_probability: float,
    validated_side_probability: float | None,
) -> dict:
    """Require an independently validated edge before risking near-par contracts."""
    price = float(side_price)
    fee = taker_fee(price, 1.0)
    upside = max(0.0, 1.0 - price - fee)
    downside = price + fee
    if validated_side_probability is None:
        return {
            "allowed": False, "reason": "validated independent probability unavailable",
            "fee_per_contract": fee, "maximum_upside_after_fee": upside,
            "downside_risk_with_fee": downside, "expected_net_per_contract": None,
            "model_disagreement": None,
        }
    probability = min(1.0, max(0.0, float(validated_side_probability)))
    strategy_probability = min(1.0, max(0.0, float(strategy_side_probability)))
    slippage = MODEL_ENTRY_SLIPPAGE_BUFFER
    expected_net = probability - price - fee - slippage
    downside_with_execution_cost = downside + slippage
    disagreement = abs(strategy_probability - probability)
    if upside < HIGH_PRICE_MIN_EXPECTED_NET:
        reason = "insufficient remaining upside after entry fee"
    elif disagreement > HIGH_PRICE_MAX_MODEL_DISAGREEMENT:
        reason = "strategy estimate conflicts with validated independent model"
    elif expected_net < HIGH_PRICE_MIN_EXPECTED_NET:
        reason = "expected net value after fees below minimum"
    elif downside_with_execution_cost <= 0 or expected_net / downside_with_execution_cost < HIGH_PRICE_MIN_RETURN_ON_RISK:
        reason = "expected return is too small relative to downside risk"
    else:
        reason = "validated probability supports positive fee-aware expected value"
    return {
        "allowed": reason == "validated probability supports positive fee-aware expected value",
        "reason": reason, "fee_per_contract": fee,
        "slippage_buffer_per_contract": slippage,
        "maximum_upside_after_fee": upside, "downside_risk_with_fee": downside,
        "expected_net_per_contract": expected_net,
        "expected_return_on_risk": expected_net / downside_with_execution_cost
        if downside_with_execution_cost > 0 else None,
        "model_disagreement": disagreement,
        "validated_side_probability": probability,
    }


def review_validated_model_entry(
    side: str, side_price: float, validated_side_probability: float,
) -> dict:
    """Require model-backed signals to clear entry fees and a slippage cushion."""
    price = min(1.0, max(0.0, float(side_price)))
    probability = min(1.0, max(0.0, float(validated_side_probability)))
    fee = taker_fee(price, 1.0)
    expected_net = probability - price - fee - MODEL_ENTRY_SLIPPAGE_BUFFER
    return {
        "allowed": expected_net >= MODEL_ENTRY_MIN_NET_EXPECTED,
        "expected_net_per_contract": expected_net,
        "probability": probability,
        "price": price,
        "entry_fee": fee,
        "slippage_buffer": MODEL_ENTRY_SLIPPAGE_BUFFER,
        "minimum_net_expected": MODEL_ENTRY_MIN_NET_EXPECTED,
    }


def _refresh_accounting_gate(conn: sqlite3.Connection, cash: float) -> dict:
    """Persist a fail-closed entry gate from independent cash-flow evidence."""
    report = state.paper_accounting_diagnostics(conn, cash, {})
    flow = report.get("cash_flow_reconciliation") or {}
    settlement_rows = report.get("settlement_cash_reconciliation_by_ticker") or []
    settlement_ok = all(abs(float(row.get("difference", 0.0))) < 0.005 for row in settlement_rows)
    cash_ok = abs(float(report.get("cash_reconciliation_difference", float("inf")))) < 0.005
    ok = cash_ok and bool(flow.get("ok")) and settlement_ok
    state.set_status(conn, "paper_accounting_halt", "off" if ok else "on")
    reason = "" if ok else (
        f"cash_vs_ledger={float(report.get('cash_reconciliation_difference', 0.0)):+.4f}; "
        f"fill_or_settlement_mismatches={len(flow.get('mismatches') or [])}; "
        f"first_mismatch={(flow.get('mismatches') or [{}])[0].get('ticker', 'none')}/"
        f"{(flow.get('mismatches') or [{}])[0].get('kind', 'none')}; "
        f"settlement_audit_ok={settlement_ok}"
    )
    state.set_status(conn, "paper_accounting_halt_reason", reason)
    state.set_status(conn, "paper_accounting_gate_checked_at", now_iso())
    state.set_status(conn, "paper_accounting_gate_report", json.dumps({
        "ok": ok,
        "cash_reconciliation_difference": report.get("cash_reconciliation_difference"),
        "cash_flow_reconciliation": flow,
        "settlement_cash_reconciliation_by_ticker": settlement_rows,
    }, sort_keys=True))
    if not ok:
        log.error("paper accounting entry gate ON: %s; scanning and settlement continue", reason)
    return report


def _fresh_crypto_spot(conn: sqlite3.Connection, market: dict, now_ts: int) -> tuple[str | None, float | None]:
    text = " ".join(str(market.get(key) or "") for key in ("ticker", "title", "subtitle", "yes_sub_title")).lower()
    ticker_text = " ".join(str(market.get(key) or "") for key in ("ticker", "series_ticker")).upper()
    asset = None
    asset_aliases = {
        "BTC": ("bitcoin", "btc"), "ETH": ("ethereum", "eth"),
        "SOL": ("solana", "sol"), "ZEC": ("zcash", "zec"),
    }
    for symbol, aliases in asset_aliases.items():
        # Match full names and standalone symbols in contract text. Kalshi
        # series tickers compact symbols into names such as KXBTC15M.
        named = any(alias in text for alias in aliases if len(alias) > 3)
        standalone = any(re.search(rf"\b{re.escape(alias)}\b", text, re.I)
                         for alias in aliases if len(alias) <= 4)
        compact_ticker = f"KX{symbol}" in ticker_text
        if named or standalone or compact_ticker:
            asset = symbol
            break
    if not asset:
        return None, None
    rows = conn.execute(
        "SELECT source,close,candle_ts FROM bot_external_candles WHERE asset=? AND candle_ts>=? "
        "AND candle_ts<=? ORDER BY candle_ts DESC", (asset, now_ts - 180, now_ts + 2),
    ).fetchall()
    latest_by_source = {}
    for row in rows:
        latest_by_source.setdefault(row["source"], float(row["close"]))
    if len(latest_by_source) < 2:
        return asset, None
    return asset, median(latest_by_source.values())


def _historical_crypto_candles(conn: sqlite3.Connection, asset: str | None,
                               now_ts: int, hours: int = 24) -> list[dict]:
    """Build a minute spot series with provider provenance.

    The spot *price* used against contract thresholds still requires two fresh
    venues in ``_fresh_crypto_spot``. Candle history is different: demanding
    two venues at the identical minute dropped the entire indicator series
    whenever one provider missed a timestamp. Retain a single-provider bar for
    technical context and record its source count so validation can account
    for weaker provenance.
    """
    if not asset:
        return []
    rows = conn.execute(
        "SELECT candle_ts,source,open,high,low,close,volume FROM bot_external_candles "
        "WHERE asset=? AND candle_ts>=? AND candle_ts<=? ORDER BY candle_ts,source",
        (asset, now_ts - hours * 3600, now_ts),
    ).fetchall()
    by_minute: dict[int, list] = {}
    for row in rows:
        by_minute.setdefault(int(row["candle_ts"]), []).append(row)
    out = []
    for stamp, group in sorted(by_minute.items()):
        sources = {str(row["source"]) for row in group}
        if not sources:
            continue
        # Use a median when venues align; otherwise retain the freshest
        # reported minute rather than turning a short provider gap into a zero
        # length candle series. Venue count is kept with every bar.
        out.append({
            "end_ts": stamp,
            "open": median(float(row["open"]) for row in group),
            "high": median(float(row["high"]) for row in group),
            "low": median(float(row["low"]) for row in group),
            "close": median(float(row["close"]) for row in group),
            "volume": median(float(row["volume"]) for row in group),
            "source_count": len(sources),
            "consensus": len(sources) >= 2,
            "sources": sorted(sources),
        })
    return out


def _contract_threshold(market: dict) -> float | None:
    text = " ".join(str(market.get(key) or "") for key in ("title", "subtitle", "yes_sub_title"))
    match = re.search(r"(?:above|below|over|under|at least|at most|greater than|less than)\s*\$?([0-9][0-9,]*(?:\.\d+)?)", text, re.I)
    if not match:
        return None
    try:
        value = float(match.group(1).replace(",", ""))
        return value if math.isfinite(value) and value > 0 else None
    except ValueError:
        return None


class ExecutionEngine:
    def __init__(
        self,
        settings: Settings,
        mode: str,
        strategies: list[Strategy],
        series: list[str],
        client: KalshiClient,
        executor,
        conn: sqlite3.Connection | None = None,
        interval: float = 60.0,
        bankroll: float = 1000.0,
    ):
        if mode != "paper":
            raise RuntimeError(
                "REFUSED: paper trading only"
            )

        if not isinstance(executor, PaperExecutor):
            raise RuntimeError(
                "REFUSED: PaperExecutor required"
            )

        self.settings = settings
        self.mode = "paper"
        self.strategies = strategies
        selected = {strategy.name for strategy in strategies}
        self.shadow_strategies = []
        for name, strategy_type in STRATEGIES.items():
            if name in selected:
                continue
            try:
                self.shadow_strategies.append(strategy_type())
            except Exception:
                log.exception("could not initialize paper shadow strategy %s", name)
        self.series = series
        self.client = client
        self.executor = executor
        self.conn = conn if conn is not None else state.connect()
        self.competition = CompetitionArena(self.conn)
        self.interval = interval
        self.storage_monitor = storage.StorageMonitor(DB_PATH)
        self.discovery = IncrementalMarketDiscovery(
            client, self.conn,
            additional_series=[ticker for ticker in series if ticker != "AUTO"],
            storage_monitor=self.storage_monitor,
        )
        self.client.discovery_paused = False
        self._cycle_number = int(state.get_status(self.conn, "paper_cycle_count", "0") or 0)

        self.risk = RiskManager(
            settings,
            self.conn,
            "paper",
            bankroll=bankroll,
        )

        self._stop = asyncio.Event()
        self.position_monitor_interval = 2.0
        self.position_monitor_batch = 5
        self.position_monitor_stats = {
            "polls": 0, "quotes": 0, "errors": 0, "last_poll_at": None,
            "last_position_count": 0, "max_position_quote_age_seconds": None,
        }
        self._position_monitor_cursor = 0
        self._last_settlement_log_signature = None
        self._last_position_status_write = 0.0
        self._last_monitor_error_log = 0.0
        self._last_settlement_error_log = 0.0

    def request_stop(self) -> None:
        self._stop.set()

    async def run(
        self,
        max_seconds: float | None = None,
    ) -> None:
        loop = asyncio.get_running_loop()

        for s in (_signal.SIGINT, _signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(
                    s, self.request_stop
                )

        deadline = (
            loop.time() + max_seconds
            if max_seconds is not None
            else None
        )

        state.set_status(
            self.conn, "engine_running", "true"
        )
        state.set_status(
            self.conn, "mode", "paper"
        )

        discovery_task = asyncio.create_task(self.discovery.run(self._stop), name="paper-market-discovery")
        monitor_task = asyncio.create_task(self._fast_position_monitor(), name="paper-position-monitor")
        learning_task = asyncio.create_task(self._background_model_training(), name="paper-model-training")
        settlement_task = asyncio.create_task(self._settlement_monitor(), name="paper-settlement-monitor")
        storage_task = asyncio.create_task(self._storage_monitor(), name="paper-storage-monitor")
        try:
            while not self._stop.is_set():
                disk_full = False
                try:
                    await self.cycle()
                except Exception as exc:
                    disk_full = self.storage_monitor.note_write_failure(exc)
                    if not disk_full:
                        log.exception("cycle failed")

                if (
                    deadline is not None
                    and loop.time() >= deadline
                ):
                    break

                with contextlib.suppress(
                    asyncio.TimeoutError
                ):
                    await asyncio.wait_for(
                        self._stop.wait(),
                        timeout=max(self.interval, 30.0) if disk_full else self.interval,
                    )
        finally:
            for task in (discovery_task, monitor_task, learning_task, settlement_task, storage_task):
                task.cancel()
            for task in (discovery_task, monitor_task, learning_task, settlement_task, storage_task):
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            state.set_status(
                self.conn, "engine_running", "false"
            )
            log.info("paper engine stopped")

    async def _fast_position_monitor(self) -> None:
        """Poll open-position books independently of full catalog scans."""
        while not self._stop.is_set():
            started = asyncio.get_running_loop().time()
            try:
                await self.monitor_positions_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.position_monitor_stats["errors"] += 1
                self.position_monitor_stats["last_task_error"] = type(exc).__name__
                if self.storage_monitor.note_write_failure(exc):
                    pass
                elif time.monotonic() - self._last_monitor_error_log >= 60:
                    log.exception("fast paper-position monitor failed (%s); repeat logs are rate-limited for 60 seconds",
                                  type(exc).__name__)
                    self._last_monitor_error_log = time.monotonic()
            elapsed = asyncio.get_running_loop().time() - started
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=max(0.1, self.position_monitor_interval - elapsed))

    async def _storage_monitor(self) -> None:
        """Watch volume pressure and prune stale raw data before it reaches full."""
        while not self._stop.is_set():
            try:
                metrics = self.storage_monitor.observe()
                now = time.monotonic()
                self.storage_monitor.last_usage = metrics
                preventive_due, daily_due = self.storage_monitor.maintenance_due(now)
                if preventive_due or daily_due:
                    self.storage_monitor.last_maintenance = now
                    if preventive_due:
                        self.storage_monitor.last_pressure_maintenance = now
                    try:
                        maintenance = await asyncio.to_thread(storage.daily_maintenance, DB_PATH)
                        log.warning("daily storage maintenance at %.2f%% volume use: %s",
                                    metrics["used_percent"], maintenance)
                        self.storage_monitor.note_maintenance_success()
                        self.storage_monitor.note_write_success()
                    except sqlite3.Error as exc:
                        self.storage_monitor.note_maintenance_failure()
                        self.storage_monitor.last_maintenance = time.monotonic()
                        self.storage_monitor.last_pressure_maintenance = time.monotonic()
                        if self.storage_monitor.note_write_failure(exc):
                            pass
                        else:
                            log.error("storage maintenance failed (%s); retries paused for 24 hours",
                                      type(exc).__name__)
                    except OSError as exc:
                        self.storage_monitor.note_maintenance_failure()
                        self.storage_monitor.last_maintenance = time.monotonic()
                        self.storage_monitor.last_pressure_maintenance = time.monotonic()
                        if self.storage_monitor.note_write_failure(exc):
                            pass
                        else:
                            log.error("storage maintenance failed (%s); retries paused for 24 hours",
                                      type(exc).__name__)
                if now - self.storage_monitor.last_report_log >= 300:
                    state.set_status(self.conn, "storage_usage", json.dumps(metrics, sort_keys=True))
                    previous_inventory = None
                    try:
                        previous_inventory = json.loads(
                            state.get_status(self.conn, "storage_inventory", "") or ""
                        )
                    except (TypeError, ValueError, json.JSONDecodeError):
                        pass
                    inventory = storage.database_inventory(self.conn, DB_PATH)
                    inventory["files"] = storage.file_inventory(DB_PATH, limit=10)
                    inventory["growth_since_previous"] = storage.inventory_growth(
                        inventory, previous_inventory,
                    )
                    inventory["observed_at"] = now_iso()
                    state.set_status(
                        self.conn, "storage_inventory",
                        json.dumps(inventory, sort_keys=True),
                    )
                    log.info("storage inventory: %s", inventory)
                    self.storage_monitor.last_report_log = now
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self.storage_monitor.note_write_failure(exc):
                    pass
                elif time.monotonic() - self.storage_monitor.last_error_log >= 60:
                    log.exception("storage monitor failed; will retry in 30 seconds")
                    self.storage_monitor.last_error_log = time.monotonic()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=30)

    async def _settlement_monitor(self) -> None:
        """Settle expired paper positions independently of catalog and trade cycles."""
        while not self._stop.is_set():
            started = asyncio.get_running_loop().time()
            cash_before = float(self.executor.cash)
            try:
                records = await settle.settle_open_positions(
                    self.client, self.conn, "paper",
                )
                competition_settlement = await self.competition.settle_expired(self.client)
                if competition_settlement.get("settled"):
                    log.info("competition settlement resolved official outcomes: %s", competition_settlement)
                cash_after = state.recover_paper_cash(self.conn, self.settings.starting_balance)
                self.executor.cash = cash_after
                audit = _refresh_accounting_gate(self.conn, cash_after)
                metrics_raw = state.get_status(self.conn, "settlement_worker_metrics", "{}") or "{}"
                try:
                    metrics = json.loads(metrics_raw)
                except (TypeError, ValueError):
                    metrics = {}
                pending = int(metrics.get("progress_pending", 0) or 0)
                timeouts = int(metrics.get("timeouts", 0) or 0)
                expired_pending = int(metrics.get("expired_positions_pending", 0) or 0)
                status = "partial" if pending or timeouts or expired_pending else "ok"
                state.set_status(self.conn, "settlement_step_status", status)
                state.set_status(
                    self.conn, "settlement_step_error",
                    f"expired_positions={expired_pending}; pending_retries={pending}; timeouts={timeouts}"
                    if status == "partial" else "",
                )
                signature = (
                    status, pending, timeouts, expired_pending,
                    int(metrics.get("deferred_backoff", 0)),
                    round(float(metrics.get("expired_cost_basis_pending", 0.0)), 2),
                    round(float(metrics.get("trapped_cost_basis", 0.0)), 2),
                    round(cash_after - cash_before, 2),
                    bool(audit.get("cash_flow_reconciliation", {}).get("ok")),
                )
                if records or signature != self._last_settlement_log_signature:
                    log.info(
                        "PAPER SETTLEMENT worker status=%s settled=%d attempted=%d lookups=%d "
                        "timeouts=%d deferred=%d expired_positions_pending=%d "
                        "expired_cost_basis_pending=%.2f retry_rows=%d trapped_cost_basis=%.2f "
                        "cash_delta=%+.4f accounting_reconciled=%s duration_seconds=%.3f",
                        status, len(records), int(metrics.get("attempted", 0)),
                        int(metrics.get("lookups", 0)), timeouts,
                        int(metrics.get("deferred_backoff", 0)), expired_pending,
                        float(metrics.get("expired_cost_basis_pending", 0.0)), pending,
                        float(metrics.get("trapped_cost_basis", 0.0)), cash_after - cash_before,
                        bool(audit.get("cash_flow_reconciliation", {}).get("ok")),
                        asyncio.get_running_loop().time() - started,
                    )
                    self._last_settlement_log_signature = signature
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                state.set_status(self.conn, "settlement_step_status", "error")
                state.set_status(self.conn, "settlement_step_error", f"{type(exc).__name__}: {str(exc)[:180]}")
                if time.monotonic() - self._last_settlement_error_log >= 60:
                    log.exception("independent paper settlement pass failed; repeat logs are rate-limited for 60 seconds")
                    self._last_settlement_error_log = time.monotonic()
            elapsed = asyncio.get_running_loop().time() - started
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=max(5.0, 15.0 - elapsed))

    async def monitor_positions_once(self) -> dict:
        """Refresh a bounded round-robin batch, exiting only through paper logic."""
        positions = state.get_positions(self.conn, "paper")
        competition_tickers = self.competition.open_tickers()
        tickers = sorted(set(positions) | competition_tickers)
        self.position_monitor_stats["polls"] += 1
        self.position_monitor_stats["last_poll_at"] = now_iso()
        self.position_monitor_stats["last_position_count"] = len(tickers)
        if not tickers:
            if time.monotonic() - self._last_position_status_write >= 30:
                state.set_status(self.conn, "paper_position_monitor", json.dumps(self.position_monitor_stats, sort_keys=True))
                self._last_position_status_write = time.monotonic()
            return dict(self.position_monitor_stats)
        start = self._position_monitor_cursor % len(tickers)
        rotated = tickers[start:] + tickers[:start]
        batch = rotated[:self.position_monitor_batch]
        self._position_monitor_cursor = (start + len(batch)) % max(1, len(tickers))
        monitor_loop = asyncio.get_running_loop()
        observed = monitor_loop.time()
        marks = {}
        closed = []
        failures = Counter()
        for ticker in batch:
            position = state.get_positions(self.conn, "paper").get(ticker)
            try:
                raw = await asyncio.wait_for(
                    self.client.get_orderbook(ticker),
                    timeout=ORDERBOOK_REQUEST_TIMEOUT_SECONDS,
                )
                book = parse_orderbook(raw)
                self.position_monitor_stats["quotes"] += 1
                self.competition.monitor_quote(ticker, book)
                if position is None:
                    continue
                liquidation = book.best_bid if float(position["contracts"]) > 0 else book.best_ask
                if liquidation is not None:
                    marks[ticker] = liquidation
                # The executor logs HOLD for missing liquidity and for positions
                # below/inside the trailing trigger. Keep this call unconditional.
                candle_rows = state.recent_live_candles(
                    self.conn, int(time.time()) - 4 * 3600, ticker=ticker,
                ).get(ticker, [])
                candle_analysis = analyze_candles(
                    candle_rows, observed_at=time.time(),
                    base_minutes=min((int(row.get("period_minutes") or 1)
                                      for row in candle_rows), default=1),
                )
                base_minutes = min((int(row.get("period_minutes") or 1)
                                    for row in candle_rows), default=1)
                current_frame = (candle_analysis.get("by_timeframe") or {}).get(str(base_minutes)) or {}
                latest_minute_ts = current_frame.get("last_bar_end_ts")
                candles_fresh = (latest_minute_ts is not None
                                 and time.time() - float(latest_minute_ts)
                                 <= max(240, base_minutes * 60 * 1.5))
                yes_side = float(position["contracts"]) > 0
                bullish = float(candle_analysis.get("bullish_score") or 0.0)
                bearish = float(candle_analysis.get("bearish_score") or 0.0)
                aligned = bullish - bearish if yes_side else bearish - bullish
                reversal = bearish if yes_side else bullish
                depth_levels = book.bids if yes_side else book.asks
                visible_depth = sum(max(0.0, float(size)) for _, size in depth_levels[:5])
                depth_factor = min(1.0, visible_depth / max(1.0, abs(float(position["contracts"]))))
                quote_spread = ((book.best_ask - book.best_bid)
                                if book.best_ask is not None and book.best_bid is not None else 0.20)
                spread_factor = max(0.0, 1.0 - max(0.0, float(quote_spread)) / 0.20)
                conditions = {
                    "trend_strength_aligned": max(-1.0, min(1.0, aligned)) if candles_fresh else 0.0,
                    "reversal_pressure": reversal if candles_fresh else 0.0,
                    "liquidity_factor": depth_factor * spread_factor,
                    "candlestick_timeframes": candle_analysis.get("timeframes_minutes", []),
                    "candlestick_patterns": candle_analysis.get("patterns", []),
                    "candlestick_age_seconds": max(0.0, time.time() - float(latest_minute_ts)
                    - base_minutes * 60)
                    if latest_minute_ts is not None else None,
                }
                closed.extend(self.executor.take_quick_profits(
                    {ticker: book}, {ticker: conditions},
                ))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures[type(exc).__name__] += 1
                self.position_monitor_stats["errors"] += 1
                if position is not None:
                    self.executor._log_hold(
                        ticker, position, None,
                        f"independent monitor quote failed; position remains open; error={type(exc).__name__}",
                    )
        elapsed = monitor_loop.time() - observed
        self.position_monitor_stats["max_position_quote_age_seconds"] = round(elapsed, 3)
        self.position_monitor_stats["last_errors"] = dict(failures)
        self.position_monitor_stats["last_closed_positions"] = [row.get("ticker") for row in closed]
        self.position_monitor_stats["poll_interval_seconds"] = self.position_monitor_interval
        self.position_monitor_stats["api_limiter_minimum_request_interval_seconds"] = getattr(self.client, "_min_interval", None)
        if time.monotonic() - self._last_position_status_write >= 30 or closed:
            state.set_status(self.conn, "paper_position_monitor", json.dumps(self.position_monitor_stats, sort_keys=True))
            self._last_position_status_write = time.monotonic()
        if closed:
            log.info("fast paper-position monitor closed %d position(s): %s", len(closed), [row["ticker"] for row in closed])
        return dict(self.position_monitor_stats)

    async def _background_model_training(self) -> None:
        """Train only on settled, persistent market samples; retain champion on failure."""
        while not self._stop.is_set():
            try:
                active_raw = state.get_status(self.conn, "adaptive_market_model", "{}") or "{}"
                try:
                    active = json.loads(active_raw)
                except (TypeError, ValueError):
                    active = {}
                existing_samples = training_samples_from_database(self.conn)
                sample_count = len(existing_samples)
                last_count = int(state.get_status(self.conn, "adaptive_model_last_sample_count", "-1") or -1)
                if (sample_count >= MODEL_MIN_SAMPLES and sample_count > last_count
                        and (last_count < MODEL_MIN_SAMPLES
                             or sample_count - last_count >= 25)):
                    # SQLite reads stay on the event-loop thread; only the pure
                    # CPU fit moves to the worker thread.
                    from kalshi_bot.execution.intelligence import train_candidate
                    result = await asyncio.to_thread(train_candidate, existing_samples, active or None)
                    state.set_status(self.conn, "adaptive_market_model_training", json.dumps(result, sort_keys=True))
                    state.set_status(self.conn, "adaptive_model_last_sample_count", str(sample_count))
                    research_report = {
                        "split": result.get("split", {}),
                        "challengers": result.get("challengers", []),
                        "river_shadow": result.get("river_shadow", {}),
                    }
                    log.info("adaptive model research report: %s",
                             json.dumps(research_report, sort_keys=True, separators=(",", ":")))
                    if result.get("status") == "activated":
                        state.set_status(self.conn, "adaptive_market_model", json.dumps(result["candidate"], sort_keys=True))
                        log.info("adaptive market model activated after chronological validation: n=%d brier=%.4f baseline=%.4f",
                                 sample_count, result["candidate"]["validation_brier"], result["candidate"]["baseline_brier"])
                    elif result.get("status") == "rejected":
                        candidate = result.get("candidate") or {}
                        log.info(
                            "adaptive market model candidate rejected; validated model preserved: "
                            "n=%d reason=%s fresh_validation=%s brier=%s baseline=%s active_brier=%s",
                            sample_count, result.get("rejection_reason", "candidate_failed_validation"),
                            result.get("fresh_validation_count", candidate.get("validation_count")),
                            candidate.get("validation_brier"), candidate.get("baseline_brier"),
                            candidate.get("active_model_fresh_validation_brier"),
                        )
                    else:
                        log.info(
                            "adaptive market model is waiting for resolved data: n=%d status=%s fresh_validation=%s",
                            sample_count, result.get("status"), result.get("fresh_validation_count"),
                        )
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("adaptive market model training failed; active model retained")
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=1800.0)

    def _build_daily_report(self, equity: float, diagnostics: dict) -> dict:
        """Persist an auditable, local daily paper performance summary."""
        day = today_utc()
        first = self.conn.execute(
            "SELECT equity FROM bot_equity WHERE mode='paper' ORDER BY ts,rowid LIMIT 1"
        ).fetchone()
        day_start = state.equity_at_day_start(self.conn, "paper", day)
        outcomes = self.conn.execute(
            "SELECT strategy,ticker,outcome,realized_pnl,fees,details_json,ts "
            "FROM bot_trade_outcomes WHERE mode='paper' ORDER BY ts"
        ).fetchall()
        wins = sum(float(row["realized_pnl"]) > 0 for row in outcomes)
        losses = sum(float(row["realized_pnl"]) < 0 for row in outcomes)
        daily_outcomes = [row for row in outcomes if str(row["ts"] or "").startswith(day)]
        by_strategy: dict[str, dict] = {}
        by_market: dict[str, dict] = {}
        by_category: dict[str, dict] = {}
        by_entry_price: dict[str, dict] = {}
        durations = []
        market_categories = {}
        for ticker in {str(row["ticker"]) for row in outcomes}:
            market_row = self.conn.execute("SELECT raw FROM markets WHERE ticker=?", (ticker,)).fetchone()
            try:
                market_payload = decode_market_payload(market_row["raw"]) if market_row else {}
            except (TypeError, ValueError, json.JSONDecodeError):
                market_payload = {}
            market_categories[ticker] = str(
                market_payload.get("_paper_category") or market_payload.get("category") or "unknown"
            )

        def add_performance(bucket: dict, key: str, row) -> None:
            item = bucket.setdefault(key, {"completed": 0, "wins": 0, "losses": 0,
                                           "net_after_fees": 0.0, "fees": 0.0})
            net = float(row["realized_pnl"])
            item["completed"] += 1
            item["wins"] += int(net > 0)
            item["losses"] += int(net < 0)
            item["net_after_fees"] += net
            item["fees"] += float(row["fees"] or 0)

        for row in outcomes:
            add_performance(by_strategy, str(row["strategy"] or "unknown"), row)
            add_performance(by_market, str(row["ticker"] or "unknown"), row)
            category = market_categories.get(str(row["ticker"]), "unknown")
            add_performance(by_category, category, row)
            try:
                details = json.loads(row["details_json"] or "{}")
                if not isinstance(details, dict):
                    details = {}
            except (TypeError, ValueError, json.JSONDecodeError):
                details = {}
            entry_price = details.get("entry_contract_price")
            if entry_price is None:
                entry_price = details.get("entry_price")
            try:
                if entry_price is not None:
                    price = float(entry_price)
                    if 0.0 <= price < 0.50:
                        price_bucket = "under_50c"
                    elif price < 0.70:
                        price_bucket = "50_to_69c"
                    elif price < 0.85:
                        price_bucket = "70_to_84c"
                    elif price < 0.95:
                        price_bucket = "85_to_94c"
                    else:
                        price_bucket = "95c_plus"
                    add_performance(by_entry_price, price_bucket, row)
            except (TypeError, ValueError):
                pass
            try:
                opened = details.get("position_opened_at")
                exited = details.get("exit_timestamp") or row["ts"]
                if opened:
                    duration = (dt.datetime.fromisoformat(exited.replace("Z", "+00:00")) -
                                dt.datetime.fromisoformat(opened.replace("Z", "+00:00"))).total_seconds()
                    if duration >= 0:
                        durations.append(duration)
            except (TypeError, ValueError, AttributeError):
                pass
        equity_rows = [float(row[0]) for row in self.conn.execute(
            "SELECT equity FROM bot_equity WHERE mode='paper' ORDER BY ts,rowid")]
        peak = -float("inf")
        max_drawdown = 0.0
        for value in equity_rows:
            peak = max(peak, value)
            if peak > 0:
                max_drawdown = max(max_drawdown, (peak - value) / peak)
        realized = sum(float(row["realized_pnl"]) for row in outcomes)
        exit_method = {name: {"completed": 0, "net_after_fees": 0.0, "fees": 0.0,
                              "wins": 0, "_trade_net": []}
                       for name in ("trailing_or_quick_exit", "hold_to_settlement", "other")}
        for row in outcomes:
            kind = str(row["outcome"] or "")
            if "trailing" in kind or "quick" in kind:
                group = "trailing_or_quick_exit"
            elif kind in ("yes", "no", "void", "settlement"):
                group = "hold_to_settlement"
            else:
                group = "other"
            exit_method[group]["completed"] += 1
            exit_method[group]["net_after_fees"] += float(row["realized_pnl"])
            exit_method[group]["fees"] += float(row["fees"] or 0)
            exit_method[group]["wins"] += int(float(row["realized_pnl"]) > 0)
            exit_method[group]["_trade_net"].append(float(row["realized_pnl"]))
        for metrics in exit_method.values():
            sample = metrics.pop("_trade_net")
            metrics["win_rate"] = metrics["wins"] / metrics["completed"] if metrics["completed"] else None
            metrics["average_net_per_trade"] = sum(sample) / len(sample) if sample else None
            spread = pstdev(sample) if len(sample) > 1 else 0.0
            metrics["risk_adjusted_net_return"] = (metrics["average_net_per_trade"] / spread
                                                   if spread > 0 else None)
        shadow = shadow_performance(self.conn)
        shadow_entry_ranges: dict[str, dict] = {}
        for row in self.conn.execute(
            "SELECT entry_price,hold_pnl,quick_exit_pnl,trailing_exit_pnl "
            "FROM bot_shadow_trades WHERE status='settled' AND entry_price IS NOT NULL"
        ):
            entry = float(row["entry_price"])
            if entry < 0.50:
                price_bucket = "under_50c"
            elif entry < 0.70:
                price_bucket = "50_to_69c"
            elif entry < 0.85:
                price_bucket = "70_to_84c"
            elif entry < 0.95:
                price_bucket = "85_to_94c"
            else:
                price_bucket = "95c_plus"
            bucket = shadow_entry_ranges.setdefault(price_bucket, {})
            for method, column in (
                ("hold_to_settlement", "hold_pnl"),
                ("quick_exit", "quick_exit_pnl"),
                ("trailing_exit", "trailing_exit_pnl"),
            ):
                value = row[column]
                if value is None:
                    continue
                item = bucket.setdefault(method, {"samples": 0, "net_per_contract": 0.0, "wins": 0})
                item["samples"] += 1
                item["net_per_contract"] += float(value)
                item["wins"] += int(float(value) > 0)
        for bucket in shadow_entry_ranges.values():
            for item in bucket.values():
                item["average_net_per_contract"] = item["net_per_contract"] / item["samples"]
                item["win_rate"] = item["wins"] / item["samples"]
        try:
            settlement_progress = json.loads(
                state.get_status(self.conn, "settlement_worker_metrics", "{}") or "{}"
            )
        except (TypeError, ValueError):
            settlement_progress = {}
        health = [dict(row) for row in self.conn.execute(
            "SELECT source,checked_at,status,detail FROM bot_external_source_health ORDER BY source")]
        accounting = {}
        try:
            accounting = json.loads(state.get_status(self.conn, "paper_accounting_diagnostics", "{}") or "{}")
        except (TypeError, ValueError):
            pass
        return {
            "day_utc": day,
            "starting_equity": float(first[0]) if first else float(self.settings.starting_balance),
            "day_start_equity": day_start,
            "current_equity": float(equity),
            "net_profit_loss_since_start_after_fees": float(equity) - float(self.settings.starting_balance),
            "realized_net_profit_loss_after_fees": realized,
            "daily_realized_net_profit_loss_after_fees": sum(float(row["realized_pnl"]) for row in daily_outcomes),
            "daily_completed_trades": len(daily_outcomes),
            "daily_wins": sum(float(row["realized_pnl"]) > 0 for row in daily_outcomes),
            "daily_losses": sum(float(row["realized_pnl"]) < 0 for row in daily_outcomes),
            "completed_trades": len(çŸ|¶‰žËkºwµç\˜›ÛÚÊ]ØZ]\Þ[˜Ú[ËØZ]Ù›ÜŠˆÙ[‹˜ÛY[™Ù]ÛÜ™\˜›ÛÚÊXÚÙ\ŠKˆ[Y[Ý][Z[ŠÔ‘T“ÓÒ×Ô‘TUQTÕÕSQSÕUÔÑPÓÓ‘Ë™[XZ[š[™×ØYÙ]
Kˆ
JBˆ^Ù\\Þ[˜Ú[ËØ[˜Ù[Y\œ›ÜŽ‚ˆ˜Z\ÙBˆ^Ù\^Ù\[Ûˆ\È^Î‚ˆ›ÛÚ×Ù˜Z[\™\ÖÝ\J^ÊK—×Û˜[YW××H
ÏHBˆX\šÙ]Ø›ÛÚ×Ý[˜]˜Z[X›VÂˆˆžÛX\šÙ]™Ù]
	×Ü\\—ØØ]YÛÜžIÊHÜˆX\šÙ]™Ù]
	ØØ]YÛÜžIÊHÜˆ	ÓÝ\‰ß_‚ˆˆžÛX\šÙ]™Ù]
	×Ü\\—Ù\˜][Û—ØXÚÙ]	ÊHÜˆ	Ý[šÛ›ÝÛ‰ß_Ý\J^ÊK—×Û˜[YW×ßH‚ˆH
ÏHBˆÙËØ\›š[™Êˆœ\\ˆÜ™\˜›ÛÚÈ[˜]˜Z[X›H›Üˆ	\È
	\ÊH‹XÚÙ\‹\J^ÊK—×Û˜[YW×Ëˆ
BˆÛÛ[YB‚ˆYˆ›ÛÚË™[\N‚ˆX\šÙ]Ø›ÛÚ×Ý[˜]˜Z[X›VÂˆˆžÛX\šÙ]™Ù]
	×Ü\\—ØØ]YÛÜžIÊHÜˆX\šÙ]™Ù]
	ØØ]YÛÜžIÊHÜˆ	ÓÝ\‰ß_‚ˆˆžÛX\šÙ]™Ù]
	×Ü\\—Ù\˜][Û—ØXÚÙ]	ÊHÜˆ	Ý[šÛ›ÝÛ‰ß_[\WÛÜ™\˜›ÛÚÈ‚ˆH
ÏHBˆÛÛ[YB‚ˆ›ÛÚÜÖÝXÚÙ\—HH›ÛÚÂ‚ˆÜÚ][ÛˆHÜÚ][ÛœË™Ù]
XÚÙ\ŠBˆYˆÜÚ][ÛŽ‚ˆÈHÛ™ÈQTÈ\È\]ZY]Y]HQTÈšYÈHÛ™È“È\ÂˆÈ\]ZY]Y]H“ÈšY™\™\Ù[YžHHHQTÈ\ÚË‚ˆ\]ZY][Û—ÛX\šÈH›ÛÚË˜™\ÝØšYYˆÜÚ][Û–È˜ÛÛ˜XÝÈ—Hˆ[ÙH›ÛÚË˜™\ÝØ\ÚÂˆYˆ\]ZY][Û—ÛX\šÈ\È›Ý›Û™N‚ˆX\šÜÖÝXÚÙ\—HH\]ZY][Û—ÛX\šÂˆ[Yˆ›ÛÚË˜™\ÝØšY\È›Ý›Û™N‚ˆX\šÜÖÝXÚÙ\—HH›ÛÚË˜™\ÝØšY‚ˆYˆ›ÝÙ[‹œÝÜ˜YÙWÛ[Ûš]Ü‹˜ÛÛXÝ[Û—Ý›ÝY‚ˆÝ]Kœ™XÛÜ™Û]™WØØ[™JˆÙ[‹˜ÛÛ›‹X\šÙ][
›ÝË[Y\Ý[\

JKˆ›ÛÚË˜™\ÝØšY›ÛÚË˜™\ÝØ\ÚËˆ
Bˆ™XÙ[ØØ[™\ÈHÝ]Kœ™XÙ[Û]™WØØ[™\ÊˆÙ[‹˜ÛÛ›‹[
›ÝË[Y\Ý[\

JHH
ˆÍŒXÚÙ\]XÚÙ\‹ˆ
K™Ù]
XÚÙ\‹×JBˆ\ÜÙ]ÜÝHÙœ™\ÚØÜž\×ÜÜÝ
Ù[‹˜ÛÛ›‹X\šÙ][
›ÝË[Y\Ý[\

JJBˆYˆ\ÜÙ][™\ÜÙ]›Ý[ˆ[™\›Z[™×ØØ[™WØØXÚN‚ˆ[™\›Z[™×ØØ[™WØØXÚVØ\ÜÙ]HHÚ\ÝÜšXØ[ØÜž\×ØØ[™\ÊˆÙ[‹˜ÛÛ›‹\ÜÙ][
›ÝË[Y\Ý[\

JKÝ\œÏLˆ
Bˆ[™\›Z[™×Ü™\ÜØØXÚVØ\ÜÙ]HH[˜[^™WØØ[™\Êˆ[™\›Z[™×ØØ[™WØØXÚVØ\ÜÙ]KØœÙ\™YØ][›ÝË[Y\Ý[\

Kˆ
Bˆ[™\›Z[™×ØØ[™\ÈH[™\›Z[™×ØØ[™WØØXÚK™Ù]
\ÜÙ]Üˆˆ‹×JBˆ[™\›Z[™×ØØ[™WÜ™\ÜH[™\›Z[™×Ü™\ÜØØXÚK™Ù]
\ÜÙ]ÜˆˆŠBˆ™\ÚÛHØÛÛ˜XÝÝ™\ÚÛ
X\šÙ]
BˆžN‚ˆ›Û[YHH›Ø]
X\šÙ]™Ù]
›Û[YWÌÙœŠHÜˆX\šÙ]™Ù]
›Û[YWÙœŠHÜˆX\šÙ]™Ù]
›Û[YHŠHÜˆŒ
Bˆ^Ù\
\Q\œ›Ü‹˜[YQ\œ›ÜŠN‚ˆ›Û[YHHŒˆ™X]\™\ÈH^˜XÝÛX\šÙ]Ù™X]\™\Êˆ›ÛÚË™XÙ[ØØ[™\ËØœÙ\™YØ][›ÝË[Y\Ý[\

KÜÝ\ÜÝˆX\šÙ]Ý›Û[YO]›Û[YK™\ÚÛ]™\ÚÛˆ[™\›Z[™×ØØ[™\Ï][™\›Z[™×ØØ[™\Ëˆ[™\›Z[™×ØØ[™WÜ™\Ü][™\›Z[™×ØØ[™WÜ™\ÜˆØ]YÛÜžO\ÝŠX\šÙ]™Ù]
—Ü\\—ØØ]YÛÜžHŠHÜˆX\šÙ]™Ù]
˜Ø]YÛÜžHŠHÜˆ[šÛ›ÝÛˆŠKˆ
BˆYˆÜÝ\È›Ý›Û™H[™™\ÚÛ\È›Ý›Û™N‚ˆ™X]\™\ÖÈ˜ÛÛ˜XÝÝ™\ÚÛ—HH™\ÚÛˆ™X]\™\ÖÈœÜÝÝ™\ÚÛÙ\Ý[˜ÙWÜÝ—HH
ÜÝH™\ÚÛ
HÈ™\ÚÛˆ™X]\™\ÖÈ[™\›Z[™×Ø\ÜÙ]—HH\ÜÙ]ˆ™X]\™\ÖÈ˜XÝ]™WÛ[Ù[ÞY\×Ü›Ø˜Xš[]H—HH™YXÝÞY\ÊXÝ]™WÛ[Ù[™X]\™\ÊBˆÙ[‹™\ØÛÝ™\žK›X\š×Ø[˜[^™Y
XÚÙ\‹›ÝË[Y\Ý[\

JBˆ[˜[^™YÛX\šÙ]ØÛÝ™\˜YÙVÂˆˆžÛX\šÙ]™Ù]
	×Ü\\—ØØ]YÛÜžIÊHÜˆX\šÙ]™Ù]
	ØØ]YÛÜžIÊHÜˆ	ÓÝ\‰ß_‚ˆˆžÛX\šÙ]™Ù]
	×Ü\\—Ù\˜][Û—ØXÚÙ]	ÊHÜˆ	Ý[šÛ›ÝÛ‰ßH‚ˆH
ÏHBˆX\šÙ]È—Ü\\—Ú[[YÙ[˜ÙH—HH™X]\™\Âˆ™X]\™WÜ]X[]WØÛÝ[ÖÙ™X]\™\ÖÈœ]X[]H—WH
ÏHBˆØ[™WØÛÛ^H™X]\™\Ë™Ù]
˜Ø[™\ÝXÚ×ØÛÛ^ŠHÜˆßBˆØ[™WÛX\šÙ]HØ[™WØÛÛ^™Ù]
›X\šÙ]ŠHÜˆßBˆØ[™WÝ[™\›Z[™ÈHØ[™WØÛÛ^™Ù]
[™\›Z[™ÈŠHÜˆßBˆØ[™\ÝXÚ×ØÛÝ™\˜YÙVÈ›X\šÙ]ÜÙ\šY\È—H
ÏH[
›ÛÛ
Ø[™WÛX\šÙ]™Ù]
˜]˜Z[X›HŠJJBˆØ[™\ÝXÚ×ØÛÝ™\˜YÙVÈ[™\›Z[™×ÜÙ\šY\È—H
ÏH[
›ÛÛ
Ø[™WÝ[™\›Z[™Ë™Ù]
˜]˜Z[X›HŠJJBˆ›Üˆœ˜[YH[ˆØ[™WÛX\šÙ]™Ù]
[YYœ˜[Y\×ÛZ[]\ÈŠHÜˆ×N‚ˆØ[™\ÝXÚ×ØÛÝ™\˜YÙVÙˆ›X\šÙ]ÞÙœ˜[Y_[H—H
ÏHBˆ›Üˆœ˜[YH[ˆØ[™WÝ[™\›Z[™Ë™Ù]
[YYœ˜[Y\×ÛZ[]\ÈŠHÜˆ×N‚ˆØ[™\ÝXÚ×ØÛÝ™\˜YÙVÙˆ[™\›Z[™×ÞÙœ˜[Y_[H—H
ÏHBˆ›Üˆ]\›ˆ[ˆØ[™WÛX\šÙ]™Ù]
œ]\›œÈŠHÜˆ×N‚ˆØ[™\ÝXÚ×Ü]\›—ØÛÝ[ÖÜ]\›—H
ÏHBˆYˆ\ÜÙ]‚ˆØ[™WÜ›ÝÜÈH[™\›Z[™×ØØ[™WØØXÚK™Ù]
\ÜÙ]×JBˆYˆØ[™WÜ›ÝÜÎ‚ˆØ[™\ÝXÚ×ØÛÝ™\˜YÙVÙˆ[™\›Z[™×Ø\ÜÙ]žØ\ÜÙ]H—HH[ŠØ[™WÜ›ÝÜÊBˆØ[™\ÝXÚ×ØÛÝ™\˜YÙVÙˆ[™\›Z[™×ØÛÛœÙ[œÝ\×Ø˜\œÎžØ\ÜÙ]H—HHÝ[Jˆ›ÛÛ
›ÝË™Ù]
˜ÛÛœÙ[œÝ\ÈŠJH›Üˆ›ÝÈ[ˆØ[™WÜ›ÝÜÂˆ
Bˆ›Üˆœ˜[YH[ˆØ[™WÝ[™\›Z[™Ë™Ù]
[YYœ˜[Y\×ÛZ[]\ÈŠHÜˆ×N‚ˆ˜\œÈH
Ø[™WÝ[™\›Z[™Ë™Ù]
˜žWÝ[YYœ˜[YHŠHÜˆßJK™Ù]
ÝŠœ˜[YJKßJBˆØ[™\ÝXÚ×ØÛÝ™\˜YÙVÙˆ[™\›Z[™×ÞØ\ÜÙ]WÞÙœ˜[Y_[H—HH[
˜\œË™Ù]
˜˜\—ØÛÝ[ŠHÜˆ
BˆYˆX\šÙ]ÜÝ\Ü×ÛX\›š[™×ÛØœÙ\˜][ÛŠX\šÙ]
N‚ˆ™XÛÜ™Ù™X]\™WÜØ[\JÙ[‹˜ÛÛ›‹XÚÙ\‹™X]\™\Ë›ÝËš\ÛÙ›Ü›X]

Kˆ]™[ÝXÚÙ\[X\šÙ]™Ù]
™]™[ÝXÚÙ\ˆŠJBˆ™\ÛÛ™YÜ™\Ý[HÝŠX\šÙ]™Ù]
œ™\Ý[ŠHÜˆˆŠK›ÝÙ\Š
BˆYˆ™\ÛÛ™YÜ™\Ý[[ˆ
žY\È‹››È‹›ÚYŠN‚ˆ™\ÛÛ™WÙ™X]\™WÜØ[\JÙ[‹˜ÛÛ›‹XÚÙ\‹™\ÛÛ™YÜ™\Ý[
B‚ˆYˆX\šÙ]™Ù]
—Ü\\—ÜÜÚ][Û—ÛÛ›HŠH[™XÚÙ\ˆ›Ý[ˆÛÛ\]][Û—ÝXÚÙ\œÎ‚ˆÛÛ[YBˆÝ]\Ë˜\[™
ˆX\šÙ]Ý]JˆXÚÙ\]XÚÙ\‹ˆÏ[›ÝËˆY\×ØšYX›ÛÚË˜™\ÝØšYˆY\×Ø\ÚÏX›ÛÚË˜™\ÝØ\ÚËˆ\ÝWÙŠˆX\šÙ]™Ù]
›\ÝÜšXÙWÙÛ\œÈŠBˆ
Kˆ›Û[YOY›Ø]
ˆX\šÙ]™Ù]
›Û[YWÙœŠBˆÜˆX\šÙ]™Ù]
›Û[YHŠBˆÜˆˆ
KˆÜ[—Ú[\™\ÝY›Ø]
ˆX\šÙ]™Ù]
›Ü[—Ú[\™\ÝÙœŠBˆÜˆX\šÙ]™Ù]
›Ü[—Ú[\™\ÝŠBˆÜˆˆ
KˆY]O[X\šÙ]ˆ
Bˆ
B‚ˆØœÙ\™WÜÚYÝ×Ü][Ý\ÊˆÙ[‹˜ÛÛ›‹XÚÙ\‹›ÛÚË˜™\ÝØšY›ÛÚË˜™\ÝØ\ÚËˆ
B‚ˆÈÙY\HØØ[›Û[™ÈØ[™HÚ[™ÝÈÛX[Ú[H™]Z[š[™È[›ÝYÚˆÈ\ÝÜžH›ÜˆHMK[Z[]HÜ›ÜÜË[X\šÙ]ÚYÛ˜[[™Ü˜\Ú™XÛÝ™\žK‚ˆÙ[‹˜ÛÛ›‹™^XÝ]Jˆ‘SUH”“ÓH›ÝÛ]™WØØ[™\ÈÒT‘H[™ÝÈÈ‹ˆ
[
›ÝË[Y\Ý[\

JHH
ˆÍŒ
Kˆ
BˆÙ[‹˜ÛÛ›‹˜ÛÛ[Z]

B‚ˆÈÚXÚÈ^\Ý[™ÈÚ[][]Y™\Ý[™ÈÜ™\œË‚ˆÙ[‹œš\ÚËœ™Yœ™\ÚÙ^\™YÙZ[WÚ[

BˆÚ[YHÙ[‹œš\ÚËšÚ[ÜÝÚ]ÚÛÛŠ
B‚ˆXØÛÝ[[™×Ø›ØÚÙYH
Ý]K™Ù]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œ\\—ØXØÛÝ[[™×Ú[‹›Ù™ˆŠHÜˆ›Ù™ˆŠK›ÝÙ\Š
H[ˆ
›Ûˆ‹YH‹ŒHŠBˆYˆ›ÝÚ[Y[™›ÝXØÛÝ[[™×Ø›ØÚÙY‚ˆ›Üˆš[[ˆÙ[‹™^XÝ]Ü‹˜ÚXÚ×Ü™\Ý[™Êˆ›ÛÚÜËXÝ]™WÝXÚÙ\œÏ^ÛVÈXÚÙ\ˆ—H›ÜˆH[ˆX\šÙ]ßBˆ
N‚ˆÙËš[™›Êˆœ\\ˆ™\Ý[™Èš[ˆ	\È	\È	KŒYˆ‹ˆš[XÚÙ\‹ˆš[œÚYKˆš[˜ÛÛ˜XÝËˆ
B‚ˆÈ]˜[X]H^\Ý[™ÈÜÚ][ÛœÈ™Y›Ü™HÜ[š[™È™]ÈÛ™\Ë‚ˆÛÜÙYHÙ[‹™^XÝ]Ü‹ZÙWÜ]ZXÚ×Ü›Ùš]Ê›ÛÚÜÊBˆ›Üˆ][H[ˆÛÜÙY‚ˆÙËš[™›Êœ\\ˆ›Ùš]^]ˆ	\È\Ý[X]Y™]IKŒ™ˆ‹][VÈXÚÙ\ˆ—K][VÈ™\Ý[X]YÛ™]Ü›Ùš]—JB‚ˆÈ\]H\]Z]H[™Z[HÓ‚ˆ\]Z]HHÙ[‹™^XÝ]Ü‹œÛ˜\ÚÝÙ\]Z]JX\šÜÊBˆXØÛÝ[[™×Ü˜]ÈHÝ]K™Ù]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œ\\—ØXØÛÝ[[™×ÙXYÛ›ÜÝXÜÈ‹žßHŠHÜˆžßH‚ˆžN‚ˆXØÛÝ[[™ÈHœÛÛ‹›ØYÊXØÛÝ[[™×Ü˜]ÊBˆÙËš[™›Êˆœ\\ˆXØÛÝ[[™È]Y]ˆ\]Z]OIKŒ™ˆÞXÛWÙ[OIJËŒ™ˆØ\ÚIKŒ™ˆØ\ÚÙ[OIJËŒ™ˆ‚ˆ›Ü[—ÛX\š×Ù[OIJËŒ™ˆÜ[—ÜÜÚ][ÛœÏIY˜\Ú\ÏIKŒ™ˆX\šÙYIKŒ™ˆ‚ˆ[œ™X[^™YÙÜ›ÜÜÏIJËŒ™ˆ™X[^™YÛ™]IJËŒ™ˆ™Y\ÏIKŒ™ˆÚYÝ×ÚÛÜ›IJËŒ™ˆ‚ˆ˜Ø\ÚÜ™XÛÛ˜Ú[X][ÛIJËˆ‹ˆXØÛÝ[[™Ë™Ù]
™\]Z]H‹\]Z]JKˆXØÛÝ[[™Ë™Ù]
™\]Z]WØÚ[™ÙWÜÚ[˜ÙWÜ™]š[Ý\×ÜÛ˜\ÚÝŠHÜˆŒˆXØÛÝ[[™Ë™Ù]
˜Ø\Ú‹Œ
KˆXØÛÝ[[™Ë™Ù]
˜Ø\ÚØÚ[™ÙWÜÚ[˜ÙWÜ™]š[Ý\×ÜÛ˜\ÚÝŠHÜˆŒˆXØÛÝ[[™Ë™Ù]
›Ü[—ÛX\š×ØÚ[™ÙWÜÚ[˜ÙWÜ™]š[Ý\×ÜÛ˜\ÚÝŠHÜˆŒˆXØÛÝ[[™Ë™Ù]
›Ü[—ÜÜÚ][Û—ØÛÝ[‹
KˆXØÛÝ[[™Ë™Ù]
›Ü[—ØÛÜÝØ˜\Ú\È‹Œ
KXØÛÝ[[™Ë™Ù]
›Ü[—ÛX\šÙYÝ˜[YH‹Œ
KˆXØÛÝ[[™Ë™Ù]
[œ™X[^™YÙÜ›ÜÜ×Ü›‹Œ
KXØÛÝ[[™Ë™Ù]
œ™X[^™YÝ˜YWÛ™]Ü›‹Œ
KˆXØÛÝ[[™Ë™Ù]
™™Y\×Ü™XÛÜ™YÚ[—Ùš[È‹Œ
KˆXØÛÝ[[™Ë™Ù]
œÚYÝÈ‹ßJK™Ù]
šÛÜ›‹Œ
KˆXØÛÝ[[™Ë™Ù]
˜Ø\ÚÜ™XÛÛ˜Ú[X][Û—ÙY™™\™[˜ÙH‹Œ
Kˆ
Bˆ^Ù\
\Q\œ›Ü‹˜[YQ\œ›ÜŠN‚ˆÙËØ\›š[™Êœ\\ˆXØÛÝ[[™ÈXYÛ›ÜÝXÈ[˜]˜Z[X›NÈÝ]\È›ÝÈØ\ÈX[›Ü›YYŠB‚ˆÈ™XÚXÚÈY\ˆÙ][Y[Ù^]š[È[™™Y›Ü™HÛÛœÚY\š[™È™]ÈÚYÛ˜[Ë‚ˆÜ™Yœ™\ÚØXØÛÝ[[™×ÙØ]JÙ[‹˜ÛÛ›‹Ù[‹™^XÝ]Ü‹˜Ø\Ú
B‚ˆ^WÜÝ\HÝ]K™\]Z]WØ]Ù^WÜÝ\
ˆÙ[‹˜ÛÛ›‹ˆœ\\ˆ‹ˆÙ^WÝ]Ê
Kˆ
B‚ˆZ[WÜ›H
ˆ\]Z]HH^WÜÝ\ˆYˆ^WÜÝ\\È›Ý›Û™Bˆ[ÙHŒˆ
B‚ˆÝ]KœÙ]ÜÝ]\ÊˆÙ[‹˜ÛÛ›‹ˆ™Z[WÜ›‹ˆˆžÙZ[WÜ›‹Œ™ŸH‹ˆ
BˆZ[WÛÜÜ×Ý™\ÚÛH[X^
Œ\]Z]JH
ˆŒLˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹™Z[WÛÜÜ×Û[Z]Ø[[Ý[‹ˆžÙZ[WÛÜÜ×Ý™\ÚÛ‹Œ™ŸHŠBˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹™Z[WÛÜÜ×Û[Z]Ø˜\Ú\×Ù\]Z]H‹ˆžÙ\]Z]N‹Œ™ŸHŠBˆžN‚ˆÝ\œ™[ØXØÛÝ[[™ÈHœÛÛ‹›ØYÊˆÝ]K™Ù]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œ\\—ØXØÛÝ[[™×ÙXYÛ›ÜÝXÜÈ‹žßHŠHÜˆžßH‚ˆ
Bˆ^Ù\
\Q\œ›Ü‹˜[YQ\œ›ÜŠN‚ˆÝ\œ™[ØXØÛÝ[[™ÈHßBˆYˆÙ[‹œš\ÚË˜ÛX\—Ü›Ý™[—ÜÝ[WØXØÛÝ[[™×Ú[
ˆ\]Z]KZ[WÜ›Ý\œ™[ØXØÛÝ[[™Ëˆ
N‚ˆÙËØ\›š[™Êˆ˜ÛX\™YYØXÞHZ[K[ÜÜÈ[Y\ˆ›Ýš[™ÈØ[YKY^HYÙ\ˆZ\ÛX]ÚØ]\ÙYH˜[ÙHœ™XXÚÈ‚ˆ™\]Z]OIKŒ™ˆZ[WÜ›IKŒ™ˆ[Z]IKŒ™ˆØ\ÚÜ™XÛÛ˜Ú[X][ÛIJËˆ‹ˆ\]Z]KZ[WÜ›Z[WÛÜÜ×Ý™\ÚÛˆÝ\œ™[ØXØÛÝ[[™Ë™Ù]
˜Ø\ÚÜ™XÛÛ˜Ú[X][Û—ÙY™™\™[˜ÙH‹Œ
Kˆ
BˆÈHÝ[KZ[ÚXÚÈ\È[X™\˜][HY\ˆ]™HXØÛÝ[[™È[™š\ÚÂˆÈY]šXÜÈ\™H™Yœ™\ÚYˆHÛX\™YÝÚ]ÚØ[ˆ™\Ý[YH™]È\\ˆÚYÛ˜[ÂˆÈ\ÈÞXÛNÈ™\Ý[™ÈÜ™\œÈÚÚ\YX\›Y\ˆ[ˆHÞXÛHØZ][[BˆÈ™^ÞXÛKÛÈ›ÈÜ™\ˆ\È™\^YY\ÈHÚYHY™™XÝÙˆ™XÛÝ™\žK‚ˆÚ[YHÙ[‹œš\ÚËšÚ[ÜÝÚ]ÚÛÛŠ
BˆYˆÙ[‹œš\ÚËšÚ[ÜÝÚ]ÚÛÛŠ
N‚ˆÙËØ\›š[™Êˆœ\\ˆÚ[ÝÚ]Ú™[XZ[œÈÛŽˆ™X\ÛÛI\ÈšYÙÙ\—Ý\OI\ÈšYÙÙ\™YØ]I\È‚ˆ™Z[WÜ›IKŒ™ˆÝ\œ™[Ù[˜[ZX×Ý™\ÚÛIKŒ™ˆ[Ù^OI\È‹ˆÝ]K™Ù]ÜÝ]\ÊÙ[‹˜ÛÛ›‹š[Ü™X\ÛÛˆ‹ˆŠHÜˆ[œÜXÚYšYY‹ˆÝ]K™Ù]ÜÝ]\ÊÙ[‹˜ÛÛ›‹šÚ[ÜÝÚ]ÚÝšYÙÙ\—Ý\H‹[šÛ›ÝÛˆŠHÜˆ[šÛ›ÝÛˆ‹ˆÝ]K™Ù]ÜÝ]\ÊÙ[‹˜ÛÛ›‹šÚ[ÜÝÚ]ÚÝšYÙÙ\™YØ]‹[šÛ›ÝÛˆŠHÜˆ[šÛ›ÝÛˆ‹ˆZ[WÜ›Z[WÛÜÜ×Ý™\ÚÛˆÝ]K™Ù]ÜÝ]\ÊÙ[‹˜ÛÛ›‹™Z[WÛÜÜ×Ú[Ù^H‹ˆŠHÜˆˆ‹ˆ
B‚ˆÈ\]H˜[šÜ›Û›Üˆ[˜[ZXÈÜÚ][ÛˆÚ^š[™Ë‚ˆÙ[‹œš\ÚË˜˜[šÜ›ÛH\]Z]B‚ˆÈÙ[™\˜]HÚYÛ˜[È[™Ú[][]H\›Ý™Y˜Y\Ë‚ˆÝHØYØÛÛ^
Ù[‹˜ÛÛ›ŠB‚ˆÝœÜÚ][ÛœÈHÂˆXÚÙ\ŽˆÜÚ][Û–È˜ÛÛ˜XÝÈ—Bˆ›ÜˆXÚÙ\‹ÜÚ][Ûˆ[ˆÝ]K™Ù]ÜÜÚ][ÛœÊˆÙ[‹˜ÛÛ›‹œ\\ˆ‚ˆ
Kš][\Ê
BˆB‚ˆ—ÜÚYÛ˜[ÈHˆ—ØXÝYHˆ—ÜÚYÝ×ÜÚYÛ˜[ÈHˆš\Ú×Ø›ØÚÜÈHÛÝ[\Š
Bˆ›×ÜÚYÛ˜[ØÛÝ[ÈHÛÝ[\Š
B‚ˆÈØ]\ˆ[™˜[šÈ\\ˆÜÜ[š]Y\È™Y›Ü™HÜ[™[™È[žH™[XZ[š[™ÂˆÈ^ÜÝ\™KˆØÛÜ™H\Ù\ÈÛÝ\˜ÙYÝ˜]YÞH›Ø˜Xš[]Y\ËÝ\œ™[\ÚËØšYˆÈ™YH[Ù[š\ÚX›HÜYš]™H\]ZY]K[YK]ËXÛÜÙK]H]X[]KˆÈ[™˜[Y]YÝ˜]YÞHÚš[šØYÙKˆ›È›Ø˜Xš[]H\ÈÞ[\Ú^™Y\™K‚ˆ˜[šÙYÜÚYÛ˜[ÈH×Bˆ›ÜˆX\šÙ]ÜÝ]H[ˆÝ]\Î‚ˆ›ÛÚÈH›ÛÚÜË™Ù]
X\šÙ]ÜÝ]KXÚÙ\ŠBˆYˆ›ÛÚÈ\È›Û™N‚ˆÛÛ[YBˆ™X]\™\ÈHX\šÙ]ÜÝ]K›Y]K™Ù]
—Ü\\—Ú[[YÙ[˜ÙHŠHÜˆßBˆ›ÜˆÝ˜]YÞH[ˆÙ[‹œÝ˜]YÚY\Î‚ˆÚYÛ˜[ÈHÝ˜]YÞK™Ù[™\˜]WÜÚYÛ˜[ÊX\šÙ]ÜÝ]KÝ
BˆYˆ›ÝÚYÛ˜[Î‚ˆ›×ÜÚYÛ˜[ØÛÝ[ÖÜÝ˜]YÞK›˜[YWH
ÏHBˆ›ÜˆÚYÈ[ˆÚYÛ˜[Î‚ˆ—ÜÚYÛ˜[È
ÏHBˆ[™\[™[ÜÝ˜]YÞWÙ˜Z\—Ý˜[YHHZ[ŠŽNKX^
ŒK›Ø]
ÚYË™˜Z\—Ý˜[YJJJBˆ[Ù[Ü›Ø˜Xš[]HH™YXÝÞY\ÊˆXÝ]™WÛ[Ù[ˆÊŠ™™X]\™\ËœÝ˜]YÞWÜ›Ø˜Xš[]HŽˆ[™\[™[ÜÝ˜]YÞWÙ˜Z\—Ý˜[Y_Kˆ
Bˆ™X]\™\ÖÈ˜XÝ]™WÛ[Ù[ÞY\×Ü›Ø˜Xš[]H—HH[Ù[Ü›Ø˜Xš[]BˆYˆ[Ù[Ü›Ø˜Xš[]H\È›Ý›Û™N‚ˆÚYË™˜Z\—Ý˜[YHHZ[ŠŽNKX^
ŒKˆŽ
ˆ›Ø]
ÚYË™˜Z\—Ý˜[YJH
ÈŒŒ
ˆ›Ø]
[Ù[Ü›Ø˜Xš[]JJJBˆÚYËœ™X\ÛÛˆH
ÚYËœ™X\ÛÛˆ
Èˆˆ˜[Y]YÛ[Ù[ÞY\Ï^Ù›Ø]
[Ù[Ü›Ø˜Xš[]JN‹ŸHŠVÎLBˆX\šÙ]Ü][ÝHH›ÛÚË˜™\ÝØ\ÚÈYˆÚYËœÚYHOHžY\Èˆ[ÙH›ÛÚË˜™\ÝØšYˆÚYWÜšXÙHHX\šÙ]Ü][ÝHYˆÚYËœÚYHOHžY\Èˆ[ÙH
KŒHX\šÙ]Ü][ÝHYˆX\šÙ]Ü][ÝH\È›Ý›Û™H[ÙH›Û™JBˆ›Ø˜Xš[]HHÚYË™˜Z\—Ý˜[YHYˆÚYËœÚYHOHžY\Èˆ[ÙHKŒHÚYË™˜Z\—Ý˜[YBˆYÙHH›Ø˜Xš[]HHÚYWÜšXÙHHZÙ\—Ù™YJÚYWÜšXÙKKŒ
HYˆÚYWÜšXÙH\È›Ý›Û™H[ÙHLKŒˆXÚ\Ú[Û—Ü™]šY]ÈH™]šY]×ØØ[™Y]JˆÚYO\ÚYËœÚYKˆÝ˜]YÞWÞY\×Ü›Ø˜Xš[]OZ[™\[™[ÜÝ˜]YÞWÙ˜Z\—Ý˜[YKˆ[Ù[ÞY\×Ü›Ø˜Xš[]O[[Ù[Ü›Ø˜Xš[]Kˆ›ÛÚÏX›ÛÚËˆ™\]Y\ÝYØÛÛ˜XÝÏY›Ø]
ÚYË˜ÛÛ˜XÝÊKˆ
BˆYÚÜšXÙWÜ™]šY]ÈH›Û™Bˆ[Ù[Ù[žWÜ™]šY]ÈH›Û™BˆYˆÚYWÜšXÙH\È›Ý›Û™H[™[Ù[Ü›Ø˜Xš[]H\È›Ý›Û™N‚ˆ[Ù[ÜÚYWÜ›Ø˜Xš[]HH
ˆ[Ù[Ü›Ø˜Xš[]HYˆÚYËœÚYHOHžY\Èˆ[ÙHKŒH[Ù[Ü›Ø˜Xš[]Bˆ
Bˆ[Ù[Ù[žWÜ™]šY]ÈH™]šY]×Ý˜[Y]YÛ[Ù[Ù[žJˆÚYËœÚYKÚYWÜšXÙK[Ù[ÜÚYWÜ›Ø˜Xš[]Kˆ
BˆYˆÚYWÜšXÙH\È›Ý›Û™H[™ÚYWÜšXÙHHQÒÔ’PÑWÑS•–WÕ‘TÒÓ‚ˆ[Ù[ÜÚYWÜ›Ø˜Xš[]HH
ˆ[Ù[Ü›Ø˜Xš[]HYˆÚYËœÚYHOHžY\È‚ˆ[ÙH
KŒH[Ù[Ü›Ø˜Xš[]HYˆ[Ù[Ü›Ø˜Xš[]H\È›Ý›Û™H[ÙH›Û™JBˆ
BˆYÚÜšXÙWÜ™]šY]ÈH™]šY]×ÚYÚÜšXÙWÙ[žJˆÚYËœÚYKÚYWÜšXÙKˆ[™\[™[ÜÝ˜]YÞWÙ˜Z\—Ý˜[YHYˆÚYËœÚYHOHžY\Èˆ[ÙHKŒH[™\[™[ÜÝ˜]YÞWÙ˜Z\—Ý˜[YKˆ[Ù[ÜÚYWÜ›Ø˜Xš[]Kˆ
Bˆ\Û]™[ÈH›ÛÚË˜\ÚÜÈYˆÚYËœÚYHOHžY\Èˆ[ÙH›ÛÚË˜šYÂˆš\ÚX›HHÝ[JX^
Œ›Ø]
Ú^™JJH›ÜˆËÚ^™H[ˆ\Û]™[ÖÎWJBˆ\]ZY]WÙ˜XÝÜˆHZ[ŠKŒš\ÚX›HÈX^
KŒ›Ø]
ÚYË˜ÛÛ˜XÝÊJJBˆ]WÙ˜XÝÜˆHKŒYˆ™X]\™\Ë™Ù]
™[žWØ[ÝÙYŠH\ÈYH[ÙHŒˆžN‚ˆÝ\œÈHX\šÙ]ÜÝ]KšÝ\œ×Ý×ØÛÜÙJ
Bˆ^Ù\
\Q\œ›Ü‹˜[YQ\œ›ÜŠN‚ˆÝ\œÈH›Û™Bˆ[YWÙ˜XÝÜˆHÍHYˆÝ\œÈ\È›Û™H[ÙHKŒÈ
KŒ
ÈX^
ŒÝ\œÈHŒ
HÈŒ
BˆX\›š[™ÈHÙ[‹œš\ÚË›X\›š[™ÊÚYËœÝ˜]YÞJBˆš\Ú×Ù˜XÝÜˆH›Ø]
X\›š[™Ë™Ù]
œš\Ú×Û][\Y\ˆ‹KŒ
JBˆXÚ\Ú[Û—ÙYÙHH›Ø]
XÚ\Ú[Û—Ü™]šY]Ë™Ù]
˜ÛÛœÙ\˜]]™WÛ™]Ü\—ØÛÛ˜XÝŠBˆYˆXÚ\Ú[Û—Ü™]šY]Ë™Ù]
˜ÛÛœÙ\˜]]™WÛ™]Ü\—ØÛÛ˜XÝŠH\È›Ý›Û™Bˆ[ÙHLKŒ
Bˆš[Üš]HHXÚ\Ú[Û—ÙYÙH
ˆ\]ZY]WÙ˜XÝÜˆ
ˆ]WÙ˜XÝÜˆ
ˆ[YWÙ˜XÝÜˆ
ˆš\Ú×Ù˜XÝÜ‚ˆ˜[šÙYÜÚYÛ˜[Ë˜\[™

š[Üš]KXÚ\Ú[Û—ÙYÙK\]ZY]WÙ˜XÝÜ‹[YWÙ˜XÝÜ‹š\Ú×Ù˜XÝÜ‹ˆYÚÜšXÙWÜ™]šY]Ë[Ù[Ù[žWÜ™]šY]ËXÚ\Ú[Û—Ü™]šY]ËˆX\šÙ]ÜÝ]K›ÛÚËÚYÊJB‚ˆ˜[šÙYÜÚYÛ˜[ËœÛÜ
Ù^O[[X™H›ÝÎˆ›ÝÖÌK™]™\œÙOUYJBˆ›Üˆš[Üš]K˜[š×ÙYÙK\]ZY]WÙ˜XÝÜ‹[YWÙ˜XÝÜ‹š\Ú×Ù˜XÝÜ‹YÚÜšXÙWÜ™]šY]Ë[Ù[Ù[žWÜ™]šY]ËXÚ\Ú[Û—Ü™]šY]ËX\šÙ]ÜÝ]K›ÛÚËÚYÈ[ˆ˜[šÙYÜÚYÛ˜[Î‚ˆ™X]\™\ÈHX\šÙ]ÜÝ]K›Y]K™Ù]
—Ü\\—Ú[[YÙ[˜ÙHŠHÜˆßBˆ^X×ÜšXÙHH›ÛÚË˜™\ÝØ\ÚÈYˆÚYËœÚYHOHžY\Èˆ[ÙH›ÛÚË˜™\ÝØšY‚ˆXÝYH˜[ÙBˆš[H›Û™BˆXÚ\Ú[Û—ØÛÛ˜XÝÈHÚYË˜ÛÛ˜XÝÂ‚ˆYˆÙ[‹œÝÜ˜YÙWÛ[Ûš]Ü‹›ØœÙ\™J
VÈ™[šY\×Ø›ØÚÙY—N‚ˆ™X\ÛÛˆHœÝÜ˜YÙH›ÝXÝ[ÛˆXÝ]™NÈ™]È\\ˆ[šY\È]\ÙY‚‚ˆ[Yˆ
ˆÚ[YˆÜˆÙ[‹œš\ÚËšÚ[ÜÝÚ]ÚÛÛŠ
Bˆ
N‚ˆ™X\ÛÛˆHšÚ[ÜÝÚ]ÚÛˆ‚‚ˆ[Yˆ
Ý]K™Ù]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œ\\—ØXØÛÝ[[™×Ú[‹›Ù™ˆŠHÜˆ›Ù™ˆŠK›ÝÙ\Š
H[ˆ
›Ûˆ‹YH‹ŒHŠN‚ˆ™X\ÛÛˆH˜XØÛÝ[[™È™XÛÛ˜Ú[X][Ûˆ[‚‚ˆ[Yˆ^X×ÜšXÙH\È›Û™N‚ˆ™X\ÛÛˆH››ÈÜÜÚ[™È\]ZY]H‚‚ˆ[YˆYÚÜšXÙWÜ™]šY]È\È›Ý›Û™H[™›ÝYÚÜšXÙWÜ™]šY]ÖÈ˜[ÝÙY—N‚ˆ™X\ÛÛˆH
ˆˆšYÚ\šXÙYÛÛ˜XÝ™Z™XÝYˆÚYÚÜšXÙWÜ™]šY]ÖÉÜ™X\ÛÛ‰×_NÈ‚ˆˆ™^XÝYÛ™]^ÚYÚÜšXÙWÜ™]šY]ÖÉÙ^XÝYÛ™]Ü\—ØÛÛ˜XÝ	×_NÈ‚ˆˆ\ÚYO^ÚYÚÜšXÙWÜ™]šY]ÖÉÛX^[][WÝ\ÚYWØY\—Ù™YI×N‹ŸNÈ‚ˆˆ™ÝÛœÚYO^ÚYÚÜšXÙWÜ™]šY]ÖÉÙÝÛœÚYWÜš\Ú×ÝÚ]Ù™YI×N‹ŸH‚ˆ
B‚ˆ[Yˆ[Ù[Ù[žWÜ™]šY]È\È›Ý›Û™H[™›Ý[Ù[Ù[žWÜ™]šY]ÖÈ˜[ÝÙY—N‚ˆ™X\ÛÛˆH
ˆ˜[Y]Y[[Ù[^XÝY™]Y\ˆ[žH™YH[™Û\YÙHY™™\ˆ™[ÝÈZ[š[][NÈ‚ˆˆ™^XÝYÛ™]^Û[Ù[Ù[žWÜ™]šY]ÖÉÙ^XÝYÛ™]Ü\—ØÛÛ˜XÝ	×NŠËYŸNÈ‚ˆˆœ›Ø˜Xš[]O^Û[Ù[Ù[žWÜ™]šY]ÖÉÜ›Ø˜Xš[]I×N‹ŸNÈ‚ˆˆœšXÙO^Û[Ù[Ù[žWÜ™]šY]ÖÉÜšXÙI×N‹ŸNÈ‚ˆˆ™™YO^Û[Ù[Ù[žWÜ™]šY]ÖÉÙ[žWÙ™YI×N‹ŸNÈ‚ˆˆœÛ\YÙWØY™™\^Û[Ù[Ù[žWÜ™]šY]ÖÉÜÛ\YÙWØY™™\‰×N‹ŸH‚ˆ
B‚ˆ[Yˆ›ÝXÚ\Ú[Û—Ü™]šY]ÖÈ˜[ÝÙY—N‚ˆ™X\ÛÛˆHš[™\[™[]X[]]]™H™]šY]È™Z™XÝYˆˆ
ÈŽÈ‹š›Ú[ŠˆXÚ\Ú[Û—Ü™]šY]Ë™Ù]
™˜Z[\™WÛ[Ù\ÈŠHÜˆÈ˜ÛÛœÙ\˜]]™H™]YÙH™[ÝÈ™\ÚÛ—Bˆ
B‚ˆ[Yˆ›Ý
™X]\™\Ë™Ù]
™[žWØ[ÝÙYŠH\ÈYJN‚ˆ™X\ÛÛˆH[œ™[XX›HX\šÙ]]Nˆˆ
È‹‹š›Ú[Š™X]\™\Ë™Ù]
œ™Z™XÝ[Û—Ü™X\ÛÛœÈŠHÜˆÈ[šÛ›ÝÛˆ—JB‚ˆ[Yˆ
˜Ø[™Hˆ[ˆÚYËœÝ˜]YÞH[™™X]\™\Ë™Ù]
˜Ø[™WØYÙWÜÙXÛÛ™ÈŠH\È›Ý›Û™Bˆ[™›Ø]
™X]\™\ÖÈ˜Ø[™WØYÙWÜÙXÛÛ™È—JHˆLŒ
N‚ˆ™X\ÛÛˆHœÝ[HØ[™H]H‚‚ˆ[ÙN‚ˆXÚ\Ú[ÛˆHÙ[‹œš\ÚË˜ÚXÚÊˆÚYË^X×ÜšXÙBˆ
Bˆ™X\ÛÛˆHXÚ\Ú[Û‹œ™X\ÛÛ‚ˆXÚ\Ú[Û—ØÛÛ˜XÝÈHXÚ\Ú[Û‹˜ÛÛ˜XÝÂ‚ˆYˆXÚ\Ú[Û‹˜[ÝÙY‚ˆš[H]ØZ]Ù[‹™^XÝ]Ü‹™^XÝ]JˆÚYËˆXÚ\Ú[Û‹˜ÛÛ˜XÝËˆ›ÛÚËˆ
BˆXÝYHš[\È›Ý›Û™BˆYˆ›ÝXÝY‚ˆ™X\ÛÛˆHœ\\ˆ^XÝ]ÜˆY›Ýš[‚‚ˆÚYWØÝ\œ™[ÜšXÙHH
ˆ^X×ÜšXÙHYˆÚYËœÚYHOHžY\Èˆ[ÙBˆ
KŒH^X×ÜšXÙHYˆ^X×ÜšXÙH\È›Ý›Û™H[ÙH›Û™JBˆ
BˆYˆš[\È›Ý›Û™H[™›Ýš[œ™\Ý[™Î‚ˆ[žWÜšXÙHH›Ø]
š[œšXÙJBˆ˜YWÙ™YHH›Ø]
š[™™YJBˆXÚ\Ú[Û—Û˜[YHH™š[Y‚ˆÛÛ˜XÝ×Ù›Ü—ÛÙÈH›Ø]
š[˜ÛÛ˜XÝÊBˆ™]Ù›Ü—ÛÙÈH]˜YWÙ™YBˆ[Yˆš[\È›Ý›Û™H[™š[œ™\Ý[™Î‚ˆ[žWÜšXÙHH›Ø]
ÚYË›[Z]ÜšXÙHYˆÚYËœÚYHOHžY\Èˆ[ÙHKŒHÚYË›[Z]ÜšXÙJBˆ˜YWÙ™YHHZÙ\—Ù™YJ[žWÜšXÙK›Ø]
š[˜ÛÛ˜XÝÊJBˆXÚ\Ú[Û—Û˜[YHHœ]Y]YY‚ˆÛÛ˜XÝ×Ù›Ü—ÛÙÈH›Ø]
š[˜ÛÛ˜XÝÊBˆ™]Ù›Ü—ÛÙÈH]˜YWÙ™YBˆ[ÙN‚ˆ[žWÜšXÙHHÚYWØÝ\œ™[ÜšXÙBˆ˜YWÙ™YHHZÙ\—Ù™YJ[žWÜšXÙK›Ø]
XÚ\Ú[Û—ØÛÛ˜XÝÊJHYˆ[žWÜšXÙH\È›Ý›Û™H[™XÚ\Ú[Û—ØÛÛ˜XÝÈ[ÙHŒˆXÚ\Ú[Û—Û˜[YHH˜›ØÚÙY‚ˆÛÛ˜XÝ×Ù›Ü—ÛÙÈH›Ø]
XÚ\Ú[Û—ØÛÛ˜XÝÈÜˆÚYË˜ÛÛ˜XÝÊBˆ™]Ù›Ü—ÛÙÈH]˜YWÙ™YHYˆ[žWÜšXÙH\È›Ý›Û™H[ÙH›Û™BˆÙËš[™›Êˆ”TTˆ•VHXÚ\Ú[ÛI\ÈÛÛ˜XÝI\ÈØ]YÛÜžOI\È˜[YOI\ˆÚYOI\ÈÛÛ˜XÝÏIKŒ™ˆ‚ˆ™[žWÜšXÙOI\ÈÝ\œ™[ÜšXÙOI\È^]ÜšXÙO[‹ØH™Y\ÏI\È‚ˆ›™]Ü›ØY\—Ù™Y\ÏI\ÈÛÛœÙ\˜]]™WÛ™]ÙYÙWÜ\—ØÛÛ˜XÝIJËYˆ\]ZY]WÙ˜XÝÜIKŒÙˆ‚ˆ[YWÙ˜XÝÜIKŒÙˆX\›™YÜš\Ú×Ù˜XÝÜIKŒÙˆYÚÜšXÙWÙ^XÝYÛ™]I\È‚ˆšYÚÜšXÙWÝ\ÚYOI\ÈYÚÜšXÙWÙÝÛœÚYOI\È™X\ÛÛI\È‹ˆXÚ\Ú[Û—Û˜[YKÚYËXÚÙ\‹ˆX\šÙ]ÜÝ]K›Y]K™Ù]
—Ü\\—ØØ]YÛÜžHŠHÜˆX\šÙ]ÜÝ]K›Y]K™Ù]
˜Ø]YÛÜžHŠHÜˆ[šÛ›ÝÛˆ‹ˆÝŠX\šÙ]ÜÝ]K›Y]K™Ù]
]HŠHÜˆX\šÙ]ÜÝ]K›Y]K™Ù]
œÝX]HŠHÜˆÚYËXÚÙ\ŠVÎŒLŒKˆÚYËœÚYKÛÛ˜XÝ×Ù›Ü—ÛÙËˆˆžÙ[žWÜšXÙN‹ŸHˆYˆ[žWÜšXÙH\È›Ý›Û™H[ÙH[˜]˜Z[X›H‹ˆˆžÜÚYWØÝ\œ™[ÜšXÙN‹ŸHˆYˆÚYWØÝ\œ™[ÜšXÙH\È›Ý›Û™H[ÙH[˜]˜Z[X›H‹ˆˆžÝ˜YWÙ™YN‹ŸHˆYˆš[\È›Ý›Û™H[™›Ýš[œ™\Ý[™È[ÙHˆ™\Ý[X]YžÝ˜YWÙ™YN‹ŸH‹ˆˆžÛ™]Ù›Ü—ÛÙÎŠËŸHˆYˆ™]Ù›Ü—ÛÙÈ\È›Ý›Û™H[ÙH[˜]˜Z[X›H‹ˆ˜[š×ÙYÙK\]ZY]WÙ˜XÝÜ‹[YWÙ˜XÝÜ‹š\Ú×Ù˜XÝÜ‹ˆˆžÚYÚÜšXÙWÜ™]šY]ÖÉÙ^XÝYÛ™]Ü\—ØÛÛ˜XÝ	×NŠËŸH‚ˆYˆYÚÜšXÙWÜ™]šY]È[™YÚÜšXÙWÜ™]šY]ÖÈ™^XÝYÛ™]Ü\—ØÛÛ˜XÝ—H\È›Ý›Û™H[ÙH›‹ØH‹ˆˆžÚYÚÜšXÙWÜ™]šY]ÖÉÛX^[][WÝ\ÚYWØY\—Ù™YI×N‹ŸHˆYˆYÚÜšXÙWÜ™]šY]È[ÙH›‹ØH‹ˆˆžÚYÚÜšXÙWÜ™]šY]ÖÉÙÝÛœÚYWÜš\Ú×ÝÚ]Ù™YI×N‹ŸHˆYˆYÚÜšXÙWÜ™]šY]È[ÙH›‹ØH‹ˆˆžÜÚYËœ™X\ÛÛŸNÈÜ™X\ÛÛŸNÈ[™\[™[Ü™]šY]Ï^ÚœÛÛ‹™[\ÊXÚ\Ú[Û—Ü™]šY]ËÛÜÚÙ^\ÏUYJ_H‹ˆ
B‚ˆÝ]Kœ™XÛÜ™ÜÚYÛ˜[
ˆÙ[‹˜ÛÛ›‹ˆÚYËœÝ˜]YÞKˆÚYËXÚÙ\‹ˆÚYËœÚYKˆÚYË˜ÛÛ˜XÝËˆÚYË™˜Z\—Ý˜[YKˆ^X×ÜšXÙKˆ
ˆˆžÜÚYËœ™X\ÛÛŸH‚ˆˆŸš\ÚÎˆÜ™X\ÛÛŸH‚ˆ
KˆXÝYˆ
BˆÚYÝ×Ù[žWÜšXÙHH›Û™BˆYˆ^X×ÜšXÙH\È›Ý›Û™N‚ˆÚYÝ×Ù[žWÜšXÙHH^X×ÜšXÙHYˆÚYËœÚYHOHžY\Èˆ[ÙHKŒH^X×ÜšXÙBˆYˆ›ÝXÝY‚ˆš\Ú×Ø›ØÚÜÖÜ™X\ÛÛ—H
ÏHBˆ—ÜÚYÝ×ÜÚYÛ˜[È
ÏH[
™XÛÜ™ÜÚYÝ×ÜÚYÛ˜[
ˆÙ[‹˜ÛÛ›‹ÚYËÚYÝ×Ù[žWÜšXÙKØœÙ\™YØ][›ÝËˆXÝYXXÝYÚÚ\Ü™X\ÛÛ\™X\ÛÛ‹ˆX\šÙ]ØÛÛ^^ÊŠŠX\šÙ]ÜÝ]K›Y]K™Ù]
—Ü\\—Ú[[YÙ[˜ÙHŠHÜˆßJKˆš[™\[™[ÙXÚ\Ú[Û—Ü™]šY]ÈŽˆXÚ\Ú[Û—Ü™]šY]ßKˆ
JB‚ˆ—ØXÝY
ÏH[
XÝY
Bˆ›ÜˆX\šÙ]ÜÝ]H[ˆÝ]\Î‚ˆ›ÛÚÈH›ÛÚÜË™Ù]
X\šÙ]ÜÝ]KXÚÙ\ŠBˆYˆ›ÛÚÈ\È›Û™N‚ˆÛÛ[YB‚ˆÈ[ˆ]™\žH›Û‹\Ù[XÝYÝ˜]YÞH\È[ˆ[™\[™[\\‹[Û›BˆÈÚYÝËˆ]Üš]\ÈØœÙ\˜][ÛœÈ[™™]™\ˆ™XXÚ\ÈH^XÝ]Ü‹‚ˆ›ÜˆÝ˜]YÞH[ˆÙ[‹œÚYÝ×ÜÝ˜]YÚY\Î‚ˆžN‚ˆÚYÛ˜[ÈHÝ˜]YÞK™Ù[™\˜]WÜÚYÛ˜[ÊX\šÙ]ÜÝ]KÝ
Bˆ^Ù\^Ù\[ÛŽ‚ˆÙË™^Ù\[ÛŠœÚYÝÈÝ˜]YÞH˜Z[Yˆ	\È‹Ý˜]YÞK›˜[YJBˆÛÛ[YBˆYˆ›ÝÚYÛ˜[Î‚ˆ›×ÜÚYÛ˜[ØÛÝ[ÖÜÝ˜]YÞK›˜[YWH
ÏHBˆ›ÜˆÚYÈ[ˆÚYÛ˜[Î‚ˆ[žWÜ][ÝHH›ÛÚË˜™\ÝØ\ÚÈYˆÚYËœÚYHOHžY\Èˆ[ÙH›ÛÚË˜™\ÝØšYˆ[žWÜšXÙHH
ˆ[žWÜ][ÝHYˆÚYËœÚYHOHžY\È‚ˆ[ÙH
KŒH[žWÜ][ÝHYˆ[žWÜ][ÝH\È›Ý›Û™H[ÙH›Û™JBˆ
BˆYˆ™XÛÜ™ÜÚYÝ×ÜÚYÛ˜[
ˆÙ[‹˜ÛÛ›‹ÚYË[žWÜšXÙKØœÙ\™YØ][›ÝËˆXÝYQ˜[ÙKÚÚ\Ü™X\ÛÛHœ\˜[[ÚYÝÈÛ›H‹ˆX\šÙ]ØÛÛ^[X\šÙ]ÜÝ]K›Y]K™Ù]
—Ü\\—Ú[[YÙ[˜ÙHŠHÜˆßKˆ
N‚ˆ—ÜÚYÝ×ÜÚYÛ˜[È
ÏHB‚ˆÈ›Ý\ˆ\ÛÛ]YÛÛ\]]ÜœÈÚ\™HÛ›HH[™XYKY™]ÚYX\šÙ]ˆÈÝ]\È[™›ÛÚÜËˆZ\ˆØ\Úš[È[™š\ÚÈÚXÚÜÈ]™H[ˆÙ\\˜]BˆÈX›\ÎÈ\È]Ø[››ÝÝX›Z]›ÝYÚHÜšYÚ[˜[\\ˆ^XÝ]Ü‹‚ˆÛÛ\]][Û—Ü™\ÜHÙ[‹˜ÛÛ\]][Û‹œ[ŠˆÝ]\Ë›ÛÚÜËÝÙ[‹œÝ˜]YÚY\ËXÝ]™WÛ[Ù[ˆ
BˆÛÛ\]][Û—ÜØÛÜ™\ÈHÛÛ\]][Û—Ü™\Ü™Ù]
›XY\˜›Ø\™‹ßJBˆÛÛ\]][Û—ØXÝ]š]HHÛÛ\]][Û—Ü™\Ü™Ù]
™[™Ú[™\È‹ßJBˆÛÛ\XÝØÛÛ\]][ÛˆHßBˆ›Üˆ[™Ú[™WÛ˜[YH[ˆ
›ÜšYÚ[˜[ØÚ[\[Ûˆ‹˜Y\]™WÚ[[YÙ[˜ÙH‹XÚšXØ[Ü]X[‹›X\Ý\—Øœ˜Z[ˆŠN‚ˆØÛÜ™HHÛÛ\]][Û—ÜØÛÜ™\Ë™Ù]
[™Ú[™WÛ˜[YKßJBˆXÝ]š]HHÛÛ\]][Û—ØXÝ]š]K™Ù]
[™Ú[™WÛ˜[YKßJBˆÛÛ\XÝØÛÛ\]][Û–Ù[™Ú[™WÛ˜[YWHHÂˆ™\]Z]HŽˆØÛÜ™K™Ù]
™\]Z]HŠKˆœ™X[^™YÛ™]ŽˆØÛÜ™K™Ù]
œ™X[^™YÛ™]ŠKˆ™™Y\ÈŽˆØÛÜ™K™Ù]
™™Y\×ÜZYŠKˆ˜ÛÜÙYŽˆØÛÜ™K™Ù]
˜ÛÜÙYÝ˜Y\ÈŠKˆÚ[œÈŽˆØÛÜ™K™Ù]
Ú[œÈŠKˆ›ÜÜÙ\ÈŽˆØÛÜ™K™Ù]
›ÜÜÙ\ÈŠKˆ›Ü[ˆŽˆØÛÜ™K™Ù]
›Ü[—ÜÜÚ][ÛœÈŠKˆ›Ü[—Ù^ÜÝ\™HŽˆØÛÜ™K™Ù]
›Ü[—Ù^ÜÝ\™HŠKˆ›Ü[—Ù^ÜÝ\™WÛ[Z]ŽˆØÛÜ™K™Ù]
›Ü[—Ù^ÜÝ\™WÛ[Z]ŠKˆ™^ÜÝ\™WÝÚ][—ØÝ\œ™[Û[Z]ŽˆØÛÜ™K™Ù]
™^ÜÝ\™WÝÚ][—ØÝ\œ™[Û[Z]ŠKˆœÚYÛ˜[ÈŽˆXÝ]š]K™Ù]
œÚYÛ˜[ÈŠKˆ™[šY\ÈŽˆXÝ]š]K™Ù]
™[šY\ÈŠKˆœ™Z™XÝYŽˆXÝ]š]K™Ù]
œ™Z™XÝYŠKˆœ]\ÙYØY\—ÛÜÜ×ÜÝ™XZÈŽˆXÝ]š]K™Ù]
œ]\ÙYØY\—ÛÜÜ×ÜÝ™XZÈŠKˆ˜Ø[™\ÝXÚ×ÙY™™XÝÈŽˆXÝ]š]K™Ù]
˜Ø[™\ÝXÚ×ÙY™™XÝÈŠKˆ˜Z[[™×ÜÜÚ][Ûœ×ØXÝ]˜]YŽˆØÛÜ™K™Ù]
˜Z[[™×ÜÜÚ][Ûœ×ØXÝ]˜]YŠKˆ˜Z[[™×ÛÜ[—ÜÜÚ][ÛœÈŽˆØÛÜ™K™Ù]
˜Z[[™×ÛÜ[—ÜÜÚ][ÛœÈŠKˆ˜Z[[™×Ù^]×ØÛÛ\]YŽˆØÛÜ™K™Ù]
˜Z[[™×Ù^]×ØÛÛ\]YŠKˆœÙ]YÜ™YXÝ[ÛœÈŽˆØÛÜ™K™Ù]
œÙ]YÜ™YXÝ[ÛœÈŠKˆžY\×Ù]˜[X]YŽˆØÛÜ™K™Ù]
žY\×ÛÜÜ[š]Y\×Ù]˜[X]YŠKˆ››×Ù]˜[X]YŽˆØÛÜ™K™Ù]
››×ÛÜÜ[š]Y\×Ù]˜[X]YŠKˆ[š\]YWÛX\šÙ]ÈŽˆØÛÜ™K™Ù]
[š\]YWÛX\šÙ]×Ù]˜[X]YŠKˆœ™Z™XÝ[Û—Ü™X\ÛÛœÈŽˆØÛÜ™K™Ù]
œ™XÝ\œš[™×Ü™Z™XÝ[Û—Ü™X\ÛÛœÈŠKˆœ™Z™XÝ[Û—Ü™X\ÛÛœ×ØžWÜÝ˜]YÞHŽˆØÛÜ™K™Ù]
œ™Z™XÝ[Û—Ü™X\ÛÛœ×ØžWÜÝ˜]YÞHŠKˆœÝ˜]YÞWÝ˜[Y][ÛˆŽˆØÛÜ™K™Ù]
œÝ˜]YÞWÝ˜[Y][Û—Ü™\Ý[ÈŠKˆ›Z\ÜÙYÜ›Ùš]X›WÛÜÜ[š]Y\ÈŽˆØÛÜ™K™Ù]
›Z\ÜÙYÜ›Ùš]X›WÛÜÜ[š]Y\ÈŠKˆBˆÙËš[™›Êˆ”TTˆÓÓTUUSÓˆ\\—ÛÛ›OI\ÈX\Ý\—ÜÝ]\ÏI\È˜[Y]YÜÝ˜]YÚY\ÏIY‚ˆœÚ\™YÛX\šÙ]Ù™YYI\È[™Ú[™\ÏI\È‹ˆ›ÛÛ
ÛÛ\]][Û—Ü™\Ü™Ù]
œ\\—ÛÛ›HŠJKˆÛÛ\]][Û—Ü™\Ü™Ù]
›X\Ý\—ÜÝ]\È‹[šÛ›ÝÛˆŠKˆ[ŠÛÛ\]][Û—Ü™\Ü™Ù]
›X\Ý\—Ý˜[Y]YÜÝ˜]YÚY\È‹×JJKˆÛÛ\]][Û—Ü™\Ü™Ù]
œÚ\™YÛX\šÙ]Ù™YY‹ßJKˆÛÛ\XÝØÛÛ\]][Û‹ˆ
B‚ˆ™X]\™WØÛÝ™\˜YÙHHX\šÙ]Ù™X]\™WÜ™\Ü
Ù[‹˜ÛÛ›ŠBˆÚYÝ×Ü™\ÙX\˜ÚHÚYÝ×Ü™\ÙX\˜ÚÜ™\Ü
Ù[‹˜ÛÛ›ŠBˆ˜YWØ]Y]H˜YWÛÝ]ÛÛYWØ]Y]
Ù[‹˜ÛÛ›ŠBˆžN‚ˆ˜Z[š[™×ÜÝ]\ÈHœÛÛ‹›ØYÊˆÝ]K™Ù]ÜÝ]\ÊÙ[‹˜ÛÛ›‹˜Y\]™WÛX\šÙ]Û[Ù[Ý˜Z[š[™È‹žßHŠHÜˆžßH‚ˆ
Bˆ^Ù\
\Q\œ›Ü‹˜[YQ\œ›ÜŠN‚ˆ˜Z[š[™×ÜÝ]\ÈHÈœÝ]\ÈŽˆ[˜]˜Z[X›HŸBˆ[Ù[ÜØ[\\ÈH[
™X]\™WØÛÝ™\˜YÙK™Ù]
œ™\ÛÛ™YÝ˜Z[š[™×ÛX\šÙ]È‹
HÜˆ
BˆXYÛ›ÜÝXÜÈHÂˆ˜ÞXÛWÛ[X™\ˆŽˆÙ[‹—ØÞXÛWÛ[X™\ˆ
ÈKˆ˜ÛÛ\]YØ]Žˆ›Ý×Ú\ÛÊ
Kˆ˜ÞXÛWÙ\˜][Û—ÜÙXÛÛ™ÈŽˆ›Ý[™
\Þ[˜Ú[Ë™Ù]Ü[›š[™×ÛÛÜ

K[YJ
HHÞXÛWÜÝ\YÊKˆ›X\šÙ]ÈŽˆ[ŠX\šÙ]ÊKˆ›X\šÙ]×ÜÙ[XÝYÙ›Ü—Ø[˜[\Ú\ÈŽˆ[ŠX\šÙ]ÊKˆ™[YÚX›WÛX\šÙ]×ØØXÚYŽˆ[
Ù[‹™\ØÛÝ™\žKœ™\Ü™Ù]
™[YÚX›WØØXÚYÛX\šÙ]È‹[ŠÙ[‹™\ØÛÝ™\žK›X\šÙ]ØØXÚJJJKˆ›X\šÙ]×Ù\ØÛÝ™\™YÛ\ÝÚ]\˜][ÛˆŽˆ[
Ù[‹™\ØÛÝ™\žKœ™\Ü™Ù]
Ý[Ù\ØÛÝ™\™YÛ\ÝÚ]\˜][Ûˆ‹
JKˆ›X\šÙ]×Ùš[\™YÛ\ÝÚ]\˜][ÛˆŽˆ[
Ù[‹™\ØÛÝ™\žKœ™\Ü™Ù]
™š[\™YÛ\ÝÚ]\˜][Ûˆ‹
JKˆ›X\šÙ]ØØ]YÛÜšY\×ØØXÚYŽˆÙ[‹™\ØÛÝ™\žKœ™\Ü™Ù]
˜Ø]YÛÜžWØÛÝ[È‹ßJKˆ›X\šÙ]Ù\˜][Û—ØØXÚYŽˆÙ[‹™\ØÛÝ™\žKœ™\Ü™Ù]
™\˜][Û—ØÛÝ[È‹ßJKˆ›X\šÙ]ØÛÝ™\˜YÙHŽˆÂˆ™\ØÛÝ™\žWÛ\ÝÚ]\˜][ÛˆŽˆÙ[‹™\ØÛÝ™\žKœ™\Ü™Ù]
›X\šÙ]ØÛÝ™\˜YÙWÛ\ÝÚ]\˜][Ûˆ‹ßJKˆ™[YÚX›WÜØØ[—ØYÙ\ÈŽˆÙ[‹™\ØÛÝ™\žKœ™\Ü™Ù]
›X\šÙ]ÜØØ[—ØÛÝ™\˜YÙH‹ßJKˆœÙ[XÝYÝ\×ØÞXÛHŽˆXÝ
Ù[XÝYÛX\šÙ]ØÛÝ™\˜YÙJKˆ˜[˜[^™YÝ\×ØÞXÛHŽˆXÝ
[˜[^™YÛX\šÙ]ØÛÝ™\˜YÙJKˆ›Ü™\˜›ÛÚ×Ý[˜]˜Z[X›WÝ\×ØÞXÛHŽˆXÝ
X\šÙ]Ø›ÛÚ×Ý[˜]˜Z[X›JKˆœ™Z™XÝYÛ\ÝÚ]\˜][ÛˆŽˆÙ[‹™\ØÛÝ™\žKœ™\Ü™Ù]
›\ÝÜØØ[—ØÛÝ[È‹ßJKˆKˆ›ÜÜ[š]WÜ˜[šÚ[™ÈŽˆÂˆ›Y]ÙŽˆ™™YKXY\ÝYÝ˜]YÞHYÙHš\ÚX›H\]ZY]H[YK]ËXÛÜÙH˜[Y]Yš\ÚÈÚš[šØYÙH‹ˆ˜Ø[™Y]\ÈŽˆ[Š˜[šÙYÜÚYÛ˜[ÊKˆÜØØ[™Y]\ÈŽˆÂˆÈXÚÙ\ˆŽˆ›ÝÖÎKXÚÙ\‹œÝ˜]YÞHŽˆ›ÝÖÌLKœÝ˜]YÞKˆœ˜[š×ÜØÛÜ™HŽˆ›Ý[™
›Ø]
›ÝÖÌJKŠK™^XÝYÛ™]ÙYÙWÜ\—ØÛÛ˜XÝŽˆ›Ý[™
›Ø]
›ÝÖÌWJKŠKˆš\ÚX›WÛ\]ZY]WÙ˜XÝÜˆŽˆ›Ý[™
›Ø]
›ÝÖÌ—JK
KˆšYÚÜšXÙWÜ™]šY]ÈŽˆ›ÝÖÍWK˜[Y]YÛ[Ù[Ü™]šY]ÈŽˆ›ÝÖÍ—Kˆš[™\[™[Ü™]šY]ÈŽˆ›ÝÖÍ×_Bˆ›Üˆ›ÝÈ[ˆ˜[šÙYÜÚYÛ˜[ÖÎŒLBˆKˆKˆ˜›ÛÚÜÈŽˆ[Š›ÛÚÜÊKˆ›Ü™\˜›ÛÚ×Ù˜Z[\™\ÈŽˆXÝ
›ÛÚ×Ù˜Z[\™\ÊKˆ˜›ÛÚÜ×ÜÚÚ\YØÞXÛWØYÙ]ŽˆÚÚ\YØ›ÛÚÜ×ØYÙ]ˆ›X\šÙ]Ù]WÜ]X[]HŽˆXÝ
™X]\™WÜ]X[]WØÛÝ[ÊKˆ˜Ø[™\ÝXÚ×Ø[˜[\Ú\ÈŽˆÂˆ˜]˜Z[X›WÜÙ\šY\ÈŽˆXÝ
Ø[™\ÝXÚ×ØÛÝ™\˜YÙJKˆ›]\ÝÛX\šÙ]Ü]\›œÈŽˆXÝ
Ø[™\ÝXÚ×Ü]\›—ØÛÝ[ÊKˆ[YYœ˜[Y\×ÛZ[]\ÈŽˆÌKKMKŒKˆœÛÝ\˜ÙWÚ[\˜[ÛZ[]\ÈŽˆKˆ\Ù\×ØÛÛ\]YØ˜\œ×ÛÛ›HŽˆYKˆ™^\›˜[Ý[™\›Z[™×ØžWØ\ÜÙ]Žˆ[™\›Z[™×Ø\ÜÙ]Ü™\ÜËˆKˆ™™X]\™WØÛÝ™\˜YÙHŽˆ™X]\™WØÛÝ™\˜YÙKˆœÚYÝ×Ü™\ÙX\˜ÚŽˆÚYÝ×Ü™\ÙX\˜Úˆ˜ÛÛ\]][ÛˆŽˆÛÛ\]][Û—Ü™\Üˆš\ÝÜšXØ[Ý˜YWØ]Y]Žˆ˜YWØ]Y]ˆ˜Y\]™WÛ[Ù[ŽˆÂˆ˜XÝ]™HŽˆ›ÛÛ
XÝ]™WÛ[Ù[™Ù]
˜[Y]YŠJKˆœØ[\WØÛÝ[ŽˆXÝ]™WÛ[Ù[™Ù]
œØ[\WØÛÝ[‹
Kˆ˜]˜Z[X›WÝ˜Z[š[™×ÜØ[\\ÈŽˆ[Ù[ÜØ[\\Ëˆ›Z[š[][WÜØ[\\ÈŽˆLˆ˜Z[š[™×Ü›ÙÜ™\ÜÈŽˆZ[ŠKŒ[Ù[ÜØ[\\ÈÈLŒ
Kˆ˜[Y][Û—ØœšY\ˆŽˆXÝ]™WÛ[Ù[™Ù]
˜[Y][Û—ØœšY\ˆŠKˆ˜Z[š[™×ÜÝ]\ÈŽˆ˜Z[š[™×ÜÝ]\ËˆKˆ˜ÛÜÙWÝ[Z[™ÈŽˆÙ[‹—ØÛÜÙWÝ[Z[™×ØÛÝ[Ê
KˆœÜÚ][Û—Û[Ûš]ÜˆŽˆXÝ
Ù[‹œÜÚ][Û—Û[Ûš]Ü—ÜÝ]ÊKˆ™\ØÛÝ™\žHŽˆXÝ
Ù[‹™\ØÛÝ™\žKœ™\Ü
Kˆ˜XÝ]™WÜÚYÛ˜[ÈŽˆ—ÜÚYÛ˜[Ëˆ›ÜÜ[š]Y\ÈŽˆ—ÜÚYÛ˜[È
È—ÜÚYÝ×ÜÚYÛ˜[Ëˆœ\\—ØXÝ[ÛœÈŽˆ—ØXÝYˆœÚ[][]YÝ˜Y\ÈŽˆ—ØXÝYˆ›™]×ÜÚYÝ×ÜÚYÛ˜[ÈŽˆ—ÜÚYÝ×ÜÚYÛ˜[Ëˆœ\˜[[ÜÚYÝ×ÜÝ˜]YÚY\ÈŽˆ[ŠÙ[‹œÚYÝ×ÜÝ˜]YÚY\ÊKˆœš\Ú×Ø›ØÚ×Ü™X\ÛÛœÈŽˆXÝ
š\Ú×Ø›ØÚÜÊKˆ››×ÜÚYÛ˜[ØžWÜÝ˜]YÞHŽˆXÝ
›×ÜÚYÛ˜[ØÛÝ[ÊKˆ›X\›š[™ÈŽˆÂˆÝ˜]YÞK›˜[YNˆÙ[‹œš\ÚË›X\›š[™ÊÝ˜]YÞK›˜[YJBˆ›ÜˆÝ˜]YÞH[ˆÙ[‹œÝ˜]YÚY\È
ÈÙ[‹œÚYÝ×ÜÝ˜]YÚY\ÂˆKˆ™^]ÛX\›š[™ÈŽˆÂˆÝ˜]YÞK›˜[YNˆÝ]K™^]ÜÛXÞWÛX\›š[™ÊÙ[‹˜ÛÛ›‹Ý˜]YÞK›˜[YJBˆ›ÜˆÝ˜]YÞH[ˆÙ[‹œÝ˜]YÚY\È
ÈÙ[‹œÚYÝ×ÜÝ˜]YÚY\ÂˆKˆ˜\WÜ™\]Y\ÝÜÝ]ÈŽˆXÝ
Ù]]ŠÙ[‹˜ÛY[œ™\]Y\ÝÜÝ]È‹ßJJKˆœš\Ú×Û[Z]ÈŽˆÂˆœ›ÝXÝYÜ™\Ù\™WÜ˜]HŽˆŒŒˆœ\—Ý˜YWÜ˜]WÛÙ—Ø]˜Z[X›HŽˆŒËˆÝ[Ù^ÜÝ\™WÜ˜]WÛÙ—Ø]˜Z[X›HŽˆŒLˆ™Z[WÛÜÜ×Ü˜]WÛÙ—Ù\]Z]HŽˆŒLˆKˆBˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œ\\—ØÞXÛWÙXYÛ›ÜÝXÜÈ‹œÛÛ‹™[\ÊXYÛ›ÜÝXÜËÛÜÚÙ^\ÏUYJJBˆÙËš[™›Êˆ“PT’ÑUSSTÒTÈÙ[XÝYØžWØØ]YÛÜžWÙ\˜][ÛI\È[˜[^™YØžWØØ]YÛÜžWÙ\˜][ÛI\È‚ˆ›Ü™\˜›ÛÚ×Ý[˜]˜Z[X›OI\È[YÚX›WØYÙWØÛÝ™\˜YÙOI\È‹ˆXÝ
Ù[XÝYÛX\šÙ]ØÛÝ™\˜YÙJKXÝ
[˜[^™YÛX\šÙ]ØÛÝ™\˜YÙJKˆXÝ
X\šÙ]Ø›ÛÚ×Ý[˜]˜Z[X›JKÙ[‹™\ØÛÝ™\žKœ™\Ü™Ù]
›X\šÙ]ÜØØ[—ØÛÝ™\˜YÙH‹ßJKˆ
BˆÙËš[™›Êˆ”TTˆPT“’S‘ÈØ[\\ÏIYZ[š[][OLLXÝ]™OI\ÈXÝ]™WÜØ[\\ÏI\È‚ˆ˜Z[š[™×ÜÝ]\ÏI\È˜[Y][Û—ØœšY\I\È‹ˆ[Ù[ÜØ[\\ËXYÛ›ÜÝXÜÖÈ˜Y\]™WÛ[Ù[—VÈ˜XÝ]™H—KˆXYÛ›ÜÝXÜÖÈ˜Y\]™WÛ[Ù[—VÈœØ[\WØÛÝ[—K˜Z[š[™×ÜÝ]\Ë™Ù]
œÝ]\È‹[šÛ›ÝÛˆŠKˆXYÛ›ÜÝXÜÖÈ˜Y\]™WÛ[Ù[—VÈ˜[Y][Û—ØœšY\ˆ—Kˆ
BˆÙËš[™›ÊˆÐS‘HSSTÒTÈX\šÙ]ÜÙ\šY\ÏIY[™\›Z[™×ÜÙ\šY\ÏIYÛÝ™\˜YÙOI\È]\›œÏI\È‚ˆœ™\ÛÛ™YÜ]\›—ÛX\›š[™ÏI\È‹ˆØ[™\ÝXÚ×ØÛÝ™\˜YÙK™Ù]
›X\šÙ]ÜÙ\šY\È‹
KˆØ[™\ÝXÚ×ØÛÝ™\˜YÙK™Ù]
[™\›Z[™×ÜÙ\šY\È‹
KˆÚÙ^Nˆ˜[YH›ÜˆÙ^K˜[YH[ˆØ[™\ÝXÚ×ØÛÝ™\˜YÙKš][\Ê
BˆYˆÙ^H›Ý[ˆ
›X\šÙ]ÜÙ\šY\È‹[™\›Z[™×ÜÙ\šY\ÈŠ_KˆXÝ
Ø[™\ÝXÚ×Ü]\›—ØÛÝ[ÊKˆ™X]\™WØÛÝ™\˜YÙK™Ù]
˜Ø[™\ÝXÚ×ÛX\›š[™È‹ßJKˆ
BˆÙËš[™›Ê•S‘T“RS‘ÈÐS‘HSSTÒTÈžWØ\ÜÙ]I\È‹[™\›Z[™×Ø\ÜÙ]Ü™\ÜÊBˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œÚYÝ×ÜÝ˜]YÞWÜ\™›Ü›X[˜ÙH‹œÛÛ‹™[\ÊÚYÝ×Ü\™›Ü›X[˜ÙJÙ[‹˜ÛÛ›ŠKÛÜÚÙ^\ÏUYJJBˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œÚYÝ×Ü™\ÙX\˜ÚÜ™\Ü‹œÛÛ‹™[\ÊÚYÝ×Ü™\ÙX\˜ÚÛÜÚÙ^\ÏUYJJBˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹˜ÛÛ\]][Û—ÛXY\˜›Ø\™‹œÛÛ‹™[\ÊˆÛÛ\]][Û—Ü™\Ü™Ù]
›XY\˜›Ø\™‹ßJKÛÜÚÙ^\ÏUYKˆ
JBˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹˜ÛÛ\]][Û—ÜÝ]\È‹œÛÛ‹™[\ÊÛÛ\]][Û—Ü™\ÜÛÜÚÙ^\ÏUYJJBˆÙËš[™›Êˆ”ÒQÕÈ‘TÑPTÒ˜]×ÛØœÙ\˜][ÛœÏIY˜]×ÚÛÛ™]IJËŒ™ˆ‚ˆ™Y\XØ]YÙ]™[ÏIYY\XØ]YÚÛÛ™]IJËŒ™ˆX\šÙ]Ú[\YYØœšY\I\È‚ˆœÝ˜]YÞWÙ^]ÏI\È^\žWØÛÛ™\™Ù[˜ÙWØ˜XÚÝ\ÝI\ÈX\šÙ]ÜÜXÚYšXÏI\È‹ˆÚYÝ×Ü™\ÙX\˜ÚÈœ˜]×ÛØœÙ\˜][ÛœÈ—KÚYÝ×Ü™\ÙX\˜ÚÈœ˜]×ÚÛÛ™]—KˆÚYÝ×Ü™\ÙX\˜ÚÈ™Y\XØ]YÙ]™[È—KÚYÝ×Ü™\ÙX\˜ÚÈ™Y\XØ]YÚÛÛ™]—KˆÚYÝ×Ü™\ÙX\˜ÚÈ›X\šÙ]Ú[\YYØœšY\ˆ—KˆÜ›ÝÖÈœÝ˜]YÞH—Nˆ›ÝÖÈ™^]ÛY]ÙÈ—H›Üˆ›ÝÈ[ˆÚYÝ×Ü™\ÙX\˜Ú™Ù]
œÝ˜]YÚY\È‹×J_KˆÚYÝ×Ü™\ÙX\˜Ú™Ù]
™^\žWØÛÛ™\™Ù[˜ÙWØ˜XÚÝ\Ý‹ßJKˆÚYÝ×Ü™\ÙX\˜Ú™Ù]
›X\šÙ]ÜÜXÚYšX×ÜÚYÝÈ‹×JKˆ
BˆÙËš[™›Êˆ•QHUQU˜Y\ÏIYÚ[œÏIYÜÜÙ\ÏIY™]ØY\—Ù™Y\ÏIJËŒ™ˆ™Y\ÏIKŒ™ˆ‚ˆ›X^Ù˜]ÙÝÛIKŒ™ˆX\šÙ]Ú[\YYØœšY\I\ÈÜÜ×Ü™X\ÛÛœÏI\È‹ˆ˜YWØ]Y]È˜Y\È—K˜YWØ]Y]ÈÚ[œÈ—K˜YWØ]Y]È›ÜÜÙ\È—Kˆ˜YWØ]Y]È›™]ØY\—Ù™Y\È—K˜YWØ]Y]È™™Y\È—K˜YWØ]Y]È›X^Ù˜]ÙÝÛˆ—Kˆ˜YWØ]Y]È›X\šÙ]Ú[\YYØœšY\ˆ—K˜YWØ]Y]È›ÜÜ×Ü™X\ÛÛœÈ—Kˆ
BˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œ\\—Ý˜YWØ]Y]‹œÛÛ‹™[\Ê˜YWØ]Y]ÛÜÚÙ^\ÏUYJJBˆÙ[‹—ØÞXÛWÛ[X™\ˆ
ÏHBˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œ\\—ØÞXÛWØÛÝ[‹ÝŠÙ[‹—ØÞXÛWÛ[X™\ŠJBˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œ\\—Û\ÝØÛÛ\]YØÞXÛH‹œÛÛ‹™[\ÊXYÛ›ÜÝXÜËÛÜÚÙ^\ÏUYJJBˆZ[WÜ™\ÜHÙ[‹—ØZ[ÙZ[WÜ™\Ü
\]Z]KXYÛ›ÜÝXÜÊBˆZ[WÚÙ^HHˆœ\\—ÙZ[WÜ™\ÜžÝÙ^WÝ]Ê
_H‚ˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹Z[WÚÙ^KœÛÛ‹™[\ÊZ[WÜ™\ÜÛÜÚÙ^\ÏUYJJBˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹œ\\—ÙZ[WÜ™\ÜÛ]\Ý‹œÛÛ‹™[\ÊZ[WÜ™\ÜÛÜÚÙ^\ÏUYJJB‚ˆÙËš[™›Êˆœ\\ˆÞXÛHÛÛ\]YÉYˆ	YØXÚYX\šÙ]Ë	Y›ÛÚÜË‚ˆ‰YÚYÛ˜[Ë	YÚ[][]YXÝ[ÛœË	Y™]ÈÚYÝÈØœÙ\˜][ÛœË‚ˆ™\]Z]OIKŒ™ˆZ[WÜ›IKŒ™‰\È‹ˆÙ[‹—ØÞXÛWÛ[X™\‹ˆ[ŠX\šÙ]ÊKˆ[Š›ÛÚÜÊKˆ—ÜÚYÛ˜[Ëˆ—ØXÝYˆ—ÜÚYÝ×ÜÚYÛ˜[Ëˆ\]Z]KˆZ[WÜ›ˆ
ˆˆÒÒSÕÒUÒÓ—H‚ˆYˆÙ[‹œš\ÚËšÚ[ÜÝÚ]ÚÛÛŠ
Bˆ[ÙHˆ‚ˆ
Kˆ
BˆYˆ—ØXÝYOH‚ˆYˆ—ÜÚYÛ˜[Î‚ˆÙËš[™›Êœ\\ˆØØ[ˆ[˜XÝ]š]NˆÚYÛ˜[ÈÙ\™H›ØÚÙYÜˆÛÝ[›Ýš[È™X\ÛÛœÏI\È‹XÝ
š\Ú×Ø›ØÚÜÊJBˆ[Yˆ›Ý›ÛÚÜÎ‚ˆÙËš[™›Êœ\\ˆØØ[ˆ[˜XÝ]š]Nˆ›È\ØX›HÜ™\ˆ›ÛÚÜÎÈ›È˜Y\È›Ü˜ÙYŠBˆ[ÙN‚ˆÙËš[™›Êœ\\ˆØØ[ˆ[˜XÝ]š]NˆÝ˜]YÚY\È›Ý[™›È™YKX]Ø\™H[žNÈ›È˜Y\È›Ü˜ÙYŠB‚ˆ\Þ[˜ÈYˆÜ™Yœ™\ÚÛ\ÝYØÛÛX›×ÛX\šÙ]ÊÙ[ŠHOˆ›Û™N‚ˆˆˆØXÚHX›XÛH\ÝYØ[ÚHÛÛX›ÈYÜÈ[™][Ý\ÈÚ]™XY[Û›HÑUËˆˆˆ‚ˆ™]š[Ý\ÈHÝ]K™Ù]ÜÝ]\ÊÙ[‹˜ÛÛ›‹›\ÝYØÛÛX›×Û\ÝÜ™Yœ™\Ú‹ˆŠHÜˆˆ‚ˆ›ÝÈH™]][YK››ÝÊ•UÊBˆYˆ™]š[Ý\Î‚ˆžN‚ˆYˆ
›ÝÈH™]][YK™œ›ÛZ\ÛÙ›Ü›X]
™]š[Ý\Ëœ™\XÙJ–ˆ‹ŠÌŒŠJJKÝ[ÜÙXÛÛ™Ê
HN‚ˆ™]\›‚ˆ^Ù\˜[YQ\œ›ÜŽ‚ˆ\ÜÂˆÝ\œÛÜˆH›Û™BˆYÙ\ÈHˆ\]YHˆÚ[HYÙ\ÈN‚ˆžN‚ˆ™\ÜÛœÙHH]ØZ]Ù[‹˜ÛY[™Ù]Û][]˜\šX]WÙ]™[ÊˆÚ]Û™\ÝYÛX\šÙ]ÏUYK[Z]LŒÝ\œÛÜXÝ\œÛÜ‹ˆ
Bˆ^Ù\^Ù\[ÛŽ‚ˆÙË™^Ù\[ÛŠ›\ÝYÛÛX›ÈX\šÙ]™Yœ™\Ú˜Z[YŠBˆ™]\›‚ˆ]™[ÈH™\ÜÛœÙK™Ù]
™]™[ÈŠHÜˆ×BˆØœÙ\™YH›ÝËš\ÛÙ›Ü›X]

Bˆ›Üˆ]™[[ˆ]™[Î‚ˆ›ÜˆX\šÙ][ˆ]™[™Ù]
›X\šÙ]ÈŠHÜˆ×N‚ˆÙ[XÝYHX\šÙ]™Ù]
›]™WÜÙ[XÝYÛYÜÈŠHÜˆ×Bˆ›Ü›X[^™YH×Bˆ›ÜˆYÈ[ˆÙ[XÝY‚ˆXÚÙ\ˆHYË™Ù]
›X\šÙ]ÝXÚÙ\ˆŠHÜˆYË™Ù]
XÚÙ\ˆŠBˆÚYHHÝŠYË™Ù]
œÚYHŠHÜˆˆŠK›ÝÙ\Š
BˆYˆXÚÙ\ˆ[™ÚYH[ˆ
žY\È‹››ÈŠN‚ˆ›Ü›X[^™Y˜\[™
È›X\šÙ]ÝXÚÙ\ˆŽˆXÚÙ\‹œÚYHŽˆÚY_JBˆYˆ[Š›Ü›X[^™Y
HˆÜˆ›ÝX\šÙ]™Ù]
XÚÙ\ˆŠN‚ˆÛÛ[YBˆ›Ü›X[^™YœÛÜ
Ù^O[[X™H][Nˆ
][VÈ›X\šÙ]ÝXÚÙ\ˆ—K][VÈœÚYH—JJBˆY\×ØšYHÛ\œÊX\šÙ]™Ù]
žY\×ØšYÙÛ\œÈ‹X\šÙ]™Ù]
žY\×ØšYŠJJBˆY\×Ø\ÚÈHÛ\œÊX\šÙ]™Ù]
žY\×Ø\Ú×ÙÛ\œÈ‹X\šÙ]™Ù]
žY\×Ø\ÚÈŠJJBˆÙ[‹˜ÛÛ›‹™^XÝ]Jˆ’S”ÑT•S•È›ÝÚØ[ÚWØÛÛX›×ÛX\šÙ]ÊXÚÙ\‹Ù[XÝYÛYÜ×ÚœÛÛ‹Y\×ØšYY\×Ø\ÚË\]YØ]
H‚ˆ•SQTÊËËËËÊHÓˆÓÓ‘“PÕ
XÚÙ\ŠHÈTUHÑU‚ˆœÙ[XÝYÛYÜ×ÚœÛÛY^ÛYYœÙ[XÝYÛYÜ×ÚœÛÛ‹Y\×ØšYY^ÛYYžY\×ØšY‚ˆžY\×Ø\ÚÏY^ÛYYžY\×Ø\ÚË\]YØ]Y^ÛYY\]YØ]‹ˆ
X\šÙ]ÈXÚÙ\ˆ—KœÛÛ‹™[\Ê›Ü›X[^™YÙ\\˜]ÜœÏJ‹‹ŽˆŠJKY\×ØšYY\×Ø\ÚËØœÙ\™Y
Kˆ
Bˆ\]Y
ÏHBˆYÙ\È
ÏHBˆÝ\œÛÜˆH™\ÜÛœÙK™Ù]
˜Ý\œÛÜˆŠBˆYˆ›ÝÝ\œÛÜˆÜˆ›Ý]™[Î‚ˆœ™XZÂˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹›\ÝYØÛÛX›×Û\ÝÜ™Yœ™\Ú‹›ÝËš\ÛÙ›Ü›X]

JBˆÝ]KœÙ]ÜÝ]\ÊÙ[‹˜ÛÛ›‹›\ÝYØÛÛX›×ÛX\šÙ]×ÜÙY[ˆ‹ÝŠ\]Y
JBˆÙ[‹˜ÛÛ›‹˜ÛÛ[Z]

B‚‚™YˆÙŠ˜[YJHOˆ›Ø]›Û™N‚ˆžN‚ˆ™]\›ˆ
ˆ›Ø]
˜[YJBˆYˆ˜[YH\È›Ý›Û™Bˆ[ÙH›Û™Bˆ
Bˆ^Ù\
\Q\œ›Ü‹˜[YQ\œ›ÜŠN‚ˆ™]\›ˆ›Û™B‚‚™YˆZ[
ˆ\™ÜÎˆ\™Ü\œÙK“˜[Y\ÜXÙKˆÙ][™ÜÎˆÙ][™ÜËŠHOˆ^XÝ][Û‘[™Ú[™N‚ˆ[ÙHH\™ÜË›[ÙHÜˆÙ][™ÜË˜Y[™×Û[ÙK˜[YB‚ˆYˆ[ÙHOHœ\\ˆŽ‚ˆ˜Z\ÙH[[YQ\œ›ÜŠˆ”‘Q•TÑQˆ\È[™Ú[™HÝ\ÜÈ‚ˆœ\\ˆ˜Y[™ÈÛ›H‚ˆ
B‚ˆÈÝ\\\È™XY[Û›H[[]X˜\ÙH[YÜš]K\\ˆXØÛÝ[[™Ë[™ˆÈZ[š[][Hœ™YK\ÜXÙHÚXÚÜÈ\ÜËˆ™\XÙ[Y[ØÛÛ\XÝ[Ûˆ\È[ˆ^XÚ]ˆÈÙ™›[™HÜ\˜][Ûˆ[™\È™]™\ˆ[ˆ\È\Ùˆ[ˆ]]ÛX]XÈ™\Ý\‚ˆÝÜ˜YÙKœÝ\\ÚX[ØÚXÚÊ—ÔU
BˆÛÛ›ˆHÝ]K˜ÛÛ›™XÝ

B‚ˆÈX›XÈX\šÙ]]HÛ›Kˆ›ÈTHÜ™Y[X[Ë‚ˆÛY[HØ[ÚPÛY[
˜\ÙWÝ\›T“ÑÐTÑJB‚ˆ^XÝ]ÜˆH\\‘^XÝ]ÜŠˆÛY[ˆÛÛ›‹ˆÝ\[™×ØØ\ÚX\™ÜË˜˜[šÜ›Ûˆ
B‚ˆÝ˜]YÚY\ÈHÂˆÕUQÒQTÖÛ˜[YWJ
Bˆ›Üˆ˜[YH[ˆ\™ÜËœÝ˜]YÚY\ÂˆB‚ˆØØ[—ÜÙ\šY\ÈH\Ý
XÝ™œ›ÛZÙ^\ÊÊ˜\™ÜËœÙ\šY\ËUUÈ—JJB‚ˆ™]\›ˆ^XÝ][Û‘[™Ú[™JˆÙ][™ÜÏ\Ù][™ÜËˆ[ÙOHœ\\ˆ‹ˆÝ˜]YÚY\Ï\Ý˜]YÚY\ËˆÙ\šY\Ï\ØØ[—ÜÙ\šY\ËˆÛY[XÛY[ˆ^XÝ]ÜY^XÝ]Ü‹ˆÛÛ›XÛÛ›‹ˆ[\˜[X\™ÜËš[\˜[ˆ˜[šÜ›ÛX\™ÜË˜˜[šÜ›Ûˆ
B‚‚™YˆXZ[Š
HOˆ›Û™N‚ˆÙÙÚ[™Ë˜˜\ÚXÐÛÛ™šYÊˆ]™[[ÙÙÚ[™Ë’S‘“Ëˆ›Ü›X]Jˆ‰J\ØÝ[YJ\È	J]™[˜[YJ\È‚ˆ‰J˜[YJ\È	JY\ÜØYÙJ\È‚ˆ
Kˆ
B‚ˆ\œÙ\ˆH\™Ü\œÙK\™Ý[Y[\œÙ\Šˆ\ØÜš\[ÛH’Ø[ÚH\\‹]˜Y[™È[™Ú[™H‚ˆ
B‚ˆ\œÙ\‹˜YØ\™Ý[Y[
ˆ‹K[[ÙH‹ˆÚÚXÙ\ÏVÈœ\\ˆ—KˆY˜][Hœ\\ˆ‹ˆ
B‚ˆ\œÙ\‹˜YØ\™Ý[Y[
ˆ‹K\Ý˜]YÚY\È‹ˆ˜\™ÜÏHŠÈ‹ˆY˜][QQUSÔÕUQÒQTËˆÚÚXÙ\Ï\ÛÜY
ÕUQÒQTÊKˆ
B‚ˆ\œÙ\‹˜YØ\™Ý[Y[
ˆ‹K\Ù\šY\È‹ˆ˜\™ÜÏHŠÈ‹ˆY˜][QQUSÔÑT’QTËˆ
B‚ˆ\œÙ\‹˜YØ\™Ý[Y[
ˆ‹KZ[\˜[‹ˆ\OY›Ø]ˆY˜][MŒŒˆ
B‚ˆ\œÙ\‹˜YØ\™Ý[Y[
ˆ‹KX˜[šÜ›Û‹ˆ\OY›Ø]ˆY˜][LLŒˆ
B‚ˆ\œÙ\‹˜YØ\™Ý[Y[
ˆ‹KY\˜][Ûˆ‹ˆ\OY›Ø]ˆY˜][S›Û™Kˆ
B‚ˆ\™ÜÈH\œÙ\‹œ\œÙWØ\™ÜÊ
B‚ˆÙ][™ÜÈHÙ]ÜÙ][™ÜÊ
Bˆ[™Ú[™HHZ[
\™ÜËÙ][™ÜÊB‚ˆ\Þ[˜ÈYˆÜ[Š
HOˆ›Û™N‚ˆžN‚ˆ]ØZ][™Ú[™Kœ[ŠˆX^ÜÙXÛÛ™ÏX\™ÜË™\˜][Û‚ˆ
Bˆš[˜[N‚ˆ]ØZ][™Ú[™K˜ÛY[˜XÛÜÙJ
Bˆ[™Ú[™K˜ÛÛ›‹˜ÛÜÙJ
B‚ˆ\Þ[˜Ú[Ëœ[ŠÜ[Š
JB‚‚šYˆ×Û˜[YW×ÈOH—×ÛXZ[—×ÈŽ‚ˆXZ[Š
B