Warning: truncated output (original token count: 24644)
Total output lines: 1968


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
      …12644 tokens truncated…y_fair_value if sig.side == "yes" else 1.0 - independent_strategy_fair_value,
                            model_side_probability,
                        )
                    depth_levels = book.asks if sig.side == "yes" else book.bids
                    visible = sum(max(0.0, float(size)) for _, size in depth_levels[:5])
                    liquidity_factor = min(1.0, visible / max(1.0, float(sig.contracts)))
                    data_factor = 1.0 if features.get("entry_allowed") is True else 0.0
                    try:
                        hours = market_state.hours_to_close()
                    except (TypeError, ValueError):
                        hours = None
                    time_factor = 0.75 if hours is None else 1.0 / (1.0 + max(0.0, hours - 24.0) / 24.0)
                    learning = self.risk.learning(sig.strategy)
                    risk_factor = float(learning.get("risk_multiplier", 1.0))
                    decision_edge = float(decision_review.get("conservative_net_per_contract")
                                          if decision_review.get("conservative_net_per_contract") is not None
                                          else -1.0)
                    priority = decision_edge * liquidity_factor * data_factor * time_factor * risk_factor
                    ranked_signals.append((priority, decision_edge, liquidity_factor, time_factor, risk_factor,
                                           high_price_review, model_entry_review, decision_review,
                                           market_state, book, sig))

        ranked_signals.sort(key=lambda row: row[0], reverse=True)
        for priority, rank_edge, liquidity_factor, time_factor, risk_factor, high_price_review, model_entry_review, decision_review, market_state, book, sig in ranked_signals:
            features = market_state.meta.get("_paper_intelligence") or {}
            exec_price = book.best_ask if sig.side == "yes" else book.best_bid

            acted = False
            fill = None
            decision_contracts = sig.contracts

            if self.storage_monitor.observe()["entries_blocked"]:
                reason = "storage protection active; new paper entries paused"

            elif (
                killed
                or self.risk.kill_switch_on()
            ):
                reason = "kill_switch on"

            elif (state.get_status(self.conn, "paper_accounting_halt", "off") or "off").lower() in ("on", "true", "1"):
                reason = "accounting reconciliation halt"

            elif exec_price is None:
                reason = "no opposing liquidity"

            elif high_price_review is not None and not high_price_review["allowed"]:
                reason = (
                    f"high-priced contract rejected: {high_price_review['reason']}; "
                    f"expected_net={high_price_review['expected_net_per_contract']}; "
                    f"upside={high_price_review['maximum_upside_after_fee']:.4f}; "
                    f"downside={high_price_review['downside_risk_with_fee']:.4f}"
                )

            elif model_entry_review is not None and not model_entry_review["allowed"]:
                reason = (
                    "validated-model expected net after entry fee and slippage buffer below minimum; "
                    f"expected_net={model_entry_review['expected_net_per_contract']:+.5f}; "
                    f"probability={model_entry_review['probability']:.4f}; "
                    f"price={model_entry_review['price']:.4f}; "
                    f"fee={model_entry_review['entry_fee']:.4f}; "
                    f"slippage_buffer={model_entry_review['slippage_buffer']:.4f}"
                )

            elif not decision_review["allowed"]:
                reason = "independent quantitative review rejected: " + "; ".join(
                    decision_review.get("failure_modes") or ["conservative net edge below threshold"]
                )

            elif not (features.get("entry_allowed") is True):
                reason = "unreliable market data: " + ",".join(features.get("rejection_reasons") or ["unknown"])

            elif ("candle" in sig.strategy and features.get("candle_age_seconds") is not None
                  and float(features["candle_age_seconds"]) > 120):
                reason = "stale candle data"

            else:
                decision = self.risk.check(
                    sig, exec_price
                )
                reason = decision.reason
                decision_contracts = decision.contracts

                if decision.allowed:
                    fill = await self.executor.execute(
                        sig,
                        decision.contracts,
                        book,
                    )
                    acted = fill is not None
                    if not acted:
                        reason = "paper executor did not fill"

            side_current_price = (
                exec_price if sig.side == "yes" else
                (1.0 - exec_price if exec_price is not None else None)
            )
            if fill is not None and not fill.resting:
                entry_price = float(fill.price)
                trade_fee = float(fill.fee)
                decision_name = "filled"
                contracts_for_log = float(fill.contracts)
                net_for_log = -trade_fee
            elif fill is not None and fill.resting:
                entry_price = float(sig.limit_price if sig.side == "yes" else 1.0 - sig.limit_price)
                trade_fee = taker_fee(entry_price, float(fill.contracts))
                decision_name = "queued"
                contracts_for_log = float(fill.contracts)
                net_for_log = -trade_fee
            else:
                entry_price = side_current_price
                trade_fee = taker_fee(entry_price, float(decision_contracts)) if entry_price is not None and decision_contracts else 0.0
                decision_name = "blocked"
                contracts_for_log = float(decision_contracts or sig.contracts)
                net_for_log = -trade_fee if entry_price is not None else None
            log.info(
                "PAPER BUY decision=%s contract=%s category=%s name=%r side=%s contracts=%.2f "
                "entry_price=%s current_price=%s exit_price=n/a fees=%s "
                "net_pnl_after_fees=%s conservative_net_edge_per_contract=%+.5f liquidity_factor=%.3f "
                "time_factor=%.3f learned_risk_factor=%.3f high_price_expected_net=%s "
                "high_price_upside=%s high_price_downside=%s reason=%s",
                decision_name, sig.ticker,
                market_state.meta.get("_paper_category") or market_state.meta.get("category") or "unknown",
                str(market_state.meta.get("title") or market_state.meta.get("subtitle") or sig.ticker)[:120],
                sig.side, contracts_for_log,
                f"{entry_price:.4f}" if entry_price is not None else "unavailable",
                f"{side_current_price:.4f}" if side_current_price is not None else "unavailable",
                f"{trade_fee:.4f}" if fill is not None and not fill.resting else f"estimated:{trade_fee:.4f}",
                f"{net_for_log:+.4f}" if net_for_log is not None else "unavailable",
                rank_edge, liquidity_factor, time_factor, risk_factor,
                f"{high_price_review['expected_net_per_contract']:+.4f}"
                if high_price_review and high_price_review["expected_net_per_contract"] is not None else "n/a",
                f"{high_price_review['maximum_upside_after_fee']:.4f}" if high_price_review else "n/a",
                f"{high_price_review['downside_risk_with_fee']:.4f}" if high_price_review else "n/a",
                f"{sig.reason}; {reason}; independent_review={json.dumps(decision_review, sort_keys=True)}",
            )

            state.record_signal(
                self.conn,
                sig.strategy,
                sig.ticker,
                sig.side,
                sig.contracts,
                sig.fair_value,
                exec_price,
                (
                    f"{sig.reason} "
                    f"| risk: {reason}"
                ),
                acted,
            )
            shadow_entry_price = None
            if exec_price is not None:
                shadow_entry_price = exec_price if sig.side == "yes" else 1.0 - exec_price
            if not acted:
                risk_blocks[reason] += 1
            n_shadow_signals += int(record_shadow_signal(
                self.conn, sig, shadow_entry_price, observed_at=now,
                acted=acted, skip_reason=reason,
                market_context={**(market_state.meta.get("_paper_intelligence") or {}),
                                "independent_decision_review": decision_review},
            ))

            n_acted += int(acted)
        for market_state in states:
            book = books.get(market_state.ticker)
            if book is None:
                continue

            # Run every non-selected strategy as an independent paper-only
            # shadow. It writes observations and never reaches the executor.
            for strategy in self.shadow_strategies:
                try:
                    signals = strategy.generate_signals(market_state, ctx)
                except Exception:
                    log.exception("shadow strategy failed: %s", strategy.name)
                    continue
                if not signals:
                    no_signal_counts[strategy.name] += 1
                for sig in signals:
                    entry_quote = book.best_ask if sig.side == "yes" else book.best_bid
                    entry_price = (
                        entry_quote if sig.side == "yes"
                        else (1.0 - entry_quote if entry_quote is not None else None)
                    )
                    if record_shadow_signal(
                        self.conn, sig, entry_price, observed_at=now,
                        acted=False, skip_reason="parallel shadow only",
                        market_context=market_state.meta.get("_paper_intelligence") or {},
                    ):
                        n_shadow_signals += 1

        feature_coverage = market_feature_report(self.conn)
        shadow_research = shadow_research_report(self.conn)
        trade_audit = trade_outcome_audit(self.conn)
        try:
            training_status = json.loads(
                state.get_status(self.conn, "adaptive_market_model_training", "{}") or "{}"
            )
        except (TypeError, ValueError):
            training_status = {"status": "unavailable"}
        model_samples = int(feature_coverage.get("resolved_training_markets", 0) or 0)
        diagnostics = {
            "cycle_number": self._cycle_number + 1,
            "completed_at": now_iso(),
            "cycle_duration_seconds": round(asyncio.get_running_loop().time() - cycle_started, 3),
            "markets": len(markets),
            "markets_selected_for_analysis": len(markets),
            "eligible_markets_cached": int(self.discovery.report.get("eligible_cached_markets", len(self.discovery.market_cache))),
            "markets_discovered_last_iteration": int(self.discovery.report.get("total_discovered_last_iteration", 0)),
            "markets_filtered_last_iteration": int(self.discovery.report.get("filtered_last_iteration", 0)),
            "market_categories_cached": self.discovery.report.get("category_counts", {}),
            "opportunity_ranking": {
                "method": "fee-adjusted strategy edge x visible liquidity x time-to-close x validated risk shrinkage",
                "candidates": len(ranked_signals),
                "top_candidates": [
                    {"ticker": row[8].ticker, "strategy": row[10].strategy,
                     "rank_score": round(float(row[0]), 6), "expected_net_edge_per_contract": round(float(row[1]), 6),
                     "visible_liquidity_factor": round(float(row[2]), 4),
                     "high_price_review": row[5], "validated_model_review": row[6],
                     "independent_review": row[7]}
                    for row in ranked_signals[:10]
                ],
            },
            "books": len(books),
            "orderbook_failures": dict(book_failures),
            "books_skipped_cycle_budget": skipped_books_budget,
            "market_data_quality": dict(feature_quality_counts),
            "candlestick_analysis": {
                "available_series": dict(candlestick_coverage),
                "latest_market_patterns": dict(candlestick_pattern_counts),
                "timeframes_minutes": [1, 5, 15, 60, 240],
                "source_interval_minutes": 1,
                "uses_completed_bars_only": True,
            },
            "feature_coverage": feature_coverage,
            "shadow_research": shadow_research,
            "historical_trade_audit": trade_audit,
            "adaptive_model": {
                "active": bool(active_model.get("validated")),
                "sample_count": active_model.get("sample_count", 0),
                "available_training_samples": model_samples,
                "minimum_samples": 100,
                "training_progress": min(1.0, model_samples / 100.0),
                "validation_brier": active_model.get("validation_brier"),
                "training_status": training_status,
            },
            "close_timing": self._close_timing_counts(),
            "position_monitor": dict(self.position_monitor_stats),
            "discovery": dict(self.discovery.report),
            "active_signals": n_signals,
            "opportunities": n_signals + n_shadow_signals,
            "paper_actions": n_acted,
            "simulated_trades": n_acted,
            "new_shadow_signals": n_shadow_signals,
            "parallel_shadow_strategies": len(self.shadow_strategies),
            "risk_block_reasons": dict(risk_blocks),
            "no_signal_by_strategy": dict(no_signal_counts),
            "learning": {
                strategy.name: self.risk.learning(strategy.name)
                for strategy in self.strategies + self.shadow_strategies
            },
            "exit_learning": {
                strategy.name: state.exit_policy_learning(self.conn, strategy.name)
                for strategy in self.strategies + self.shadow_strategies
            },
            "api_request_stats": dict(getattr(self.client, "request_stats", {})),
            "risk_limits": {
                "protected_reserve_rate": 0.20,
                "per_trade_rate_of_available": 0.03,
                "total_exposure_rate_of_available": 0.10,
                "daily_loss_rate_of_equity": 0.10,
            },
        }
        state.set_status(self.conn, "paper_cycle_diagnostics", json.dumps(diagnostics, sort_keys=True))
        log.info(
            "PAPER LEARNING samples=%d minimum=100 active=%s active_samples=%s "
            "training_status=%s validation_brier=%s",
            model_samples, diagnostics["adaptive_model"]["active"],
            diagnostics["adaptive_model"]["sample_count"], training_status.get("status", "unknown"),
            diagnostics["adaptive_model"]["validation_brier"],
        )
        log.info(
            "CANDLE ANALYSIS market_series=%d underlying_series=%d coverage=%s patterns=%s "
            "resolved_pattern_learning=%s",
            candlestick_coverage.get("market_series", 0),
            candlestick_coverage.get("underlying_series", 0),
            {key: value for key, value in candlestick_coverage.items()
             if key not in ("market_series", "underlying_series")},
            dict(candlestick_pattern_counts),
            feature_coverage.get("candlestick_learning", {}),
        )
        state.set_status(self.conn, "shadow_strategy_performance", json.dumps(shadow_performance(self.conn), sort_keys=True))
        state.set_status(self.conn, "shadow_research_report", json.dumps(shadow_research, sort_keys=True))
        log.info(
            "SHADOW RESEARCH raw_observations=%d raw_hold_net=%+.2f "
            "deduplicated_events=%d deduplicated_hold_net=%+.2f market_implied_brier=%s",
            shadow_research["raw_observations"], shadow_research["raw_hold_net"],
            shadow_research["deduplicated_events"], shadow_research["deduplicated_hold_net"],
            shadow_research["market_implied_brier"],
        )
        log.info(
            "TRADE AUDIT trades=%d wins=%d losses=%d net_after_fees=%+.2f fees=%.2f "
            "max_drawdown=%.2f market_implied_brier=%s loss_reasons=%s",
            trade_audit["trades"], trade_audit["wins"], trade_audit["losses"],
            trade_audit["net_after_fees"], trade_audit["fees"], trade_audit["max_drawdown"],
            trade_audit["market_implied_brier"], trade_audit["loss_reasons"],
        )
        state.set_status(self.conn, "paper_trade_audit", json.dumps(trade_audit, sort_keys=True))
        self._cycle_number += 1
        state.set_status(self.conn, "paper_cycle_count", str(self._cycle_number))
        state.set_status(self.conn, "paper_last_completed_cycle", json.dumps(diagnostics, sort_keys=True))
        daily_report = self._build_daily_report(equity, diagnostics)
        daily_key = f"paper_daily_report:{today_utc()}"
        state.set_status(self.conn, daily_key, json.dumps(daily_report, sort_keys=True))
        state.set_status(self.conn, "paper_daily_report_latest", json.dumps(daily_report, sort_keys=True))

        log.info(
            "paper cycle completed #%d: %d cached markets, %d books, "
            "%d signals, %d simulated actions, %d new shadow observations, "
            "equity=%.2f daily_pnl=%.2f%s",
            self._cycle_number,
            len(markets),
            len(books),
            n_signals,
            n_acted,
            n_shadow_signals,
            equity,
            daily_pnl,
            (
                " [KILL SWITCH ON]"
                if self.risk.kill_switch_on()
                else ""
            ),
        )
        if n_acted == 0:
            if n_signals:
                log.info("paper scan inactivity: signals were blocked or could not fill; reasons=%s", dict(risk_blocks))
            elif not books:
                log.info("paper scan inactivity: no usable order books; no trades forced")
            else:
                log.info("paper scan inactivity: strategies found no fee-aware entry; no trades forced")

    async def _refresh_listed_combo_markets(self) -> None:
        """Cache publicly listed Kalshi combo legs and quotes with read-only GETs."""
        previous = state.get_status(self.conn, "listed_combo_last_refresh", "") or ""
        now = dt.datetime.now(dt.UTC)
        if previous:
            try:
                if (now - dt.datetime.fromisoformat(previous.replace("Z", "+00:00"))).total_seconds() < 1800:
                    return
            except ValueError:
                pass
        cursor = None
        pages = 0
        updated = 0
        while pages < 5:
            try:
                response = await self.client.get_multivariate_events(
                    with_nested_markets=True, limit=200, cursor=cursor,
                )
            except Exception:
                log.exception("listed combo market refresh failed")
                return
            events = response.get("events") or []
            observed = now.isoformat()
            for event in events:
                for market in event.get("markets") or []:
                    selected = market.get("mve_selected_legs") or []
                    normalized = []
                    for leg in selected:
                        ticker = leg.get("market_ticker") or leg.get("ticker")
                        side = str(leg.get("side") or "").lower()
                        if ticker and side in ("yes", "no"):
                            normalized.append({"market_ticker": ticker, "side": side})
                    if len(normalized) < 2 or not market.get("ticker"):
                        continue
                    normalized.sort(key=lambda item: (item["market_ticker"], item["side"]))
                    yes_bid = dollars(market.get("yes_bid_dollars", market.get("yes_bid")))
                    yes_ask = dollars(market.get("yes_ask_dollars", market.get("yes_ask")))
                    self.conn.execute(
                        "INSERT INTO bot_kalshi_combo_markets(ticker,selected_legs_json,yes_bid,yes_ask,updated_at) "
                        "VALUES(?,?,?,?,?) ON CONFLICT(ticker) DO UPDATE SET "
                        "selected_legs_json=excluded.selected_legs_json,yes_bid=excluded.yes_bid,"
                        "yes_ask=excluded.yes_ask,updated_at=excluded.updated_at",
                        (market["ticker"], json.dumps(normalized, separators=(",", ":")), yes_bid, yes_ask, observed),
                    )
                    updated += 1
            pages += 1
            cursor = response.get("cursor")
            if not cursor or not events:
                break
        state.set_status(self.conn, "listed_combo_last_refresh", now.isoformat())
        state.set_status(self.conn, "listed_combo_markets_seen", str(updated))
        self.conn.commit()


def _f(value) -> float | None:
    try:
        return (
            float(value)
            if value is not None
            else None
        )
    except (TypeError, ValueError):
        return None


def build(
    args: argparse.Namespace,
    settings: Settings,
) -> ExecutionEngine:
    mode = args.mode or settings.trading_mode.value

    if mode != "paper":
        raise RuntimeError(
            "REFUSED: this engine supports "
            "paper trading only"
        )

    # Startup is read-only until database integrity, paper accounting, and
    # minimum free-space checks pass. Replacement/compaction is an explicit
    # offline operation and is never run as part of an automatic restart.
    storage.startup_health_check(DB_PATH)
    conn = state.connect()

    # Public market data only. No API credentials.
    client = KalshiClient(base_url=PROD_BASE)

    executor = PaperExecutor(
        client,
        conn,
        starting_cash=args.bankroll,
    )

    strategies = [
        STRATEGIES[name]()
        for name in args.strategies
    ]

    scan_series = list(dict.fromkeys([*args.series, "AUTO"]))

    return ExecutionEngine(
        settings=settings,
        mode="paper",
        strategies=strategies,
        series=scan_series,
        client=client,
        executor=executor,
        conn=conn,
        interval=args.interval,
        bankroll=args.bankroll,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s %(levelname)s "
            "%(name)s %(message)s"
        ),
    )

    parser = argparse.ArgumentParser(
        description="Kalshi paper-trading engine"
    )

    parser.add_argument(
        "--mode",
        choices=["paper"],
        default="paper",
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        default=DEFAULT_STRATEGIES,
        choices=sorted(STRATEGIES),
    )

    parser.add_argument(
        "--series",
        nargs="+",
        default=DEFAULT_SERIES,
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=60.0,
    )

    parser.add_argument(
        "--bankroll",
        type=float,
        default=1000.0,
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    settings = get_settings()
    engine = build(args, settings)

    async def _run() -> None:
        try:
            await engine.run(
                max_seconds=args.duration
            )
        finally:
            await engine.client.aclose()
            engine.conn.close()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
