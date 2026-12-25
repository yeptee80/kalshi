
"""Paper-only Kalshi execution engine.

Polls markets, evaluates strategies, checks risk, and records
simulated orders. Real-money and exchange-demo order execution
are disabled in this engine.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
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
from collections.abc import Mapping
from statistics import median, pstdev

from kalshi_bot.api.client import KalshiAPIError, PROD_BASE, KalshiClient
from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.backtest.runner import load_context
from kalshi_bot.config import DB_PATH, Settings, get_settings
from kalshi_bot.data.external.market_sources import refresh_public_market_sources
from kalshi_bot.data.store import decode_market_payload, dollars
from kalshi_bot.execution import state
from kalshi_bot.execution.discovery import IncrementalMarketDiscovery
from kalshi_bot.execution.audit import trade_outcome_audit
from kalshi_bot.execution.competition import (
    ACTIVE_ENGINES, PRODUCTION_ACTIVE_ENGINES, CompetitionArena, _market_domain,
)
from kalshi_bot.execution.paper import PaperExecutor
from kalshi_bot.execution.risk import RiskManager
from kalshi_bot.execution import settle
from kalshi_bot.execution.decision_review import review_candidate
from kalshi_bot import storage
from kalshi_bot.execution.intelligence import (
    FEATURE_NAMES, extract_market_features, market_feature_report,
    model_is_live_eligible, market_supports_learning_observation, predict_yes, record_feature_sample,
    resolve_feature_sample,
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
    market_accepts_entries,
    market_close_time,
    now_iso,
    parse_market_datetime,
    parse_orderbook,
    today_utc,
)
from kalshi_bot.strategies import STRATEGIES
from kalshi_bot.strategies.base import Context, MarketState, Strategy
from kalshi_bot.strategies.candle_analysis import analyze_candles
from kalshi_bot.strategies.cross_market_candles import directional_crypto_series
from kalshi_bot.strategies.sports_combo import settle_simulated_combos

log = logging.getLogger("kalshi_bot.engine")


async def _refresh_public_sources_best_effort(conn) -> dict:
    """Keep optional public feeds from turning a slow response into a scan error loop."""
    try:
        return await asyncio.wait_for(refresh_public_market_sources(conn), timeout=8.0)
    except asyncio.TimeoutError:
        # The refresh routine only writes its cooldown after completing. A
        # cancelled refresh would therefore be retried on every bot cycle.
        # Persist the normal one-minute refresh gate so a slow public provider
        # cannot generate repeated cancellation tracebacks or starve scans.
        state.set_status(conn, "external_last_refresh", now_iso())
        log.warning("external public data refresh timed out; paper scan continuing; retry_after_seconds=60")
        return {"updated": False, "reason": "refresh timeout"}
    except Exception:
        log.exception("external public data refresh failed; continuing paper scan")
        return {"updated": False, "reason": "refresh error"}

# The previous 1.5-second wrapper routinely cancelled public GETs before the
# shared 3-rps limiter or a transient Railway/network delay could complete.
# Keep this bounded, but let the HTTP client's own connect/read deadlines do
# the primary timeout work.
ORDERBOOK_REQUEST_TIMEOUT_SECONDS = 8.0
CHAMPION_COPY_B_SCAN_INTERVAL_SECONDS = 30.0
CHAMPION_COPY_B_SCAN_MARKET_LIMIT = 12
CHAMPION_COPY_B_SHARED_QUOTE_MAX_AGE_SECONDS = 15.0
AGGRESSIVE_CHAMPION_SCAN_INTERVAL_SECONDS = 15.0
AGGRESSIVE_CHAMPION_SCAN_MARKET_LIMIT = 6
ORIGINAL_SUPPLEMENTAL_COVERAGE_WINDOW_SECONDS = 120.0
ORIGINAL_SUPPLEMENTAL_MARKET_LIMIT = 12
ORIGINAL_COVERAGE_SCAN_INTERVAL_SECONDS = 30.0
ORIGINAL_COVERAGE_BATCH_SIZE = 10
ORIGINAL_COVERAGE_QUOTE_CONCURRENCY = 4
ORIGINAL_COVERAGE_BATCHES_PER_SCAN = 4
ORIGINAL_COVERAGE_REPORT_WINDOW_SECONDS = 300.0
ORIGINAL_COVERAGE_FAILED_ATTEMPT_RETRY_SECONDS = 120.0

DEFAULT_SERIES = ["AUTO"]
DEFAULT_STRATEGIES = ["cross_market_candles"]
HIGH_PRICE_ENTRY_THRESHOLD = 0.85
HIGH_PRICE_MIN_EXPECTED_NET = 0.01
HIGH_PRICE_MIN_RETURN_ON_RISK = 0.10
HIGH_PRICE_MAX_MODEL_DISAGREEMENT = 0.10
MODEL_ENTRY_MIN_NET_EXPECTED = 0.01
MODEL_ENTRY_SLIPPAGE_BUFFER = 0.01


def _original_quote_skip_reason(book: Book) -> str | None:
    """Skip only books with no executable YES ask or NO bid."""
    if book.empty:
        return "empty_orderbook"
    if not book.asks and not book.bids:
        return "no_executable_entry_quote"
    return None


def _process_rss_megabytes() -> float | None:
    """Return current Linux process RSS for deployment-to-deployment comparison."""
    try:
        with open("/proc/self/status", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("VmRSS:"):
                    return round(float(line.split()[1]) / 1024.0, 2)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _original_market_priority(market: Mapping) -> int:
    """Prioritize fresh crypto 15-minute contracts, then other finance."""
    market_type = str(market.get("_paper_market_type") or "").lower()
    category = str(market.get("_paper_category") or market.get("category") or "").lower()
    ticker = str(market.get("ticker") or "").upper()
    is_crypto = category == "crypto" or ticker.startswith(
        ("KXBTC", "KXETH", "KXSOL", "KXZEC", "KXDOGE", "KXXRP", "KXADA")
    )
    if market_type == "15_minute" and is_crypto:
        return 0
    if market_type == "15_minute":
        return 1
    if category in {"financials", "stocks", "indexes", "indices", "commodities",
                    "currencies", "currency", "crypto"}:
        return 2
    return 3


def _original_diverse_candidates(markets: list[dict], slots: int) -> list[dict]:
    """Keep priority groups but avoid filling a batch with one market series.

    Catalog hints affect order only; fresh executable quotes still decide.
    Missing hints do not disqualify single-sided markets.
    """
    def quote_quality(market: dict) -> int:
        try:
            bid = float(market["yes_bid_dollars"] if market.get("yes_bid_dollars") is not None
                        else dollars(market.get("yes_bid")))
            ask = float(market["yes_ask_dollars"] if market.get("yes_ask_dollars") is not None
                        else dollars(market.get("yes_ask")))
        except (TypeError, ValueError, OverflowError):
            return 1
        if 0 < bid <= ask < 1 and ask - bid <= 0.08:
            return 0
        return 2

    if slots <= 0:
        return []
    selected = []
    for priority in sorted({_original_market_priority(m) for m in markets}):
        group = [m for m in markets if _original_market_priority(m) == priority]
        group.sort(key=quote_quality)  # stable within equally useful catalog hints
        by_series: dict[str, list[dict]] = {}
        for market in group:
            ticker = str(market.get("ticker") or "")
            series = str(market.get("series_ticker") or ticker.split("-", 1)[0])
            by_series.setdefault(series, []).append(market)
        for round_index in range(max((len(rows) for rows in by_series.values()), default=0)):
            for rows in by_series.values():
                if round_index < len(rows):
                    selected.append(rows[round_index])
                    if len(selected) >= slots:
                        return selected[:slots]
    return selected[:slots]


def _original_candle_lane(markets: list[dict], attempted: dict[str, float],
                          sampled: dict[str, float], clock: float,
                          slots: int) -> list[dict]:
    """Reserve a bounded part of the existing batch for crypto minute history.

    Successfully sampled contracts become due after a minute; failed attempts
    retain the normal retry delay. This schedules observations, not entries.
    """
    due = []
    for market in markets:
        ticker = str(market.get("ticker") or "")
        if (not ticker or _original_market_priority(market) != 0
                or directional_crypto_series(market, ticker) is None):
            continue
        last_attempt = attempted.get(ticker, -1e9)
        last_sample = sampled.get(ticker, -1e9)
        retry = (60.0 if last_sample >= last_attempt
                 else ORIGINAL_COVERAGE_FAILED_ATTEMPT_RETRY_SECONDS)
        if clock - last_attempt >= retry:
            due.append(market)
    due.sort(key=lambda m: (attempted.get(str(m["ticker"]), -1e9),
                            str(m["ticker"])))
    # Keep BTC and ETH paired when due, before rotating other assets.
    # Multi-outcome leader contracts remain in ordinary coverage, but cannot
    # consume the scarce minute-history lane. Never add requests or bypass
    # retry limits: these are reservations inside the same four-slot ceiling.
    limit = min(4, max(0, slots))
    core = []
    for series in ("KXBTC15M", "KXETH15M"):
        first = next((m for m in due if directional_crypto_series(
            m, str(m["ticker"])) == series), None)
        if first is not None:
            core.append(first)
    core.sort(key=lambda m: (attempted.get(str(m["ticker"]), -1e9), str(m["ticker"])))
    chosen = core[:limit]
    chosen_tickers = {str(m["ticker"]) for m in chosen}
    chosen.extend(m for m in due if str(m["ticker"]) not in chosen_tickers)
    return chosen[:limit]


def _record_original_fast_candle(conn, market: dict, book: Book, observed_ts: int,
                                 *, reused: bool, throttled: bool) -> bool:
    """Only fresh executable two-sided snapshots produce new minute bars."""
    if reused or throttled or _original_market_priority(market) != 0:
        return False
    bid, ask = book.best_bid, book.best_ask
    if bid is None or ask is None or not 0 <= bid <= ask <= 1:
        return False
    state.record_live_candle(conn, market, observed_ts, bid, ask)
    return True


def _original_fast_scan_model(conn, model: object) -> dict:
    """Use the same persisted validation gate as the regular paper cycle."""
    if not isinstance(model, dict):
        return {}
    try:
        report = json.loads(state.get_status(
            conn, "adaptive_market_model_training", "{}") or "{}")
    except (TypeError, ValueError):
        report = {}
    if not model_is_live_eligible(model, report):
        return {**model, "live_eligible": False}
    return model


def _copy_b_market_number(value, default: float = 0.0) -> float:
    """Parse optional numeric catalog fields without letting bad metadata abort Copy B."""
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if math.isfinite(parsed) and parsed >= 0 else default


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
    asset = _crypto_asset_for_market(market)
    if not asset:
        return None, None
    return asset, _fresh_crypto_spot_for_asset(conn, asset, now_ts)


def _crypto_asset_for_market(market: dict) -> str | None:
    text = " ".join(str(market.get(key) or "") for key in ("ticker", "title", "subtitle", "yes_sub_title")).lower()
    ticker_text = " ".join(str(market.get(key) or "") for key in ("ticker", "series_ticker")).upper()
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
            return symbol
    return None


def _fresh_crypto_spot_for_asset(conn: sqlite3.Connection, asset: str,
                                 now_ts: int) -> float | None:
    rows = conn.execute(
        "SELECT source,close,candle_ts FROM bot_external_candles WHERE asset=? AND candle_ts>=? "
        "AND candle_ts<=? ORDER BY candle_ts DESC", (asset, now_ts - 180, now_ts + 2),
    ).fetchall()
    latest_by_source = {}
    for row in rows:
        latest_by_source.setdefault(row["source"], float(row["close"]))
    if len(latest_by_source) < 2:
        return None
    return median(latest_by_source.values())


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


def _market_remaining_minutes(market: dict, observed_at: float) -> float | None:
    close_at = parse_market_datetime(market_close_time(market))
    if close_at is None:
        return None
    now = dt.datetime.fromtimestamp(float(observed_at), dt.UTC)
    return max(0.0, (close_at - now).total_seconds() / 60.0)


def _contract_threshold(market: dict) -> float | None:
    # Direct price-direction contracts may expose the opening reference level
    # in structured strike metadata, not in the display title.
    ticker = str(market.get("ticker") or "")
    if (directional_crypto_series(market, ticker) is not None
            and str(market.get("strike_type") or "").lower() in
            {"greater", "greater_or_equal", "greater_than", "greater_than_or_equal"}):
        try:
            floor = float(market["floor_strike"])
            if math.isfinite(floor) and floor > 0:
                return floor
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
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
        active_competition_engines: tuple[str, ...] = ACTIVE_ENGINES,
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
        self.competition = CompetitionArena(
            self.conn, experiment_report_interval=300.0,
            active_engines=active_competition_engines,
        )
        self.active_competition_engines = self.competition.active_engines
        self.retired_competition_engines = self.competition.retired_engines
        self.interval = interval
        self.storage_monitor = storage.StorageMonitor(DB_PATH)
        self.discovery = IncrementalMarketDiscovery(
            client, self.conn,
            additional_series=[ticker for ticker in series if ticker != "AUTO"],
            storage_monitor=self.storage_monitor,
        )
        self.client.discovery_paused = False
        self._cycle_number = int(state.get_status(self.conn, "paper_cycle_count", "0") or 0)
        self._cycle_in_progress = False
        self._original_recently_reviewed: dict[str, float] = {}
        self._original_supplemental_metrics = {"runs": 0, "additional_market_reviews": 0,
                                               "entries": 0, "errors": 0}
        self._original_coverage_metrics = {
            "runs": 0, "errors": 0, "rate_limit_errors": 0,
            "fresh_quotes": 0, "shared_quotes_reused": 0,
            "last_scan_at": None, "last_error": None,
            "malformed_market_rows": 0, "empty_catalog_scans": 0,
        }
        self._original_coverage_last_started: float | None = None
        self._original_coverage_reviewed: dict[str, float] = {}
        self._original_two_sided_reviewed: dict[str, float] = {}
        self._original_coverage_attempted: dict[str, float] = {}
        self._original_candle_sampled: dict[str, float] = {}
        self._copy_b_rotation_offset = 0
        self._copy_b_last_scan_started: float | None = None
        self._copy_b_shared_quotes: dict[str, tuple[Book, float]] = {}
        self._entry_quote_inflight: dict[str, asyncio.Task] = {}
        self._copy_b_scan_metrics = {
            "runs": 0, "errors": 0, "rate_limit_errors": 0,
            "fresh_quotes": 0, "shared_quotes_reused": 0,
            "last_scan_at": None, "last_error": None,
            "malformed_market_rows": 0, "empty_catalog_scans": 0,
        }
        self._aggressive_scan_rotation_offset = 0
        self._aggressive_scan_last_started: float | None = None
        self._aggressive_scan_metrics = {
            "runs": 0, "errors": 0, "rate_limit_errors": 0,
            "fresh_quotes": 0, "shared_quotes_reused": 0,
            "last_scan_at": None, "last_error": None,
            "malformed_market_rows": 0, "empty_catalog_scans": 0,
        }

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
        copy_b_scan_task = asyncio.create_task(
            self._champion_copy_b_scan_loop(), name="champion-copy-b-fast-scan",
        )
        aggressive_scan_task = (
            asyncio.create_task(self._aggressive_champion_scan_loop(),
                                name="aggressive-champion-fast-scan")
            if "aggressive_champion" in self.active_competition_engines else None
        )
        state.set_status(self.conn, "competition_active_engines",
                         json.dumps(self.active_competition_engines))
        state.set_status(self.conn, "competition_retired_engines",
                         json.dumps(self.retired_competition_engines))
        log.info("PAPER COMPETITION ROSTER active=%s retired_settlement_only=%s",
                 self.active_competition_engines, self.retired_competition_engines)
        original_coverage_task = asyncio.create_task(
            self._original_coverage_scan_loop(), name="original-coverage-scan",
        )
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
            for task in (discovery_task, monitor_task, copy_b_scan_task, aggressive_scan_task,
                         original_coverage_task, learning_task, settlement_task, storage_task):
                if task is not None:
                    task.cancel()
            for task in (discovery_task, monitor_task, copy_b_scan_task, aggressive_scan_task,
                         original_coverage_task, learning_task, settlement_task, storage_task):
                if task is not None:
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
                            "n=%d reason=%s fresh_validation=%s brier=%s baseline=%s active_brier=%s "
                            "market_brier=%s",
                            sample_count, result.get("rejection_reason", "candidate_failed_validation"),
                            result.get("fresh_validation_count", candidate.get("validation_count")),
                            candidate.get("validation_brier"), candidate.get("baseline_brier"),
                            candidate.get("active_model_fresh_validation_brier"),
                            result.get("active_model_fresh_market_brier"),
                        )
                        # Preserve the old model and all its learning data, but
                        # do not let a drifted model veto entries when the same
                        # fresh chronological holdout shows it trailing market.
                        if (active.get("validated")
                                and result.get("active_model_live_eligible") is False):
                            active["live_eligible"] = False
                            active["live_eligibility_reason"] = (
                                "fresh_chronological_holdout_failed_market_benchmark"
                            )
                            active["live_eligibility_checked_at"] = now_iso()
                            state.set_status(
                                self.conn, "adaptive_market_model",
                                json.dumps(active, sort_keys=True),
                            )
                            log.warning(
                                "adaptive market model retained for records but disabled for live "
                                "probabilities: active_brier=%s market_brier=%s",
                                candidate.get("active_model_fresh_validation_brier"),
                                result.get("active_model_fresh_market_brier"),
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
            "completed_trades": len(outcomes),
            "wins": wins,
            "losses": losses,
            "win_rate": wins / len(outcomes) if outcomes else None,
            "maximum_drawdown_fraction": max_drawdown,
            "average_trade_duration_seconds": sum(durations) / len(durations) if durations else None,
            "duration_sample_count": len(durations),
            "performance_by_strategy": by_strategy,
            "performance_by_market": by_market,
            "performance_by_market_category": by_category,
            "performance_by_entry_price_range": by_entry_price,
            "exit_method_counts": exit_method,
            "close_timing": self._close_timing_counts(day),
            "shadow_strategy_results": shadow,
            "shadow_performance_by_entry_price_range": shadow_entry_ranges,
            "settlement_status": settlement_progress,
            "learning": {
                "market_model": diagnostics.get("adaptive_model", {}),
                "strategy_learning": diagnostics.get("learning", {}),
                "exit_learning": diagnostics.get("exit_learning", {}),
                "activation_requires_out_of_sample_improvement": True,
            },
            "accounting": {
                "reconciliation_difference": accounting.get("cash_reconciliation_difference"),
                "accounting_halt": state.get_status(self.conn, "paper_accounting_halt", "on"),
                "risk_halt": state.get_status(self.conn, "kill_switch", "off"),
                "risk_limits": diagnostics.get("risk_limits", {}),
                "open_positions": accounting.get("open_position_count", 0),
            },
            "data_coverage": {
                "markets": diagnostics.get("markets", 0),
                "orderbooks": diagnostics.get("books", 0),
                "market_data_quality": diagnostics.get("market_data_quality", {}),
                "source_health": health,
                "errors": diagnostics.get("orderbook_failures", {}),
                "feature_samples": diagnostics.get("feature_coverage", {}),
            },
            "processing": {
                "cycle_seconds": diagnostics.get("cycle_duration_seconds"),
                "position_monitor": diagnostics.get("position_monitor", {}),
                "api_request_stats": diagnostics.get("api_request_stats", {}),
            },
        }

    def _close_timing_counts(self, day: str | None = None) -> dict:
        """Count actual early-close outcome events and expiration settlements."""
        params = ()
        early_filter = "mode='paper' AND (outcome LIKE '%trailing_exit%' OR outcome LIKE '%quick_exit%')"
        settle_filter = "mode='paper'"
        if day:
            early_filter = f"({early_filter}) AND substr(ts,1,10)=?"
            settle_filter += " AND substr(ts,1,10)=?"
            params = (day,)
        early = self.conn.execute(
            f"SELECT COUNT(*) FROM bot_trade_outcomes WHERE {early_filter}", params,
        ).fetchone()[0]
        settlements = self.conn.execute(
            f"SELECT COUNT(*) FROM bot_settlements WHERE {settle_filter}", params,
        ).fetchone()[0]
        return {
            "period_utc": day or "all_time",
            "early_close_events": int(early),
            "expiration_settlement_events": int(settlements),
            "note": "Counts close events; partial exits and later settlement can both occur for one position.",
        }

    async def cycle(self) -> None:
        # Reserve the shared Kalshi request lane for live positions, open orders,
        # and this cycle's paper decisions. Background catalog work yields here.
        self.client.discovery_paused = True
        self._cycle_in_progress = True
        try:
            await self._cycle_impl()
        finally:
            self._cycle_in_progress = False
            self.client.discovery_paused = False

    async def _champion_copy_b_scan_loop(self) -> None:
        """Run Copy B's isolated financial scan on a 30-second target cadence."""
        failure_streak = 0
        delay = CHAMPION_COPY_B_SCAN_INTERVAL_SECONDS
        while not self._stop.is_set():
            iteration_started = asyncio.get_running_loop().time()
            try:
                quote_errors = await self._scan_champion_copy_b_once()
                if quote_errors:
                    # Individual unavailable quotes are isolated to their own
                    # markets. Keep the next catalog pass on the 30-second
                    # target; only systemic failures and API throttling back off.
                    self._copy_b_scan_metrics["errors"] += quote_errors
                    self._copy_b_scan_metrics["last_error"] = "quote_refresh_failure"
                    state.set_status(self.conn, "champion_copy_b_fast_scan", json.dumps(
                        self._copy_b_scan_metrics, sort_keys=True,
                    ))
                    self.conn.commit()
                failure_streak = 0
                delay = CHAMPION_COPY_B_SCAN_INTERVAL_SECONDS
                self._copy_b_scan_metrics.pop("backoff_seconds", None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failure_streak += 1
                delay = min(300.0, CHAMPION_COPY_B_SCAN_INTERVAL_SECONDS * (2 ** min(failure_streak, 4)))
                if isinstance(exc, KalshiAPIError) and exc.status == 429:
                    self._copy_b_scan_metrics["rate_limit_errors"] += 1
                self._copy_b_scan_metrics["errors"] += 1
                self._copy_b_scan_metrics["last_error"] = type(exc).__name__
                state.set_status(self.conn, "champion_copy_b_fast_scan", json.dumps(
                    {**self._copy_b_scan_metrics, "backoff_seconds": delay,
                     "target_interval_seconds": CHAMPION_COPY_B_SCAN_INTERVAL_SECONDS,
                     "paper_only": True}, sort_keys=True,
                ))
                self.conn.commit()
                log.warning(
                    "Champion Copy B scan failed; backing off %.0fs (error=%s)",
                    delay, type(exc).__name__,
                )
                log.exception("Champion Copy B scan traceback")
            # Keep a start-to-start cadence even when a Copy B pass takes time.
            # It shares the client's global request limiter with the regular
            # cycle, so concurrent scanning still observes the same API budget.
            remaining = max(
                0.0,
                delay - (asyncio.get_running_loop().time() - iteration_started),
            )
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=remaining)

    async def _aggressive_champion_scan_loop(self) -> None:
        """Run Aggressive Champion's isolated scan on a guarded 15-second cadence."""
        failure_streak = 0
        delay = AGGRESSIVE_CHAMPION_SCAN_INTERVAL_SECONDS
        while not self._stop.is_set():
            iteration_started = asyncio.get_running_loop().time()
            try:
                quote_errors = await self._scan_aggressive_champion_once()
                if quote_errors:
                    self._aggressive_scan_metrics["errors"] += quote_errors
                    self._aggressive_scan_metrics["last_error"] = "quote_refresh_failure"
                    state.set_status(self.conn, "aggressive_champion_fast_scan", json.dumps(
                        self._aggressive_scan_metrics, sort_keys=True,
                    ))
                    self.conn.commit()
                failure_streak = 0
                delay = AGGRESSIVE_CHAMPION_SCAN_INTERVAL_SECONDS
                self._aggressive_scan_metrics.pop("backoff_seconds", None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failure_streak += 1
                delay = min(300.0, AGGRESSIVE_CHAMPION_SCAN_INTERVAL_SECONDS
                            * (2 ** min(failure_streak, 4)))
                if isinstance(exc, KalshiAPIError) and exc.status == 429:
                    self._aggressive_scan_metrics["rate_limit_errors"] += 1
                self._aggressive_scan_metrics["errors"] += 1
                self._aggressive_scan_metrics["last_error"] = type(exc).__name__
                state.set_status(self.conn, "aggressive_champion_fast_scan", json.dumps(
                    {**self._aggressive_scan_metrics, "backoff_seconds": delay,
                     "target_interval_seconds": AGGRESSIVE_CHAMPION_SCAN_INTERVAL_SECONDS,
                     "paper_only": True}, sort_keys=True,
                ))
                self.conn.commit()
                log.warning("Aggressive Champion scan failed; backing off %.0fs (error=%s)",
                            delay, type(exc).__name__)
            remaining = max(0.0, delay - (asyncio.get_running_loop().time() - iteration_started))
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=remaining)

    async def _original_coverage_scan_loop(self) -> None:
        """Expand Original's coverage in small fresh-quote batches, paper only."""
        delay = ORIGINAL_COVERAGE_SCAN_INTERVAL_SECONDS
        failures = 0
        while not self._stop.is_set():
            started = asyncio.get_running_loop().time()
            try:
                for _ in range(ORIGINAL_COVERAGE_BATCHES_PER_SCAN):
                    if self._stop.is_set() or asyncio.get_running_loop().time() - started >= 24:
                        break
                    errors = await self._scan_competition_engine_once("original_champion")
                    if errors:
                        self._original_coverage_metrics["errors"] += errors
                        self._original_coverage_metrics["last_error"] = "quote_refresh_failure"
                        state.set_status(self.conn, "original_coverage_scan", json.dumps(
                            self._original_coverage_metrics, sort_keys=True))
                        self.conn.commit()
                    if not self._original_coverage_metrics.get("markets_selected"):
                        break
                failures = 0
                delay = ORIGINAL_COVERAGE_SCAN_INTERVAL_SECONDS
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                delay = min(300.0, ORIGINAL_COVERAGE_SCAN_INTERVAL_SECONDS * 2 ** min(failures, 4))
                metrics = self._original_coverage_metrics
                metrics["errors"] += 1
                if isinstance(exc, KalshiAPIError) and exc.status == 429:
                    metrics["rate_limit_errors"] += 1
                metrics["last_error"] = type(exc).__name__
                state.set_status(self.conn, "original_coverage_scan", json.dumps(
                    {**metrics, "backoff_seconds": delay, "paper_only": True}, sort_keys=True))
                self.conn.commit()
                log.warning("Original coverage scan backed off %.0fs (%s)", delay, type(exc).__name__)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=max(
                    0.0, delay - (asyncio.get_running_loop().time() - started)))

    def _mark_original_reviewed(self, states: list[MarketState]) -> None:
        now = time.monotonic()
        cutoff = now - ORIGINAL_SUPPLEMENTAL_COVERAGE_WINDOW_SECONDS
        self._original_recently_reviewed = {
            ticker: seen for ticker, seen in self._original_recently_reviewed.items()
            if seen >= cutoff
        }
        self._original_coverage_reviewed = {
            ticker: seen for ticker, seen in self._original_coverage_reviewed.items()
            if now - seen < ORIGINAL_COVERAGE_REPORT_WINDOW_SECONDS
        }
        self._original_two_sided_reviewed = {
            ticker: seen for ticker, seen in self._original_two_sided_reviewed.items()
            if now - seen < ORIGINAL_COVERAGE_REPORT_WINDOW_SECONDS
        }
        for market in states:
            if (_market_domain(market) == "financial"
                    and not market.meta.get("_paper_position_only")
                    and market_accepts_entries(market.meta, dt.datetime.now(dt.UTC))):
                if market.yes_bid is not None or market.yes_ask is not None:
                    self._original_recently_reviewed[market.ticker] = now
                    self._original_coverage_reviewed[market.ticker] = now
                    if market.yes_bid is not None and market.yes_ask is not None:
                        self._original_two_sided_reviewed[market.ticker] = now

    def _original_late_entry_skip_reason(self, market: MarketState, book: Book,
                                        clock: float, utc_now: dt.datetime) -> str | None:
        # A reserved direct 15-minute candle lane already fetches a new minute
        # snapshot every 60s; do not discard every second fresh observation
        # solely because the general coverage deduplication window is 120s.
        review_window = (60.0 if _original_market_priority(market.meta) == 0
                         and directional_crypto_series(market.meta, market.ticker) is not None
                         else ORIGINAL_SUPPLEMENTAL_COVERAGE_WINDOW_SECONDS)
        if clock - self._original_recently_reviewed.get(market.ticker, -1e9) < review_window:
            return "recently_reviewed"
        cached = self._copy_b_shared_quotes.get(market.ticker)
        if cached is None or cached[0] is not book:
            return "quote_missing_or_replaced"
        if clock - cached[1] > CHAMPION_COPY_B_SHARED_QUOTE_MAX_AGE_SECONDS:
            return "quote_stale"
        if not market_accepts_entries(market.meta, utc_now):
            return "market_no_longer_open"
        return None

    def _review_original_supplemental(self, states: list[MarketState],
                                      books: dict[str, Book], context: Context,
                                      active_model: dict | None) -> None:
        """Reuse fresh rotating financial quotes from Copy B, with no extra GETs.

        Only Original's ledger is evaluated. Skip repeated markets in the
        recent coverage window; the regular shared cycle remains unchanged.
        """
        now = time.monotonic()
        cutoff = now - ORIGINAL_SUPPLEMENTAL_COVERAGE_WINDOW_SECONDS
        self._original_recently_reviewed = {
            ticker: seen for ticker, seen in self._original_recently_reviewed.items()
            if seen >= cutoff
        }
        chosen = []
        selected = set()
        utc_now = dt.datetime.now(dt.UTC)
        for market in states:
            ticker = market.ticker
            if ticker in selected or ticker in self._original_recently_reviewed:
                continue
            if (_market_domain(market) != "financial"
                    or market.meta.get("_paper_position_only")
                    or not market_accepts_entries(market.meta, utc_now)):
                continue
            cached = self._copy_b_shared_quotes.get(ticker)
            book = books.get(ticker)
            if (cached is None or book is None or cached[0] is not book
                    or now - cached[1] > CHAMPION_COPY_B_SHARED_QUOTE_MAX_AGE_SECONDS
                    or (not book.asks and not book.bids)):
                continue
            chosen.append(copy.deepcopy(market))
            selected.add(ticker)
            if len(chosen) >= ORIGINAL_SUPPLEMENTAL_MARKET_LIMIT:
                break
        metrics = self._original_supplemental_metrics
        metrics["runs"] += 1
        metrics["last_markets_evaluated"] = len(chosen)
        metrics["last_new_entries"] = 0
        if chosen:
            try:
                report = self.competition.run(
                    chosen, {m.ticker: books[m.ticker] for m in chosen},
                    context, self.strategies, active_model,
                    engine_names=("original_champion",), include_audits=False,
                )
                activity = report.get("engines", {}).get("original_champion", {})
                metrics["additional_market_reviews"] += len(chosen)
                metrics["last_new_entries"] = activity.get("entries", 0)
                metrics["entries"] += metrics["last_new_entries"]
                self._mark_original_reviewed(chosen)
            except Exception:
                self.conn.rollback()
                metrics["errors"] += 1
                log.exception("Original supplemental scan failed")
        metrics["paper_only"] = True
        metrics["additional_api_requests"] = 0
        metrics["last_scan_at"] = now_iso()
        state.set_status(self.conn, "original_supplemental_scan", json.dumps(metrics, sort_keys=True))
        log.info("Original supplemental scan %s", json.dumps(metrics, sort_keys=True))

    async def _scan_champion_copy_b_once(self) -> int:
        return await self._scan_competition_engine_once("champion_copy_b")

    async def _scan_aggressive_champion_once(self) -> int:
        return await self._scan_competition_engine_once("aggressive_champion")

    async def _scan_competition_engine_once(self, engine_name: str) -> int:
        """Refresh a small rotating quote set and evaluate one isolated bot."""
        if engine_name not in self.active_competition_engines:
            return 0
        original = engine_name == "original_champion"
        aggressive = engine_name == "aggressive_champion"
        if original:
            metrics = self._original_coverage_metrics
            target_interval = ORIGINAL_COVERAGE_SCAN_INTERVAL_SECONDS
            market_limit = ORIGINAL_COVERAGE_BATCH_SIZE
            rotation_offset = 0
            status_key = "original_coverage_scan"
            label = "Original coverage"
            metrics["markets_selected"] = 0
            self._mark_original_reviewed([])
            metrics["unique_two_sided_markets_last_5m"] = len(self._original_two_sided_reviewed)
            metrics["coverage_target_last_5m"] = 200
        else:
            metrics = self._aggressive_scan_metrics if aggressive else self._copy_b_scan_metrics
            target_interval = (AGGRESSIVE_CHAMPION_SCAN_INTERVAL_SECONDS if aggressive
                               else CHAMPION_COPY_B_SCAN_INTERVAL_SECONDS)
            market_limit = (AGGRESSIVE_CHAMPION_SCAN_MARKET_LIMIT if aggressive
                            else CHAMPION_COPY_B_SCAN_MARKET_LIMIT)
            rotation_offset = (self._aggressive_scan_rotation_offset if aggressive
                               else self._copy_b_rotation_offset)
            status_key = "aggressive_champion_fast_scan" if aggressive else "champion_copy_b_fast_scan"
            label = "Aggressive Champion" if aggressive else "Champion Copy B"
        # Both fast scanners share this quote cache, so an HTTP snapshot newer
        # than the 15-second age bound is reused instead of refetched.
        cache = self.discovery.market_cache
        if not isinstance(cache, Mapping) or not cache:
            metrics.update({
                "runs": metrics["runs"] + 1,
                "empty_catalog_scans": metrics["empty_catalog_scans"] + 1,
                "financial_markets_available": 0, "markets_evaluated": 0,
                "last_scan_at": now_iso(), "last_error": None,
                "target_interval_seconds": target_interval,
                "paper_only": True,
            })
            state.set_status(self.conn, status_key, json.dumps(
                metrics, sort_keys=True,
            ))
            self.conn.commit()
            log.info("%s fast scan %s", label, json.dumps(
                metrics, sort_keys=True, separators=(",", ":"),
            ))
            return 0
        started = asyncio.get_running_loop().time()
        cpu_started = time.process_time()
        rss_before = _process_rss_megabytes()
        prior_scan_started = (self._aggressive_scan_last_started if aggressive
                              else self._copy_b_last_scan_started)
        if original:
            prior_scan_started = self._original_coverage_last_started
            self._original_coverage_last_started = started
        elif aggressive:
            self._aggressive_scan_last_started = started
        else:
            self._copy_b_last_scan_started = started
        now = dt.datetime.now(dt.UTC)
        model_raw = state.get_status(self.conn, "adaptive_market_model", "{}") or "{}"
        try:
            active_model = json.loads(model_raw)
        except (TypeError, ValueError):
            active_model = {}
        if original:
            active_model = _original_fast_scan_model(self.conn, active_model)
        open_tickers = {str(row[0]) for row in self.conn.execute(
            "SELECT DISTINCT ticker FROM bot_competition_trades "
            "WHERE engine=? AND status='open'", (engine_name,),
        )}
        eligible = []
        malformed_rows = 0
        for ticker, cached in self.discovery.market_cache.items():
            if not isinstance(cached, Mapping):
                malformed_rows += 1
                continue
            market = dict(cached)
            state_view = MarketState(
                ticker=str(ticker), ts=now, yes_bid=None, yes_ask=None, last=None, meta=market,
            )
            if _market_domain(state_view) == "financial" and market_accepts_entries(market, now):
                eligible.append(market)
        eligible.sort(key=lambda m: (
            _original_market_priority(m),
            not bool(m.get("_paper_newly_opened")),
            _copy_b_market_number(
                self.discovery._analysis_times.get(str(m.get("ticker") or ""), 0.0)
            ),
            -_copy_b_market_number(m.get("volume_fp") or m.get("volume")),
            str(m.get("ticker") or ""),
        ))
        by_ticker = {str(m.get("ticker")): m for m in eligible if m.get("ticker")}
        for ticker in open_tickers - set(by_ticker):
            row = self.conn.execute("SELECT raw FROM markets WHERE ticker=?", (ticker,)).fetchone()
            try:
                market = decode_market_payload(row[0]) if row and row[0] else {"ticker": ticker}
            except (TypeError, ValueError):
                market = {"ticker": ticker}
            market["_paper_position_only"] = True
            state_view = MarketState(
                ticker=ticker, ts=now, yes_bid=None, yes_ask=None, last=None, meta=market,
            )
            if _market_domain(state_view) == "financial":
                by_ticker[ticker] = market
        # Keep Copy B's held markets visible while its independent cursor rotates
        # through the financial catalog without moving the benchmark cursor.
        required = [by_ticker.pop(ticker) for ticker in sorted(open_tickers) if ticker in by_ticker]
        remaining = list(by_ticker.values())
        candle_lane = []
        if original:
            # Rotate by Original's own attempts, not Copy B's or shared scan ages.
            # Retry empty books later rather than letting them starve other markets.
            clock = time.monotonic()
            self._original_coverage_attempted = {
                t: at for t, at in self._original_coverage_attempted.items()
                if clock - at < ORIGINAL_COVERAGE_REPORT_WINDOW_SECONDS
            }
            self._original_candle_sampled = {
                t: at for t, at in self._original_candle_sampled.items()
                if clock - at < ORIGINAL_COVERAGE_REPORT_WINDOW_SECONDS
            }
            if not self.storage_monitor.collection_throttled:
                candle_lane = _original_candle_lane(
                    remaining, self._original_coverage_attempted,
                    self._original_candle_sampled, clock, market_limit,
                )
            remaining = [m for m in remaining
                         if clock - self._original_recently_reviewed.get(str(m.get("ticker")), -1e9)
                         >= ORIGINAL_SUPPLEMENTAL_COVERAGE_WINDOW_SECONDS
                         and clock - self._original_coverage_attempted.get(
                             str(m.get("ticker")), -1e9
                         ) >= ORIGINAL_COVERAGE_FAILED_ATTEMPT_RETRY_SECONDS]
            remaining.sort(key=lambda m: (
                clock - self._original_coverage_reviewed.get(str(m.get("ticker")), -1e9)
                < ORIGINAL_COVERAGE_REPORT_WINDOW_SECONDS,
                self._original_coverage_attempted.get(str(m.get("ticker")), 0.0) > 0.0,
                _original_market_priority(m),
                not bool(m.get("_paper_newly_opened")),
                self._original_coverage_attempted.get(str(m.get("ticker")), 0.0),
            ))
            # The independent position monitor already covers holdings; this
            # additional lane is exclusively for fresh entry-market coverage.
            required = []
        elif remaining:
            offset = rotation_offset % len(remaining)
            remaining = remaining[offset:] + remaining[:offset]
            rotation_offset = (offset + market_limit) % len(remaining)
            if aggressive:
                self._aggressive_scan_rotation_offset = rotation_offset
            else:
                self._copy_b_rotation_offset = rotation_offset
        candidate_slots = max(0, market_limit - len(required))
        lane_tickers = {str(m.get('ticker')) for m in candle_lane}
        remaining = [m for m in remaining if str(m.get('ticker')) not in lane_tickers]
        remaining_slots = max(0, candidate_slots-len(candle_lane))
        candidates = (_original_diverse_candidates(remaining, remaining_slots) if original
                      else remaining[:remaining_slots])
        markets = required + candle_lane + candidates
        if original:
            metrics["markets_selected"] = len(markets)
            metrics["last_scan_candle_lane_selected"] = len(candle_lane)
            metrics["last_scan_candles_recorded"] = 0
            metrics["last_selected_tickers"] = [str(m.get("ticker") or "") for m in markets]
            metrics["last_selected_priority_groups"] = [
                _original_market_priority(m) for m in markets
            ]
            for market in markets:
                self._original_coverage_attempted[str(market.get("ticker"))] = time.monotonic()
        if not markets:
            metrics.update({
                "runs": metrics["runs"] + 1,
                "malformed_market_rows": metrics["malformed_market_rows"] + malformed_rows,
                "financial_markets_available": len(eligible), "markets_evaluated": 0,
                "last_scan_at": now_iso(), "last_error": None,
                "target_interval_seconds": target_interval,
                "paper_only": True,
            })
            state.set_status(self.conn, status_key, json.dumps(
                metrics, sort_keys=True,
            ))
            self.conn.commit()
            log.info("%s fast scan %s", label, json.dumps(
                metrics, sort_keys=True, separators=(",", ":"),
            ))
            return 0

        books: dict[str, Book] = {}
        states: list[MarketState] = []
        fresh_quotes = 0
        shared_reused = 0
        quote_errors = 0
        empty_books = 0
        incomplete_books = 0
        fresh_entry_quote_books = 0
        fresh_two_sided_quote_books = 0
        fresh_one_sided_quote_books = 0
        late_entry_gate_skips = 0
        late_entry_reasons = Counter()
        quote_error_types = Counter()
        # Multiple contracts on the same underlying share identical external
        # candle/spot snapshots during this scan. Read/analyze each asset once.
        underlying_candle_cache: dict[str, list[dict]] = {}
        underlying_report_cache: dict[str, dict] = {}
        spot_cache: dict[str, float | None] = {}
        asset_cache_hits = 0
        # The API client's shared pacing/backoff still controls request rate.
        # Overlap at most four of the same ten selected requests; serialized
        # waits previously aged the first quotes beyond the 15-second guard.
        async def read_quote(ticker: str):
            try:
                book, reused = await self._shared_entry_quote(
                    ticker, ORDERBOOK_REQUEST_TIMEOUT_SECONDS,
                )
                stamp = dt.datetime.now(dt.UTC)
                cached = self._copy_b_shared_quotes.get(ticker)
                if cached is not None and cached[0] is book:
                    stamp -= dt.timedelta(seconds=max(0.0, time.monotonic() - cached[1]))
                return book, reused, stamp
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                return exc

        if original:
            semaphore = asyncio.Semaphore(ORIGINAL_COVERAGE_QUOTE_CONCURRENCY)
            async def bounded_read(ticker):
                async with semaphore:
                    return await read_quote(ticker)
            selected_tickers = [str(m.get("ticker") or "") for m in markets if m.get("ticker")]
            quote_results = dict(zip(selected_tickers, await asyncio.gather(*(
                bounded_read(ticker) for ticker in selected_tickers
            ))))
            # Cache shared asset inputs from the earliest observation so no
            # later quote's context can leak backward into an earlier one.
            def observation_order(market):
                result = quote_results.get(str(market.get("ticker") or ""))
                return result[2] if isinstance(result, tuple) else dt.datetime.max.replace(tzinfo=dt.UTC)
            markets = sorted(markets, key=observation_order)
        else:
            quote_results = {}
        for market in markets:
            ticker = str(market.get("ticker") or "")
            if not ticker:
                continue
            result = quote_results[ticker] if original else await read_quote(ticker)
            if isinstance(result, Exception):
                if isinstance(result, KalshiAPIError) and result.status == 429:
                    raise result
                quote_errors += 1
                quote_error_types[type(result).__name__] += 1
                log.debug("fast-scanner quote unavailable for %s (%s)", ticker, type(result).__name__)
                continue
            book, reused, quote_observed_at = result
            observed_at = quote_observed_at if original else now
            shared_reused += int(reused)
            fresh_quotes += int(not reused)
            if book.best_bid is None or book.best_ask is None:
                incomplete_books += 1
            quote_skip_reason = _original_quote_skip_reason(book)
            if quote_skip_reason == "empty_orderbook":
                empty_books += 1
                continue
            if quote_skip_reason is not None:
                continue
            fresh_entry_quote_books += 1
            if book.best_bid is not None and book.best_ask is not None:
                fresh_two_sided_quote_books += 1
            else:
                fresh_one_sided_quote_books += 1

            market = copy.deepcopy(market)
            if original and _record_original_fast_candle(
                    self.conn, market, book, int(observed_at.timestamp()), reused=reused,
                    throttled=self.storage_monitor.collection_throttled):
                self._original_candle_sampled[ticker] = time.monotonic()
                metrics["last_scan_candles_recorded"] += 1
            recent_candles = state.recent_live_candles(
                self.conn, int(observed_at.timestamp()) - 4 * 3600, ticker=ticker,
            ).get(ticker, [])
            if original:
                recent_candles = [
                    row for row in recent_candles
                    if int(row.get("end_ts") or 0) + 60 * int(row.get("period_minutes") or 1)
                    <= observed_at.timestamp()
                ]
            asset = _crypto_asset_for_market(market)
            if asset:
                if asset in underlying_candle_cache:
                    asset_cache_hits += 1
                else:
                    underlying_candle_cache[asset] = _historical_crypto_candles(
                        self.conn, asset, int(observed_at.timestamp()), hours=24,
                    )
                    underlying_report_cache[asset] = analyze_candles(
                        underlying_candle_cache[asset], observed_at=observed_at.timestamp(),
                    )
                    spot_cache[asset] = _fresh_crypto_spot_for_asset(
                        self.conn, asset, int(observed_at.timestamp()),
                    )
            spot = spot_cache.get(asset or "")
            underlying_candles = underlying_candle_cache.get(asset or "", [])
            underlying_report = underlying_report_cache.get(asset or "")
            volume = _copy_b_market_number(
                market.get("volume_24h_fp") or market.get("volume_fp") or market.get("volume")
            )
            features = extract_market_features(
                book, recent_candles, observed_at=observed_at.timestamp(), spot=spot,
                market_volume=volume, threshold=_contract_threshold(market),
                remaining_minutes=_market_remaining_minutes(market, observed_at.timestamp()),
                underlying_candles=underlying_candles,
                underlying_candle_report=underlying_report,
                category=str(market.get("_paper_category") or market.get("category") or "unknown"),
            )
            features["underlying_asset"] = asset
            features["active_model_yes_probability"] = predict_yes(active_model, features)
            market["_paper_intelligence"] = features
            if (original and not reused and not self.storage_monitor.collection_throttled
                    and _original_market_priority(market) == 0
                    and directional_crypto_series(market, ticker) is not None
                    and market_supports_learning_observation(market)
                    and market_accepts_entries(market, observed_at)):
                record_feature_sample(self.conn, ticker, features, observed_at.isoformat(),
                                      event_ticker=market.get("event_ticker"))
            states.append(MarketState(
                ticker=ticker, ts=observed_at, yes_bid=book.best_bid, yes_ask=book.best_ask,
                last=_f(market.get("last_price_dollars")),
                volume=_copy_b_market_number(market.get("volume_fp") or market.get("volume")),
                open_interest=_copy_b_market_number(
                    market.get("open_interest_fp") or market.get("open_interest")
                ),
                meta=market,
            ))
            books[ticker] = book

        if not states:
            metrics["fresh_quotes"] += fresh_quotes
            metrics["shared_quotes_reused"] += shared_reused
            metrics["runs"] += 1
            metrics["malformed_market_rows"] += malformed_rows
            if original:
                metrics.update({
                    "last_scan_selected_count": len(markets),
                    "last_scan_quote_errors": quote_errors,
                    "last_scan_empty_books": empty_books,
                    "last_scan_incomplete_books": incomplete_books,
                    "last_scan_fresh_two_sided_quotes": 0,
                    "last_scan_fresh_entry_quotes": 0,
                    "last_scan_one_sided_books": 0,
                    "last_scan_late_entry_gate_skips": 0,
                    "last_scan_late_entry_gate_reasons": {},
                    "last_scan_quote_error_types": dict(quote_error_types),
                })
            metrics.update({
                "financial_markets_available": len(eligible), "markets_evaluated": 0,
                "last_scan_at": now_iso(), "last_error": None,
                "target_interval_seconds": target_interval,
                "paper_only": True,
            })
            state.set_status(self.conn, status_key, json.dumps(
                metrics, sort_keys=True,
            ))
            self.conn.commit()
            log.info("%s fast scan %s", label, json.dumps(
                metrics, sort_keys=True, separators=(",", ":"),
            ))
            return quote_errors
        scan_context = load_context(self.conn)
        if original:
            # Recheck AFTER loading context, not before a potentially expensive
            # database read. A stale quote is never made eligible by overlap.
            clock = time.monotonic()
            utc_now = dt.datetime.now(dt.UTC)
            chosen = []
            for market in states:
                reason = self._original_late_entry_skip_reason(
                    market, books[market.ticker], clock, utc_now,
                )
                if reason is None:
                    chosen.append(market)
                else:
                    late_entry_reasons[reason] += 1
            late_entry_gate_skips = len(states) - len(chosen)
            states = chosen
            books = {m.ticker: books[m.ticker] for m in states}
        # Use the same fee, liquidity, probability, candlestick, loss-streak and
        # exposure checks as Copy B's regular competition pass.
        report = self.competition.run(
            states, books, scan_context, self.strategies, active_model,
            engine_names=(engine_name,), include_audits=False,
        ) if states else {}
        if original:
            self._mark_original_reviewed(states)
            metrics["unique_two_sided_markets_last_5m"] = len(self._original_two_sided_reviewed)
            metrics["coverage_target_last_5m"] = 200
        elapsed = asyncio.get_running_loop().time() - started
        cpu_seconds = time.process_time() - cpu_started
        rss_after = _process_rss_megabytes()
        if original:
            metrics.update({
                "last_scan_selected_count": len(markets),
                "last_scan_quote_errors": quote_errors,
                "last_scan_empty_books": empty_books,
                "last_scan_incomplete_books": incomplete_books,
                "last_scan_fresh_two_sided_quotes": fresh_two_sided_quote_books,
                "last_scan_fresh_entry_quotes": fresh_entry_quote_books,
                "last_scan_one_sided_books": fresh_one_sided_quote_books,
                "last_scan_late_entry_gate_skips": late_entry_gate_skips,
                "last_scan_late_entry_gate_reasons": dict(late_entry_reasons),
                "last_scan_quote_error_types": dict(quote_error_types),
            })
        metrics.update({
            "runs": metrics["runs"] + 1,
            "fresh_quotes": metrics["fresh_quotes"] + fresh_quotes,
            "shared_quotes_reused": metrics["shared_quotes_reused"] + shared_reused,
            "last_scan_at": now_iso(), "last_error": None,
            "scan_duration_seconds": round(elapsed, 3),
            "scan_start_gap_seconds": round(started - prior_scan_started, 3)
            if prior_scan_started is not None else None,
            "last_cpu_seconds": round(cpu_seconds, 3),
            "cpu_percent_during_scan": round(100.0 * cpu_seconds / max(elapsed, 0.001), 2),
            "rss_before_megabytes": rss_before,
            "rss_after_megabytes": rss_after,
            "rss_delta_megabytes": round(rss_after - rss_before, 2)
            if rss_after is not None and rss_before is not None else None,
            "financial_markets_available": len(eligible),
            "underlying_assets_refreshed": len(underlying_candle_cache),
            "underlying_asset_cache_hits": asset_cache_hits,
            "malformed_market_rows": metrics["malformed_market_rows"] + malformed_rows,
            "markets_evaluated": len(states),
            "new_entries": report.get("engines", {}).get(engine_name, {}).get("entries", 0),
            "signals": report.get("engines", {}).get(engine_name, {}).get("signals", 0),
            "rejected": report.get("engines", {}).get(engine_name, {}).get("rejected", 0),
            "target_interval_seconds": target_interval,
            "paper_only": True,
        })
        state.set_status(self.conn, status_key, json.dumps(
            metrics, sort_keys=True,
        ))
        self.conn.commit()
        log.info("%s fast scan %s", label, json.dumps(
            metrics, sort_keys=True, separators=(",", ":"),
        ))
        if engine_name == "champion_copy_b":
            try:
                self._review_original_supplemental(states, books, scan_context, active_model)
            except Exception:
                self.conn.rollback()
                log.exception("Original supplemental scan bookkeeping failed")
        return quote_errors

    async def _shared_entry_quote(self, ticker: str, timeout: float, *,
                                  use_cache: bool = True) -> tuple[Book, bool]:
        """Reuse one current public snapshot per ticker across entry scanners.

        The position monitor retains its independent, fresh exit quote path.
        A timed-out waiter cannot cancel a request another scanner is awaiting.
        """
        cached = self._copy_b_shared_quotes.get(ticker)
        if (use_cache and cached is not None and not cached[0].empty
                and time.monotonic() - cached[1] <= CHAMPION_COPY_B_SHARED_QUOTE_MAX_AGE_SECONDS):
            return cached[0], True
        task = self._entry_quote_inflight.get(ticker)
        reused = task is not None
        if task is None:
            async def read():
                raw = await asyncio.wait_for(
                    self.client.get_orderbook(ticker), timeout=ORDERBOOK_REQUEST_TIMEOUT_SECONDS,
                )
                book = parse_orderbook(raw)
                if not book.empty:
                    self._copy_b_shared_quotes[ticker] = (book, time.monotonic())
                return book

            task = asyncio.create_task(read())
            self._entry_quote_inflight[ticker] = task

            def finished(done):
                if self._entry_quote_inflight.get(ticker) is done:
                    self._entry_quote_inflight.pop(ticker, None)
                # A caller may have timed out before the bounded shared read.
                if not done.cancelled():
                    done.exception()

            task.add_done_callback(finished)
        return await asyncio.wait_for(asyncio.shield(task), timeout=timeout), reused

    async def _cycle_orderbooks(self, markets: list[dict], budget_seconds: float,
                                required_tickers: set[str] | None = None):
        """Overlap a few paced public reads within the cycle's quote budget."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + budget_seconds

        async def fetch(ticker: str, timeout: float):
            try:
                book, _ = await self._shared_entry_quote(
                    ticker, timeout, use_cache=ticker not in (required_tickers or set()),
                )
                return book
            except Exception as exc:
                return exc

        for start in range(0, len(markets), 4):
            remaining = deadline - loop.time()
            if remaining <= 0:
                for market in markets[start:]:
                    yield market, None
                return
            batch = markets[start:start + 4]
            books = await asyncio.gather(*(
                fetch(market["ticker"], min(ORDERBOOK_REQUEST_TIMEOUT_SECONDS, remaining))
                for market in batch
            ))
            for market, book in zip(batch, books):
                yield market, book

    async def _cycle_impl(self) -> None:
        cycle_started = asyncio.get_running_loop().time()
        self.risk.begin_cycle()
        now = dt.datetime.now(dt.UTC)
        book_budget_seconds = 30.0

        state.set_status(
            self.conn, "last_heartbeat", now_iso()
        )
        state.set_status(
            self.conn, "engine_running", "true"
        )
        state.set_status(
            self.conn, "mode", "paper"
        )

        # Rebuild runtime cash from the durable ledger on each trade cycle.
        # The settlement worker runs independently and only exposes committed
        # payouts here; no in-memory or uncommitted payout is trusted.
        runtime_cash_before_recovery = float(self.executor.cash)
        recovered_cash = state.recover_paper_cash(self.conn, self.settings.starting_balance)
        if abs(runtime_cash_before_recovery - recovered_cash) >= 0.005:
            recovery_reason = "runtime cash refreshed from committed ledger flows; reconciliation gate remains authoritative"
            recovery_event = {
                "at": now_iso(),
                "runtime_cash_before": runtime_cash_before_recovery,
                "ledger_cash_after": recovered_cash,
                "difference": recovered_cash - runtime_cash_before_recovery,
                "reason": recovery_reason,
                "source": "committed paper cash ledger; no correction ledger row is written",
            }
            state.set_status(self.conn, "paper_cash_recovery_event", json.dumps(recovery_event, sort_keys=True))
            recovery_count = int(state.get_status(self.conn, "paper_cash_recovery_count", "0") or 0) + 1
            state.set_status(self.conn, "paper_cash_recovery_count", str(recovery_count))
            log.warning(
                "PAPER CASH RECONCILIATION event=%d before=%.2f after=%.2f delta=%+.2f "
                "reason=%s",
                recovery_count, runtime_cash_before_recovery, recovered_cash,
                recovered_cash - runtime_cash_before_recovery, recovery_reason,
            )
        self.executor.cash = recovered_cash
        _refresh_accounting_gate(self.conn, self.executor.cash)

        # Trade from the latest persisted/cache snapshot. Discovery runs in its
        # own task, so a full catalog scan can never gate this paper cycle.
        positions = state.get_positions(self.conn, "paper")
        resting = state.load_resting_orders(self.conn)
        competition_tickers = self.competition.open_tickers()
        required_tickers = (set(positions) | competition_tickers
                            | {str(row.get("ticker")) for row in resting if row.get("ticker")})
        markets = self.discovery.cycle_batch(required_tickers, limit=60)
        markets = list({m["ticker"]: m for m in markets if m.get("ticker")}.values())
        market_counts = Counter(
            m.get("_paper_market_type", "other") for m in markets
        )
        selected_market_coverage = Counter(
            f"{m.get('_paper_category') or m.get('category') or 'Other'}|"
            f"{m.get('_paper_duration_bucket') or 'unknown'}"
            for m in markets
        )
        state.set_status(
            self.conn, "market_counts", json.dumps(dict(market_counts), sort_keys=True)
        )
        crypto_markets = [m for m in markets if any(
            word in " ".join(str(m.get(k) or "") for k in ("ticker", "title", "subtitle", "yes_sub_title")).lower()
            for word in ("btc", "bitcoin", "eth", "ethereum")
        )]
        crypto_15m = [m for m in crypto_markets if m.get("_paper_market_type") == "15_minute"]
        log.info(
            "paper scan batch: analyzed=%d types=%s crypto_analyzed=%d crypto_15m_analyzed=%d btc_eth_tickers=%s",
            len(markets), dict(market_counts), len(crypto_markets), len(crypto_15m),
            [m.get("ticker") for m in crypto_markets[:20]],
        )
        discovery_report = dict(self.discovery.report)
        if discovery_report:
            state.set_status(self.conn, "market_discovery_report",
                             json.dumps(discovery_report, sort_keys=True))
            log.info(
                "MARKET DISCOVERY unique_discovered_last_iteration=%d rows_seen_last_iteration=%d "
                "filtered_last_iteration=%d eligible_unique_last_iteration=%d eligible_cached=%d analyzed_batch=%d categories_cached=%s "
                "types_cached=%s duration_cached=%s coverage_last_iteration=%s scan_age_coverage=%s "
                "reasons=%s upcoming=%d newly_opened=%d",
                discovery_report.get("total_discovered_last_iteration", 0),
                discovery_report.get("rows_seen_last_iteration", 0),
                discovery_report.get("filtered_last_iteration", 0),
                discovery_report.get("eligible_last_iteration", 0),
                discovery_report.get("eligible_cached_markets", 0), len(markets),
                discovery_report.get("category_counts", {}),
                discovery_report.get("market_type_counts", {}),
                discovery_report.get("duration_counts", {}),
                discovery_report.get("market_coverage_last_iteration", {}),
                discovery_report.get("market_scan_coverage", {}),
                discovery_report.get("last_scan_counts", {}),
                discovery_report.get("upcoming_last_iteration", 0),
                discovery_report.get("newly_opened_markets", 0),
            )
            state.set_status(
                self.conn, "upcoming_market_count",
                str(discovery_report.get("upcoming_markets", 0)),
            )
            state.set_status(
                self.conn, "newly_opened_market_count",
                str(discovery_report.get("newly_opened_markets", 0)),
            )

        # Read-only public exchange/cross-market data; no credentials or orders.
        external_status = await _refresh_public_sources_best_effort(self.conn)
        if external_status.get("updated"):
            log.info("external public data refresh: sources=%s history_bootstrap=%s",
                     external_status.get("sources"), external_status.get("history_bootstrap", {}))

        # Keep resolving already-open listed combo positions, but stop refreshing
        # combo listings now that new sports combinations are disabled.
        try:
            combo_settlements = await asyncio.wait_for(
                settle_simulated_combos(self.conn, self.client), timeout=5.0,
            )
            if combo_settlements["resolved_legs"]:
                log.info("paper sports combos resolved: %s", combo_settlements)
        except Exception:
            log.exception("paper combo outcome observation failed")

        log.info("sportsbook requests disabled; existing sports positions remain eligible for settlement")

        # Build market states from public orderbooks.
        books: dict[str, Book] = {}
        states: list[MarketState] = []
        marks: dict[str, float] = {}
        feature_quality_counts = Counter()
        candlestick_coverage = Counter()
        candlestick_pattern_counts = Counter()
        underlying_candle_cache: dict[str, list[dict]] = {}
        underlying_report_cache: dict[str, dict] = {}
        # Keep the underlying feed audit independent from the current Kalshi
        # market batch, which may contain no crypto contracts at all.
        underlying_asset_reports = {}
        for supported_asset in ("BTC", "ETH", "SOL", "ZEC"):
            rows = _historical_crypto_candles(
                self.conn, supported_asset, int(now.timestamp()), hours=24,
            )
            report = analyze_candles(rows, observed_at=now.timestamp())
            underlying_candle_cache[supported_asset] = rows
            underlying_report_cache[supported_asset] = report
            by_timeframe = report.get("by_timeframe") or {}
            underlying_asset_reports[supported_asset] = {
                "minute_bars": len(rows),
                "consensus_minute_bars": sum(bool(row.get("consensus")) for row in rows),
                "last_candle_age_seconds": (max(0.0, now.timestamp() - float(rows[-1]["end_ts"]) - 60)
                                             if rows else None),
                "timeframes": {
                    str(frame): int((by_timeframe.get(str(frame)) or {}).get("bar_count") or 0)
                    for frame in (1, 5, 15, 60, 240)
                },
            }
        active_model_raw = state.get_status(self.conn, "adaptive_market_model", "{}") or "{}"
        try:
            active_model = json.loads(active_model_raw)
        except (TypeError, ValueError):
            active_model = {}
        try:
            training_report = json.loads(
                state.get_status(self.conn, "adaptive_market_model_training", "{}") or "{}"
            )
        except (TypeError, ValueError):
            training_report = {}
        if not model_is_live_eligible(active_model, training_report):
            active_model["live_eligible"] = False
            active_model["live_eligibility_reason"] = (
                "fresh_chronological_holdout_failed_market_benchmark"
            )
            active_model["live_eligibility_checked_at"] = now_iso()
            state.set_status(
                self.conn, "adaptive_market_model",
                json.dumps(active_model, sort_keys=True),
            )
            log.warning(
                "adaptive market model retained for records but disabled for live "
                "probabilities using persisted chronological validation: active_brier=%s market_brier=%s",
                ((training_report.get("candidate") or {}).get(
                    "active_model_fresh_validation_brier")
                 if isinstance(training_report.get("candidate"), dict) else None),
                (training_report.get("active_model_fresh_market_brier")
                 if isinstance(training_report, dict) else None),
            )

        book_failures = Counter()
        market_book_unavailable = Counter()
        analyzed_market_coverage = Counter()
        skipped_books_budget = 0
        quote_attempts = Counter()
        quote_successes = Counter()
        book_failure_samples: list[str] = []
        async for market, book in self._cycle_orderbooks(markets, book_budget_seconds, required_tickers):
            ticker = market["ticker"]
            if book is None:
                skipped_books_budget += 1
                continue
            quote_lane = "required" if ticker in required_tickers else "new_candidate"
            quote_attempts[quote_lane] += 1
            if isinstance(book, Exception):
                error_name = type(book).__name__
                book_failures[error_name] += 1
                market_book_unavailable[
                    f"{market.get('_paper_category') or market.get('category') or 'Other'}|"
                    f"{market.get('_paper_duration_bucket') or 'unknown'}|{error_name}"
                ] += 1
                if len(book_failure_samples) < 5:
                    book_failure_samples.append(f"{ticker}:{error_name}")
                continue

            if book.empty:
                market_book_unavailable[
                    f"{market.get('_paper_category') or market.get('category') or 'Other'}|"
                    f"{market.get('_paper_duration_bucket') or 'unknown'}|empty_orderbook"
                ] += 1
                continue

            books[ticker] = book
            quote_successes[quote_lane] += 1

            position = positions.get(ticker)
            if position:
                # A long YES is liquidated at the YES bid; a long NO is
                # liquidated at the NO bid, represented by 1 - YES ask.
                liquidation_mark = book.best_bid if position["contracts"] > 0 else book.best_ask
                if liquidation_mark is not None:
                    marks[ticker] = liquidation_mark
            elif book.best_bid is not None:
                marks[ticker] = book.best_bid

            if not self.storage_monitor.collection_throttled:
                state.record_live_candle(
                    self.conn, market, int(now.timestamp()),
                    book.best_bid, book.best_ask,
                )
            recent_candles = state.recent_live_candles(
                self.conn, int(now.timestamp()) - 4 * 3600, ticker=ticker,
            ).get(ticker, [])
            asset, spot = _fresh_crypto_spot(self.conn, market, int(now.timestamp()))
            if asset and asset not in underlying_candle_cache:
                underlying_candle_cache[asset] = _historical_crypto_candles(
                    self.conn, asset, int(now.timestamp()), hours=24,
                )
                underlying_report_cache[asset] = analyze_candles(
                    underlying_candle_cache[asset], observed_at=now.timestamp(),
                )
            underlying_candles = underlying_candle_cache.get(asset or "", [])
            underlying_candle_report = underlying_report_cache.get(asset or "")
            threshold = _contract_threshold(market)
            try:
                volume = float(market.get("volume_24h_fp") or market.get("volume_fp") or market.get("volume") or 0.0)
            except (TypeError, ValueError):
                volume = 0.0
            features = extract_market_features(
                book, recent_candles, observed_at=now.timestamp(), spot=spot,
                market_volume=volume, threshold=threshold,
                remaining_minutes=_market_remaining_minutes(market, now.timestamp()),
                underlying_candles=underlying_candles,
                underlying_candle_report=underlying_candle_report,
                category=str(market.get("_paper_category") or market.get("category") or "unknown"),
            )
            if spot is not None and threshold is not None:
                features["contract_threshold"] = threshold
                features["spot_threshold_distance_pct"] = (spot - threshold) / threshold
            features["underlying_asset"] = asset
            features["active_model_yes_probability"] = predict_yes(active_model, features)
            self.discovery.mark_analyzed(ticker, now.timestamp())
            analyzed_market_coverage[
                f"{market.get('_paper_category') or market.get('category') or 'Other'}|"
                f"{market.get('_paper_duration_bucket') or 'unknown'}"
            ] += 1
            market["_paper_intelligence"] = features
            feature_quality_counts[features["quality"]] += 1
            candle_context = features.get("candlestick_context") or {}
            candle_market = candle_context.get("market") or {}
            candle_underlying = candle_context.get("underlying") or {}
            candlestick_coverage["market_series"] += int(bool(candle_market.get("available")))
            candlestick_coverage["underlying_series"] += int(bool(candle_underlying.get("available")))
            for frame in candle_market.get("timeframes_minutes") or []:
                candlestick_coverage[f"market_{frame}m"] += 1
            for frame in candle_underlying.get("timeframes_minutes") or []:
                candlestick_coverage[f"underlying_{frame}m"] += 1
            for pattern in candle_market.get("patterns") or []:
                candlestick_pattern_counts[pattern] += 1
            if asset:
                candle_rows = underlying_candle_cache.get(asset, [])
                if candle_rows:
                    candlestick_coverage[f"underlying_asset:{asset}"] = len(candle_rows)
                    candlestick_coverage[f"underlying_consensus_bars:{asset}"] = sum(
                        bool(row.get("consensus")) for row in candle_rows
                    )
                for frame in candle_underlying.get("timeframes_minutes") or []:
                    bars = (candle_underlying.get("by_timeframe") or {}).get(str(frame), {})
                    candlestick_coverage[f"underlying_{asset}_{frame}m"] = int(bars.get("bar_count") or 0)
            if market_supports_learning_observation(market):
                record_feature_sample(self.conn, ticker, features, now.isoformat(),
                                      event_ticker=market.get("event_ticker"))
            resolved_result = str(market.get("result") or "").lower()
            if resolved_result in ("yes", "no", "void"):
                resolve_feature_sample(self.conn, ticker, resolved_result)

            if market.get("_paper_position_only") and ticker not in competition_tickers:
                continue
            states.append(
                MarketState(
                    ticker=ticker,
                    ts=now,
                    yes_bid=book.best_bid,
                    yes_ask=book.best_ask,
                    last=_f(
                        market.get("last_price_dollars")
                    ),
                    volume=float(
                        market.get("volume_fp")
                        or market.get("volume")
                        or 0
                    ),
                    open_interest=float(
                        market.get("open_interest_fp")
                        or market.get("open_interest")
                        or 0
                    ),
                    meta=market,
                )
            )

            observe_shadow_quotes(
                self.conn, ticker, book.best_bid, book.best_ask,
            )

        # Keep the local rolling candle window small while retaining enough
        # history for a 15-minute cross-market signal and crash recovery.
        self.conn.execute(
            "DELETE FROM bot_live_candles WHERE end_ts < ?",
            (int(now.timestamp()) - 4 * 3600,),
        )
        quote_cutoff = time.monotonic() - 60.0
        self._copy_b_shared_quotes = {
            ticker: item for ticker, item in self._copy_b_shared_quotes.items()
            if item[1] >= quote_cutoff
        }
        if len(self._copy_b_shared_quotes) > 120:
            self._copy_b_shared_quotes = dict(sorted(
                self._copy_b_shared_quotes.items(), key=lambda row: row[1][1], reverse=True,
            )[:120])
        self.conn.commit()

        # Check existing simulated resting orders.
        self.risk.refresh_expired_daily_halt()
        killed = self.risk.kill_switch_on()

        accounting_blocked = (state.get_status(self.conn, "paper_accounting_halt", "off") or "off").lower() in ("on", "true", "1")
        if not killed and not accounting_blocked:
            for fill in self.executor.check_resting(
                books, active_tickers={m["ticker"] for m in markets}
            ):
                log.info(
                    "paper resting fill: %s %s x%.1f",
                    fill.ticker,
                    fill.side,
                    fill.contracts,
                )

        # Evaluate existing positions before opening new ones.
        closed = self.executor.take_quick_profits(books)
        for item in closed:
            log.info("paper profit exit: %s estimated net=%.2f", item["ticker"], item["estimated_net_profit"])

        # Update equity and daily P/L.
        equity = self.executor.snapshot_equity(marks)
        accounting_raw = state.get_status(self.conn, "paper_accounting_diagnostics", "{}") or "{}"
        try:
            accounting = json.loads(accounting_raw)
            log.info(
                "paper accounting audit: equity=%.2f cycle_delta=%+.2f cash=%.2f cash_delta=%+.2f "
                "open_mark_delta=%+.2f open_positions=%d basis=%.2f marked=%.2f "
                "unrealized_gross=%+.2f realized_net=%+.2f fees=%.2f shadow_hold_pnl=%+.2f "
                "cash_reconciliation=%+.4f",
                accounting.get("equity", equity),
                accounting.get("equity_change_since_previous_snapshot") or 0.0,
                accounting.get("cash", 0.0),
                accounting.get("cash_change_since_previous_snapshot") or 0.0,
                accounting.get("open_mark_change_since_previous_snapshot") or 0.0,
                accounting.get("open_position_count", 0),
                accounting.get("open_cost_basis", 0.0), accounting.get("open_marked_value", 0.0),
                accounting.get("unrealized_gross_pnl", 0.0), accounting.get("realized_trade_net_pnl", 0.0),
                accounting.get("fees_recorded_in_fills", 0.0),
                accounting.get("shadow", {}).get("hold_pnl", 0.0),
                accounting.get("cash_reconciliation_difference", 0.0),
            )
        except (TypeError, ValueError):
            log.warning("paper accounting diagnostic unavailable; status row was malformed")

        # Recheck after settlement/exit fills and before considering new signals.
        _refresh_accounting_gate(self.conn, self.executor.cash)

        day_start = state.equity_at_day_start(
            self.conn,
            "paper",
            today_utc(),
        )

        daily_pnl = (
            equity - day_start
            if day_start is not None
            else 0.0
        )

        state.set_status(
            self.conn,
            "daily_pnl",
            f"{daily_pnl:.2f}",
        )
        daily_loss_threshold = -max(0.0, equity) * 0.10
        state.set_status(self.conn, "daily_loss_limit_amount", f"{daily_loss_threshold:.2f}")
        state.set_status(self.conn, "daily_loss_limit_basis_equity", f"{equity:.2f}")
        try:
            current_accounting = json.loads(
                state.get_status(self.conn, "paper_accounting_diagnostics", "{}") or "{}"
            )
        except (TypeError, ValueError):
            current_accounting = {}
        if self.risk.clear_proven_stale_accounting_halt(
            equity, daily_pnl, current_accounting,
        ):
            log.warning(
                "cleared legacy daily-loss halt after proving same-day ledger mismatch caused a false breach; "
                "equity=%.2f daily_pnl=%.2f limit=%.2f cash_reconciliation=%+.4f",
                equity, daily_pnl, daily_loss_threshold,
                current_accounting.get("cash_reconciliation_difference", 0.0),
            )
        # The stale-halt check is deliberately after live accounting and risk
        # metrics are refreshed. A cleared switch can resume new paper signals
        # this cycle; resting orders skipped earlier in the cycle wait until the
        # next cycle, so no order is replayed as a side effect of recovery.
        killed = self.risk.kill_switch_on()
        if self.risk.kill_switch_on():
            log.warning(
                "paper kill switch remains on: reason=%s trigger_type=%s triggered_at=%s "
                "daily_pnl=%.2f current_dynamic_threshold=%.2f halt_day=%s",
                state.get_status(self.conn, "halt_reason", "") or "unspecified",
                state.get_status(self.conn, "kill_switch_trigger_type", "unknown") or "unknown",
                state.get_status(self.conn, "kill_switch_triggered_at", "unknown") or "unknown",
                daily_pnl, daily_loss_threshold,
                state.get_status(self.conn, "daily_loss_halt_day", "") or "",
            )

        # Update bankroll for dynamic position sizing.
        self.risk.bankroll = equity

        # Generate signals and simulate approved trades.
        ctx = load_context(self.conn)

        ctx.positions = {
            ticker: position["contracts"]
            for ticker, position in state.get_positions(
                self.conn, "paper"
            ).items()
        }

        n_signals = 0
        n_acted = 0
        n_shadow_signals = 0
        risk_blocks = Counter()
        no_signal_counts = Counter()

        # Gather and rank paper opportunities before spending any remaining
        # exposure. Score uses sourced strategy probabilities, current ask/bid,
        # fee model, visible top-five liquidity, time-to-close, data quality,
        # and validated strategy shrinkage. No probability is synthesized here.
        ranked_signals = []
        for market_state in states:
            if _market_domain(market_state) == "sports":
                continue
            book = books.get(market_state.ticker)
            if book is None:
                continue
            features = market_state.meta.get("_paper_intelligence") or {}
            for strategy in self.strategies:
                signals = strategy.generate_signals(market_state, ctx)
                if not signals:
                    no_signal_counts[strategy.name] += 1
                for sig in signals:
                    n_signals += 1
                    independent_strategy_fair_value = min(0.99, max(0.01, float(sig.fair_value)))
                    model_probability = predict_yes(
                        active_model,
                        {**features, "strategy_probability": independent_strategy_fair_value},
                    )
                    features["active_model_yes_probability"] = model_probability
                    if model_probability is not None:
                        sig.fair_value = min(0.99, max(0.01,
                            0.80 * float(sig.fair_value) + 0.20 * float(model_probability)))
                        sig.reason = (sig.reason + f" | validated_model_yes={float(model_probability):.4f}")[:500]
                    market_quote = book.best_ask if sig.side == "yes" else book.best_bid
                    side_price = market_quote if sig.side == "yes" else (1.0 - market_quote if market_quote is not None else None)
                    probability = sig.fair_value if sig.side == "yes" else 1.0 - sig.fair_value
                    edge = probability - side_price - taker_fee(side_price, 1.0) if side_price is not None else -1.0
                    decision_review = review_candidate(
                        side=sig.side,
                        strategy_yes_probability=independent_strategy_fair_value,
                        model_yes_probability=model_probability,
                        book=book,
                        requested_contracts=float(sig.contracts),
                    )
                    high_price_review = None
                    model_entry_review = None
                    if side_price is not None and model_probability is not None:
                        model_side_probability = (
                            model_probability if sig.side == "yes" else 1.0 - model_probability
                        )
                        model_entry_review = review_validated_model_entry(
                            sig.side, side_price, model_side_probability,
                        )
                    if side_price is not None and side_price >= HIGH_PRICE_ENTRY_THRESHOLD:
                        model_side_probability = (
                            model_probability if sig.side == "yes"
                            else (1.0 - model_probability if model_probability is not None else None)
                        )
                        high_price_review = review_high_price_entry(
                            sig.side, side_price,
                            independent_strategy_fair_value if sig.side == "yes" else 1.0 - independent_strategy_fair_value,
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
            if _market_domain(market_state) == "sports":
                continue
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

        # Isolated competitors share only the already-fetched market
        # states and books. Their cash, fills and risk checks live in separate
        # tables; this path cannot submit through the original paper executor.
        competition_report = self.competition.run(
            states, books, ctx, self.strategies, active_model,
        )
        self._mark_original_reviewed(states)
        if book_failures:
            log.warning(
                "paper orderbook refresh failures count=%d reasons=%s samples=%s",
                sum(book_failures.values()), dict(book_failures), book_failure_samples,
            )
        competition_scores = competition_report.get("leaderboard", {})
        competition_activity = competition_report.get("engines", {})
        compact_competition = {}
        for engine_name in competition_scores:
            score = competition_scores.get(engine_name, {})
            activity = competition_activity.get(engine_name, {})
            compact_competition[engine_name] = {
                "equity": score.get("equity"),
                "realized_net": score.get("realized_net"),
                "fees": score.get("fees_paid"),
                "closed": score.get("closed_trades"),
                "wins": score.get("wins"),
                "losses": score.get("losses"),
                "average_win_after_fees": score.get("average_win"),
                "average_loss_after_fees": score.get("average_loss"),
                "profit_factor": score.get("profit_factor"),
                "open": score.get("open_positions"),
                "open_exposure": score.get("open_exposure"),
                "open_exposure_limit": score.get("open_exposure_limit"),
                "exposure_within_current_limit": score.get("exposure_within_current_limit"),
                "signals": activity.get("signals"),
                "entries": activity.get("entries"),
                "rejected": activity.get("rejected"),
                "specialist_scope_markets": activity.get("specialist_scope_markets"),
                "out_of_scope_market_domains": activity.get("out_of_scope_market_domains"),
                "paused_after_loss_streak": activity.get("paused_after_loss_streak"),
                "candlestick_effects": activity.get("candlestick_effects"),
                "trailing_positions_activated": score.get("trailing_positions_activated"),
                "trailing_open_positions": score.get("trailing_open_positions"),
                "trailing_exits_completed": score.get("trailing_exits_completed"),
                "returns_by_exit_type": score.get("returns_by_exit_type"),
                "settled_predictions": score.get("settled_predictions"),
                "resolved_learning_coverage": score.get("resolved_learning_coverage"),
                "prediction_confidence_calibration": score.get("prediction_confidence_calibration"),
                "strategy_probability_learning": score.get("strategy_probability_learning"),
                "learning_decision_effects": score.get("learning_decision_effects"),
                "learning_validation_method": score.get("learning_validation_method"),
                "yes_evaluated": score.get("yes_opportunities_evaluated"),
                "no_evaluated": score.get("no_opportunities_evaluated"),
                "unique_markets": score.get("unique_markets_evaluated"),
                "rejection_reasons": score.get("recurring_rejection_reasons"),
                "rejection_reasons_by_strategy": score.get("rejection_reasons_by_strategy"),
                "strategy_validation": score.get("strategy_validation_results"),
                "missed_profitable_opportunities": score.get("missed_profitable_opportunities"),
                "filtered_performance_by_category": score.get("performance_by_requested_category"),
                "recent_trade_records": score.get("recent_trade_records"),
                "unfiltered_shadow_activity": {
                    "mode": "isolated one-contract shadow; no bot balance or actual order path",
                    "signals": activity.get("unfiltered_shadow_signals"),
                    "executable": activity.get("unfiltered_shadow_executable"),
                    "blocked": activity.get("unfiltered_shadow_blocked"),
                    "performance_by_strategy_and_category": competition_report.get(
                        "unfiltered_shadow", {}).get(
                            "performance_by_strategy_and_category", {}).get(engine_name, {}),
                    "filter_rejections_by_strategy": competition_report.get(
                        "unfiltered_shadow", {}).get(
                            "filter_rejections_by_strategy", {}).get(engine_name, {}),
                    "resolved_rejected_opportunities": competition_report.get(
                        "unfiltered_shadow", {}).get(
                            "resolved_rejected_opportunities", {}).get(engine_name, {}),
                    "independent_learning": competition_report.get(
                        "unfiltered_shadow", {}).get(
                            "independent_learning", {}).get(engine_name, {}),
                    "matched_exit_comparison": competition_report.get(
                        "unfiltered_shadow", {}).get(
                            "paired_exit_comparison_by_engine", {}).get(engine_name, {}),
                    "entry_timing_comparison": competition_report.get(
                        "unfiltered_shadow", {}).get(
                            "entry_timing_comparison_by_engine", {}).get(engine_name, {}),
                    "exit_improvement_activation": "shadow-only; benchmark unchanged",
                },
            }
        # Log bounded individual scorecards before the verbose diagnostic report.
        # These reuse the existing snapshot and never change strategy or account state.
        for engine_name, summary in compact_competition.items():
            learning = summary["unfiltered_shadow_activity"]["independent_learning"]
            score = competition_scores.get(engine_name, {})
            fields = (
                "equity", "realized_net", "fees", "closed", "wins", "losses",
                "average_win_after_fees", "average_loss_after_fees", "profit_factor",
                "open", "open_exposure", "open_exposure_limit",
                "exposure_within_current_limit", "signals", "entries", "rejected",
                "unique_markets", "yes_evaluated", "no_evaluated",
                "settled_predictions", "trailing_exits_completed",
            )
            card = {field: summary.get(field) for field in fields}
            card.update(
                paper_only=bool(competition_report.get("paper_only")),
                shadow_calibration_strategy_samples=sum(
                    int(item.get("samples", 0) or 0) for item in learning.values()
                ),
                eligible_closed_binary_learning_events=(score.get(
                    "resolved_learning_coverage", {}).get("unique_strategy_event_labels")),
                closed_binary_trade_rows=(score.get(
                    "resolved_learning_coverage", {}).get("eligible_binary_trade_rows")),
                scalar_settlements_excluded_from_binary_learning=(score.get(
                    "resolved_learning_coverage", {}).get(
                        "scalar_outcomes_excluded_from_binary_probability_learning")),
                active_learning_strategies=sum(
                    bool(item.get("active")) for item in learning.values()
                ),
                shadow_model_validation=learning,
                funded_calibration_sources={
                    strategy: {
                        "own_engine_samples": audit["own_engine_samples"],
                        "inherited_original_samples": audit["inherited_original_samples"],
                        "active": audit["active"],
                    }
                    for strategy, audit in score.get("strategy_probability_learning", {}).items()
                },
                changed_fee_aware_entry_reviews=sum(
                    int(item.get("fee_aware_entry_review_crossings", 0) or 0)
                    for item in (score.get("learning_decision_effects") or {}).values()
                ),
                updated_probabilities_on_unseen_quotes=sum(
                    int(item.get("probability_updates", 0) or 0)
                    for item in (score.get("learning_decision_effects") or {}).values()
                ),
                candlestick_feature_effects=summary.get("candlestick_effects"),
                learning_improvement_brier=score.get("learning_improvement_brier"),
                win_loss_sizing_audit=score.get("win_loss_sizing_audit"),
                strategy_performance=score.get("strategy_performance"),
                losing_trade_diagnostics=score.get("losing_trade_diagnostics"),
                daily_net=score.get("daily_net"),
                max_drawdown=score.get("max_drawdown_from_realized_path"),
            )
            if engine_name == "master_brain":
                card["master_status"] = competition_report.get("master_status", "unknown")
                card["validated_strategies"] = len(
                    competition_report.get("master_validated_strategies", [])
                )
            if engine_name == "original_champion":
                card["checkpoint_tail_replay"] = competition_report.get(
                    "unfiltered_shadow", {},
                ).get("original_checkpoint_tail_replay", {})
            log.info("PAPER BOT SUMMARY %s %s", engine_name,
                     json.dumps(card, sort_keys=True, separators=(",", ":")))
        log.info(
            "PAPER COMPETITION paper_only=%s master_status=%s validated_strategies=%d "
            "shared_market_feed=%s engines=%s",
            bool(competition_report.get("paper_only")),
            competition_report.get("master_status", "unknown"),
            len(competition_report.get("master_validated_strategies", [])),
            competition_report.get("shared_market_feed", {}),
            {name: {key: summary[key] for key in (
                "equity", "realized_net", "fees", "closed", "wins", "losses",
                "open", "open_exposure", "signals", "entries", "rejected",
            )} for name, summary in compact_competition.items()},
        )
        log.debug("PAPER COMPETITION DETAIL %s", compact_competition)
        log.info(
            "PAPER RESOURCE current_rss_mb=%s market_cache=%d analysis_cache=%d "
            "shared_states=%d shared_books=%d candle_asset_series=%d",
            _process_rss_megabytes(), len(self.discovery.market_cache),
            len(self.discovery._analysis_times), len(states), len(books),
            len(underlying_candle_cache),
        )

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
            "market_duration_cached": self.discovery.report.get("duration_counts", {}),
            "market_coverage": {
                "discovery_last_iteration": self.discovery.report.get("market_coverage_last_iteration", {}),
                "eligible_scan_ages": self.discovery.report.get("market_scan_coverage", {}),
                "selected_this_cycle": dict(selected_market_coverage),
                "analyzed_this_cycle": dict(analyzed_market_coverage),
                "orderbook_unavailable_this_cycle": dict(market_book_unavailable),
                "rejected_last_iteration": self.discovery.report.get("last_scan_counts", {}),
            },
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
            "quote_attempts_by_lane": dict(quote_attempts),
            "usable_books_by_lane": dict(quote_successes),
            "market_data_quality": dict(feature_quality_counts),
            "candlestick_analysis": {
                "available_series": dict(candlestick_coverage),
                "latest_market_patterns": dict(candlestick_pattern_counts),
                "timeframes_minutes": [1, 5, 15, 60, 240],
                "source_interval_minutes": 1,
                "uses_completed_bars_only": True,
                "external_underlying_by_asset": underlying_asset_reports,
            },
            "feature_coverage": feature_coverage,
            "shadow_research": shadow_research,
            "competition": competition_report,
            "historical_trade_audit": trade_audit,
            "adaptive_model": {
                "active": bool(active_model.get("validated") and active_model.get("live_eligible") is not False),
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
        log.info("QUOTE SCHEDULER attempts=%s usable_books=%s skipped_budget=%d",
                 dict(quote_attempts), dict(quote_successes), skipped_books_budget)
        log.info(
            "MARKET ANALYSIS selected_by_category_duration=%s analyzed_by_category_duration=%s "
            "orderbook_unavailable=%s eligible_age_coverage=%s",
            dict(selected_market_coverage), dict(analyzed_market_coverage),
            dict(market_book_unavailable), self.discovery.report.get("market_scan_coverage", {}),
        )
        log.info(
            "PAPER LEARNING samples=%d minimum=100 active=%s active_samples=%s "
            "training_status=%s validation_brier=%s",
            model_samples, diagnostics["adaptive_model"]["active"],
            diagnostics["adaptive_model"]["sample_count"], training_status.get("status", "unknown"),
            diagnostics["adaptive_model"]["validation_brier"],
        )
        model_feature_names = active_model.get("feature_names") or FEATURE_NAMES
        model_weights = active_model.get("weights") or []
        candle_feature_names = {
            "momentum_3", "momentum_10", "realized_volatility", "reversal",
            "volume_log", "candle_bullish_score", "candle_bearish_score",
            "candle_rsi_14", "candle_macd_histogram", "candle_ma_trend_strength",
            "candle_support_distance", "candle_resistance_distance", "candle_volume_ratio",
            "candle_atr_pct", "candle_adx_14", "candle_bollinger_position",
            "spot_candle_bullish_score", "spot_candle_bearish_score", "spot_rsi_14",
            "spot_macd_histogram", "spot_ma_trend_strength", "spot_candle_atr_pct",
            "spot_candle_adx_14", "spot_candle_bollinger_position",
            "spot_threshold_distance_pct", "time_to_close_log_minutes",
        }
        candle_model_weights = {
            name: round(float(model_weights[index]), 6)
            for index, name in enumerate(model_feature_names)
            if index < len(model_weights) and name in candle_feature_names
        }
        log.info("CANDLE PROBABILITY MODEL validated=%s live_eligible=%s validation_brier=%s feature_weights=%s",
                 bool(active_model.get("validated")),
                 active_model.get("live_eligible") is not False,
                 active_model.get("validation_brier"), candle_model_weights)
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
        log.info(
            "CANDLE SHADOW BACKTEST %s",
            json.dumps(shadow_research.get("candlestick_pattern_backtest", {}),
                       sort_keys=True, separators=(",", ":")),
        )
        log.info("UNDERLYING CANDLE ANALYSIS by_asset=%s", underlying_asset_reports)
        state.set_status(self.conn, "shadow_strategy_performance", json.dumps(shadow_performance(self.conn), sort_keys=True))
        state.set_status(self.conn, "shadow_research_report", json.dumps(shadow_research, sort_keys=True))
        state.set_status(self.conn, "competition_leaderboard", json.dumps(
            competition_report.get("leaderboard", {}), sort_keys=True,
        ))
        state.set_status(self.conn, "competition_status", json.dumps(competition_report, sort_keys=True))
        log.info(
            "SHADOW RESEARCH raw_observations=%d raw_hold_net=%+.2f "
            "deduplicated_events=%d deduplicated_hold_net=%+.2f market_implied_brier=%s "
            "strategy_exits=%s expiry_convergence_backtest=%s market_specific=%s",
            shadow_research["raw_observations"], shadow_research["raw_hold_net"],
            shadow_research["deduplicated_events"], shadow_research["deduplicated_hold_net"],
            shadow_research["market_implied_brier"],
            {row["strategy"]: row["exit_methods"] for row in shadow_research.get("strategies", [])},
            shadow_research.get("expiry_convergence_backtest", {}),
            shadow_research.get("market_specific_shadow", []),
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
        active_competition_engines=PRODUCTION_ACTIVE_ENGINES,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s %(levelname)s "
            "%(name)s %(message)s"
        ),
    )

    # Successful per-request logs are extremely repetitive; HTTP warnings
    # and bot/settlement diagnostics remain visible.
    logging.getLogger("httpx").setLevel(logging.WARNING)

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
