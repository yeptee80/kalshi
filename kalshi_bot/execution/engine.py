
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
import signal as _signal
import sqlite3
import httpx
from collections import Counter

from kalshi_bot.api.client import PROD_BASE, KalshiClient
from kalshi_bot.backtest.runner import load_context
from kalshi_bot.config import Settings, get_settings
from kalshi_bot.data.external.sports_reference import update_market_references
from kalshi_bot.data.external.market_sources import refresh_public_market_sources
from kalshi_bot.data.store import dollars
from kalshi_bot.execution import state
from kalshi_bot.execution.discovery import IncrementalMarketDiscovery
from kalshi_bot.execution.paper import PaperExecutor
from kalshi_bot.execution.risk import RiskManager
from kalshi_bot.execution import settle
from kalshi_bot.execution.shadow import (
    observe_shadow_quotes,
    record_shadow_signal,
    shadow_performance,
)
from kalshi_bot.execution.util import (
    Book,
    now_iso,
    parse_orderbook,
    today_utc,
)
from kalshi_bot.strategies import STRATEGIES
from kalshi_bot.strategies.base import MarketState, Strategy
from kalshi_bot.strategies.sports_combo import settle_simulated_combos

log = logging.getLogger("kalshi_bot.engine")

DEFAULT_SERIES = ["AUTO"]
DEFAULT_STRATEGIES = [
    "cross_market_candles", "sports_devig", "inplay_favorite",
    "expiry_convergence",
]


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
        self.discovery = IncrementalMarketDiscovery(
            client, self.conn,
            additional_series=[ticker for ticker in series if ticker != "AUTO"],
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
        try:
            while not self._stop.is_set():
                try:
                    await self.cycle()
                except Exception:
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
                        timeout=self.interval,
                    )
        finally:
            discovery_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await discovery_task
            state.set_status(
                self.conn, "engine_running", "false"
            )
            log.info("paper engine stopped")

    async def cycle(self) -> None:
        # Reserve the shared Kalshi request lane for live positions, open orders,
        # and this cycle's paper decisions. Background catalog work yields here.
        self.client.discovery_paused = True
        try:
            await self._cycle_impl()
        finally:
            self.client.discovery_paused = False

    async def _cycle_impl(self) -> None:
        now = dt.datetime.now(dt.UTC)
        book_budget_seconds = 20.0

        state.set_status(
            self.conn, "last_heartbeat", now_iso()
        )
        state.set_status(
            self.conn, "engine_running", "true"
        )
        state.set_status(
            self.conn, "mode", "paper"
        )

        # Settle resolved simulated positions.
        try:
            settled = await asyncio.wait_for(settle.settle_open_positions(
                self.client, self.conn, "paper",
            ), timeout=8.0)
            if settled:
                log.info(
                    "settled %d simulated positions",
                    len(settled),
                )
            state.set_status(self.conn, "settlement_step_status", "ok")
            state.set_status(self.conn, "settlement_step_error", "")
        except asyncio.TimeoutError as exc:
            state.set_status(self.conn, "settlement_step_status", "timeout")
            state.set_status(self.conn, "settlement_step_error", "TimeoutError after 8 seconds")
            log.error("settlement step timed out after 8 seconds; open positions remain retryable")
        except Exception as exc:
            state.set_status(self.conn, "settlement_step_status", "error")
            state.set_status(
                self.conn, "settlement_step_error",
                f"{type(exc).__name__}: {str(exc)[:240]}",
            )
            log.exception("settlement step failed (error_type=%s)", type(exc).__name__)

        # Rebuild runtime cash from durable flows even if settlement timed out
        # after committing one or more market rows. The independent audit below
        # prevents new exposure if any ledger component still disagrees.
        runtime_cash_before_recovery = float(self.executor.cash)
        recovered_cash = state.recover_paper_cash(self.conn, self.settings.starting_balance)
        if abs(runtime_cash_before_recovery - recovered_cash) >= 0.005:
            recovery_event = {
                "at": now_iso(),
                "runtime_cash_before": runtime_cash_before_recovery,
                "ledger_cash_after": recovered_cash,
                "difference": recovered_cash - runtime_cash_before_recovery,
                "source": "committed paper cash ledger",
            }
            state.set_status(self.conn, "paper_cash_recovery_event", json.dumps(recovery_event, sort_keys=True))
            log.warning(
                "paper runtime cash recovered from committed ledger: before=%.2f after=%.2f delta=%+.2f; independent flow audit gates entries if inconsistent",
                runtime_cash_before_recovery, recovered_cash, recovered_cash - runtime_cash_before_recovery,
            )
        self.executor.cash = recovered_cash
        _refresh_accounting_gate(self.conn, self.executor.cash)

        # Trade from the latest persisted/cache snapshot. Discovery runs in its
        # own task, so a full catalog scan can never gate this paper cycle.
        positions = state.get_positions(self.conn, "paper")
        resting = state.load_resting_orders(self.conn)
        required_tickers = set(positions) | {str(row.get("ticker")) for row in resting if row.get("ticker")}
        markets = self.discovery.cycle_batch(required_tickers, limit=40)
        markets = list({m["ticker"]: m for m in markets if m.get("ticker")}.values())
        market_counts = Counter(
            m.get("_paper_market_type", "other") for m in markets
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
            "paper scan discovery: total=%d types=%s crypto_total=%d crypto_15m=%d btc_eth_tickers=%s",
            len(markets), dict(market_counts), len(crypto_markets), len(crypto_15m),
            [m.get("ticker") for m in crypto_markets[:20]],
        )
        discovery_report = dict(self.discovery.report)
        if discovery_report:
            state.set_status(self.conn, "market_discovery_report",
                             json.dumps(discovery_report, sort_keys=True))
            log.info(
                "market discovery report: discovered=%d filtered=%d eligible=%d categories=%s "
                "rejections=%s global_pages=%d targeted_series_pages=%d upcoming=%d newly_opened=%d page_limit_hit=%s series_error=%s",
                discovery_report.get("total_discovered", 0),
                discovery_report.get("filtered", 0),
                discovery_report.get("eligible", 0),
                discovery_report.get("category_counts", {}),
                discovery_report.get("rejection_reasons", {}),
                discovery_report.get("global_pages", 0),
                discovery_report.get("targeted_series_pages", 0),
                discovery_report.get("upcoming_markets", 0),
                discovery_report.get("newly_opened_markets", 0),
                discovery_report.get("page_limit_hit", False),
                discovery_report.get("series_lookup_error"),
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
        try:
            external_status = await asyncio.wait_for(refresh_public_market_sources(self.conn), timeout=8.0)
            if external_status.get("updated"):
                log.info("external public data refresh: %s", external_status.get("sources"))
        except Exception:
            log.exception("external public data refresh failed; continuing paper scan")

        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._refresh_listed_combo_markets(), timeout=5.0)
        try:
            combo_settlements = await asyncio.wait_for(
                settle_simulated_combos(self.conn, self.client), timeout=5.0,
            )
            if combo_settlements["resolved_legs"]:
                log.info("paper sports combos resolved: %s", combo_settlements)
        except Exception:
            log.exception("paper combo outcome observation failed")

        # Optional sportsbook data. Budgeted requests are public GETs only and
        # are skipped unless the user supplies their own API key.
        if self.settings.odds_api_key:
            try:
                odds_status = await asyncio.wait_for(update_market_references(
                    self.conn, self.settings.odds_api_key, markets,
                    daily_credit_limit=self.settings.sports_odds_daily_credits,
                ), timeout=8.0)
                log.info(
                    "sportsbook refresh: status=%s reason=%s sports_market_candidates=%d sports_requested=%d api_calls=%d "
                    "matched_markets=%d credits_used_today=%s daily_credit_limit=%d",
                    "updated" if odds_status.get("updated") else "skipped",
                    odds_status.get("reason", "completed"),
                    odds_status.get("sports_market_candidates", 0),
                    len(odds_status.get("sports", [])),
                    len(odds_status.get("requests", [])),
                    odds_status.get("matched_markets", 0),
                    odds_status.get("credits_used", "unknown"),
                    self.settings.sports_odds_daily_credits,
                )
                self.conn.execute(
                    "INSERT INTO bot_external_source_health(source,checked_at,status,detail) VALUES(?,?,?,?) "
                    "ON CONFLICT(source) DO UPDATE SET checked_at=excluded.checked_at,status=excluded.status,detail=excluded.detail",
                    ("the_odds_api", now.isoformat(), "ok" if odds_status.get("updated") else "skipped",
                     str(odds_status.get("reason") or f"matched {odds_status.get('matched_markets', 0)} markets")[:180]),
                )
                self.conn.commit()
            except httpx.HTTPStatusError as exc:
                # Never log request URLs: The Odds API key is passed as a query parameter.
                log.error("sportsbook reference request failed: HTTP %s; key value redacted", exc.response.status_code)
                state.set_status(self.conn, "sports_odds_last_refresh", now.isoformat())
                self.conn.execute(
                    "INSERT INTO bot_external_source_health(source,checked_at,status,detail) VALUES(?,?,?,?) "
                    "ON CONFLICT(source) DO UPDATE SET checked_at=excluded.checked_at,status=excluded.status,detail=excluded.detail",
                    ("the_odds_api", now.isoformat(), "error", f"HTTP {exc.response.status_code}; key value redacted"),
                )
                self.conn.commit()
            except Exception as exc:
                log.error("sportsbook reference refresh failed (%s); continuing paper scan; details redacted", type(exc).__name__)
                state.set_status(self.conn, "sports_odds_last_refresh", now.isoformat())
                self.conn.execute(
                    "INSERT INTO bot_external_source_health(source,checked_at,status,detail) VALUES(?,?,?,?) "
                    "ON CONFLICT(source) DO UPDATE SET checked_at=excluded.checked_at,status=excluded.status,detail=excluded.detail",
                    ("the_odds_api", now.isoformat(), "error", "Provider request failed; see engine log"),
                )
                self.conn.commit()
        else:
            log.info("sportsbook refresh skipped: ODDS_API_KEY is not configured in the running service environment")

        # Build market states from public orderbooks.
        books: dict[str, Book] = {}
        states: list[MarketState] = []
        marks: dict[str, float] = {}

        book_failures = Counter()
        skipped_books_budget = 0
        books_started = asyncio.get_running_loop().time()
        for market in markets:
            ticker = market["ticker"]

            # Protect the cycle's completion time. Required position/resting
            # tickers are ordered first; remaining catalog candidates yield when
            # the bounded quote window is exhausted.
            if asyncio.get_running_loop().time() - books_started >= book_budget_seconds:
                skipped_books_budget += 1
                continue

            try:
                book = parse_orderbook(await asyncio.wait_for(self.client.get_orderbook(ticker), timeout=1.5))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                book_failures[type(exc).__name__] += 1
                log.warning(
                    "paper orderbook unavailable for %s (%s)", ticker, type(exc).__name__,
                )
                continue

            if book.empty:
                continue

            books[ticker] = book

            position = positions.get(ticker)
            if position:
                # A long YES is liquidated at the YES bid; a long NO is
                # liquidated at the NO bid, represented by 1 - YES ask.
                liquidation_mark = book.best_bid if position["contracts"] > 0 else book.best_ask
                if liquidation_mark is not None:
                    marks[ticker] = liquidation_mark
            elif book.best_bid is not None:
                marks[ticker] = book.best_bid

            if market.get("_paper_position_only"):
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

            state.record_live_candle(
                self.conn, market, int(now.timestamp()),
                book.best_bid, book.best_ask,
            )
            observe_shadow_quotes(
                self.conn, ticker, book.best_bid, book.best_ask,
            )

        # Keep the local rolling candle window small while retaining enough
        # history for a 15-minute cross-market signal and crash recovery.
        self.conn.execute(
            "DELETE FROM bot_live_candles WHERE end_ts < ?",
            (int(now.timestamp()) - 20 * 60,),
        )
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
        closed_tickers = {item["ticker"] for item in closed}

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

        for market_state in states:
            if market_state.ticker in closed_tickers:
                continue
            book = books[market_state.ticker]

            for strategy in self.strategies:
                signals = strategy.generate_signals(
                    market_state, ctx
                )
                if not signals:
                    no_signal_counts[strategy.name] += 1

                for sig in signals:
                    n_signals += 1

                    exec_price = (
                        book.best_ask
                        if sig.side == "yes"
                        else book.best_bid
                    )

                    acted = False

                    if (
                        killed
                        or self.risk.kill_switch_on()
                    ):
                        reason = "kill_switch on"

                    elif (state.get_status(self.conn, "paper_accounting_halt", "off") or "off").lower() in ("on", "true", "1"):
                        reason = "accounting reconciliation halt"

                    elif exec_price is None:
                        reason = "no opposing liquidity"

                    else:
                        decision = self.risk.check(
                            sig, exec_price
                        )
                        reason = decision.reason

                        if decision.allowed:
                            result = await self.executor.execute(
                                sig,
                                decision.contracts,
                                book,
                            )
                            acted = result is not None
                            if not acted:
                                reason = "paper executor did not fill"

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
                    ))

                    n_acted += int(acted)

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
                    ):
                        n_shadow_signals += 1

        diagnostics = {
            "cycle_number": self._cycle_number + 1,
            "completed_at": now_iso(),
            "markets": len(markets),
            "books": len(books),
            "orderbook_failures": dict(book_failures),
            "books_skipped_cycle_budget": skipped_books_budget,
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
                strategy.name: state.strategy_learning(self.conn, strategy.name)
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
        state.set_status(self.conn, "shadow_strategy_performance", json.dumps(shadow_performance(self.conn), sort_keys=True))
        self._cycle_number += 1
        state.set_status(self.conn, "paper_cycle_count", str(self._cycle_number))
        state.set_status(self.conn, "paper_last_completed_cycle", json.dumps(diagnostics, sort_keys=True))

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
