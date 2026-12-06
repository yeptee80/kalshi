
"""Percentage-based risk checks for PAPER trading only."""

from __future__ import annotations

import math
import json
import sqlite3
import re
from dataclasses import dataclass

from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.config import Settings
from kalshi_bot.execution import state
from kalshi_bot.execution.util import today_utc
from kalshi_bot.strategies.base import Signal

KELLY_FRACTION = 0.25
RESERVE_FRACTION = 0.20
TRADE_FRACTION = 0.03
TOTAL_FRACTION = 0.10
DAILY_LOSS_FRACTION = 0.10
CORRELATED_EXPOSURE_FRACTION = 0.50


@dataclass
class RiskDecision:
    allowed: bool
    contracts: float
    reason: str = ""


class RiskManager:
    def __init__(
        self,
        settings: Settings,
        conn: sqlite3.Connection,
        mode: str,
        bankroll: float = 1000.0,
    ):
        self.settings = settings
        self.conn = conn
        self.mode = mode
        self.bankroll = float(bankroll)
        self.start_of_day_balance = float(bankroll)
        self._learning_cache: dict[str, dict] = {}
        self._cycle_cache_active = False

    def begin_cycle(self) -> None:
        """Reuse learning statistics throughout one scan; refresh next cycle."""
        self._learning_cache.clear()
        self._cycle_cache_active = True

    def learning(self, strategy: str) -> dict:
        key = str(strategy or "unknown")
        if not self._cycle_cache_active:
            return state.strategy_learning(self.conn, key)
        if key not in self._learning_cache:
            self._learning_cache[key] = state.strategy_learning(self.conn, key)
        return self._learning_cache[key]

    def kill_switch_on(self) -> bool:
        return (state.get_status(
            self.conn, "kill_switch", "off"
        ) or "off").lower() in ("on", "true", "1")

    def halt(self, reason: str) -> None:
        state.set_status(self.conn, "kill_switch", "on")
        state.set_status(self.conn, "halt_reason", reason)
        state.set_status(self.conn, "kill_switch_triggered_at", state.now_iso())
        state.set_status(
            self.conn, "kill_switch_trigger_type",
            "daily_loss" if reason.startswith("daily loss") else "risk_or_manual",
        )
        if reason.startswith("daily loss"):
            state.set_status(self.conn, "daily_loss_halt_day", today_utc())
            equity = self._equity()
            raw = state.get_status(self.conn, "daily_pnl", "0") or "0"
            try:
                daily_pnl = float(raw)
            except (TypeError, ValueError):
                daily_pnl = None
            state.set_status(self.conn, "kill_switch_trigger_equity", f"{equity:.8f}")
            state.set_status(self.conn, "kill_switch_trigger_daily_pnl",
                             "invalid" if daily_pnl is None else f"{daily_pnl:.8f}")
            state.set_status(self.conn, "kill_switch_trigger_threshold",
                             f"{-equity * DAILY_LOSS_FRACTION:.8f}")
            # Freeze the accounting evidence at the moment of the trigger so
            # later repairs can prove or disprove whether it was a false halt.
            raw_audit = state.get_status(self.conn, "paper_accounting_diagnostics", "{}") or "{}"
            try:
                audit = json.loads(raw_audit)
            except (TypeError, ValueError):
                audit = {}
            state.set_status(self.conn, "kill_switch_trigger_accounting_snapshot",
                             json.dumps({
                                 "cash_reconciliation_difference": audit.get("cash_reconciliation_difference"),
                                 "cash_flow_reconciliation": audit.get("cash_flow_reconciliation"),
                                 "settlement_cash_reconciliation_by_ticker": audit.get("settlement_cash_reconciliation_by_ticker"),
                                 "captured_at": state.now_iso(),
                             }, sort_keys=True))

    def _reset_expired_daily_halt(self) -> None:
        if not self.kill_switch_on():
            return
        reason = state.get_status(self.conn, "halt_reason", "") or ""
        day = state.get_status(self.conn, "daily_loss_halt_day", "") or ""
        if reason.startswith("daily loss") and day and day < today_utc():
            state.set_status(self.conn, "kill_switch", "off")
            state.set_status(self.conn, "halt_reason", "")

    def refresh_expired_daily_halt(self) -> None:
        """Apply the normal next-day reset before engine gating decisions."""
        self._reset_expired_daily_halt()

    def clear_proven_stale_accounting_halt(
        self, equity: float, daily_pnl: float, accounting: dict,
    ) -> bool:
        """Clear a daily-loss halt only when its trigger snapshot is proven false.

        Manual halts, unbalanced cash/fill/settlement records, open positions,
        current breaches, unrelated trigger dates, and insufficient history
        remain latched. The trigger metadata and evidence are retained.
        """
        if not self.kill_switch_on():
            return False
        reason = state.get_status(self.conn, "halt_reason", "") or ""
        if not reason.lower().startswith("daily loss"):
            return False
        trigger_at = state.get_status(self.conn, "kill_switch_triggered_at", "") or ""
        trigger_type = state.get_status(self.conn, "kill_switch_trigger_type", "") or ""
        if trigger_type not in ("", "unknown", "daily_loss"):
            return False
        halt_day = state.get_status(self.conn, "daily_loss_halt_day", "") or ""
        if not halt_day or halt_day != today_utc():
            return False
        if trigger_at:
            try:
                trigger_day = trigger_at[:10]
            except (TypeError, ValueError):
                return False
            if trigger_day != halt_day:
                return False
        if abs(float(accounting.get("cash_reconciliation_difference", float("inf")))) > 0.005:
            return False
        flow_audit = accounting.get("cash_flow_reconciliation") or {}
        if not flow_audit.get("ok", False):
            return False
        if any(abs(float(row.get("difference", 0.0))) > 0.005 for row in accounting.get("settlement_cash_reconciliation_by_ticker", [])):
            return False
        if int(accounting.get("open_position_count", -1)) != 0:
            return False
        if daily_pnl <= -max(0.0, float(equity)) * DAILY_LOSS_FRACTION:
            return False

        evidence = state.accounting_false_daily_loss_evidence(
            self.conn, halt_day, DAILY_LOSS_FRACTION, trigger_at or None,
        )
        if not evidence.get("proven"):
            state.set_status(
                self.conn, "kill_switch_recovery_check",
                json.dumps({"cleared": False, **evidence}, sort_keys=True),
            )
            return False
        if trigger_at:
            trigger_snapshot = evidence.get("trigger_snapshot") or {}
            try:
                reported_equity = float(state.get_status(self.conn, "kill_switch_trigger_equity", "nan"))
                reported_pnl = float(state.get_status(self.conn, "kill_switch_trigger_daily_pnl", "nan"))
                reported_limit = float(state.get_status(self.conn, "kill_switch_trigger_threshold", "nan"))
                metadata_matches = (
                    abs(reported_equity - float(trigger_snapshot.get("reported_equity", float("inf")))) < 0.02
                    and abs(reported_pnl - float(trigger_snapshot.get("reported_daily_pnl", float("inf")))) < 0.02
                    and abs(reported_limit - float(trigger_snapshot.get("reported_daily_limit", float("inf")))) < 0.02
                )
            except (TypeError, ValueError):
                metadata_matches = False
            if not metadata_matches:
                state.set_status(
                    self.conn, "kill_switch_recovery_check",
                    json.dumps({"cleared": False, "proven": False,
                                "reason": "trigger metadata does not match the reconstructed trigger snapshot",
                                **evidence}, sort_keys=True),
                )
                return False

        state.set_status(self.conn, "kill_switch_original_halt_reason", reason)
        state.set_status(self.conn, "kill_switch_cleared_at", state.now_iso())
        state.set_status(
            self.conn, "kill_switch_clear_reason",
            "legacy daily-loss halt proven to be caused by same-day ledger mismatch",
        )
        state.set_status(self.conn, "kill_switch_recovery_check",
                         json.dumps({"cleared": True, **evidence}, sort_keys=True))
        state.set_status(self.conn, "halt_reason", "")
        state.set_status(self.conn, "kill_switch", "off")
        return True

    def _equity(self) -> float:
        snapshot = state.latest_equity(self.conn, self.mode)
        if snapshot is None:
            return self.bankroll
        return max(0.0, float(snapshot["equity"]))

    def _day_start(self) -> float:
        start = state.equity_at_day_start(
            self.conn, self.mode, today_utc()
        )
        if start is not None:
            return max(0.0, float(start))
        return self.start_of_day_balance

    def _limits(self) -> tuple[float, float, float]:
        balance = self._equity()
        available = max(
            0.0, balance * (1.0 - RESERVE_FRACTION)
        )
        return (
            available,
            available * TRADE_FRACTION,
            available * TOTAL_FRACTION,
        )

    def _correlation_group(self, ticker: str) -> str:
        row = self.conn.execute(
            "SELECT event_ticker,series_ticker,raw,title FROM markets WHERE ticker=?",
            (ticker,),
        ).fetchone()
        try:
            market = json.loads(row["raw"] or "{}") if row else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            market = {}
        if row is None and not ticker.upper().startswith(("KXBTC", "KXETH")):
            return f"market:{ticker}"
        series = str((row["series_ticker"] if row else None) or market.get("series_ticker") or ticker.split("-", 1)[0]).upper()
        event = str((row["event_ticker"] if row else None) or market.get("event_ticker") or "").upper()
        category = str(market.get("_paper_category") or market.get("category") or "").lower()
        text = " ".join((ticker, str((row["title"] if row else None) or ""), str(market.get("title") or ""))).lower()
        if series.startswith("KXBTC") or re.search(r"\b(bitcoin|btc)\b", text):
            return "underlying:BTC"
        if series.startswith("KXETH") or re.search(r"\b(ethereum|ether|eth)\b", text):
            return "underlying:ETH"
        if event:
            return f"event:{event}"
        if category == "sports":
            return f"sports-series:{series}"
        return f"series:{series}"

    def _correlated_exposure(self, ticker: str) -> float:
        group = self._correlation_group(ticker)
        positions = state.get_positions(self.conn, self.mode)
        return sum(
            state.market_exposure(self.conn, self.mode, position_ticker)
            for position_ticker in positions
            if self._correlation_group(position_ticker) == group
        )

    def daily_loss_breached(self) -> bool:
        raw = state.get_status(
            self.conn, "daily_pnl", "0"
        ) or "0"
        try:
            daily_pnl = float(raw)
        except (ValueError, TypeError):
            self.halt("invalid daily P/L")
            return True
        return daily_pnl <= -(
            self._equity() * DAILY_LOSS_FRACTION
        )

    def size(self, sig: Signal, price: float) -> float:
        if sig.side == "yes":
            p, f = price, sig.fair_value
        elif sig.side == "no":
            p, f = 1.0 - price, 1.0 - sig.fair_value
        else:
            return 0.0

        if not (0.0 < p < 1.0):
            return 0.0

        kelly = (f - p) / (1.0 - p)
        if kelly <= 0:
            return 0.0

        available, trade_cap, total_cap = self._limits()

        market_remaining = max(
            0.0,
            trade_cap - state.market_exposure(
                self.conn, self.mode, sig.ticker
            ),
        )
        total_remaining = max(
            0.0,
            total_cap - state.total_exposure(
                self.conn, self.mode
            ),
        )
        correlation_cap = total_cap * CORRELATED_EXPOSURE_FRACTION
        correlated_remaining = max(0.0, correlation_cap - self._correlated_exposure(sig.ticker))

        learning = self.learning(sig.strategy)
        budget = min(
            KELLY_FRACTION * kelly * available * learning["risk_multiplier"],
            trade_cap,
            market_remaining,
            total_remaining,
            correlated_remaining,
        )

        if budget <= 0:
            return 0.0

        return float(
            min(sig.contracts, math.floor(budget / p))
        )

    def check(
        self, sig: Signal, price: float
    ) -> RiskDecision:
        if self.mode != "paper":
            return RiskDecision(
                False, 0.0, "paper trading only"
            )

        if (state.get_status(self.conn, "paper_accounting_halt", "off") or "off").lower() in ("on", "true", "1"):
            detail = state.get_status(self.conn, "paper_accounting_halt_reason", "ledger reconciliation failed") or "ledger reconciliation failed"
            return RiskDecision(False, 0.0, f"accounting reconciliation halt: {detail}")

        self._reset_expired_daily_halt()
        if self.kill_switch_on():
            return RiskDecision(
                False, 0.0,
                "kill_switch on: " +
                (state.get_status(
                    self.conn, "halt_reason", ""
                ) or ""),
            )

        if self.daily_loss_breached():
            self.halt(
                "daily loss limit "
                "(10% of current equity) breached"
            )
            return RiskDecision(
                False, 0.0, "daily loss halt"
            )

        if sig.side not in ("yes", "no"):
            return RiskDecision(
                False, 0.0, "invalid side"
            )

        unit_cost = (
            price if sig.side == "yes"
            else 1.0 - price
        )

        if not (0.0 < unit_cost < 1.0):
            return RiskDecision(
                False, 0.0, f"bad price {price}"
            )

        probability = sig.fair_value if sig.side == "yes" else 1.0 - sig.fair_value
        one_contract_fee = taker_fee(unit_cost, 1.0)
        net_edge_after_fee = float(probability) - unit_cost - one_contract_fee
        learning = self.learning(sig.strategy)
        learned_floor = one_contract_fee * float(learning.get("entry_minimum_fee_multiple", 0.0))
        if net_edge_after_fee <= 0:
            return RiskDecision(False, 0.0, "non-positive expected value after taker fee")
        if net_edge_after_fee < learned_floor:
            return RiskDecision(False, 0.0, "adaptive entry filter: validation losses require a stronger fee-adjusted edge")

        contracts = self.size(sig, price)
        if contracts < 1:
            return RiskDecision(
                False, 0.0, "sized to zero (edge/cap)"
            )

        cost = contracts * unit_cost
        _, trade_cap, total_cap = self._limits()

        market_exp = state.market_exposure(
            self.conn, self.mode, sig.ticker
        )
        total_exp = state.total_exposure(
            self.conn, self.mode
        )
        correlated_exp = self._correlated_exposure(sig.ticker)
        correlated_cap = total_cap * CORRELATED_EXPOSURE_FRACTION

        if market_exp + cost > trade_cap + 1e-9:
            return RiskDecision(
                False, 0.0, "3% per-market cap"
            )

        if total_exp + cost > total_cap + 1e-9:
            return RiskDecision(
                False, 0.0, "10% total exposure cap"
            )

        if correlated_exp + cost > correlated_cap + 1e-9:
            return RiskDecision(False, 0.0, "50% correlated-event exposure cap")

        return RiskDecision(True, contracts, "ok")
