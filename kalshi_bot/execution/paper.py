
"""Kalshi paper-only trade execution.

Simulates:
- Marketable entries
- Resting limit bids
- Position accounting
- Fees and cash balances
- Trailing-profit exits

No real orders are submitted.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
import datetime as dt
from dataclasses import dataclass
from statistics import pstdev

from kalshi_bot.api.client import KalshiClient
from kalshi_bot.backtest.fees import maker_fee, taker_fee
from kalshi_bot.data.store import decode_market_payload
from kalshi_bot.execution import state
from kalshi_bot.execution.util import (
    Book, market_close_time, now_iso, parse_market_datetime, parse_orderbook,
)
from kalshi_bot.strategies.base import Signal


MODE = "paper"

PROFIT_ACTIVATION = 0.20
PROFIT_TRAIL = 0.05
LOSS_STOP_FRACTION = 0.25
EARLY_PROFIT_NET_BUFFER = 0.01


def adaptive_exit_thresholds(
    entry_price: float, remaining_seconds: float | None,
    recent_net_per_contract: list[float], learned_activation: float = PROFIT_ACTIVATION,
    learned_giveback: float = PROFIT_TRAIL, *, trend_strength: float = 0.0,
    reversal_pressure: float = 0.0, liquidity_factor: float = 1.0,
) -> dict:
    """Keep the 20-cent activation fixed; adapt trailing giveback to conditions.

    A limited remaining payout must not silently lower the activation threshold.
    Positions that cannot reach it still retain independent loss protection and
    fee-aware early exits when live momentum weakens.
    """
    entry_price = min(0.999, max(0.001, float(entry_price)))
    entry_fee = taker_fee(entry_price, 1.0)
    near_certain_exit_fee = taker_fee(0.99, 1.0)
    upside = max(0.0, 1.0 - entry_price - entry_fee - near_certain_exit_fee)
    activation = max(0.01, float(learned_activation))
    changes = [abs(float(b) - float(a)) for a, b in zip(
        recent_net_per_contract, recent_net_per_contract[1:]
    )]
    volatility = pstdev(changes) if len(changes) > 1 else (changes[0] if changes else 0.0)
    giveback = min(0.12, max(0.02, float(learned_giveback) + min(0.04, volatility)))
    trend_strength = min(1.0, max(-1.0, float(trend_strength)))
    reversal_pressure = min(1.0, max(0.0, float(reversal_pressure)))
    liquidity_factor = min(1.0, max(0.0, float(liquidity_factor)))
    # Let an aligned trend breathe. Countertrend evidence and thin executable
    # depth tighten the trail; quotes still determine P/L and any actual close.
    if trend_strength >= 0.35 and reversal_pressure < 0.35:
        giveback = min(0.12, giveback * (1.0 + 0.30 * trend_strength))
    if reversal_pressure >= 0.35:
        giveback = max(0.01, giveback * (1.0 - 0.50 * reversal_pressure))
    if liquidity_factor < 0.50:
        giveback = max(0.01, giveback - 0.02 * (0.50 - liquidity_factor))
    if upside > 0:
        giveback = min(giveback, max(0.01, upside * 0.35))
    if remaining_seconds is not None and remaining_seconds <= 45:
        giveback = min(giveback, 0.02)
    return {
        "activation_net_per_contract": activation,
        "giveback_net_per_contract": giveback,
        "remaining_upside_after_fees": upside,
        "recent_net_volatility": volatility,
        "trend_strength_aligned": trend_strength,
        "reversal_pressure": reversal_pressure,
        "liquidity_factor": liquidity_factor,
        "remaining_seconds": remaining_seconds,
    }

log = logging.getLogger("kalshi_bot.paper")


@dataclass
class RestingOrder:
    order_id: str
    ticker: str
    side: str
    contracts: float
    limit_price: float
    strategy: str


@dataclass
class PaperFill:
    ticker: str
    side: str
    contracts: float
    price: float
    yes_price: float
    fee: float
    resting: bool = False


class PaperExecutor:

    def __init__(
        self,
        client: KalshiClient,
        conn: sqlite3.Connection,
        starting_cash: float = 1000.0,
        profit_target: float = PROFIT_ACTIVATION,
    ):
        self.client = client
        self.conn = conn
        self.mode = MODE

        self.cash = state.recover_paper_cash(conn, starting_cash)

        self.resting = [
            RestingOrder(
                order_id=row["order_id"], ticker=row["ticker"],
                side=row["side"], contracts=float(row["contracts"]),
                limit_price=float(row["limit_price"]), strategy=row["strategy"],
            )
            for row in state.load_resting_orders(conn)
        ]

        self.profit_target = max(
            0.01, float(profit_target)
        )

        # Tracks the highest estimated net profit
        # per contract for each open position.
        self.profit_peaks: dict[str, float] = state.load_profit_peaks(conn)
        self._exit_quote_history: dict[str, list[float]] = {}
        self._last_hold_log: dict[str, tuple[float, str]] = {}

    def _market_log_context(self, ticker: str) -> tuple[str, str]:
        row = self.conn.execute(
            "SELECT m.title,m.raw,s.category AS series_category FROM markets m "
            "LEFT JOIN series s ON s.ticker=m.series_ticker WHERE m.ticker=?", (ticker,),
        ).fetchone()
        if not row:
            return "unknown", ticker
        try:
            market = decode_market_payload(row["raw"])
        except (TypeError, ValueError, json.JSONDecodeError):
            market = {}
        category = (market.get("_paper_category") or market.get("category")
                    or row["series_category"] or "unknown")
        return str(category), str(row["title"] or market.get("title") or ticker)[:120]

    def _seconds_to_close(self, ticker: str) -> float | None:
        row = self.conn.execute(
            "SELECT close_time,expiration_time,raw FROM markets WHERE ticker=?", (ticker,),
        ).fetchone()
        if not row:
            return None
        try:
            payload = decode_market_payload(row["raw"])
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = {}
        close_time = row["close_time"] or market_close_time(payload)
        close = parse_market_datetime(close_time)
        if close is None and row["expiration_time"]:
            close = parse_market_datetime(row["expiration_time"])
        if close is None:
            return None
        return (close - dt.datetime.now(dt.UTC)).total_seconds()

    def _position_opened_at(self, ticker: str, position: dict) -> str:
        return state.position_opened_at(self.conn, ticker, MODE) or str(position.get("updated_at") or "")

    def _held_seconds(self, ticker: str, position: dict) -> float | None:
        try:
            opened = dt.datetime.fromisoformat(self._position_opened_at(ticker, position).replace("Z", "+00:00"))
            if opened.tzinfo is None:
                opened = opened.replace(tzinfo=dt.UTC)
            return max(0.0, (dt.datetime.now(dt.UTC) - opened).total_seconds())
        except (TypeError, ValueError):
            return None

    def _new_id(self) -> str:
        # A process-local counter repeats after Railway restarts; UUIDs keep
        # marketable fills unique across every persisted run.
        return f"paper-{uuid.uuid4()}"

    def _reserved_cash(
        self,
        exclude: RestingOrder | None = None,
    ) -> float:
        reserved = 0.0

        for order in self.resting:
            if order is exclude:
                continue

            price = (
                order.limit_price
                if order.side == "yes"
                else 1.0 - order.limit_price
            )

            reserved += (
                order.contracts * price
                + taker_fee(
                    price, order.contracts
                )
            )

        return reserved

    def _can_afford(
        self,
        cost: float,
        exclude: RestingOrder | None = None,
    ) -> bool:
        return cost <= max(
            0.0,
            self.cash - self._reserved_cash(exclude),
        )

    async def execute(
        self,
        sig: Signal,
        contracts: float,
        book: Book | None = None,
    ) -> PaperFill | None:

        if contracts < 1:
            return None

        if sig.side not in ("yes", "no"):
            return None
        if any(o.ticker == sig.ticker and o.side == sig.side for o in self.resting):
            return None

        if book is None:
            book = parse_orderbook(
                await self.client.get_orderbook(
                    sig.ticker
                )
            )

        if sig.side == "yes":
            level = book.asks[0] if book.asks else None
            marketable = (
                level is not None
                and (
                    sig.limit_price is None
                    or level[0] <= sig.limit_price
                )
            )
        else:
            level = book.bids[0] if book.bids else None
            marketable = (
                level is not None
                and (
                    sig.limit_price is None
                    or level[0] >= sig.limit_price
                )
            )

        if marketable:
            yes_price, available = level
            qty = min(contracts, available)

            if qty < 1:
                return None

            price = (
                yes_price
                if sig.side == "yes"
                else 1.0 - yes_price
            )

            cost = (
                qty * price
                + taker_fee(price, qty)
            )

            if not self._can_afford(cost):
                return None

            return self._fill(
                sig.ticker,
                sig.side,
                qty,
                yes_price,
                sig.strategy,
                taker=True,
            )

        if sig.limit_price is None:
            return None

        if not 0 < sig.limit_price < 1:
            return None

        price = (
            sig.limit_price
            if sig.side == "yes"
            else 1.0 - sig.limit_price
        )

        cost = (
            contracts * price
            + taker_fee(price, contracts)
        )

        if not self._can_afford(cost):
            return None

        order = RestingOrder(
            order_id=f"paper-rest-{uuid.uuid4()}",
            ticker=sig.ticker,
            side=sig.side,
            contracts=contracts,
            limit_price=sig.limit_price,
            strategy=sig.strategy,
        )

        self.resting.append(order)
        state.save_resting_order(self.conn, {
            "order_id": order.order_id, "ticker": order.ticker,
            "side": order.side, "contracts": order.contracts,
            "limit_price": order.limit_price, "strategy": order.strategy,
        })

        current_yes_price = book.best_ask if sig.side == "yes" else book.best_bid
        current_price = (current_yes_price if sig.side == "yes" else
                         1.0 - current_yes_price if current_yes_price is not None else None)
        category, name = self._market_log_context(sig.ticker)
        log.info(
            "PAPER BUY decision=queued contract=%s category=%s name=%r side=%s contracts=%.2f "
            "entry_price=%.4f current_price=%s exit_price=n/a fees=estimated-at-fill "
            "net_pnl_after_fees=unrealized reason=limit order waiting for a crossing quote",
            sig.ticker, category, name, sig.side, contracts, price,
            f"{current_price:.4f}" if current_price is not None else "unavailable",
        )

        return PaperFill(
            sig.ticker,
            sig.side,
            contracts,
            0.0,
            sig.limit_price,
            0.0,
            resting=True,
        )

    def check_resting(
        self,
        books: dict[str, Book],
        active_tickers: set[str] | None = None,
    ) -> list[PaperFill]:

        fills = []
        remaining = []

        for order in self.resting:
            already_filled = self.conn.execute(
                "SELECT 1 FROM bot_fills WHERE mode='paper' AND order_id=? LIMIT 1",
                (order.order_id,),
            ).fetchone()
            if already_filled:
                # Legacy recovery from an order committed before its pending
                # row was removed. Never charge or position it twice.
                state.delete_resting_order(self.conn, order.order_id)
                continue
            if active_tickers is not None and order.ticker not in active_tickers:
                state.delete_resting_order(self.conn, order.order_id)
                continue
            book = books.get(order.ticker)

            if book is None:
                remaining.append(order)
                continue

            if order.side == "yes":
                level = book.asks[0] if book.asks else None
                crossed = (
                    level is not None
                    and level[0] <= order.limit_price
                )
            else:
                level = book.bids[0] if book.bids else None
                crossed = (
                    level is not None
                    and level[0] >= order.limit_price
                )

            if not crossed:
                remaining.append(order)
                continue

            _, available = level
            qty = min(order.contracts, available)

            if qty < 1:
                remaining.append(order)
                continue

            price = (
                order.limit_price
                if order.side == "yes"
                else 1.0 - order.limit_price
            )

            cost = (
                qty * price
                + maker_fee(price, qty)
            )

            if not self._can_afford(
                cost, exclude=order
            ):
                remaining.append(order)
                continue

            fills.append(
                self._fill(
                    order.ticker,
                    order.side,
                    qty,
                    order.limit_price,
                    order.strategy,
                    taker=False,
                    order_id=order.order_id,
                    resting_remaining_contracts=order.contracts - qty,
                )
            )

            leftover = order.contracts - qty

            if leftover >= 1:
                order.contracts = leftover
                remaining.append(order)
                state.save_resting_order(self.conn, {
                    "order_id": order.order_id, "ticker": order.ticker,
                    "side": order.side, "contracts": order.contracts,
                    "limit_price": order.limit_price, "strategy": order.strategy,
                })
            else:
                state.delete_resting_order(self.conn, order.order_id)

        self.resting = remaining
        return fills

    def _fill(
        self,
        ticker: str,
        side: str,
        qty: float,
        yes_price: float,
        strategy: str,
        taker: bool,
        order_id: str = "",
        resting_remaining_contracts: float | None = None,
    ) -> PaperFill:

        price = (
            yes_price
            if side == "yes"
            else round(1.0 - yes_price, 4)
        )

        fee = (
            taker_fee(price, qty)
            if taker
            else maker_fee(price, qty)
        )

        cost = qty * price + fee
        signed_qty = qty if side == "yes" else -qty
        state.record_paper_fill_and_cash(
            self.conn, ticker=ticker, strategy=strategy, side=side,
            contracts=qty, price=price, fee=fee,
            order_id=order_id or self._new_id(), cash_delta=-cost,
            signed_yes_contracts=signed_qty, yes_price=yes_price,
            resting_remaining_contracts=resting_remaining_contracts,
        )
        self.cash -= cost

        # A new entry changes the average cost basis.
        self.profit_peaks.pop(ticker, None)
        # The fill transaction removed the persisted peak atomically.

        category, name = self._market_log_context(ticker)
        log.info(
            "PAPER BUY fill contract=%s category=%s name=%r side=%s contracts=%.2f entry_price=%.4f "
            "current_price=%.4f exit_price=n/a entry_fee=%.4f exit_fee=0.0000 "
            "net_pnl_after_fees=%+.4f reason=%s",
            ticker, category, name, side, qty, price, price, fee, -fee,
            "marketable order filled" if taker else "resting limit order filled",
        )

        return PaperFill(
            ticker,
            side,
            qty,
            price,
            yes_price,
            fee,
        )

    def _exit_quote(
        self,
        ticker: str,
        position: dict,
        book: Book,
    ) -> dict | None:

        signed_qty = float(position["contracts"])

        if signed_qty == 0:
            return None

        is_yes = signed_qty > 0

        if is_yes:
            if not book.bids:
                return None

            yes_price, available = book.bids[0]
            exit_price = yes_price
            entry_price = float(
                position["avg_price"]
            )

        else:
            if not book.asks:
                return None

            yes_price, available = book.asks[0]
            exit_price = 1.0 - yes_price
            entry_price = (
                1.0 - float(position["avg_price"])
            )

        qty = min(abs(signed_qty), available)

        if qty < 1:
            return None

        # Use the recorded entry-fee basis so maker fills and partial closes
        # are not repriced as hypothetical taker entries.
        total_entry_fees = position.get("entry_fee_remaining")
        if total_entry_fees is None:
            entry_fee = taker_fee(entry_price, qty)
        else:
            entry_fee = float(total_entry_fees or 0.0) * qty / abs(signed_qty)
        exit_fee = taker_fee(exit_price, qty)

        net_profit = (
            (exit_price - entry_price) * qty
            - entry_fee
            - exit_fee
        )

        return {
            "ticker": ticker,
            "side": "yes" if is_yes else "no",
            "contracts": qty,
            "yes_price": yes_price,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "entry_fee": entry_fee,
            "exit_fee": exit_fee,
            "estimated_net_profit": net_profit,
            "profit_per_contract": net_profit / qty,
            "strategy": (
                position.get("strategy")
                or "quick_profit"
            ),
        }

    def quick_profit_opportunities(
        self,
        books: dict[str, Book],
        market_conditions: dict[str, dict] | None = None,
    ) -> list[dict]:
        """Find fee-aware protective and profit-taking exits."""

        opportunities = []
        positions = state.get_positions(
            self.conn, MODE
        )

        for ticker in list(self.profit_peaks):
            if ticker not in positions:
                self.profit_peaks.pop(ticker, None)

        for ticker, position in positions.items():
            book = books.get(ticker)

            if book is None:
                self._log_hold(ticker, position, None, "no fresh order book was available")
                continue

            quote = self._exit_quote(
                ticker, position, book
            )

            if quote is None:
                self._log_hold(ticker, position, None, "no executable liquidation-side liquidity")
                continue

            current_profit = quote[
                "profit_per_contract"
            ]
            history = self._exit_quote_history.setdefault(ticker, [])
            history.append(current_profit)
            del history[:-4]

            old_peak = self.profit_peaks.get(
                ticker, float("-inf")
            )

            peak = max(old_peak, current_profit)

            exit_policy = state.exit_policy_learning(
                self.conn, position.get("strategy") or "unknown",
            )
            conditions = (market_conditions or {}).get(ticker) or {}
            exit_thresholds = adaptive_exit_thresholds(
                quote["entry_price"], self._seconds_to_close(ticker), history,
                learned_activation=self.profit_target,
                learned_giveback=float(exit_policy["giveback_net_per_contract"]),
                trend_strength=conditions.get("trend_strength_aligned", 0.0),
                reversal_pressure=conditions.get("reversal_pressure", 0.0),
                liquidity_factor=conditions.get("liquidity_factor", 1.0),
            )
            activation = float(exit_thresholds["activation_net_per_contract"])
            giveback_trigger = float(exit_thresholds["giveback_net_per_contract"])
            quote["exit_thresholds"] = exit_thresholds
            if peak >= activation:
                self.profit_peaks[ticker] = peak
                state.save_profit_peak(self.conn, ticker, peak)

            # A loss cap is derived from the actual entry cost basis and includes
            # both entry and estimated liquidation fees in current_profit.
            loss_limit = max(0.02, quote["entry_price"] * LOSS_STOP_FRACTION)
            if quote["entry_price"] >= 0.85:
                loss_limit = min(loss_limit, 0.08)
            if current_profit <= -loss_limit:
                quote.update({
                    "exit_reason_code": "loss_protection_exit",
                    "exit_reason": f"fee-aware loss reached {current_profit:.4f}/contract; limit=-{loss_limit:.4f}",
                    "loss_limit_per_contract": loss_limit,
                    "exit_learning_policy": exit_policy["policy"],
                })
                opportunities.append(quote)
                continue

            if peak < activation:
                weakening = (
                    len(history) >= 4
                    and all(history[index] > history[index + 1] for index in range(len(history) - 1))
                )
                recent_decline = max(history[-4:-1]) - current_profit if len(history) >= 4 else 0.0
                early_trigger = max(0.02, min(0.05, float(exit_policy["giveback_net_per_contract"]) / 2.0))
                if (weakening and current_profit >= EARLY_PROFIT_NET_BUFFER
                        and recent_decline >= early_trigger):
                    quote.update({
                        "exit_reason_code": "adaptive_profit_exit",
                        "exit_reason": f"net profit remains positive and quote weakened by {recent_decline:.4f}/contract",
                        "trailing_decline": recent_decline,
                        "exit_learning_policy": exit_policy["policy"],
                    })
                    opportunities.append(quote)
                    continue
                self._log_hold(
                    ticker, position, quote,
                    f"net profit is below adaptive trailing activation={activation:.4f}/contract "
                    f"(base ceiling={self.profit_target:.4f}, remaining upside after fees="
                    f"{exit_thresholds['remaining_upside_after_fees']:.4f}, "
                    f"seconds_to_close={exit_thresholds['remaining_seconds']}); "
                    f"individual loss stop=-{loss_limit:.4f}/contract; "
                    f"weakening-profit exit requires {early_trigger:.4f} giveback and positive net",
                    peak=peak,
                )
                continue

            decline = peak - current_profit

            if decline >= giveback_trigger:
                quote["peak_profit_per_contract"] = peak
                quote["trailing_decline"] = decline
                quote["exit_learning_policy"] = exit_policy["policy"]
                quote["exit_reason_code"] = "trailing_exit"
                quote["exit_reason"] = f"fee-aware trailing giveback {decline:.4f} reached trigger"
                opportunities.append(quote)
            else:
                self._log_hold(
                    ticker, position, quote,
                    f"trailing protection active; giveback={decline:.4f} below "
                    f"adaptive trigger={giveback_trigger:.4f}; "
                    f"recent_volatility={exit_thresholds['recent_net_volatility']:.4f}; "
                    f"seconds_to_close={exit_thresholds['remaining_seconds']}",
                    peak=peak,
                )

        return opportunities

    def _log_hold(self, ticker: str, position: dict, quote: dict | None, reason: str,
                  *, peak: float | None = None) -> None:
        signed_qty = float(position.get("contracts") or 0.0)
        side = "yes" if signed_qty > 0 else "no"
        yes_basis = float(position.get("avg_price") or 0.0)
        entry_price = yes_basis if side == "yes" else 1.0 - yes_basis
        if quote:
            fees = float(quote.get("entry_fee", 0.0)) + float(quote.get("exit_fee", 0.0))
            net = (float(quote["exit_price"]) - entry_price) * float(quote["contracts"]) - fees
            marked_contracts = float(quote.get("contracts") or 0.0)
            current_price = f"{float(quote['exit_price']):.4f}"
            exit_price = current_price
        else:
            fees = float(position.get("entry_fee_remaining") or 0.0)
            net = None
            marked_contracts = 0.0
            current_price = "unavailable"
            exit_price = "unavailable"
        stop_per_contract = max(0.02, entry_price * LOSS_STOP_FRACTION)
        if entry_price >= 0.85:
            stop_per_contract = min(stop_per_contract, 0.08)
        stop_total = stop_per_contract * abs(signed_qty)
        peak_text = f"{peak:.4f}" if peak is not None and peak != float("-inf") else "not_activated"
        now = time.monotonic()
        previous = self._last_hold_log.get(ticker)
        if previous and previous[1] == reason and now - previous[0] < 30.0:
            return
        self._last_hold_log[ticker] = (now, reason)
        category, name = self._market_log_context(ticker)
        held = self._held_seconds(ticker, position)
        log.info(
            "PAPER HOLD contract=%s category=%s name=%r side=%s contracts=%.2f entry_price=%.4f current_price=%s "
            "exit_price=%s fees=%.4f net_pnl_after_fees_total=%s net_pnl_after_fees_per_contract=%s "
            "loss_stop_per_contract=-%.4f loss_stop_total=-%.4f marked_contracts=%.2f "
            "held_seconds=%s peak_net_per_contract=%s reason=%s",
            ticker, category, name, side, abs(signed_qty), entry_price, current_price, exit_price, fees,
            f"{net:+.4f}" if net is not None else "unavailable",
            f"{net / marked_contracts:+.4f}" if net is not None and marked_contracts > 0 else "unavailable",
            stop_per_contract, stop_total, marked_contracts,
            f"{held:.1f}" if held is not None else "unavailable", peak_text, reason,
        )

    def take_quick_profits(
        self,
        books: dict[str, Book],
        market_conditions: dict[str, dict] | None = None,
    ) -> list[dict]:
        """Close qualifying simulated positions only."""

        closed = []

        for item in self.quick_profit_opportunities(
            books, market_conditions,
        ):
            ticker = item["ticker"]
            position = state.get_positions(
                self.conn, MODE
            ).get(ticker)

            if position is None:
                continue

            signed_qty = float(
                position["contracts"]
            )

            qty = item["contracts"]

            if abs(signed_qty) < qty:
                continue

            yes_price = item["yes_price"]
            exit_price = item["exit_price"]
            fee = item["exit_fee"]

            proceeds = qty * exit_price - fee

            closing_side = (
                "no" if signed_qty > 0 else "yes"
            )

            signed_change = (
                -qty if signed_qty > 0 else qty
            )

            outcome = item.get("exit_reason_code", "trailing_exit")
            strategy = item["strategy"] + f"_{outcome}"

            signal = self.conn.execute(
                "SELECT fair_value,market_price,reason,ts FROM bot_signals "
                "WHERE ticker=? AND strategy=? ORDER BY id DESC LIMIT 1",
                (ticker, item["strategy"]),
            ).fetchone()
            category, _market_name = self._market_log_context(ticker)

            state.record_paper_fill_and_cash(
                self.conn, ticker=ticker, strategy=strategy, side=closing_side,
                contracts=qty, price=exit_price, fee=fee,
                order_id=self._new_id(), cash_delta=proceeds,
                signed_yes_contracts=signed_change, yes_price=yes_price,
                trade_outcome={
                    "strategy": item["strategy"],
                    "outcome": outcome,
                    "details": {
                        "position_opened_at": self._position_opened_at(ticker, position),
                        "exit_timestamp": now_iso(),
                        "entry_price": item["entry_price"],
                        "entry_contract_price": item["entry_price"],
                        "exit_price": exit_price,
                        "market_category": category,
                        "predicted_yes_probability": float(signal["fair_value"]) if signal and signal["fair_value"] is not None else None,
                        "entry_market_price": float(signal["market_price"]) if signal and signal["market_price"] is not None else None,
                        "decision_reason": str(signal["reason"] or "") if signal else "unavailable: no linked signal snapshot",
                        "signal_timestamp": str(signal["ts"] or "") if signal else None,
                        "market_conditions": {"exit": item.get("exit_reason", "fee-aware close")},
                    },
                },
            )
            self.cash += proceeds

            self.profit_peaks.pop(ticker, None)
            state.delete_profit_peak(self.conn, ticker)
            self._exit_quote_history.pop(ticker, None)
            self._last_hold_log.pop(ticker, None)

            net_pnl = (exit_price - item["entry_price"]) * qty - item["entry_fee"] - fee
            category, name = self._market_log_context(ticker)
            held = self._held_seconds(ticker, position)
            log.info(
                "PAPER SELL contract=%s category=%s name=%r side=%s contracts=%.2f entry_price=%.4f "
                "current_price=%.4f exit_price=%.4f entry_fee=%.4f exit_fee=%.4f "
                "net_pnl_after_fees=%+.4f held_seconds=%s reason=%s",
                ticker, category, name, item["side"], qty, item["entry_price"], exit_price, exit_price,
                item["entry_fee"], fee, net_pnl,
                f"{held:.1f}" if held is not None else "unavailable", item.get("exit_reason", outcome),
            )
            log.info(
                "PAPER %s contract=%s category=%s net_pnl_after_fees=%+.4f reason=%s",
                "PROFIT" if net_pnl > 0 else "LOSS" if net_pnl < 0 else "FLAT",
                ticker, category, net_pnl, outcome,
            )

            closed.append({
                **item,
                "cash_proceeds": proceeds,
                "status": "paper_closed",
            })

        return closed

    def snapshot_equity(
        self,
        marks: dict[str, float],
    ) -> float:
        """Record cash plus correctly sided open-position marks and audit data."""
        diagnostics = state.paper_accounting_diagnostics(self.conn, self.cash, marks)
        exposure = state.total_exposure(
            self.conn, MODE
        )
        equity = float(diagnostics["equity"])
        state.record_equity(
            self.conn,
            MODE,
            self.cash,
            exposure,
            equity,
        )
        state.set_status(
            self.conn, "paper_accounting_diagnostics",
            json.dumps(diagnostics, sort_keys=True),
        )

        return equity
