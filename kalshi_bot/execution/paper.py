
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
import uuid
from dataclasses import dataclass

from kalshi_bot.api.client import KalshiClient
from kalshi_bot.backtest.fees import maker_fee, taker_fee
from kalshi_bot.execution import state
from kalshi_bot.execution.util import Book, now_iso, parse_orderbook
from kalshi_bot.strategies.base import Signal


MODE = "paper"

PROFIT_ACTIVATION = 0.20
PROFIT_TRAIL = 0.05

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
        log.info(
            "PAPER BUY decision=queued contract=%s side=%s contracts=%.2f "
            "entry_price=%.4f current_price=%s exit_price=n/a fees=estimated-at-fill "
            "net_pnl_after_fees=unrealized reason=limit order waiting for a crossing quote",
            sig.ticker, sig.side, contracts, price,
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

        log.info(
            "PAPER BUY fill contract=%s side=%s contracts=%.2f entry_price=%.4f "
            "current_price=%.4f exit_price=n/a entry_fee=%.4f exit_fee=0.0000 "
            "net_pnl_after_fees=%+.4f reason=%s",
            ticker, side, qty, price, price, fee, -fee,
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
    ) -> list[dict]:
        """Find trailing-profit exits.

        Start trailing at 20 cents net per contract.
        Hold while profit makes new highs.
        Exit after the learned giveback from the peak, even if a fast gap
        crosses break-even; the trail protects the prior peak, not a fixed
        positive-P/L floor.
        """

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

            old_peak = self.profit_peaks.get(
                ticker, float("-inf")
            )

            peak = max(old_peak, current_profit)

            if peak >= self.profit_target:
                self.profit_peaks[ticker] = peak
                state.save_profit_peak(self.conn, ticker, peak)

            if peak < self.profit_target:
                self._log_hold(
                    ticker, position, quote,
                    "net profit is below the 20-cent trailing activation threshold; "
                    "no per-position loss stop is configured; daily-loss protection blocks new entries "
                    "but does not auto-liquidate this existing position",
                    peak=peak,
                )
                continue

            exit_policy = state.exit_policy_learning(
                self.conn, position.get("strategy") or "unknown",
            )
            decline = peak - current_profit

            if decline >= float(exit_policy["giveback_net_per_contract"]):
                quote["peak_profit_per_contract"] = peak
                quote["trailing_decline"] = decline
                quote["exit_learning_policy"] = exit_policy["policy"]
                opportunities.append(quote)
            else:
                self._log_hold(
                    ticker, position, quote,
                    f"trailing protection active; giveback={decline:.4f} below "
                    f"trigger={float(exit_policy['giveback_net_per_contract']):.4f}",
                    peak=peak,
                )

        return opportunities

    @staticmethod
    def _log_hold(ticker: str, position: dict, quote: dict | None, reason: str,
                  *, peak: float | None = None) -> None:
        signed_qty = float(position.get("contracts") or 0.0)
        side = "yes" if signed_qty > 0 else "no"
        yes_basis = float(position.get("avg_price") or 0.0)
        entry_price = yes_basis if side == "yes" else 1.0 - yes_basis
        if quote:
            fees = float(quote.get("entry_fee", 0.0)) + float(quote.get("exit_fee", 0.0))
            net = (float(quote["exit_price"]) - entry_price) * float(quote["contracts"]) - fees
            current_price = f"{float(quote['exit_price']):.4f}"
            exit_price = current_price
        else:
            fees = float(position.get("entry_fee_remaining") or 0.0)
            net = None
            current_price = "unavailable"
            exit_price = "unavailable"
        peak_text = f"{peak:.4f}" if peak is not None and peak != float("-inf") else "not_activated"
        log.info(
            "PAPER HOLD contract=%s side=%s contracts=%.2f entry_price=%.4f current_price=%s "
            "exit_price=%s fees=%.4f net_pnl_after_fees=%s peak_net_per_contract=%s reason=%s",
            ticker, side, abs(signed_qty), entry_price, current_price, exit_price, fees,
            f"{net:+.4f}" if net is not None else "unavailable", peak_text, reason,
        )

    def take_quick_profits(
        self,
        books: dict[str, Book],
    ) -> list[dict]:
        """Close qualifying simulated positions only."""

        closed = []

        for item in self.quick_profit_opportunities(
            books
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

            strategy = (
                item["strategy"] + "_trailing_exit"
            )

            signal = self.conn.execute(
                "SELECT fair_value,market_price,reason,ts FROM bot_signals "
                "WHERE ticker=? AND strategy=? ORDER BY id DESC LIMIT 1",
                (ticker, item["strategy"]),
            ).fetchone()

            state.record_paper_fill_and_cash(
                self.conn, ticker=ticker, strategy=strategy, side=closing_side,
                contracts=qty, price=exit_price, fee=fee,
                order_id=self._new_id(), cash_delta=proceeds,
                signed_yes_contracts=signed_change, yes_price=yes_price,
                trade_outcome={
                    "strategy": item["strategy"],
                    "outcome": "trailing_exit",
                    "details": {
                        "position_opened_at": str(position.get("updated_at") or ""),
                        "exit_timestamp": now_iso(),
                        "entry_price": item["entry_price"],
                        "exit_price": exit_price,
                        "predicted_yes_probability": float(signal["fair_value"]) if signal and signal["fair_value"] is not None else None,
                        "entry_market_price": float(signal["market_price"]) if signal and signal["market_price"] is not None else None,
                        "decision_reason": str(signal["reason"] or "") if signal else "unavailable: no linked signal snapshot",
                        "signal_timestamp": str(signal["ts"] or "") if signal else None,
                        "market_conditions": {"exit": "fee-aware trailing-profit close"},
                    },
                },
            )
            self.cash += proceeds

            self.profit_peaks.pop(ticker, None)
            state.delete_profit_peak(self.conn, ticker)

            log.info(
                "PAPER SELL contract=%s side=%s contracts=%.2f entry_price=%.4f "
                "current_price=%.4f exit_price=%.4f entry_fee=%.4f exit_fee=%.4f "
                "net_pnl_after_fees=%+.4f peak_net_per_contract=%.4f trailing_decline=%.4f reason=%s",
                ticker, item["side"], qty, item["entry_price"], exit_price, exit_price,
                item["entry_fee"], fee,
                (exit_price - item["entry_price"]) * qty - item["entry_fee"] - fee,
                item.get("peak_profit_per_contract", 0.0), item.get("trailing_decline", 0.0),
                f"fee-aware {item.get('exit_learning_policy', 'standard_trailing')} giveback reached",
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
