"""Paper-only relative momentum using persistent, same-event 1-minute candles.

The scanner records quotes for every tracked contract. This strategy only
acts in explicitly labeled 15-minute markets when the contract and its event
siblings move together, with the candidate showing additional momentum. Its
small probability adjustment is an experimental paper signal, not a proven
fair-value model; persisted outcomes feed the risk learner.
"""

from __future__ import annotations

from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.strategies.base import Context, MarketState, Signal, Strategy


class CrossMarketCandles(Strategy):
    name = "cross_market_candles"

    def __init__(
        self,
        lookback_minutes: int = 4,
        min_move: float = 0.025,
        min_relative_move: float = 0.015,
        min_net_edge: float = 0.015,
        max_spread: float = 0.04,
        contracts: int = 10,
    ):
        self.lookback_minutes = lookback_minutes
        self.min_move = min_move
        self.min_relative_move = min_relative_move
        self.min_net_edge = min_net_edge
        self.max_spread = max_spread
        self.contracts = contracts

    @staticmethod
    def _change(rows: list[dict], now_ts: int, lookback: int) -> float | None:
        if len(rows) < 3:
            return None
        current = rows[-1]
        cutoff = now_ts - lookback * 60
        prior = next((r for r in rows if int(r["end_ts"]) <= cutoff), None)
        if prior is None or current["close"] is None:
            return None
        return float(current["close"]) - float(prior["close"])

    def generate_signals(self, state: MarketState, ctx: Context) -> list[Signal]:
        if ctx.positions.get(state.ticker) or state.yes_bid is None or state.yes_ask is None:
            return []
        if state.meta.get("_paper_market_type") != "15_minute":
            return []
        if state.spread is None or not 0 < state.spread <= self.max_spread:
            return []

        event = state.meta.get("event_ticker") or ""
        if not event:
            return []
        now_ts = int(state.ts.timestamp()) // 60 * 60
        own_rows = ctx.market_candles.get(state.ticker, [])
        own_move = self._change(own_rows, now_ts, self.lookback_minutes)
        if own_move is None:
            return []

        sibling_moves = []
        for ticker, rows in ctx.market_candles.items():
            if ticker == state.ticker or len(rows) < 3:
                continue
            if rows[-1].get("event_ticker") != event:
                continue
            if now_ts - int(rows[-1]["end_ts"]) > 120:
                continue
            change = self._change(rows, now_ts, self.lookback_minutes)
            if change is not None:
                sibling_moves.append(change)
        if not sibling_moves:
            return []
        sibling_mean = sum(sibling_moves) / len(sibling_moves)
        mid = state.mid
        if mid is None:
            return []

        if (own_move >= self.min_move
                and sibling_mean > 0
                and own_move - sibling_mean >= self.min_relative_move):
            fair_yes = min(0.99, max(mid + 0.03, state.yes_ask + 0.015))
            edge = fair_yes - state.yes_ask - taker_fee(state.yes_ask, 1)
            if edge >= self.min_net_edge:
                return [Signal(
                    ticker=state.ticker, side="yes", contracts=self.contracts,
                    fair_value=fair_yes,
                    reason=(f"cross-candle YES own={own_move:+.3f} "
                            f"siblings={sibling_mean:+.3f}"),
                    strategy=self.name,
                )]

        if (own_move <= -self.min_move
                and sibling_mean < 0
                and sibling_mean - own_move >= self.min_relative_move):
            no_price = 1.0 - state.yes_bid
            fair_yes = max(0.01, min(mid - 0.03, state.yes_bid - 0.015))
            edge = (1.0 - fair_yes) - no_price - taker_fee(no_price, 1)
            if edge >= self.min_net_edge:
                return [Signal(
                    ticker=state.ticker, side="no", contracts=self.contracts,
                    fair_value=fair_yes,
                    reason=(f"cross-candle NO own={own_move:+.3f} "
                            f"siblings={sibling_mean:+.3f}"),
                    strategy=self.name,
                )]
        return []
