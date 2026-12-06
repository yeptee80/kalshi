"""Paper-only relative momentum using completed, same-event 1-minute candles.

This runs across supported contract durations. Crypto siblings can be matched
across their separate event IDs only when their contract interval is identical.
Candlestick evidence can veto an opposing signal; it does not invent edge.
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

    @staticmethod
    def _crypto_window(market: dict, ticker: str) -> str | None:
        """Identify a crypto 15-minute interval across separate event IDs.

        Kalshi lists each asset's 15-minute contract under its own event. Their
        ticker's second segment is the shared interval token (for example,
        ``26DEC060700``). Compare those markets only when that token matches.
        """
        series = str(market.get("series_ticker") or ticker.split("-", 1)[0]).upper()
        category = str(market.get("_paper_category") or market.get("category") or "").lower()
        if market.get("_paper_market_type") != "15_minute" and "15M" not in series:
            return None
        if category and "crypto" not in category:
            return None
        parts = ticker.split("-")
        if len(parts) < 3 or "15M" not in series:
            return None
        return parts[1]

    def generate_signals(self, state: MarketState, ctx: Context) -> list[Signal]:
        if ctx.positions.get(state.ticker) or state.yes_bid is None or state.yes_ask is None:
            return []
        if state.spread is None or not 0 < state.spread <= self.max_spread:
            return []

        event = state.meta.get("event_ticker") or ""
        crypto_window = self._crypto_window(state.meta, state.ticker)
        if not event and crypto_window is None:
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
            same_event = bool(event and rows[-1].get("event_ticker") == event)
            sibling_market = rows[-1]
            same_crypto_window = (
                crypto_window is not None
                and self._crypto_window(sibling_market, ticker) == crypto_window
            )
            if not (same_event or same_crypto_window):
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
            features = state.meta.get("_paper_intelligence") or {}
            # Do not chase a move into a strong, contemporaneous reversal.
            # Pattern evidence is informational until enough resolved samples
            # validate a learned weight; this conservative veto only suppresses
            # a clearly conflicting signal.
            if (float(features.get("candle_bearish_score") or 0.0) >= 0.70
                    and float(features.get("candle_bullish_score") or 0.0) <= 0.20):
                return []
            if (float(features.get("spot_candle_bearish_score") or 0.0) >= 0.85
                    and float(features.get("spot_candle_bullish_score") or 0.0) <= 0.15):
                return []
            fair_yes = min(0.99, max(mid + 0.03, state.yes_ask + 0.015))
            edge = fair_yes - state.yes_ask - taker_fee(state.yes_ask, 1)
            if edge + 1e-9 >= self.min_net_edge:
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
            features = state.meta.get("_paper_intelligence") or {}
            if (float(features.get("candle_bullish_score") or 0.0) >= 0.70
                    and float(features.get("candle_bearish_score") or 0.0) <= 0.20):
                return []
            if (float(features.get("spot_candle_bullish_score") or 0.0) >= 0.85
                    and float(features.get("spot_candle_bearish_score") or 0.0) <= 0.15):
                return []
            no_price = 1.0 - state.yes_bid
            fair_yes = max(0.01, min(mid - 0.03, state.yes_bid - 0.015))
            edge = (1.0 - fair_yes) - no_price - taker_fee(no_price, 1)
            if edge + 1e-9 >= self.min_net_edge:
                return [Signal(
                    ticker=state.ticker, side="no", contracts=self.contracts,
                    fair_value=fair_yes,
                    reason=(f"cross-candle NO own={own_move:+.3f} "
                            f"siblings={sibling_mean:+.3f}"),
                    strategy=self.name,
                )]
        return []
