"""Paper-only relative momentum using completed, same-event 1-minute candles.

This runs across supported contract durations. Crypto siblings can be matched
across their separate event IDs only when their contract interval is identical.
Candlestick evidence can veto an opposing signal; it does not invent edge.
"""

from __future__ import annotations

from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.strategies.base import Context, MarketState, Signal, Strategy


# Directional binary price contracts are comparable over the same interval.
# Multi-outcome "which crypto leads" events are not price-direction siblings.
DIRECTIONAL_CRYPTO_15M_SERIES = frozenset(
    f"KX{symbol}15M" for symbol in ("BTC", "ETH", "SOL", "ZEC", "XRP", "DOGE", "ADA", "BNB", "HYPE", "NEAR")
)


def directional_crypto_series(market: dict, ticker: str) -> str | None:
    series = str(market.get("series_ticker") or ticker.split("-", 1)[0]).upper()
    return series if series in DIRECTIONAL_CRYPTO_15M_SERIES else None


class CrossMarketCandles(Strategy):
    name = "cross_market_candles"
    collect_pre_fee_candidates = False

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
        self.exact_lookback = False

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
    def _exact_change(rows: list[dict], now_ts: int, lookback: int) -> float | None:
        """Measure the requested horizon from the latest completed minute bar.

        Stored candle timestamps are minute starts. Never use an incomplete
        current bar, a stale endpoint or the oldest arbitrary historical bar.
        """
        completed = [row for row in rows
                     if int(row.get("period_minutes") or 1) == 1
                     and row.get("close") is not None
                     and int(row["end_ts"]) + 60 <= now_ts]
        if len(completed) < 3:
            return None
        current = max(completed, key=lambda row: int(row["end_ts"]))
        current_ts = int(current["end_ts"])
        if now_ts - current_ts > 120:
            return None
        cutoff = current_ts - lookback * 60
        prior_rows = [row for row in completed if cutoff - 60 <= int(row["end_ts"]) <= cutoff]
        if not prior_rows:
            return None
        prior = max(prior_rows, key=lambda row: int(row["end_ts"]))
        return float(current["close"]) - float(prior["close"])

    def _measured_change(self, rows: list[dict], now_ts: int, lookback: int) -> float | None:
        if self.exact_lookback:
            return self._exact_change(rows, now_ts, lookback)
        return self._change(rows, now_ts, lookback)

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

    def _comparison_window(self, market: dict, ticker: str) -> str | None:
        # Original uses exact completed-bar windows; only comparable direct
        # price contracts can contribute to its cross-asset direction evidence.
        # Retain the legacy comparison behavior for the retired copies.
        if self.exact_lookback and directional_crypto_series(market, ticker) is None:
            return None
        return self._crypto_window(market, ticker)

    @staticmethod
    def _technical_veto(features: dict, side: str) -> str | None:
        """Veto only clear countertrend, exhaustion, or volatility conflicts."""
        bullish = float(features.get("candle_bullish_score") or 0.0)
        bearish = float(features.get("candle_bearish_score") or 0.0)
        if side == "yes" and bearish >= 0.70 and bullish <= 0.20:
            return "market candles show strong bearish reversal"
        if side == "no" and bullish >= 0.70 and bearish <= 0.20:
            return "market candles show strong bullish reversal"

        for prefix, rsi_key in (("candle", "candle_rsi_14"),
                                ("spot_candle", "spot_rsi_14")):
            rsi = features.get(rsi_key)
            trend = features.get(f"{prefix}_ma_trend_strength")
            adx = features.get(f"{prefix}_adx_14")
            atr_pct = features.get(f"{prefix}_atr_pct")
            bb = features.get(f"{prefix}_bollinger_position")
            resistance = features.get("candle_resistance_distance") if prefix == "candle" else None
            support = features.get("candle_support_distance") if prefix == "candle" else None
            if side == "yes" and rsi is not None and bb is not None and float(rsi) >= 78 and float(bb) >= 0.98:
                return f"{prefix} momentum is exhausted near the upper Bollinger band"
            if side == "no" and rsi is not None and bb is not None and float(rsi) <= 22 and float(bb) <= 0.02:
                return f"{prefix} momentum is exhausted near the lower Bollinger band"
            if (trend is not None and adx is not None and float(adx) >= 30
                    and ((side == "yes" and float(trend) < -0.002)
                         or (side == "no" and float(trend) > 0.002))):
                return f"{prefix} strong trend opposes the proposed side"
            if atr_pct is not None and float(atr_pct) >= 0.08:
                return f"{prefix} volatility is too high for the current edge estimate"
            if side == "yes" and resistance is not None and float(resistance) <= 0.005:
                return "market price is at recent resistance"
            if side == "no" and support is not None and float(support) <= 0.005:
                return "market price is at recent support"
        return None

    def generate_signals(self, state: MarketState, ctx: Context) -> list[Signal]:
        if ctx.positions.get(state.ticker):
            return []
        if (state.spread is not None
                and not 0 < state.spread <= self.max_spread):
            return []
        if state.yes_bid is None and state.yes_ask is None:
            return []

        event = state.meta.get("event_ticker") or ""
        crypto_window = self._comparison_window(state.meta, state.ticker)
        if not event and crypto_window is None:
            return []
        now_ts = int(state.ts.timestamp()) // 60 * 60
        own_rows = ctx.market_candles.get(state.ticker, [])
        own_move = self._measured_change(own_rows, now_ts, self.lookback_minutes)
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
                and self._comparison_window(sibling_market, ticker) == crypto_window
            )
            if not (same_event or same_crypto_window):
                continue
            if now_ts - int(rows[-1]["end_ts"]) > 120:
                continue
            change = self._measured_change(rows, now_ts, self.lookback_minutes)
            if change is not None:
                sibling_moves.append(change)
        if not sibling_moves:
            return []
        sibling_mean = sum(sibling_moves) / len(sibling_moves)
        mid = state.mid
        if mid is None or (self.exact_lookback and (state.yes_bid is None or state.yes_ask is None)):
            # MarketState.mid falls back to a catalog last trade when a side
            # is missing. Original must instead anchor to the fresh quote.
            mid = state.yes_bid if state.yes_bid is not None else state.yes_ask

        if (state.yes_ask is not None
                and own_move >= self.min_move
                and sibling_mean > 0
                and own_move - sibling_mean >= self.min_relative_move):
            features = state.meta.get("_paper_intelligence") or {}
            veto = self._technical_veto(features, "yes")
            if veto:
                features["candlestick_decision_veto"] = veto
                return []
            fair_yes = min(0.99, max(mid + 0.03, state.yes_ask + 0.015))
            edge = fair_yes - state.yes_ask - taker_fee(state.yes_ask, 1)
            if self.collect_pre_fee_candidates or edge + 1e-9 >= self.min_net_edge:
                return [Signal(
                    ticker=state.ticker, side="yes", contracts=self.contracts,
                    fair_value=fair_yes,
                    reason=(f"cross-candle YES own={own_move:+.3f} "
                            f"siblings={sibling_mean:+.3f}; candlestick/indicator conflict clear"),
                    strategy=self.name,
                )]

        if (state.yes_bid is not None
                and own_move <= -self.min_move
                and sibling_mean < 0
                and sibling_mean - own_move >= self.min_relative_move):
            features = state.meta.get("_paper_intelligence") or {}
            veto = self._technical_veto(features, "no")
            if veto:
                features["candlestick_decision_veto"] = veto
                return []
            no_price = 1.0 - state.yes_bid
            fair_yes = max(0.01, min(mid - 0.03, state.yes_bid - 0.015))
            edge = (1.0 - fair_yes) - no_price - taker_fee(no_price, 1)
            if self.collect_pre_fee_candidates or edge + 1e-9 >= self.min_net_edge:
                return [Signal(
                    ticker=state.ticker, side="no", contracts=self.contracts,
                    fair_value=fair_yes,
                    reason=(f"cross-candle NO own={own_move:+.3f} "
                            f"siblings={sibling_mean:+.3f}; candlestick/indicator conflict clear"),
                    strategy=self.name,
                )]
        return []


class CrossMarketCandleEarlyResearch(CrossMarketCandles):
    """Original-only 50–80c pre-fee observations, never funded entries.

    These are hypothetical directional examples, not a validated strategy.
    Existing experiment execution and outcome verification remain mandatory.
    """
    name = "cross_market_candle_early_research"
    collect_pre_fee_candidates = True
    single_sided_shadow_signal = True

    def __init__(self):
        super().__init__()
        self.exact_lookback = True

    def generate_signals(self, market: MarketState, ctx: Context) -> list[Signal]:
        candidates = super().generate_signals(market, ctx)
        return [signal for signal in candidates
                if (price := (market.yes_ask if signal.side == "yes" else
                              1.0 - market.yes_bid if market.yes_bid is not None else None))
                is not None and 0.50 <= price <= 0.80]
