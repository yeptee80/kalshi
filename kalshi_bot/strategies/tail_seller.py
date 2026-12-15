"""Tail seller: buy NO on overpriced deep-tail brackets near settlement.

Empirical basis (category_calibration over 2.06M candles, 2026-07):
- Politics 24h: 0-10c brackets priced avg 2.7c win 1.0% (n=694, 157 events)
- Politics 1h/6h, Econ 1h, Weather 24h: same shape, all TRADEABLE-flagged
- Sports excluded: the 1h horizon there is in-play (close = game end) and
  pre-game tails are fairly priced.

Within a multi-bracket event at most one bracket resolves YES, so multiple
NO-side tail positions in one event can lose at most once — intra-event
stacking is bounded, and the cap below exists to limit the size of that one
possible loss, not correlation.

Execution note: the edge is 1-2c off mid, so entry quality is the whole
trade. We only sell into a bid at/above min_premium (taker into richness);
live, prefer_maker rests an ask instead.
"""

from __future__ import annotations

from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.strategies.base import Context, MarketState, Signal, Strategy

# Only categories and horizons with documented historical tail calibration
# can emit live or shadow signals. Missing categories fail closed.
CALIBRATED_MAX_HOURS = {
    "politics": 24.0,
    "economics": 1.0,
    "weather": 24.0,
    "climate and weather": 24.0,
}


class TailSeller(Strategy):
    name = "tail_seller"

    def __init__(
        self,
        min_premium: float = 0.03,   # only sell into a yes bid >= this
        max_tail_ask: float = 0.10,  # market must still be tail-priced
        assumed_tail_prob: float = 0.012,  # measured 0.3-1.7%; take the high end
        min_net_edge: float = 0.005,
        # 24h matches the calibration horizons; 48h backtests +6.3% vs +13.2%
        # at 24h (the extra day adds adverse selection, not edge)
        max_hours_to_close: float = 24.0,
        contracts: int = 25,
        max_per_event: int = 3,      # >=2 is safe: max one bracket/event loses
        max_per_series: int = 6,
        max_loss_dollars: float = 10.0,
    ):
        self.min_premium = min_premium
        self.max_tail_ask = max_tail_ask
        self.assumed_tail_prob = assumed_tail_prob
        self.min_net_edge = min_net_edge
        self.max_hours_to_close = max_hours_to_close
        self.contracts = contracts
        self.max_per_event = max_per_event
        self.max_per_series = max_per_series
        self.max_loss_dollars = max(0.0, float(max_loss_dollars))

    @staticmethod
    def _series_key(t: str) -> str:
        root = t.split("-")[0]
        return root[2:] if root.startswith("KX") else root

    def generate_signals(self, state: MarketState, ctx: Context) -> list[Signal]:
        if ctx.positions.get(state.ticker):
            return []
        category = (state.meta.get("category")
                    or state.meta.get("market_category")
                    or state.meta.get("market_category_name")
                    or state.meta.get("_paper_category")
                    or "")
        category_key = " ".join(str(category).casefold().replace("_", " ").split())
        calibrated_horizon = CALIBRATED_MAX_HOURS.get(category_key)
        if calibrated_horizon is None:
            return []
        htc = state.hours_to_close()
        horizon = min(self.max_hours_to_close, calibrated_horizon)
        if htc is None or htc > horizon or htc < 0:
            return []
        bid, ask = state.yes_bid, state.yes_ask
        if bid is None or not self.min_premium <= bid <= self.max_tail_ask:
            return []
        # The executable NO ask is the complement of the YES bid. A missing
        # YES ask must not erase that one-sided quote; when present, it still
        # confirms the contract remains inside the observed tail band.
        if ask is not None and ask > self.max_tail_ask:
            return []

        event = state.meta.get("event_ticker") or state.ticker.rsplit("-", 1)[0]
        same_event = sum(
            1 for t, q in ctx.positions.items() if q and t.startswith(event + "-")
        )
        same_series = sum(
            1 for t, q in ctx.positions.items()
            if q and self._series_key(t) == self._series_key(state.ticker)
        )
        if same_event >= self.max_per_event or same_series >= self.max_per_series:
            return []

        no_price = 1 - bid
        edge = bid - self.assumed_tail_prob - taker_fee(no_price, 1)
        if edge < self.min_net_edge:
            return []
        # Bound settlement loss (stake plus entry fee) rather than using the
        # same 25-contract lot at 90c and 97c NO prices. This keeps qualified
        # opportunities eligible while reducing the dollar loss on a tail hit.
        risk_per_contract = no_price + taker_fee(no_price, 1)
        risk_limited_contracts = min(
            self.contracts,
            int(self.max_loss_dollars / risk_per_contract) if risk_per_contract > 0 else 0,
        )
        if risk_limited_contracts < 1:
            return []
        return [Signal(
            ticker=state.ticker, side="no", contracts=risk_limited_contracts,
            fair_value=self.assumed_tail_prob,
            limit_price=self.min_premium,  # yes-price floor for the fill
            reason=f"tail no@{no_price:.2f} bid={bid:.2f} htc={htc:.0f}h",
            strategy=self.name,
        )]


# Entry scope in the original 159-win / 9-loss checkpoint, before the
# single-sided quote change. This implementation is registered only in the
# unfiltered shadow set; it can never submit a paper order.
HISTORICAL_EXCLUDED_PREFIXES = (
    "KXMLB", "KXATP", "KXWTA", "KXUFC", "KXWNBA", "KXNBA", "KXNFL", "KXNHL",
    "KXBTC", "KXETH",
)


class TailSellerCheckpointShadow(TailSeller):
    """Faithful checkpoint entry rules, evaluated as a one-contract shadow."""

    name = "tail_seller_checkpoint_shadow"

    def generate_signals(self, state: MarketState, ctx: Context) -> list[Signal]:
        if ctx.positions.get(state.ticker):
            return []
        series = state.meta.get("series_ticker", "") or state.ticker
        if any(series.startswith(prefix) or state.ticker.startswith(prefix)
               for prefix in HISTORICAL_EXCLUDED_PREFIXES):
            return []
        hours_to_close = state.hours_to_close()
        if (hours_to_close is None or hours_to_close > self.max_hours_to_close
                or hours_to_close < 0):
            return []
        bid, ask = state.yes_bid, state.yes_ask
        if bid is None or ask is None:
            return []
        if bid < self.min_premium or ask > self.max_tail_ask:
            return []

        event = state.meta.get("event_ticker") or state.ticker.rsplit("-", 1)[0]
        same_event = sum(
            1 for ticker, quantity in ctx.positions.items()
            if quantity and ticker.startswith(event + "-")
        )
        same_series = sum(
            1 for ticker, quantity in ctx.positions.items()
            if quantity and self._series_key(ticker) == self._series_key(state.ticker)
        )
        if same_event >= self.max_per_event or same_series >= self.max_per_series:
            return []

        no_price = 1 - bid
        edge = bid - self.assumed_tail_prob - taker_fee(no_price, 1)
        if edge < self.min_net_edge:
            return []
        return [Signal(
            ticker=state.ticker, side="no", contracts=self.contracts,
            fair_value=self.assumed_tail_prob,
            limit_price=self.min_premium,
            reason=f"checkpoint tail no@{no_price:.2f} bid={bid:.2f} htc={hours_to_close:.0f}h",
            strategy=self.name,
        )]
