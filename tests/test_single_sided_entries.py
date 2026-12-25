from __future__ import annotations

import datetime as dt

from kalshi_bot.strategies.base import Context, MarketState
from kalshi_bot.strategies.cumulative_momentum import CumulativeMomentum
from kalshi_bot.strategies.long_horizon_carry import LongHorizonCarry
from kalshi_bot.strategies.politics_favorite import PoliticsFavorite
from kalshi_bot.strategies.tail_seller import TailSeller


def market(ticker: str, bid: float | None, ask: float | None, *,
           close_hours: float, category: str = "Financials") -> MarketState:
    now = dt.datetime.now(dt.UTC)
    return MarketState(
        ticker=ticker, ts=now, yes_bid=bid, yes_ask=ask, last=ask or bid,
        meta={
            "series_ticker": ticker.split("-", 1)[0],
            "event_ticker": ticker.rsplit("-", 1)[0],
            "_paper_category": category,
            "close_time": (now + dt.timedelta(hours=close_hours)).isoformat(),
        },
    )


def test_historical_tail_seller_accepts_bid_only_no_entry_quote():
    candidate = market("KXTAIL-TEST", 0.05, None, close_hours=1,
                       category="Politics")
    signals = TailSeller().generate_signals(candidate, Context())
    assert len(signals) == 1
    assert signals[0].side == "no"


def test_long_horizon_carry_accepts_ask_only_yes_entry_quote():
    candidate = market("KXMACRO-TEST", None, 0.30, close_hours=24 * 60)
    signals = LongHorizonCarry().generate_signals(candidate, Context())
    assert len(signals) == 1
    assert signals[0].side == "yes"
    assert signals[0].limit_price == 0.30


def test_politics_favorite_accepts_ask_only_yes_entry_quote():
    candidate = market("KXAPRPOTUS-TEST", None, 0.50, close_hours=10,
                       category="Politics")
    signals = PoliticsFavorite().generate_signals(candidate, Context())
    assert len(signals) == 1
    assert signals[0].side == "yes"


def test_cumulative_momentum_accepts_ask_only_after_earlier_tail():
    strategy = CumulativeMomentum()
    context = Context()
    tail = market("KXTRUTHSOCIAL-TEST", None, 0.05, close_hours=72,
                  category="Politics")
    assert strategy.generate_signals(tail, context) == []

    crossing = market("KXTRUTHSOCIAL-TEST", None, 0.35, close_hours=24,
                      category="Politics")
    signals = strategy.generate_signals(crossing, context)
    assert len(signals) == 1
    assert signals[0].side == "yes"
