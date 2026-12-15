from __future__ import annotations

import datetime as dt

import pytest

from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.strategies.base import Context, MarketState
from kalshi_bot.strategies.tail_seller import TailSeller, TailSellerCheckpointShadow


def market(category: str | None, hours: float = 0.5) -> MarketState:
    now = dt.datetime.now(dt.UTC)
    meta = {
        "event_ticker": "KXTAIL-EVENT",
        "close_time": (now + dt.timedelta(hours=hours)).isoformat(),
    }
    if category is not None:
        meta["_paper_category"] = category
    return MarketState(
        ticker="KXTAIL-EVENT-BRACKET",
        ts=now,
        yes_bid=0.08,
        yes_ask=0.10,
        last=0.08,
        meta=meta,
    )


@pytest.mark.parametrize(
    ("category", "hours", "expected"),
    [
        ("Politics", 24.0, True),
        ("Economics", 1.0, True),
        ("Weather", 24.0, True),
        ("Climate and Weather", 24.0, True),
        ("Financials", 0.5, False),
        ("Commodities", 0.5, False),
        ("Crypto", 0.5, False),
        ("Sports", 0.5, False),
        (None, 0.5, False),
        ("Economics", 1.01, False),
        ("Politics", 24.01, False),
        ("Weather", 24.01, False),
    ],
)
def test_tail_seller_requires_calibrated_category_and_horizon(category, hours, expected):
    signals = TailSeller().generate_signals(market(category, hours), Context())
    assert bool(signals) is expected


@pytest.mark.parametrize("yes_bid", [0.03, 0.05, 0.08, 0.10])
def test_tail_seller_bounds_worst_case_loss_without_dropping_qualified_entry(yes_bid):
    state = market("Politics", 12)
    state.yes_bid = yes_bid
    state.yes_ask = min(0.10, yes_bid + 0.01)

    signal = TailSeller().generate_signals(state, Context())[0]
    no_price = 1.0 - yes_bid
    worst_case_stake_and_fee = (
        no_price + taker_fee(no_price, 1)
    ) * signal.contracts

    assert signal.side == "no"
    assert 1 <= signal.contracts <= 25
    assert worst_case_stake_and_fee <= 10.0


def test_checkpoint_tail_seller_shadow_preserves_two_sided_25_contract_rules():
    state = market("Financials", 0.5)
    signal = TailSellerCheckpointShadow().generate_signals(state, Context())[0]

    assert signal.strategy == "tail_seller_checkpoint_shadow"
    assert signal.side == "no"
    assert signal.contracts == 25
    assert signal.fair_value == 0.012
    assert TailSeller().generate_signals(state, Context()) == []

    state.yes_ask = None
    assert TailSellerCheckpointShadow().generate_signals(state, Context()) == []
