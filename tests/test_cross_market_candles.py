from __future__ import annotations

import datetime as dt

from kalshi_bot.strategies.base import Context, MarketState
from kalshi_bot.strategies.cross_market_candles import CrossMarketCandles


def test_crypto_15m_momentum_compares_separate_events_in_same_window():
    now = dt.datetime.fromtimestamp(600, dt.UTC)
    own_ticker = "KXBTC15M-26DEC060700-00"
    other_ticker = "KXETH15M-26DEC060700-00"
    own = [
        {"end_ts": 120, "close": 0.10, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
        {"end_ts": 240, "close": 0.11, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
        {"end_ts": 360, "close": 0.11, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
        {"end_ts": 540, "close": 0.15, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
    ]
    sibling = [
        {"end_ts": 120, "close": 0.10, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
        {"end_ts": 240, "close": 0.10, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
        {"end_ts": 360, "close": 0.10, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
        {"end_ts": 540, "close": 0.11, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
    ]
    market = MarketState(
        ticker=own_ticker, ts=now, yes_bid=0.04, yes_ask=0.05, last=0.045,
        meta={"event_ticker": "EV-BTC", "series_ticker": "KXBTC15M",
              "_paper_category": "Crypto", "_paper_market_type": "15_minute"},
    )
    ctx = Context(market_candles={own_ticker: own, other_ticker: sibling})

    signals = CrossMarketCandles().generate_signals(market, ctx)

    assert len(signals) == 1
    assert signals[0].side == "yes"
    assert "siblings=+0.010" in signals[0].reason


def test_crypto_15m_comparison_rejects_different_windows():
    market = {"_paper_market_type": "15_minute", "_paper_category": "Crypto",
              "series_ticker": "KXBTC15M"}
    assert CrossMarketCandles._crypto_window(market, "KXBTC15M-26DEC060700-00") == "26DEC060700"
    assert CrossMarketCandles._crypto_window(market, "KXBTC15M-26DEC060715-00") != "26DEC060700"


def test_technical_indicators_veto_exhaustion_and_missing_context_is_safe():
    veto = CrossMarketCandles._technical_veto({
        "candle_rsi_14": 82, "candle_bollinger_position": 1.02,
        "candle_atr_pct": 0.02,
    }, "yes")
    assert "upper Bollinger" in veto
    assert CrossMarketCandles._technical_veto({}, "yes") is None


def test_market_candles_veto_when_trend_strength_opposes_signal():
    features = {
        "candle_bullish_score": 0.0, "candle_bearish_score": 0.0,
        "candle_ma_trend_strength": -0.01, "candle_adx_14": 35,
    }
    assert "strong trend opposes" in CrossMarketCandles._technical_veto(features, "yes")


def test_underlying_rsi_and_bollinger_exhaustion_veto_uses_emitted_feature_names():
    features = {
        "spot_rsi_14": 81,
        "spot_candle_bollinger_position": 0.99,
        "spot_candle_atr_pct": 0.02,
    }
    assert "upper Bollinger" in CrossMarketCandles._technical_veto(features, "yes")
