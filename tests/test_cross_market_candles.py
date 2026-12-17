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


def test_original_candle_lookback_excludes_old_and_incomplete_bars():
    import pytest
    rows = [{"end_ts": stamp, "close": price}
            for stamp, price in [(60, 0.50), (300, 0.20), (360, 0.17),
                                 (480, 0.20), (540, 0.25), (600, 0.90)]]
    assert CrossMarketCandles._exact_change(rows, 600, 4) == pytest.approx(0.05)
    assert CrossMarketCandles._exact_change(rows, 840, 4) is None
    assert CrossMarketCandles._exact_change([row for row in rows if row["end_ts"] != 300], 600, 4) is None


def test_original_candle_repair_does_not_change_copy_strategies():
    from kalshi_bot.execution.competition import CompetitionArena
    original = CrossMarketCandles(lookback_minutes=4, contracts=7)
    sets = CompetitionArena.strategy_sets([original])
    for engine in ("original_champion", "champion_copy_a", "champion_copy_b",
                   "aggressive_champion", "technical_quant"):
        candle = next(item for item in sets[engine] if item.name == "cross_market_candles")
        assert candle.exact_lookback is (engine == "original_champion")
        if engine != "technical_quant":
            assert candle.contracts == 7
    assert original.exact_lookback is False
    shadow = CompetitionArena.experimental_strategy_sets(sets)
    for engine in ("original_champion", "champion_copy_a", "champion_copy_b",
                   "aggressive_champion", "technical_quant"):
        candle = next(item for item in shadow[engine] if item.name == "cross_market_candles")
        assert candle.exact_lookback is (engine == "original_champion")


def test_recent_momentum_can_qualify_when_old_history_hides_it():
    from kalshi_bot.execution.competition import CompetitionArena
    now = dt.datetime.fromtimestamp(600, dt.UTC)
    ticker = "KXBTC15M-26DEC060700-00"
    sibling_ticker = "KXETH15M-26DEC060700-00"
    def bars(series, event, prices):
        return [{"end_ts": t, "close": p, "series_ticker": series,
                 "event_ticker": event} for t, p in prices]
    context = Context(market_candles={
        ticker: bars("KXBTC15M", "BTC", [(60, .50), (300, .05), (420, .06), (540, .10)]),
        sibling_ticker: bars("KXETH15M", "ETH", [(60, .50), (300, .05), (420, .06), (540, .07)]),
    })
    market = MarketState(ticker=ticker, ts=now, yes_bid=.04, yes_ask=.05, last=.045,
                         meta={"event_ticker": "BTC", "series_ticker": "KXBTC15M",
                               "_paper_category": "Crypto", "_paper_market_type": "15_minute"})
    sets = CompetitionArena.strategy_sets([])
    original = next(s for s in sets["original_champion"] if s.name == "cross_market_candles")
    copy_a = next(s for s in sets["champion_copy_a"] if s.name == "cross_market_candles")
    assert copy_a.generate_signals(market, context) == []
    signals = original.generate_signals(market, context)
    assert len(signals) == 1
    assert signals[0].side == "yes"


def test_original_repaired_recent_momentum_enters_only_when_full_risk_review_passes(tmp_path):
    from kalshi_bot.execution import state
    from kalshi_bot.execution.competition import CompetitionArena
    from kalshi_bot.execution.util import Book

    now = dt.datetime.now(dt.UTC)
    minute = int(now.timestamp()) // 60 * 60
    ticker, sibling = "KXBTC15M-26DEC060700-00", "KXETH15M-26DEC060700-00"
    def bars(series, event, prices):
        return [{"end_ts": minute + offset, "close": price, "series_ticker": series,
                 "event_ticker": event} for offset, price in prices]
    context = Context(market_candles={
        ticker: bars("KXBTC15M", "BTC", [(-540, .50), (-300, .05), (-180, .06), (-60, .10)]),
        sibling: bars("KXETH15M", "ETH", [(-540, .50), (-300, .05), (-180, .06), (-60, .07)]),
    })
    candidate = MarketState(ticker=ticker, ts=now, yes_bid=.049, yes_ask=.05, last=.05,
                            meta={"event_ticker": "BTC", "series_ticker": "KXBTC15M",
                                  "_paper_category": "Crypto", "_paper_market_type": "15_minute",
                                  "close_time": (now + dt.timedelta(minutes=10)).isoformat()})
    book = Book(bids=[(.049, 100)], asks=[(.05, 100)])
    conn = state.connect(tmp_path / "original-candle-repair.db")
    arena = CompetitionArena(conn)
    report = arena.run([candidate], {ticker: book}, context, [CrossMarketCandles()], None,
                       engine_names=("original_champion", "champion_copy_a"), include_audits=False)
    assert report["engines"]["original_champion"]["entries"] == 1
    assert report["engines"]["champion_copy_a"]["entries"] == 0
    trade = conn.execute("SELECT engine,contracts,entry_price,entry_fee,strategy FROM bot_competition_trades").fetchone()
    assert trade[0] == "original_champion"
    assert trade[1] <= 10
    assert trade[2] * trade[1] + trade[3] <= 24
    assert trade[4] == "cross_market_candles"
    conn.close()



def test_one_sided_candle_momentum_enters_only_the_quoted_direction():
    now = dt.datetime.fromtimestamp(600, dt.UTC)
    own_ticker = "KXBTC15M-26DEC060700-00"
    other_ticker = "KXETH15M-26DEC060700-00"
    sibling = [
        {"end_ts": 120, "close": 0.10, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
        {"end_ts": 240, "close": 0.10, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
        {"end_ts": 360, "close": 0.10, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
        {"end_ts": 540, "close": 0.11, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
    ]
    upward = [
        {"end_ts": 120, "close": 0.10, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
        {"end_ts": 240, "close": 0.11, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
        {"end_ts": 360, "close": 0.11, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
        {"end_ts": 540, "close": 0.15, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
    ]
    yes_only = MarketState(
        ticker=own_ticker, ts=now, yes_bid=None, yes_ask=0.05, last=0.05,
        meta={"event_ticker": "EV-BTC", "series_ticker": "KXBTC15M",
              "_paper_category": "Crypto", "_paper_market_type": "15_minute"},
    )
    context = Context(market_candles={
        own_ticker: upward, other_ticker: sibling,
    })
    yes_signals = CrossMarketCandles().generate_signals(yes_only, context)
    assert len(yes_signals) == 1
    assert yes_signals[0].side == "yes"

    downward = [
        {"end_ts": 120, "close": 0.90, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
        {"end_ts": 240, "close": 0.89, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
        {"end_ts": 360, "close": 0.88, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
        {"end_ts": 540, "close": 0.84, "event_ticker": "EV-BTC", "series_ticker": "KXBTC15M"},
    ]
    no_only = MarketState(
        ticker=own_ticker, ts=now, yes_bid=0.95, yes_ask=None, last=0.95,
        meta={"event_ticker": "EV-BTC", "series_ticker": "KXBTC15M",
              "_paper_category": "Crypto", "_paper_market_type": "15_minute"},
    )
    context.market_candles[own_ticker] = downward
    context.market_candles[other_ticker] = [
        {"end_ts": 120, "close": 0.90, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
        {"end_ts": 240, "close": 0.90, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
        {"end_ts": 360, "close": 0.90, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
        {"end_ts": 540, "close": 0.89, "event_ticker": "EV-ETH", "series_ticker": "KXETH15M"},
    ]
    no_signals = CrossMarketCandles().generate_signals(no_only, context)
    assert len(no_signals) == 1
    assert no_signals[0].side == "no"


def test_mid_price_momentum_research_is_shadow_only_not_a_forced_trade(tmp_path):
    from kalshi_bot.execution.competition import CompetitionArena
    from kalshi_bot.execution import state
    from kalshi_bot.execution.util import Book
    from kalshi_bot.strategies.cross_market_candles import CrossMarketCandleEarlyResearch

    now = dt.datetime.now(dt.UTC)
    minute = int(now.timestamp()) // 60 * 60
    ticker, sibling = "KXBTC15M-26DEC060700-00", "KXETH15M-26DEC060700-00"
    def bars(series, event, prices):
        return [{"end_ts": minute + offset, "close": price, "series_ticker": series,
                 "event_ticker": event} for offset, price in prices]
    ctx = Context(market_candles={
        ticker: bars("KXBTC15M", "BTC", [(-300,.50),(-180,.55),(-60,.61)]),
        sibling: bars("KXETH15M", "ETH", [(-300,.50),(-180,.51),(-60,.54)]),
    })
    candidate = MarketState(ticker=ticker, ts=now, yes_bid=.59, yes_ask=.60, last=.60,
                            meta={"event_ticker": "BTC", "series_ticker": "KXBTC15M",
                                  "_paper_category": "Crypto", "_paper_market_type": "15_minute",
                                  "close_time": (now + dt.timedelta(minutes=10)).isoformat()})
    original = CrossMarketCandles()
    original.exact_lookback = True
    assert original.generate_signals(candidate, ctx) == []
    research = CrossMarketCandleEarlyResearch()
    assert research.generate_signals(candidate, ctx)[0].side == "yes"
    active = CompetitionArena.strategy_sets([research])
    assert all(s.name != research.name for strategies in active.values() for s in strategies)
    shadow = CompetitionArena.experimental_strategy_sets(active)
    assert any(s.name == research.name for s in shadow["original_champion"])
    assert all(s.name != research.name for engine, strategies in shadow.items()
               if engine != "original_champion" for s in strategies)
    conn = state.connect(tmp_path / "mid-research.db")
    arena = CompetitionArena(conn, active_engines=("original_champion",))
    arena.run([candidate], {ticker: Book(bids=[(.59,100)], asks=[(.60,100)])}, ctx,
              [research], None, engine_names=("original_champion",), include_audits=False)
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_trades WHERE strategy=?", (research.name,)).fetchone()[0] == 0
    assert conn.execute("SELECT side FROM bot_competition_experiments WHERE strategy=?", (research.name,)).fetchall()[0][0] == "yes"
    conn.close()
