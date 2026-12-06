from kalshi_bot.strategies.candle_analysis import _pattern_evidence, analyze_candles


def bar(open_, high, low, close, end_ts=0, volume=1.0):
    return {"open": open_, "high": high, "low": low, "close": close,
            "end_ts": end_ts, "volume": volume}


def test_recognizes_reversal_and_indecision_patterns():
    engulfing = _pattern_evidence([
        bar(.60, .62, .38, .40), bar(.39, .65, .37, .63),
    ])
    assert "bullish_engulfing" in engulfing["patterns"]
    assert engulfing["bullish_score"] > engulfing["bearish_score"]

    hammer = _pattern_evidence([
        bar(.55, .57, .50, .52), bar(.40, .43, .28, .41),
    ])
    assert "hammer" in hammer["patterns"]

    doji = _pattern_evidence([bar(.50, .52, .48, .49), bar(.50, .55, .45, .501)])
    assert "doji" in doji["patterns"]


def test_recognizes_continuations_breakouts_and_bar_relationships():
    inside = _pattern_evidence([
        bar(.40, .50, .30, .45), bar(.44, .48, .35, .46),
    ])
    assert "inside_bar" in inside["patterns"]

    outside = _pattern_evidence([
        bar(.40, .50, .30, .45), bar(.46, .55, .25, .51),
    ])
    assert "outside_bar" in outside["patterns"]

    breakout_rows = [bar(.40 + i * .002, .45 + i * .002,
                         .35 + i * .002, .42 + i * .002, end_ts=i * 60)
                     for i in range(8)]
    breakout_rows[-1] = bar(.47, .53, .46, .52, end_ts=7 * 60)
    breakout = _pattern_evidence(breakout_rows)
    assert "breakout_up" in breakout["patterns"]


def test_recognizes_three_candle_patterns_and_trend_context():
    morning = _pattern_evidence([
        bar(.60, .62, .48, .50), bar(.50, .51, .49, .501), bar(.49, .57, .48, .56),
    ])
    assert "morning_star" in morning["patterns"]

    soldiers = _pattern_evidence([
        bar(.40, .49, .39, .48), bar(.47, .54, .46, .53), bar(.52, .60, .51, .59),
    ])
    assert "three_white_soldiers" in soldiers["patterns"]


def test_aggregates_only_completed_well_covered_timeframes():
    start = 1_800_000_000
    rows = [bar(.4 + i * .0001, .41 + i * .0001, .39 + i * .0001,
                 .405 + i * .0001, start + i * 60, volume=2)
            for i in range(240)]
    # Last row is still forming at observed_at and must not enter any timeframe.
    result = analyze_candles(rows, observed_at=start + 239 * 60 + 30)
    assert result["available"]
    assert 1 in result["timeframes_minutes"]
    assert 5 in result["timeframes_minutes"]
    assert 15 in result["timeframes_minutes"]
    assert 60 in result["timeframes_minutes"]
    assert 240 not in result["timeframes_minutes"]
    assert result["by_timeframe"]["1"]["last_bar_end_ts"] == start + 238 * 60
    # Four hours of data makes hourly bars, but not the 15 hourly observations
    # required for RSI(14); unavailable indicators stay explicitly unknown.
    assert result["by_timeframe"]["60"]["rsi_14"] is None

