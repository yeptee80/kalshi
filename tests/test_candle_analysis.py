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


def test_recognizes_requested_bearish_reversals_and_harami_patterns():
    bearish_engulfing = _pattern_evidence([
        bar(.40, .65, .39, .62), bar(.63, .64, .35, .38),
    ])
    assert "bearish_engulfing" in bearish_engulfing["patterns"]

    inverted_hammer = _pattern_evidence([
        bar(.60, .62, .48, .50), bar(.50, .62, .49, .51),
    ])
    assert "inverted_hammer" in inverted_hammer["patterns"]

    hanging_man = _pattern_evidence([
        bar(.40, .55, .39, .53), bar(.52, .54, .41, .52),
    ])
    assert "hanging_man" in hanging_man["patterns"]

    shooting_star = _pattern_evidence([
        bar(.40, .55, .39, .53), bar(.52, .65, .50, .53),
    ])
    assert "shooting_star" in shooting_star["patterns"]

    spinning_top = _pattern_evidence([
        bar(.40, .55, .39, .53), bar(.49, .55, .45, .51),
    ])
    assert "spinning_top" in spinning_top["patterns"]

    bearish_harami = _pattern_evidence([
        bar(.40, .62, .38, .60), bar(.55, .56, .49, .50),
    ])
    assert "bearish_harami" in bearish_harami["patterns"]


def test_recognizes_evening_star_crows_marubozu_and_false_breakouts():
    evening = _pattern_evidence([
        bar(.50, .62, .49, .60), bar(.60, .61, .59, .601),
        bar(.61, .63, .43, .44),
    ])
    assert "evening_star" in evening["patterns"]

    crows = _pattern_evidence([
        bar(.60, .62, .49, .50), bar(.51, .52, .45, .46),
        bar(.47, .48, .41, .42),
    ])
    assert "three_black_crows" in crows["patterns"]

    marubozu = _pattern_evidence([
        bar(.40, .50, .40, .50), bar(.40, .50, .40, .50),
    ])
    assert "marubozu_bullish" in marubozu["patterns"]

    base = [bar(.40, .50, .30, .42 + i * .001, i * 60) for i in range(6)]
    false_up = _pattern_evidence(base + [bar(.45, .53, .34, .48, 6 * 60)])
    assert "false_breakout_up" in false_up["patterns"]
    false_down = _pattern_evidence(base + [bar(.36, .46, .25, .32, 6 * 60)])
    assert "false_breakout_down" in false_down["patterns"]


def test_recognizes_downside_breakout_and_uptrend_exhaustion():
    prior = [bar(.40, .50, .30, .41 + i * .001, i * 60) for i in range(6)]
    downside = _pattern_evidence(prior + [bar(.31, .35, .28, .29, 6 * 60)])
    assert "breakout_down" in downside["patterns"]

    closes = [0.30 + i * 0.01 for i in range(19)]
    rows = [bar(value, value + 0.005, value - 0.005, value, i * 60)
            for i, value in enumerate(closes)]
    rows.append(bar(.48, .49, .44, .47, 19 * 60))
    exhausted = _pattern_evidence(rows)
    assert "bull_trend_exhaustion" in exhausted["patterns"]


def test_recognizes_pullback_recovery_and_trend_continuations():
    closes = [.30, .31, .32, .31, .33, .34]
    uptrend = [bar(value, value + .01, value - .01, value, i * 60)
               for i, value in enumerate(closes)]
    uptrend[-1]["low"] = .30
    up = _pattern_evidence(uptrend)
    assert "uptrend_pullback_recovery" in up["patterns"]
    assert "uptrend_continuation" in up["patterns"]

    closes = [.70, .69, .68, .69, .67, .66]
    downtrend = [bar(value, value + .01, value - .01, value, i * 60)
                 for i, value in enumerate(closes)]
    downtrend[-1]["high"] = .70
    down = _pattern_evidence(downtrend)
    assert "downtrend_pullback_rejection" in down["patterns"]
    assert "downtrend_continuation" in down["patterns"]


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


def test_full_day_exposes_all_timeframes_and_validated_indicators():
    start = 1_800_000_000
    rows = []
    for i in range(24 * 60):
        close = 100.0 + i * 0.01 + (0.2 if i % 9 < 4 else -0.1)
        open_ = close - (0.03 if i % 2 else -0.02)
        rows.append({"end_ts": start + i * 60, "open": open_,
                     "high": max(open_, close) + 0.08,
                     "low": min(open_, close) - 0.07,
                     "close": close, "volume": 10.0,
                     "source_count": 2 if i % 3 else 1,
                     "consensus": i % 3 != 0})

    result = analyze_candles(rows, observed_at=start + 24 * 3600 + 30)

    assert result["timeframes_minutes"] == [1, 5, 15, 60, 240]
    one_minute = result["by_timeframe"]["1"]
    assert one_minute["atr_14"] > 0
    assert one_minute["adx_14"] is not None
    assert one_minute["bollinger"]["upper"] > one_minute["bollinger"]["lower"]
    assert 0 <= one_minute["bollinger"]["position"] <= 1.5
    assert 0 < one_minute["consensus_ratio"] < 1

