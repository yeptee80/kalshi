"""Causal candlestick and technical-analysis features for paper trading.

The module reports evidence; it does not assign a probability of profit. All
timeframes are built only from completed OHLC bars with adequate coverage.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean

TIMEFRAMES = (1, 5, 15, 60, 240)


def _finite(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def aggregate_timeframes(rows: list[dict], *, observed_at: float,
                          base_minutes: int = 1) -> dict[int, list[dict]]:
    """Aggregate minute OHLC rows; discard partial bars and sparse buckets."""
    clean = []
    for row in rows:
        values = {key: _finite(row.get(key)) for key in ("open", "high", "low", "close")}
        ts = _finite(row.get("end_ts", row.get("candle_ts")))
        if ts is None or any(v is None for v in values.values()):
            continue
        if values["low"] > min(values["open"], values["close"]):
            continue
        if values["high"] < max(values["open"], values["close"]):
            continue
        # Live end_ts values identify the minute bucket start. External
        # candle_ts does too. A bar is usable only after its interval closes.
        if ts + base_minutes * 60 > observed_at:
            continue
        clean.append({**values, "end_ts": int(ts), "volume": _finite(row.get("volume")) or 0.0,
                      "source_count": max(0, int(_finite(row.get("source_count")) or 0)),
                      "consensus": bool(row.get("consensus", True))})
    clean.sort(key=lambda row: row["end_ts"])
    unique = {row["end_ts"]: row for row in clean}
    clean = [unique[t] for t in sorted(unique)]
    result: dict[int, list[dict]] = {}
    for frame in TIMEFRAMES:
        if frame < base_minutes or frame % base_minutes:
            continue
        width = frame * 60
        groups: dict[int, list[dict]] = defaultdict(list)
        for row in clean:
            groups[row["end_ts"] // width].append(row)
        bars = []
        expected = frame // base_minutes
        minimum = 1 if frame == base_minutes else math.ceil(expected * 0.75)
        for bucket, members in sorted(groups.items()):
            if (bucket + 1) * width > observed_at:
                continue
            if len(members) < minimum:
                continue
            bars.append({
                "end_ts": (bucket + 1) * width - 60,
                "open": members[0]["open"], "high": max(x["high"] for x in members),
                "low": min(x["low"] for x in members), "close": members[-1]["close"],
                "volume": sum(x["volume"] for x in members),
                "coverage": len(members) / expected,
                "source_count": min((x["source_count"] for x in members if x["source_count"] > 0),
                                     default=0),
                "consensus_ratio": sum(bool(x["consensus"]) for x in members) / len(members),
            })
        result[frame] = bars
    return result


def _ema(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    out = [values[0]]
    for value in values[1:]:
        out.append(alpha * value + (1.0 - alpha) * out[-1])
    return out


def _rsi(closes: list[float], period: int = 14) -> float | None:
    if len(closes) <= period:
        return None
    changes = [b - a for a, b in zip(closes, closes[1:])][-period:]
    gains = sum(max(0.0, x) for x in changes) / period
    losses = sum(max(0.0, -x) for x in changes) / period
    if losses == 0:
        return 100.0 if gains else 50.0
    return 100.0 - 100.0 / (1.0 + gains / losses)


def _atr(rows: list[dict], period: int = 14) -> float | None:
    if len(rows) <= period:
        return None
    ranges = []
    previous_close = float(rows[0]["close"])
    for row in rows[1:]:
        high, low, close = (float(row[key]) for key in ("high", "low", "close"))
        ranges.append(max(high - low, abs(high - previous_close), abs(low - previous_close)))
        previous_close = close
    if len(ranges) < period:
        return None
    value = sum(ranges[:period]) / period
    for current in ranges[period:]:
        value = (value * (period - 1) + current) / period
    return value


def _adx(rows: list[dict], period: int = 14) -> float | None:
    if len(rows) < period * 2 + 1:
        return None
    plus_dm, minus_dm, true_ranges = [], [], []
    for previous, current in zip(rows, rows[1:]):
        up = float(current["high"]) - float(previous["high"])
        down = float(previous["low"]) - float(current["low"])
        plus_dm.append(up if up > down and up > 0 else 0.0)
        minus_dm.append(down if down > up and down > 0 else 0.0)
        true_ranges.append(max(
            float(current["high"]) - float(current["low"]),
            abs(float(current["high"]) - float(previous["close"])),
            abs(float(current["low"]) - float(previous["close"])),
        ))
    dx = []
    for end in range(period, len(true_ranges) + 1):
        start = end - period
        tr = sum(true_ranges[start:end])
        if tr <= 1e-12:
            dx.append(0.0)
            continue
        pdi = 100.0 * sum(plus_dm[start:end]) / tr
        mdi = 100.0 * sum(minus_dm[start:end]) / tr
        dx.append(100.0 * abs(pdi - mdi) / max(pdi + mdi, 1e-12))
    if len(dx) < period:
        return None
    value = sum(dx[:period]) / period
    for current in dx[period:]:
        value = (value * (period - 1) + current) / period
    return value


def _bollinger(closes: list[float], period: int = 20, deviations: float = 2.0) -> dict:
    if len(closes) < period:
        return {"upper": None, "middle": None, "lower": None, "width": None, "position": None}
    values = closes[-period:]
    middle = mean(values)
    variance = sum((value - middle) ** 2 for value in values) / period
    sigma = math.sqrt(max(0.0, variance))
    upper, lower = middle + deviations * sigma, middle - deviations * sigma
    return {"upper": upper, "middle": middle, "lower": lower,
            "width": (upper - lower) / max(abs(middle), 1e-9),
            "position": (values[-1] - lower) / max(upper - lower, 1e-9)}


def _pattern_evidence(rows: list[dict]) -> dict:
    names: set[str] = set()
    bull = bear = 0.0
    if len(rows) < 2:
        return {"patterns": [], "bullish_score": 0.0, "bearish_score": 0.0}

    def candle(row):
        o, h, l, c = (float(row[k]) for k in ("open", "high", "low", "close"))
        span = max(h - l, 1e-9)
        body = abs(c - o)
        upper, lower = h - max(o, c), min(o, c) - l
        return o, h, l, c, span, body, upper, lower

    def add(name: str, direction: int, strength: float = 1.0):
        nonlocal bull, bear
        names.add(name)
        if direction > 0:
            bull += strength
        elif direction < 0:
            bear += strength

    a, b = candle(rows[-2]), candle(rows[-1])
    po, ph, pl, pc, _, pb, _, _ = a
    o, h, l, c, span, body, upper, lower = b
    prev_down = pc < po
    prev_up = pc > po
    small_body = body <= span * 0.12
    if small_body:
        add("doji", 0)
    if body <= span * 0.30 and upper >= body * 0.5 and lower >= body * 0.5:
        add("spinning_top", 0)
    if prev_down and c > o and o <= pc and c >= po:
        add("bullish_engulfing", 1, 1.25)
    if prev_up and c < o and o >= pc and c <= po:
        add("bearish_engulfing", -1, 1.25)
    if body <= span * 0.35 and lower >= max(body * 2.0, span * 0.45) and upper <= span * 0.2:
        if prev_down:
            add("hammer", 1, 1.0)
        elif prev_up:
            add("hanging_man", -1, 1.0)
    if body <= span * 0.35 and upper >= max(body * 2.0, span * 0.45) and lower <= span * 0.2:
        if prev_down:
            add("inverted_hammer", 1, 0.8)
        elif prev_up:
            add("shooting_star", -1, 1.0)
    prev_low_body, prev_high_body = sorted((po, pc))
    cur_low_body, cur_high_body = sorted((o, c))
    if cur_low_body >= prev_low_body and cur_high_body <= prev_high_body:
        if c > o and prev_down:
            add("bullish_harami", 1, 0.8)
        elif c < o and prev_up:
            add("bearish_harami", -1, 0.8)
    if body >= span * 0.88:
        add("marubozu_bullish" if c > o else "marubozu_bearish" if c < o else "marubozu_neutral",
            1 if c > o else -1 if c < o else 0, 0.75)
    if h <= ph and l >= pl:
        add("inside_bar", 0)
    if h >= ph and l <= pl:
        add("outside_bar", 1 if c > o else -1 if c < o else 0, 0.5)

    # Three-candle formations use only the last three completed bars.
    if len(rows) >= 3:
        x, y, z = (candle(row) for row in rows[-3:])
        xo, _, _, xc, xs, xb, _, _ = x
        yo, _, _, yc, ys, yb, _, _ = y
        zo, _, _, zc, zs, zb, _, _ = z
        first_mid = (xo + xc) / 2.0
        if xc < xo and yb <= ys * 0.25 and zc > zo and zc >= first_mid:
            add("morning_star", 1, 1.2)
        if xc > xo and yb <= ys * 0.25 and zc < zo and zc <= first_mid:
            add("evening_star", -1, 1.2)
        if (xc > xo and yc > yo and zc > zo
                and yo >= xo and yo <= xc and zo >= yo and zo <= yc
                and xb >= xs * 0.35 and yb >= ys * 0.35 and zb >= zs * 0.35):
            add("three_white_soldiers", 1, 1.3)
        if (xc < xo and yc < yo and zc < zo
                and yo <= xo and yo >= xc and zo <= yo and zo >= yc
                and xb >= xs * 0.35 and yb >= ys * 0.35 and zb >= zs * 0.35):
            add("three_black_crows", -1, 1.3)

    closes = [float(row["close"]) for row in rows]
    if len(rows) >= 6:
        prior = rows[-6:-1]
        prior_high = max(float(row["high"]) for row in prior)
        prior_low = min(float(row["low"]) for row in prior)
        if c > prior_high:
            add("breakout_up", 1, 1.0)
        elif c < prior_low:
            add("breakout_down", -1, 1.0)
        elif h > prior_high and c <= prior_high:
            add("false_breakout_up", -1, 1.1)
        elif l < prior_low and c >= prior_low:
            add("false_breakout_down", 1, 1.1)
        fast = mean(closes[-5:])
        slow = mean(closes[-20:]) if len(closes) >= 20 else mean(closes[:-1])
        trend_up, trend_down = fast > slow, fast < slow
        if trend_up and l <= fast and c > fast:
            add("uptrend_pullback_recovery", 1, 0.7)
        elif trend_down and h >= fast and c < fast:
            add("downtrend_pullback_rejection", -1, 0.7)
        if trend_up and c > closes[-2] and len(closes) >= 3 and closes[-2] > closes[-3]:
            add("uptrend_continuation", 1, 0.5)
        elif trend_down and c < closes[-2] and len(closes) >= 3 and closes[-2] < closes[-3]:
            add("downtrend_continuation", -1, 0.5)
        recent_change = closes[-1] - closes[-6]
        if len(closes) >= 20 and abs(recent_change) > 2.5 * max(1e-9, (max(closes[-20:]) - min(closes[-20:])) / 19):
            if recent_change > 0 and c < closes[-2]:
                add("bull_trend_exhaustion", -1, 0.7)
            elif recent_change < 0 and c > closes[-2]:
                add("bear_trend_exhaustion", 1, 0.7)

    scale = max(1.0, bull + bear)
    return {"patterns": sorted(names), "bullish_score": min(1.0, bull / scale),
            "bearish_score": min(1.0, bear / scale)}


def analyze_candles(rows: list[dict], *, observed_at: float,
                    base_minutes: int = 1) -> dict:
    frames = aggregate_timeframes(rows, observed_at=observed_at, base_minutes=base_minutes)
    by_frame = {}
    all_bull, all_bear = [], []
    latest = None
    for frame, bars in frames.items():
        if len(bars) < 2:
            continue
        report = _pattern_evidence(bars)
        closes = [float(row["close"]) for row in bars]
        fast = mean(closes[-min(5, len(closes)):])
        slow = mean(closes[-min(20, len(closes)):])
        rsi = _rsi(closes)
        ema12, ema26 = _ema(closes, 12), _ema(closes, 26)
        macd = [a - b for a, b in zip(ema12, ema26)]
        macd_signal = _ema(macd, 9)
        macd_hist = macd[-1] - macd_signal[-1] if len(macd_signal) >= 9 else None
        support = min(float(row["low"]) for row in bars[-20:])
        resistance = max(float(row["high"]) for row in bars[-20:])
        last_close = closes[-1]
        bands = _bollinger(closes)
        frame_result = {
            **report, "bar_count": len(bars), "last_bar_end_ts": bars[-1]["end_ts"],
            "rsi_14": rsi, "macd_histogram": macd_hist,
            "ema_12": ema12[-1], "ema_26": ema26[-1], "atr_14": _atr(bars),
            "atr_pct": (_atr(bars) / max(abs(last_close), 1e-9)) if _atr(bars) is not None else None,
            "adx_14": _adx(bars), "bollinger": bands,
            "ma_trend_strength": ((fast - slow) / max(abs(slow), 1e-9)),
            "support_distance": last_close - support,
            "resistance_distance": resistance - last_close,
            "support": support, "resistance": resistance,
            "consensus_ratio": mean([float(bar.get("consensus_ratio", 1.0)) for bar in bars[-20:]]),
            "volume_ratio": (bars[-1].get("volume", 0.0) /
                             max(mean([b.get("volume", 0.0) for b in bars[-20:]]), 1e-9)),
        }
        by_frame[str(frame)] = frame_result
        all_bull.append(report["bullish_score"])
        all_bear.append(report["bearish_score"])
        if frame == 1:
            latest = frame_result
    if latest is None and by_frame:
        latest = by_frame.get(str(min(int(key) for key in by_frame)))
    return {
        "timeframes_minutes": sorted(int(key) for key in by_frame),
        "by_timeframe": by_frame,
        "patterns": latest.get("patterns", []) if latest else [],
        "bullish_score": mean(all_bull) if all_bull else 0.0,
        "bearish_score": mean(all_bear) if all_bear else 0.0,
        "rsi_14": latest.get("rsi_14") if latest else None,
        "macd_histogram": latest.get("macd_histogram") if latest else None,
        "ema_12": latest.get("ema_12") if latest else None,
        "ema_26": latest.get("ema_26") if latest else None,
        "atr_14": latest.get("atr_14") if latest else None,
        "atr_pct": latest.get("atr_pct") if latest else None,
        "adx_14": latest.get("adx_14") if latest else None,
        "bollinger": latest.get("bollinger") if latest else None,
        "ma_trend_strength": latest.get("ma_trend_strength") if latest else None,
        "support_distance": latest.get("support_distance") if latest else None,
        "resistance_distance": latest.get("resistance_distance") if latest else None,
        "volume_ratio": latest.get("volume_ratio") if latest else None,
        "consensus_ratio": latest.get("consensus_ratio") if latest else None,
        "available": bool(by_frame),
    }

