"""Small, auditable market features and guarded paper-only model training.

The feature pipeline borrows common ideas from event-driven trading systems,
FreqAI's chronological retraining, FinRL's train/validate discipline, and
Qlib's reusable feature records.  It intentionally does not import or copy
their code or models.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import UTC, datetime
from typing import Any

from kalshi_bot.execution import state
from kalshi_bot.execution.util import Book
from kalshi_bot.strategies.candle_analysis import analyze_candles

FEATURE_NAMES = ("mid", "spread", "depth_imbalance", "microprice_delta",
                 "momentum_3", "momentum_10", "realized_volatility", "reversal",
                 "volume_log", "liquidity_log", "spot_threshold_distance_pct",
                 "strategy_probability", "candle_bullish_score", "candle_bearish_score",
                 "candle_rsi_14", "candle_macd_histogram", "candle_ma_trend_strength",
                 "candle_support_distance", "candle_resistance_distance", "candle_volume_ratio",
                 "spot_candle_bullish_score", "spot_candle_bearish_score", "spot_rsi_14",
                 "spot_macd_histogram", "spot_ma_trend_strength")
MODEL_MIN_SAMPLES = 100
MODEL_MIN_VALIDATION = 20
LIVE_OBSERVATION_STATUSES = frozenset({"active", "open"})


def market_supports_learning_observation(market: dict) -> bool:
    """Kalshi labels tradable markets as either ``active`` or ``open``.

    The paper market cache preserves the API's status verbatim. Accept both
    live aliases so candle and quote observations are actually persisted for
    markets that can later receive an official result.
    """
    return str(market.get("status") or "").strip().lower() in LIVE_OBSERVATION_STATUSES


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def extract_market_features(book: Book, candles: list[dict], *, observed_at: float,
                            spot: float | None = None, market_volume: float = 0.0,
                            threshold: float | None = None,
                            underlying_candles: list[dict] | None = None,
                            candle_interval_minutes: int = 1,
                            underlying_interval_minutes: int = 1,
                            category: str = "unknown") -> dict[str, Any]:
    """Derive bounded book/candle features and an explicit data-quality result."""
    bid, ask = book.best_bid, book.best_ask
    bid_depth = sum(max(0.0, size) for _, size in book.bids[:5])
    ask_depth = sum(max(0.0, size) for _, size in book.asks[:5])
    both_sides = bid is not None and ask is not None
    spread = ask - bid if both_sides else None
    crossed = bool(both_sides and spread < -1e-9)
    imbalance = ((bid_depth - ask_depth) / (bid_depth + ask_depth)
                 if bid_depth + ask_depth > 0 else None)
    microprice = (((ask * bid_depth + bid * ask_depth) / (bid_depth + ask_depth))
                  if both_sides and bid_depth + ask_depth > 0 else None)
    mid = (bid + ask) / 2 if both_sides else None
    liquidity = bid_depth + ask_depth
    closes = [float(row["close"]) for row in candles if row.get("close") is not None]
    changes = [b - a for a, b in zip(closes, closes[1:])]
    momentum_3 = closes[-1] - closes[-4] if len(closes) >= 4 else None
    momentum_10 = closes[-1] - closes[-11] if len(closes) >= 11 else None
    volatility = (math.sqrt(sum(change * change for change in changes[-10:]) /
                            max(1, min(10, len(changes)))) if changes else None)
    reversal = None
    if len(changes) >= 4:
        recent, prior = changes[-1], sum(changes[-4:-1])
        if recent * prior < 0:
            reversal = abs(recent)
        else:
            reversal = 0.0
    candle_age = (max(0.0, observed_at - float(candles[-1].get("end_ts", 0)))
                  if candles else None)
    periods = []
    for row in candles:
        try:
            periods.append(max(1, int(row.get("period_minutes") or candle_interval_minutes)))
        except (TypeError, ValueError):
            continue
    effective_candle_interval = min(periods) if periods else candle_interval_minutes
    candle_report = analyze_candles(
        candles, observed_at=observed_at, base_minutes=effective_candle_interval,
    )
    underlying_report = analyze_candles(
        underlying_candles or [], observed_at=observed_at,
        base_minutes=underlying_interval_minutes,
    )
    reasons = []
    if not both_sides:
        reasons.append("two_sided_book_missing")
    if crossed:
        reasons.append("crossed_book")
    if bid_depth < 1 or ask_depth < 1:
        reasons.append("insufficient_top_five_depth")
    if spread is not None and spread > 0.20:
        reasons.append("spread_over_20c")
    if candle_age is not None and candle_age > 180:
        reasons.append("stale_market_candles")
    # Entries require an internally valid live two-sided quote. Candle data is
    # useful context but is not required for non-candle strategies.
    observation_allowed = (
        both_sides and not crossed and 0.0 <= float(bid) <= 1.0
        and 0.0 <= float(ask) <= 1.0 and float(bid) <= float(ask)
    )
    entry_allowed = observation_allowed and bid_depth >= 1 and ask_depth >= 1 and spread <= 0.20
    values = {
        "mid": mid,
        "spread": spread,
        "depth_imbalance": imbalance,
        "microprice_delta": microprice - mid if microprice is not None and mid is not None else None,
        "momentum_3": momentum_3,
        "momentum_10": momentum_10,
        "realized_volatility": volatility,
        "reversal": reversal,
        "volume_log": math.log1p(max(0.0, float(market_volume or 0.0))),
        "liquidity_log": math.log1p(liquidity),
        "spot_threshold_distance_pct": ((spot - threshold) / threshold
                                         if spot is not None and threshold else None),
        "strategy_probability": None,
        "candle_bullish_score": candle_report["bullish_score"],
        "candle_bearish_score": candle_report["bearish_score"],
        "candle_rsi_14": candle_report["rsi_14"],
        "candle_macd_histogram": candle_report["macd_histogram"],
        "candle_ma_trend_strength": candle_report["ma_trend_strength"],
        "candle_support_distance": candle_report["support_distance"],
        "candle_resistance_distance": candle_report["resistance_distance"],
        "candle_volume_ratio": candle_report["volume_ratio"],
        "spot_candle_bullish_score": underlying_report["bullish_score"],
        "spot_candle_bearish_score": underlying_report["bearish_score"],
        "spot_rsi_14": underlying_report["rsi_14"],
        "spot_macd_histogram": underlying_report["macd_histogram"],
        "spot_ma_trend_strength": underlying_report["ma_trend_strength"],
    }
    return {
        **values,
        "observed_at": float(observed_at),
        "quote_age_seconds": 0.0,
        "candle_age_seconds": candle_age,
        "bid_depth_top5": bid_depth,
        "ask_depth_top5": ask_depth,
        "spot_price": spot,
        "quality": "reliable" if entry_allowed else "unreliable",
        "observation_allowed": observation_allowed,
        "entry_allowed": entry_allowed,
        "rejection_reasons": reasons,
        "candlestick_context": {
            "category": str(category or "unknown"),
            "market": candle_report,
            "underlying": underlying_report,
        },
    }


def record_feature_sample(conn: sqlite3.Connection, ticker: str, features: dict,
                          observed_at: str | None = None) -> None:
    """Keep one point-in-time row per ticker, refreshing it while still open.

    Early discovery often happens before enough bars exist to calculate
    indicators. Update only unresolved labels, and only when the current
    observation has at least as much candle context. Once a result is attached,
    the historical training row is immutable.
    """
    # Learning may use a fresh, uncrossed two-sided quote even when its spread
    # or depth makes it unsuitable for a paper entry. Trading filters remain
    # unchanged; labels still come only from confirmed outcomes.
    if not features.get("observation_allowed", features.get("entry_allowed")):
        return
    stamp = observed_at or datetime.fromtimestamp(float(features["observed_at"]), UTC).isoformat()
    values = {name: features.get(name) for name in FEATURE_NAMES}
    values["__context"] = features.get("candlestick_context") or {}
    context = values["__context"]
    market_context = context.get("market") or {}
    underlying_context = context.get("underlying") or {}
    context_score = (
        2 * len(market_context.get("timeframes_minutes") or [])
        + 2 * len(underlying_context.get("timeframes_minutes") or [])
        + sum(len(frame.get("patterns") or [])
              for report in (market_context, underlying_context)
              for frame in (report.get("by_timeframe") or {}).values())
        + sum(features.get(name) is not None for name in (
            "candle_rsi_14", "candle_macd_histogram", "candle_ma_trend_strength",
            "spot_rsi_14", "spot_macd_histogram", "spot_ma_trend_strength",
        ))
    )
    values["__context_score"] = context_score
    conn.execute(
        "INSERT INTO bot_market_feature_samples(ticker,observed_at,features_json,result,resolved_at) "
        "VALUES(?,?,?,NULL,NULL) ON CONFLICT(ticker) DO UPDATE SET "
        "observed_at=excluded.observed_at,features_json=excluded.features_json "
        "WHERE bot_market_feature_samples.result IS NULL AND "
        "COALESCE(json_extract(bot_market_feature_samples.features_json,'$.__context_score'),-1) "
        "< json_extract(excluded.features_json,'$.__context_score')",
        (ticker, stamp, json.dumps(values, sort_keys=True)),
    )
    conn.commit()


def resolve_feature_sample(conn: sqlite3.Connection, ticker: str, result: str,
                           resolved_at: str | None = None) -> bool:
    if result not in ("yes", "no", "void"):
        return False
    cur = conn.execute(
        "UPDATE bot_market_feature_samples SET result=?,resolved_at=? "
        "WHERE ticker=? AND result IS NULL",
        (result, resolved_at or state.now_iso(), ticker),
    )
    conn.commit()
    return cur.rowcount > 0


def _vector(payload: str | dict) -> list[float]:
    row = json.loads(payload) if isinstance(payload, str) else payload
    defaults = {"mid": 0.5, "spread": 0.2, "depth_imbalance": 0.0,
                "microprice_delta": 0.0, "momentum_3": 0.0,
                "momentum_10": 0.0, "realized_volatility": 0.0, "reversal": 0.0,
                "volume_log": 0.0, "liquidity_log": 0.0,
                "spot_threshold_distance_pct": 0.0, "strategy_probability": 0.5,
                "candle_bullish_score": 0.0, "candle_bearish_score": 0.0,
                "candle_rsi_14": 50.0, "candle_macd_histogram": 0.0,
                "candle_ma_trend_strength": 0.0, "candle_support_distance": 0.0,
                "candle_resistance_distance": 0.0, "candle_volume_ratio": 1.0,
                "spot_candle_bullish_score": 0.0, "spot_candle_bearish_score": 0.0,
                "spot_rsi_14": 50.0, "spot_macd_histogram": 0.0,
                "spot_ma_trend_strength": 0.0}
    out = []
    for key in FEATURE_NAMES:
        value = row.get(key)
        if value is None or not math.isfinite(float(value)):
            value = defaults[key]
        out.append(float(value))
    return out


def _sigmoid(value: float) -> float:
    value = _clamp(value, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-value))


def _fit_logistic(train: list[tuple[list[float], int]],
                  validation: list[tuple[list[float], int]], *, sample_count: int) -> dict | None:
    if len(train) < MODEL_MIN_SAMPLES - MODEL_MIN_VALIDATION or len(validation) < MODEL_MIN_VALIDATION:
        return None
    means = [sum(row[0][i] for row in train) / len(train) for i in range(len(FEATURE_NAMES))]
    scales = []
    for i, mean in enumerate(means):
        variance = sum((row[0][i] - mean) ** 2 for row in train) / len(train)
        scales.append(max(math.sqrt(variance), 1e-6))
    def norm(x):
        return [(x[i] - means[i]) / scales[i] for i in range(len(x))]
    x_train = [norm(row[0]) for row in train]
    weights = [0.0] * len(FEATURE_NAMES)
    bias = 0.0
    rate, l2 = 0.08, 0.02
    for _ in range(500):
        grad = [0.0] * len(weights)
        gb = 0.0
        for x, (_, y) in zip(x_train, train):
            error = _sigmoid(bias + sum(w * v for w, v in zip(weights, x))) - y
            gb += error
            for i, value in enumerate(x):
                grad[i] += error * value
        n = float(len(train))
        bias -= rate * gb / n
        weights = [w - rate * (grad[i] / n + l2 * w) for i, w in enumerate(weights)]
    def predict(row):
        x = norm(row[0])
        return _sigmoid(bias + sum(w * v for w, v in zip(weights, x)))
    predictions = [predict(row) for row in validation]
    brier = sum((p - row[1]) ** 2 for p, row in zip(predictions, validation)) / len(validation)
    baseline = sum((0.5 - row[1]) ** 2 for row in validation) / len(validation)
    accuracy = sum((p >= 0.5) == bool(row[1]) for p, row in zip(predictions, validation)) / len(validation)
    baseline_accuracy = max(sum(row[1] for row in validation), len(validation) - sum(row[1] for row in validation)) / len(validation)
    # Activate only on a chronological holdout that beats both naive baselines.
    validated = brier <= baseline - 0.005 and accuracy >= baseline_accuracy
    return {
        "version": 1,
        "feature_names": list(FEATURE_NAMES),
        "means": means,
        "scales": scales,
        "weights": weights,
        "bias": bias,
        "sample_count": sample_count,
        "train_count": len(train),
        "validation_count": len(validation),
        "validation_brier": brier,
        "baseline_brier": baseline,
        "validation_accuracy": accuracy,
        "baseline_accuracy": baseline_accuracy,
        "validated": validated,
        "trained_at": datetime.now(UTC).isoformat(),
    }


def train_candidate(samples: list[tuple[str, str, str]], active: dict | None = None) -> dict:
    """Train on resolved, unique markets ordered by resolution time."""
    rows = []
    for ticker, resolved_at, raw in samples:
        try:
            values = json.loads(raw)
            label = 1 if values.pop("__result") == "yes" else 0
            rows.append((resolved_at, ticker, (_vector(values), label)))
        except (TypeError, ValueError, KeyError, json.JSONDecodeError):
            continue
    rows.sort(key=lambda row: (row[0], row[1]))
    if active and active.get("validated") and active.get("validation_latest_timestamp"):
        previous_validation_end = str(active["validation_latest_timestamp"])
        train_rows = [row for row in rows if row[0] <= previous_validation_end]
        validation_rows = [row for row in rows if row[0] > previous_validation_end]
        if len(validation_rows) < MODEL_MIN_VALIDATION:
            return {"status": "insufficient_fresh_validation", "sample_count": len(rows),
                    "fresh_validation_count": len(validation_rows), "active_model_preserved": True}
    else:
        split = int(len(rows) * 0.70)
        train_rows, validation_rows = rows[:split], rows[split:]
    candidate = _fit_logistic(
        [row[2] for row in train_rows], [row[2] for row in validation_rows],
        sample_count=len(rows),
    )
    if candidate is None:
        return {"status": "insufficient_data", "sample_count": len(rows), "active_model_preserved": bool(active)}
    candidate["training_latest_timestamp"] = train_rows[-1][0] if train_rows else None
    candidate["validation_latest_timestamp"] = validation_rows[-1][0] if validation_rows else None
    previous_brier = (active or {}).get("validation_brier")
    candidate["previous_model_validation_brier"] = previous_brier
    if active and active.get("validated"):
        active_predictions = [predict_yes(active, {name: value for name, value in zip(FEATURE_NAMES, row[2][0])})
                              for row in validation_rows]
        active_brier = sum((float(p) - row[2][1]) ** 2
                           for p, row in zip(active_predictions, validation_rows)) / len(validation_rows)
        candidate["active_model_fresh_validation_brier"] = active_brier
        if candidate["validation_brier"] > active_brier - 0.005:
            return {"status": "rejected", "candidate": candidate,
                    "active_model_preserved": True, "rejection_reason": "did_not_beat_active_model_on_fresh_holdout"}
    if active and active.get("validated") and not candidate["validated"]:
        return {"status": "rejected", "candidate": candidate, "active_model_preserved": True}
    return {"status": "activated" if candidate["validated"] else "rejected",
            "candidate": candidate, "active_model_preserved": bool(active and not candidate["validated"])}


def predict_yes(model: dict | None, features: dict) -> float | None:
    if not model or not model.get("validated"):
        return None
    # Keep previously validated models readable when new optional features are
    # added. Older models carry their original feature-name list and weights.
    names = model.get("feature_names") or FEATURE_NAMES
    values = _vector({name: features.get(name) for name in names})
    size = min(len(values), len(model.get("means", [])), len(model.get("scales", [])),
               len(model.get("weights", [])))
    if size == 0:
        return None
    norm = [(values[i] - float(model["means"][i])) / float(model["scales"][i])
            for i in range(size)]
    return _sigmoid(float(model["bias"]) + sum(float(model["weights"][i]) * norm[i]
                                                for i in range(size)))


def fit_from_database(conn: sqlite3.Connection, active: dict | None = None) -> dict:
    return train_candidate(training_samples_from_database(conn), active)


def training_samples_from_database(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    """Return observed features plus settlement/prediction outcomes verified by Kalshi.

    Settlements supply ledger-derived YES basis. Older signal records can also
    contribute one point-in-time strategy probability per ticker, but only
    when the Kalshi cache has a confirmed terminal result and the recorded
    signal predates market close. No historical price or result is inferred.
    """
    samples = []
    seen = set()
    rows = conn.execute(
        "SELECT ticker,resolved_at,features_json,result FROM bot_market_feature_samples "
        "ORDER BY observed_at,ticker"
    ).fetchall()
    for row in rows:
        ticker = str(row["ticker"] or "")
        if not ticker or row["result"] not in ("yes", "no") or not row["resolved_at"]:
            continue
        try:
            features = json.loads(row["features_json"])
            features["__result"] = row["result"]
            samples.append((ticker, row["resolved_at"], json.dumps(features)))
            # Only a valid, resolved feature observation owns this ticker.
            # An unresolved observation must not block a later verified
            # settlement/shadow label from supplying its first training sample.
            seen.add(ticker)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
    settlements = conn.execute(
        "SELECT ticker,ts,result,contracts,cost_basis FROM bot_settlements "
        "WHERE mode='paper' AND result IN ('yes','no') ORDER BY ts,ticker,rowid"
    ).fetchall()
    for row in settlements:
        ticker = str(row["ticker"] or "")
        if not ticker or ticker in seen:
            continue
        try:
            qty = float(row["contracts"])
            basis = float(row["cost_basis"])
            if abs(qty) < 1e-9:
                continue
            # Settlement cost_basis encodes the actual YES basis for both
            # long directions. Reject corrupt or impossible values.
            yes_mid = basis / qty if qty > 0 else 1.0 + basis / qty
            if not math.isfinite(yes_mid) or not 0.0 < yes_mid < 1.0:
                continue
            features = {name: None for name in FEATURE_NAMES}
            features["mid"] = yes_mid
            features["__result"] = str(row["result"])
            samples.append((ticker, str(row["ts"] or ""), json.dumps(features)))
            seen.add(ticker)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
    # Recover valid pre-upgrade prediction samples from bot_signals without
    # duplicating a ticker already represented by an observation or trade.
    signal_rows = conn.execute(
        "SELECT s.ticker,s.ts,s.fair_value,m.result,m.status,m.close_time,m.expiration_time "
        "FROM bot_signals s JOIN markets m ON m.ticker=s.ticker "
        "WHERE lower(COALESCE(m.status,'')) IN ('closed','settled','finalized','determined','resolved') "
        "AND lower(COALESCE(m.result,'')) IN ('yes','no') "
        "AND s.fair_value > 0 AND s.fair_value < 1 "
        "ORDER BY s.ts,s.id"
    ).fetchall()
    for row in signal_rows:
        ticker = str(row["ticker"] or "")
        if not ticker or ticker in seen:
            continue
        close_at = row["close_time"] or row["expiration_time"]
        signal_at = str(row["ts"] or "")
        # Exclude malformed or post-close signals to prevent label leakage.
        if not close_at or not signal_at or signal_at >= str(close_at):
            continue
        try:
            features = {name: None for name in FEATURE_NAMES}
            features["strategy_probability"] = float(row["fair_value"])
            features["__result"] = str(row["result"]).lower()
            samples.append((ticker, str(close_at), json.dumps(features)))
            seen.add(ticker)
        except (TypeError, ValueError):
            continue
    # Use verified, resolved shadow outcomes that were known at the signal time.
    # Each ticker contributes at most one independent label across all strategies
    # and minute buckets; exclude outcomes that disagree with the venue cache.
    shadow_rows = conn.execute(
        "SELECT t.ticker,t.side,t.fair_value,t.entry_price,t.created_at,t.market_result,"
        "t.market_context_json,"
        "t.settled_at,t.market_close_time,m.result AS cached_result,m.status AS cached_status,"
        "m.close_time,m.expiration_time "
        "FROM bot_shadow_trades t LEFT JOIN markets m ON m.ticker=t.ticker "
        "WHERE t.status='settled' AND lower(COALESCE(t.market_result,'')) IN ('yes','no') "
        "ORDER BY t.created_at,t.ticker,t.strategy,t.id"
    ).fetchall()
    for row in shadow_rows:
        ticker = str(row["ticker"] or "")
        if not ticker or ticker in seen:
            continue
        result = str(row["market_result"] or "").lower()
        cached_result = str(row["cached_result"] or "").lower()
        cached_status = str(row["cached_status"] or "").lower()
        side = str(row["side"] or "").lower()
        created_at = str(row["created_at"] or "")
        settled_at = str(row["settled_at"] or "")
        close_at = row["market_close_time"] or row["close_time"] or row["expiration_time"]
        terminal_status = cached_status in ("closed", "settled", "finalized", "determined", "resolved")
        cache_conflicts = terminal_status and cached_result in ("yes", "no") and cached_result != result
        # The settlement worker marks a shadow row settled only after the
        # venue returns a decisive result and terminal market status. Persisting
        # that official close time lets the sample survive market-cache eviction.
        # If a retained terminal cache record contradicts it, reject the sample.
        if (result not in ("yes", "no") or cache_conflicts
                or side not in ("yes", "no") or not created_at or not settled_at
                or not close_at or created_at >= str(close_at) or created_at >= settled_at):
            continue
        try:
            fair_value = float(row["fair_value"])
            entry_price = float(row["entry_price"])
            if (not math.isfinite(fair_value) or not 0.0 < fair_value < 1.0
                    or not math.isfinite(entry_price) or not 0.0 < entry_price < 1.0):
                continue
            yes_price = entry_price if side == "yes" else 1.0 - entry_price
            features = {name: None for name in FEATURE_NAMES}
            try:
                context = json.loads(row["market_context_json"] or "{}")
                features.update(context.get("features") or {})
                candle_context = context.get("candlestick_context") or {}
                if candle_context:
                    features["__context"] = {"market": candle_context.get("market") or {},
                                              "underlying": candle_context.get("underlying") or {},
                                              "category": candle_context.get("category", "unknown")}
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
            features["mid"] = yes_price
            features["strategy_probability"] = fair_value
            features["__result"] = result
            samples.append((ticker, str(close_at), json.dumps(features)))
            seen.add(ticker)
        except (TypeError, ValueError):
            continue
    samples.sort(key=lambda item: (item[1], item[0]))
    return samples


def market_feature_report(conn: sqlite3.Connection) -> dict:
    total = conn.execute("SELECT COUNT(*) FROM bot_market_feature_samples").fetchone()[0]
    labeled = conn.execute("SELECT COUNT(*) FROM bot_market_feature_samples WHERE result IN ('yes','no')").fetchone()[0]
    legacy = conn.execute(
        "SELECT COUNT(*) FROM bot_settlements WHERE mode='paper' AND result IN ('yes','no')"
    ).fetchone()[0]
    pattern_stats: dict[str, dict[str, int]] = {}
    pattern_directions = {
        "bullish_engulfing": 1, "bullish_harami": 1, "hammer": 1,
        "inverted_hammer": 1, "morning_star": 1, "three_white_soldiers": 1,
        "marubozu_bullish": 1, "breakout_up": 1,
        "false_breakout_down": 1, "uptrend_pullback_recovery": 1,
        "uptrend_continuation": 1, "bear_trend_exhaustion": 1,
        "bearish_engulfing": -1, "bearish_harami": -1, "hanging_man": -1,
        "shooting_star": -1, "evening_star": -1, "three_black_crows": -1,
        "marubozu_bearish": -1, "breakout_down": -1,
        "false_breakout_up": -1, "downtrend_pullback_rejection": -1,
        "downtrend_continuation": -1, "bull_trend_exhaustion": -1,
    }
    rows = conn.execute(
        "SELECT features_json,result FROM bot_market_feature_samples WHERE result IN ('yes','no')"
    ).fetchall()
    for row in rows:
        try:
            payload = json.loads(row["features_json"] or "{}")
            context = payload.get("__context") or {}
            market = context.get("market") or {}
            by_timeframe = market.get("by_timeframe") or {}
            for timeframe, frame in by_timeframe.items():
                for pattern in frame.get("patterns") or []:
                    key = f"{timeframe}m:{pattern}"
                    item = pattern_stats.setdefault(
                        key, {"samples": 0, "directional_samples": 0, "directional_hits": 0},
                    )
                    item["samples"] += 1
                    direction = pattern_directions.get(str(pattern).lower(), 0)
                    if direction:
                        item["directional_samples"] += 1
                    if direction and ((row["result"] == "yes") == (direction > 0)):
                        item["directional_hits"] += 1
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
    return {"feature_markets_recorded": int(total), "resolved_feature_markets": int(labeled),
            "verified_legacy_settlement_markets": int(legacy),
            "resolved_training_markets": len(training_samples_from_database(conn)),
            "minimum_model_samples": MODEL_MIN_SAMPLES,
            "candlestick_learning": {
                key: {**value, "directional_hit_rate": round(value["directional_hits"] / value["directional_samples"], 4)
                      if value["directional_samples"] else None}
                for key, value in sorted(pattern_stats.items())
            }}

