"""Persistent, non-executing paper shadow strategy evaluation."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3

from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.execution import state
from kalshi_bot.strategies.base import Signal

QUICK_EXIT_NET = 0.05
TRAIL_ACTIVATION_NET = 0.20
TRAIL_GIVEBACK_NET = 0.05
MIN_TRAIL_EXIT_NET = 0.01
SHADOW_EXIT_SLIPPAGE_PER_CONTRACT = 0.01


def record_shadow_signal(
    conn: sqlite3.Connection,
    signal: Signal,
    entry_price: float | None,
    *,
    observed_at: dt.datetime,
    acted: bool = False,
    skip_reason: str = "shadow only",
    market_context: dict | None = None,
) -> bool:
    """Store one unit-sized hypothetical trade per strategy/market/minute."""
    if signal.side not in ("yes", "no"):
        return False
    if entry_price is not None and not 0.0 < float(entry_price) < 1.0:
        entry_price = None
    bucket = int(observed_at.timestamp()) // 60
    fee = taker_fee(float(entry_price), 1.0) if entry_price is not None else 0.0
    context = market_context or {}
    context_json = "{}"
    if context:
        context_json = json.dumps({
            "candlestick_context": context.get("candlestick_context") or {},
            "independent_decision_review": context.get("independent_decision_review") or {},
            "features": {key: context.get(key) for key in (
                "candle_bullish_score", "candle_bearish_score", "candle_rsi_14",
                "candle_macd_histogram", "candle_ma_trend_strength",
                "spot_candle_bullish_score", "spot_candle_bearish_score",
                "spot_rsi_14", "spot_macd_histogram", "spot_ma_trend_strength",
            )},
        }, sort_keys=True, separators=(",", ":"))
    existing = conn.execute(
        "SELECT 1 FROM bot_shadow_trades WHERE strategy=? AND ticker=? AND side=? AND signal_bucket=?",
        (signal.strategy or "unknown", signal.ticker, signal.side, bucket),
    ).fetchone()
    cur = conn.execute(
        "INSERT INTO bot_shadow_trades(strategy,ticker,side,fair_value,entry_price,entry_fee,"
        "signal_bucket,created_at,acted,skip_reason,market_context_json) VALUES(?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(strategy,ticker,side,signal_bucket) DO UPDATE SET "
        "acted=MAX(bot_shadow_trades.acted,excluded.acted),skip_reason=excluded.skip_reason,"
        "market_context_json=CASE WHEN excluded.market_context_json='{}' "
        "THEN bot_shadow_trades.market_context_json ELSE excluded.market_context_json END",
        (signal.strategy or "unknown", signal.ticker, signal.side, float(signal.fair_value),
         entry_price, fee, bucket, observed_at.isoformat(), int(acted), str(skip_reason)[:180],
         context_json),
    )
    conn.commit()
    return existing is None and cur.rowcount > 0


def observe_shadow_quotes(
    conn: sqlite3.Connection,
    ticker: str,
    yes_bid: float | None,
    yes_ask: float | None,
) -> None:
    """Mark hypothetical exits net of both entry and exit fees."""
    rows = conn.execute(
        "SELECT id,side,entry_price,entry_fee,best_exit_pnl,quick_exit_pnl,trailing_exit_pnl "
        "FROM bot_shadow_trades WHERE ticker=? AND status='pending' AND entry_price IS NOT NULL",
        (ticker,),
    ).fetchall()
    for row in rows:
        if row["side"] == "yes":
            exit_price = yes_bid
        else:
            exit_price = (1.0 - yes_ask) if yes_ask is not None else None
        if exit_price is None or not 0.0 < float(exit_price) < 1.0:
            continue
        exit_fee = taker_fee(float(exit_price), 1.0)
        net = float(exit_price) - float(row["entry_price"]) - float(row["entry_fee"]) - exit_fee
        old_best = row["best_exit_pnl"]
        best = max(float(old_best) if old_best is not None else float("-inf"), net)
        quick = row["quick_exit_pnl"]
        if quick is None and net >= QUICK_EXIT_NET:
            quick = net
        trailing = row["trailing_exit_pnl"]
        if (trailing is None and best >= TRAIL_ACTIVATION_NET
                and best - net >= TRAIL_GIVEBACK_NET and net >= MIN_TRAIL_EXIT_NET):
            trailing = net
        conn.execute(
            "UPDATE bot_shadow_trades SET best_exit_pnl=?,quick_exit_pnl=?,trailing_exit_pnl=? WHERE id=?",
            (best, quick, trailing, row["id"]),
        )
    if rows:
        conn.commit()


def settle_shadow_trades(
    conn: sqlite3.Connection, ticker: str, result: str, *,
    market_close_time: str | None = None,
    settlement_value: float | None = None,
) -> int:
    """Resolve shadow holds when the venue publishes the market result."""
    result = str(result or "").lower()
    if result not in ("yes", "no", "void", "scalar"):
        return 0
    if result == "scalar" and (settlement_value is None or not 0.0 <= float(settlement_value) <= 1.0):
        return 0
    rows = conn.execute(
        "SELECT id,side,entry_price,entry_fee FROM bot_shadow_trades "
        "WHERE ticker=? AND status='pending'",
        (ticker,),
    ).fetchall()
    settled_at = dt.datetime.now(dt.UTC).isoformat()
    for row in rows:
        if row["entry_price"] is None:
            hold_pnl = None
        elif result == "void":
            hold_pnl = -float(row["entry_fee"])
        elif result == "scalar":
            payout = (float(settlement_value) if row["side"] == "yes"
                      else 1.0 - float(settlement_value))
            hold_pnl = payout - float(row["entry_price"]) - float(row["entry_fee"])
        else:
            payout = 1.0 if row["side"] == result else 0.0
            hold_pnl = payout - float(row["entry_price"]) - float(row["entry_fee"])
        conn.execute(
            "UPDATE bot_shadow_trades SET market_result=?,hold_pnl=?,status='settled',settled_at=?,"
            "market_close_time=? WHERE id=?",
            (result, hold_pnl, settled_at, market_close_time, row["id"]),
        )
    conn.commit()
    return len(rows)


def pending_shadow_tickers(conn: sqlite3.Connection) -> list[str]:
    return [row["ticker"] for row in conn.execute(
        "SELECT DISTINCT ticker FROM bot_shadow_trades WHERE status='pending'"
    )]


def shadow_performance(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT strategy,COUNT(*) AS signals,SUM(status='settled') AS settled,"
        "SUM(status='pending') AS pending,SUM(acted=0) AS shadow_only,"
        "SUM(CASE WHEN hold_pnl>0 THEN 1 ELSE 0 END) AS hold_wins,"
        "SUM(CASE WHEN hold_pnl<0 THEN 1 ELSE 0 END) AS hold_losses,"
        "SUM(COALESCE(hold_pnl,0)) AS hold_net,"
        "SUM(hold_pnl IS NOT NULL) AS hold_samples,"
        "SUM(quick_exit_pnl IS NOT NULL) AS quick_exit_samples,"
        "SUM(trailing_exit_pnl IS NOT NULL) AS trailing_exit_samples,"
        "AVG(hold_pnl) AS avg_hold_pnl,AVG(quick_exit_pnl) AS avg_quick_exit,"
        "AVG(trailing_exit_pnl) AS avg_trailing_exit,"
        "AVG(best_exit_pnl) AS avg_best_exit FROM bot_shadow_trades GROUP BY strategy ORDER BY strategy"
    ).fetchall()
    return [dict(row) for row in rows]


def _candlestick_pattern_backtest(rows) -> dict:
    """Chronologically score settled candle-pattern shadow entries after fees.

    Entries are hypothetical one-contract quotes. Outcomes come only from
    settled shadow rows; no live/account state is changed by this report.
    """
    directions = {
        "bullish_engulfing": 1, "bullish_harami": 1, "hammer": 1,
        "inverted_hammer": 1, "morning_star": 1, "three_white_soldiers": 1,
        "marubozu_bullish": 1, "breakout_up": 1, "false_breakout_down": 1,
        "uptrend_pullback_recovery": 1, "uptrend_continuation": 1,
        "bear_trend_exhaustion": 1,
        "bearish_engulfing": -1, "bearish_harami": -1, "hanging_man": -1,
        "shooting_star": -1, "evening_star": -1, "three_black_crows": -1,
        "marubozu_bearish": -1, "breakout_down": -1, "false_breakout_up": -1,
        "downtrend_pullback_rejection": -1, "downtrend_continuation": -1,
        "bull_trend_exhaustion": -1,
    }
    buckets = {}
    seen = set()
    for row in rows:
        try:
            entry = float(row["entry_price"])
            side = str(row["side"]).lower()
            if not 0.0 < entry < 1.0 or side not in {"yes", "no"}:
                continue
            payload = json.loads(row["market_context_json"] or "{}")
            candle_context = payload.get("candlestick_context") or {}
            created = str(row["created_at"] or "")
            close = str(row["market_close_time"] or "")
            expiry_bucket = "unknown"
            try:
                opened_at = dt.datetime.fromisoformat(created.replace("Z", "+00:00"))
                closed_at = dt.datetime.fromisoformat(close.replace("Z", "+00:00"))
                if opened_at.tzinfo is None:
                    opened_at = opened_at.replace(tzinfo=dt.UTC)
                if closed_at.tzinfo is None:
                    closed_at = closed_at.replace(tzinfo=dt.UTC)
                minutes_left = (closed_at - opened_at).total_seconds() / 60.0
                if minutes_left < 0:
                    continue
                expiry_bucket = ("under_15m" if minutes_left <= 15
                                 else "15m_to_1h" if minutes_left <= 60
                                 else "over_1h")
            except (TypeError, ValueError, AttributeError):
                pass
            price_bucket = ("50_to_80c" if 0.50 <= entry <= 0.80
                            else "under_50c" if entry < 0.50 else "over_80c")
            strategy = str(row["strategy"] or "unknown")
            event = str(row["event_key"] or row["ticker"])
            for source in ("market", "underlying"):
                report = candle_context.get(source) or {}
                for timeframe, frame in (report.get("by_timeframe") or {}).items():
                    for pattern in frame.get("patterns") or ():
                        pattern = str(pattern).lower()
                        direction = directions.get(pattern, 0)
                        if not direction:
                            continue
                        aligned = ((side == "yes") == (direction > 0))
                        key = (strategy, source, str(timeframe), pattern,
                               "aligned" if aligned else "opposing",
                               price_bucket, expiry_bucket)
                        dedup_key = (key, event)
                        if dedup_key in seen:
                            continue
                        seen.add(dedup_key)
                        buckets.setdefault(key, []).append({
                            "created_at": created,
                            "hold": float(row["hold_pnl"]),
                            "quick": (float(row["quick_exit_pnl"])
                                      if row["quick_exit_pnl"] is not None else None),
                            "trailing": (float(row["trailing_exit_pnl"])
                                         if row["trailing_exit_pnl"] is not None else None),
                        })
        except (TypeError, ValueError, KeyError, json.JSONDecodeError):
            continue

    groups = []
    for key, samples in buckets.items():
        samples.sort(key=lambda item: item["created_at"])
        split = int(len(samples) * 0.70)
        if len(samples) >= 2:
            split = min(len(samples) - 1, max(1, split))
        train, validation = samples[:split], samples[split:]
        if not validation:
            continue

        def net(values, column, stress):
            selected = [item[column] for item in values if item[column] is not None]
            return {
                "samples": len(selected),
                "net_after_fees": round(sum(selected), 4),
                "net_after_fees_and_slippage": round(
                    sum(selected) - len(selected) * 0.01, 4),
                "wins": sum(value > 0 for value in selected),
                "losses": sum(value < 0 for value in selected),
                "slippage_assumption_per_contract": 0.01 if selected else None,
                "slippage_stage": stress,
            }
        strategy, source, timeframe, pattern, alignment, price_bucket, expiry_bucket = key
        hold = net(validation, "hold", "entry")
        groups.append({
            "strategy": strategy, "source": source, "timeframe_minutes": timeframe,
            "pattern": pattern, "alignment": alignment, "entry_price_band": price_bucket,
            "time_to_close_band": expiry_bucket,
            "events": len(samples), "training_events": len(train),
            "validation_events": len(validation),
            "training_hold_net_after_entry_fees": round(
                sum(item["hold"] for item in train), 4),
            "validation_hold": hold,
            "validation_quick_exit": net(validation, "quick", "exit"),
            "validation_trailing_exit": net(validation, "trailing", "exit"),
            "chronological_holdout_positive_after_cost_stress": (
                hold["samples"] >= 10 and hold["net_after_fees_and_slippage"] > 0
            ),
        })
    sort_key = lambda item: (
        not item["chronological_holdout_positive_after_cost_stress"],
        -item["validation_hold"]["net_after_fees_and_slippage"],
        -item["validation_events"], item["strategy"], item["pattern"],
    )
    groups.sort(key=sort_key)
    price_bands = ("under_50c", "50_to_80c", "over_80c")
    selected = []
    price_band_summary = {}
    for band in price_bands:
        band_groups = [item for item in groups if item["entry_price_band"] == band]
        selected.extend(band_groups[:10])
        price_band_summary[band] = {
            "groups_evaluated": len(band_groups),
            "profitable_holdout_groups": sum(
                item["chronological_holdout_positive_after_cost_stress"]
                for item in band_groups
            ),
            "best_holdout_net_after_fees_and_slippage": (
                band_groups[0]["validation_hold"]["net_after_fees_and_slippage"]
                if band_groups else None
            ),
            "returned_groups": min(10, len(band_groups)),
        }
    selected.sort(key=sort_key)
    return {
        "method": "officially settled candle shadow entries; first event per strategy/pattern/band; 70/30 chronological split; entry fee included; 1c adverse slippage stress",
        "groups": selected,
        "groups_evaluated": len(groups),
        "price_band_summary": price_band_summary,
        "profitable_holdout_groups": sum(
            item["chronological_holdout_positive_after_cost_stress"] for item in groups
        ),
        "minimum_holdout_events_for_profit_flag": 10,
    }


def shadow_research_report(conn: sqlite3.Connection) -> dict:
    """Report raw and event-deduplicated counterfactual performance.

    Repeated minute snapshots and sibling contracts from one event are highly
    correlated. For the overall metric, retain only the first settled row per
    event. Strategy attribution separately retains the first row per strategy
    and event. The report never changes execution or training data.
    """
    rows = conn.execute(
        "SELECT t.id,t.strategy,t.ticker,t.side,t.entry_price,t.entry_fee,t.hold_pnl,"
        "t.quick_exit_pnl,t.trailing_exit_pnl,t.market_result,t.signal_bucket,t.created_at,"
        "t.market_close_time,t.market_context_json,COALESCE(NULLIF(m.event_ticker,''),t.ticker) event_key,"
        "COALESCE(NULLIF(s.category,''),NULLIF(sr.category,''),'unknown') category "
        "FROM bot_shadow_trades t LEFT JOIN markets m ON m.ticker=t.ticker "
        "LEFT JOIN bot_market_scan_state s ON s.ticker=t.ticker "
        "LEFT JOIN series sr ON sr.ticker=m.series_ticker "
        "WHERE t.status='settled' AND t.market_result IN ('yes','no') "
        "AND t.hold_pnl IS NOT NULL AND t.entry_price IS NOT NULL "
        "ORDER BY t.created_at,t.signal_bucket,t.id"
    ).fetchall()
    if not rows:
        return {"raw_observations": 0, "deduplicated_events": 0,
                "raw_hold_net": 0.0, "deduplicated_hold_net": 0.0,
                "market_implied_brier": None, "strategies": [],
                "candlestick_pattern_backtest": _candlestick_pattern_backtest([])}

    raw_net = sum(float(row["hold_pnl"]) for row in rows)
    event_first: dict[str, object] = {}
    strategy_event_first: dict[tuple[str, str], object] = {}
    for row in rows:
        event_key = str(row["event_key"] or row["ticker"])
        event_first.setdefault(event_key, row)
        strategy_event_first.setdefault((str(row["strategy"] or "unknown"), event_key), row)

    def summarize(sample_rows):
        net = sum(float(row["hold_pnl"]) for row in sample_rows)
        prices, labels = [], []
        for row in sample_rows:
            entry = float(row["entry_price"])
            yes_probability = entry if row["side"] == "yes" else 1.0 - entry
            prices.append(min(1.0, max(0.0, yes_probability)))
            labels.append(1 if row["market_result"] == "yes" else 0)
        brier = (sum((p - y) ** 2 for p, y in zip(prices, labels)) / len(labels)
                 if labels else None)
        return {"events": len(sample_rows), "hold_net": net,
                "mean_net_per_event": net / len(sample_rows) if sample_rows else None,
                "market_implied_brier": brier}

    per_strategy: dict[str, list] = {}
    for (strategy, _event), row in strategy_event_first.items():
        per_strategy.setdefault(strategy, []).append(row)
    strategy_report = []
    for strategy, sample_rows in sorted(per_strategy.items()):
        exit_metrics = {}
        for method, column in (("hold_to_settlement", "hold_pnl"),
                               ("quick_exit", "quick_exit_pnl"),
                               ("trailing_exit", "trailing_exit_pnl")):
            values = [float(row[column]) for row in sample_rows if row[column] is not None]
            exit_metrics[method] = {
                "samples": len(values),
                "net_after_fees": round(sum(values), 4),
                "mean_net_after_fees": round(sum(values) / len(values), 6) if values else None,
                "wins": sum(value > 0 for value in values),
                "losses": sum(value < 0 for value in values),
                # Shadow exit quotes use executable best bid/ask and both taker
                # fees; subtract one more tick on the exit to stress unmodeled
                # queue position and depth slippage.
                "net_after_fees_and_1c_exit_slippage": round(
                    sum(values) - len(values) * SHADOW_EXIT_SLIPPAGE_PER_CONTRACT, 4),
            }
        strategy_report.append({"strategy": strategy, **summarize(sample_rows),
                                "exit_methods": exit_metrics})

    # Replay the actual settled expiry_convergence shadow observations using
    # only information available at the recorded entry. Each event contributes
    # its first observation, avoiding repeated-minute/sibling-market inflation.
    expiry_rows = per_strategy.get("expiry_convergence", [])
    expiry_grid = []
    for min_price, max_price, max_hours in (
        (0.90, 0.985, 6.0), (0.93, 0.985, 6.0), (0.95, 0.985, 6.0),
        (0.90, 0.985, 3.0), (0.90, 0.985, 1.0),
    ):
        eligible = []
        for row in expiry_rows:
            try:
                entry_at = dt.datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00"))
                close_at = dt.datetime.fromisoformat(str(row["market_close_time"]).replace("Z", "+00:00"))
                hours_left = (close_at - entry_at).total_seconds() / 3600.0
            except (TypeError, ValueError, AttributeError):
                continue
            price = float(row["entry_price"])
            if min_price <= price <= max_price and 0 <= hours_left <= max_hours:
                eligible.append(row)
        net = sum(float(row["hold_pnl"]) for row in eligible)
        expiry_grid.append({
            "entry_price_min": min_price, "entry_price_max": max_price,
            "hours_to_close_max": max_hours, "events": len(eligible),
            "wins": sum(float(row["hold_pnl"]) > 0 for row in eligible),
            "losses": sum(float(row["hold_pnl"]) < 0 for row in eligible),
            "net_after_entry_fees": round(net, 4),
            "net_after_entry_fees_and_1c_entry_slippage": round(
                net - len(eligible) * 0.01, 4),
        })

    market_specific: dict[tuple[str, str], list] = {}
    for (strategy, _event), row in strategy_event_first.items():
        category = _shadow_market_category(str(row["ticker"] or ""), str(row["category"] or ""))
        market_specific.setdefault((strategy, category), []).append(row)
    market_report = []
    for (strategy, category), sample_rows in sorted(market_specific.items()):
        values = [float(row["hold_pnl"]) for row in sample_rows]
        market_report.append({"strategy": strategy, "category": category,
                              "events": len(values), "hold_net_after_fees": round(sum(values), 4),
                              "mean_net_after_fees": round(sum(values) / len(values), 6),
                              "wins": sum(value > 0 for value in values),
                              "losses": sum(value < 0 for value in values)})
    return {
        "raw_observations": len(rows),
        "deduplicated_events": len(event_first),
        "raw_hold_net": raw_net,
        "deduplicated_hold_net": sum(float(row["hold_pnl"]) for row in event_first.values()),
        "market_implied_brier": summarize(list(event_first.values()))["market_implied_brier"],
        "strategies": strategy_report,
        "market_specific_shadow": market_report,
        "candlestick_pattern_backtest": _candlestick_pattern_backtest(rows),
        "expiry_convergence_backtest": {
            "source": "settled expiry_convergence shadow rows; first row per event",
            "execution_cost_note": "reported P/L includes recorded entry taker fees; stress adds 1 cent per contract at entry; historical depth beyond top quote is unavailable",
            "grid": expiry_grid,
        },
    }


def _shadow_market_category(ticker: str, stored_category: str) -> str:
    """Recover broad category labels for settled shadow rows after cache eviction."""
    raw = stored_category.strip()
    if raw and raw.lower() not in {"other", "unknown", "uncategorized"}:
        return raw
    series = ticker.split("-", 1)[0].upper()
    if series.startswith(("KXNBA", "KXNFL", "KXMLB", "KXNHL", "KXWNBA", "KXNCAAB",
                          "KXNCAAM", "KXNCAAF", "KXATP", "KXWTA", "KXUFC", "KXMMA",
                          "KXEPL", "KXMLS", "KXSOCCER", "KXCRICKET", "KXTENNIS")):
        return "Sports"
    if series.startswith(("KXBTC", "KXETH", "KXSOL", "KXZEC", "KXDOGE", "KXXRP", "KXADA")):
        return "Crypto"
    if series.startswith(("KXHIGH", "KXLOW", "KXWEATHER", "KXRAIN", "KXSNOW", "KXHURRICANE")):
        return "Climate and Weather"
    if series.startswith(("KXGOLD", "KXSILVER", "KXWTI", "KXOIL", "KXNG")):
        return "Commodities"
    if series.startswith(("KXSP", "KXNASDAQ", "KXDOW", "KXRUSSELL", "KXINX", "KXSTOCK")):
        return "Financials"
    return "Other"
