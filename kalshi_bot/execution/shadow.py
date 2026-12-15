"""Persistent, non-executing paper shadow strategy evaluation."""

from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from collections import Counter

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
                "momentum_3", "momentum_10", "realized_volatility",
                "microprice_delta", "depth_imbalance", "spread",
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
    """Evaluate candle entries by executable side/price and paired exit policy.

    Only officially settled shadow opportunities are used. Exit policies are
    scored on the same chronological holdout: an early exit uses its observed
    net only when its trigger fired; otherwise that policy holds to settlement.
    No live/account state is changed by this report.
    """
    directions = {
        "downtrend_continuation": -1,
        "breakout_down": -1,
        "uptrend_continuation": 1,
        "breakout_up": 1,
    }
    price_bands = (
        ("10_to_30c", 0.10, 0.30),
        ("30_to_50c", 0.30, 0.50),
        ("50_to_70c", 0.50, 0.70),
        ("70_to_80c", 0.70, 0.80),
        ("80_to_90c", 0.80, 0.90),
        ("90_to_95c", 0.90, 0.95),
    )

    def price_band(entry: float) -> str:
        for name, lower, upper in price_bands:
            if lower <= entry < upper or (name == "90_to_95c" and entry == upper):
                return name
        return "under_10c" if entry < 0.10 else "over_95c"

    def finite_number(value):
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return result if math.isfinite(result) else None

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
            features = payload.get("features") or {}
            momentum_3 = finite_number(features.get("momentum_3"))
            momentum_10 = finite_number(features.get("momentum_10"))
            side_direction = 1 if side == "yes" else -1
            directional_momentum = [
                value * side_direction for value in (momentum_3, momentum_10)
                if value is not None and abs(value) > 1e-12
            ]
            if not directional_momentum:
                momentum_alignment = "unknown"
            elif all(value > 0 for value in directional_momentum):
                momentum_alignment = "aligned"
            elif all(value < 0 for value in directional_momentum):
                momentum_alignment = "opposed"
            else:
                momentum_alignment = "mixed"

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

            acted = bool(row["acted"])
            skip_reason = str(row["skip_reason"] or "").strip()
            decision_status = (
                "acted" if acted else
                "shadow_only" if not skip_reason or skip_reason.lower() in {
                    "shadow only", "parallel shadow only",
                } else "rejected"
            )
            result = str(row["market_result"] or "").lower()
            price_bucket = price_band(entry)
            strategy = str(row["strategy"] or "unknown")
            event = str(row["event_key"] or row["ticker"])
            for source in ("market", "underlying"):
                report = candle_context.get(source) or {}
                for timeframe, frame in (report.get("by_timeframe") or {}).items():
                    for pattern in frame.get("patterns") or ():
                        pattern = str(pattern).lower()
                        direction = directions.get(pattern)
                        if direction is None:
                            continue
                        aligned = ((side == "yes") == (direction > 0))
                        key = (
                            strategy, source, str(timeframe), pattern,
                            "aligned" if aligned else "opposing",
                            side, price_bucket, expiry_bucket,
                            momentum_alignment, decision_status,
                        )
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
                            "momentum_3": momentum_3,
                            "momentum_10": momentum_10,
                            "market_result": result,
                            "skip_reason": skip_reason,
                        })
        except (TypeError, ValueError, KeyError, json.JSONDecodeError):
            continue

    def exit_policy_metrics(values):
        """Compare hold, quick and trailing policies on identical opportunities."""
        policies = {}
        for name, exit_column in (
            ("hold_to_settlement", None),
            ("quick_exit", "quick"),
            ("trailing_exit", "trailing"),
        ):
            nets = []
            triggers = 0
            for item in values:
                did_exit = exit_column is not None and item[exit_column] is not None
                net = item[exit_column] if did_exit else item["hold"]
                if did_exit:
                    triggers += 1
                # Shadow PnL includes fees. Apply entry slippage to every policy
                # and exit slippage only where an early exit actually filled.
                slippage = 0.01 + (0.01 if did_exit else 0.0)
                nets.append((float(net), slippage))
            fee_net = sum(value for value, _ in nets)
            stressed = sum(value - cost for value, cost in nets)
            baseline = policies.get("hold_to_settlement", {}).get(
                "net_after_fees_and_slippage"
            )
            policies[name] = {
                "samples": len(values),
                "triggered_exits": triggers,
                "net_after_fees": round(fee_net, 4),
                "net_after_fees_and_slippage": round(stressed, 4),
                "delta_vs_settlement_after_cost_stress": (
                    0.0 if name == "hold_to_settlement" else None
                ),
                "wins": sum(value - cost > 0 for value, cost in nets),
                "losses": sum(value - cost < 0 for value, cost in nets),
            }
            if name != "hold_to_settlement" and baseline is not None:
                policies[name]["delta_vs_settlement_after_cost_stress"] = round(
                    stressed - baseline, 4
                )
        return policies

    groups = []
    minimum_total_events = 100
    minimum_holdout_events = 30
    for key, samples in buckets.items():
        samples.sort(key=lambda item: item["created_at"])
        split = int(len(samples) * 0.70)
        if len(samples) >= 2:
            split = min(len(samples) - 1, max(1, split))
        train, validation = samples[:split], samples[split:]
        if not validation:
            continue

        def hold_net(values):
            return round(sum(item["hold"] for item in values), 4)

        training_policies = exit_policy_metrics(train)
        validation_policies = exit_policy_metrics(validation)
        selected_policy = max(
            training_policies,
            key=lambda name: (
                training_policies[name]["net_after_fees_and_slippage"],
                name == "hold_to_settlement",
            ),
        )
        training_selected_net = training_policies[selected_policy][
            "net_after_fees_and_slippage"
        ]
        validation_selected_net = validation_policies[selected_policy][
            "net_after_fees_and_slippage"
        ]
        validated = (
            len(samples) >= minimum_total_events
            and len(validation) >= minimum_holdout_events
            and training_selected_net > 0.0
            and validation_selected_net > 0.0
        )
        (strategy, source, timeframe, pattern, alignment, side, price_bucket,
         expiry_bucket, momentum_alignment, decision_status) = key
        holdout_results = Counter(item["market_result"] for item in validation)
        rejected_reasons = Counter(
            item["skip_reason"] for item in samples
            if decision_status == "rejected" and item["skip_reason"]
        )
        momentum_3_values = [item["momentum_3"] for item in samples
                             if item["momentum_3"] is not None]
        momentum_10_values = [item["momentum_10"] for item in samples
                              if item["momentum_10"] is not None]
        groups.append({
            "strategy": strategy, "source": source, "timeframe_minutes": timeframe,
            "pattern": pattern, "alignment": alignment, "side": side,
            "entry_price_band": price_bucket,
            "time_to_close_band": expiry_bucket,
            "momentum_alignment": momentum_alignment,
            "decision_status": decision_status,
            "events": len(samples), "training_events": len(train),
            "validation_events": len(validation),
            "official_validation_outcomes": dict(holdout_results),
            "rejected_opportunities": sum(rejected_reasons.values()),
            "rejection_reasons": dict(rejected_reasons),
            "mean_momentum_3": round(sum(momentum_3_values) / len(momentum_3_values), 6)
            if momentum_3_values else None,
            "mean_momentum_10": round(sum(momentum_10_values) / len(momentum_10_values), 6)
            if momentum_10_values else None,
            "training_hold_net_after_fees": hold_net(train),
            "training_hold_net_after_cost_stress": training_policies[
                "hold_to_settlement"
            ]["net_after_fees_and_slippage"],
            "training_exit_policies_identical_opportunities": training_policies,
            "training_selected_exit_policy": selected_policy,
            "validation_hold_net_after_fees": hold_net(validation),
            "validation_exit_policies_identical_opportunities": validation_policies,
            "validation_selected_policy_net_after_cost_stress": validation_selected_net,
            "chronological_holdout_profitable_after_cost_stress": validated,
        })

    sort_key = lambda item: (
        not item["chronological_holdout_profitable_after_cost_stress"],
        -item["validation_selected_policy_net_after_cost_stress"],
        -item["validation_events"], item["side"], item["strategy"], item["pattern"],
    )
    groups.sort(key=sort_key)
    band_names = tuple(name for name, _, _ in price_bands) + ("under_10c", "over_95c")
    selected = []
    price_band_summary = {}
    for band in band_names:
        band_groups = [item for item in groups if item["entry_price_band"] == band]
        selected.extend(band_groups[:10])
        price_band_summary[band] = {
            "groups_evaluated": len(band_groups),
            "pattern_event_observations": sum(item["events"] for item in band_groups),
            "rejected_pattern_event_observations": sum(
                item["rejected_opportunities"] for item in band_groups
            ),
            "profitable_holdout_groups": sum(
                item["chronological_holdout_profitable_after_cost_stress"]
                for item in band_groups
            ),
            "returned_groups": min(10, len(band_groups)),
        }
    selected.sort(key=sort_key)
    return {
        "method": (
            "officially settled shadow opportunities; event-deduplicated within "
            "strategy/pattern/side/price/momentum/disposition; 70/30 chronological "
            "split; train-selected exit policy scored on identical holdout events; "
            "fees included and 1c entry plus conditional 1c exit slippage stress"
        ),
        "focus_patterns": list(directions),
        "groups": selected,
        "groups_evaluated": len(groups),
        "price_band_summary": price_band_summary,
        "profitable_holdout_groups": sum(
            item["chronological_holdout_profitable_after_cost_stress"] for item in groups
        ),
        "minimum_total_events_for_validation": minimum_total_events,
        "minimum_holdout_events_for_validation": minimum_holdout_events,
        "early_exit_fallback": "settlement outcome when that exit trigger did not occur",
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
        "t.market_close_time,t.market_context_json,t.acted,t.skip_reason,"
        "COALESCE(NULLIF(m.event_ticker,''),t.ticker) event_key,"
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
