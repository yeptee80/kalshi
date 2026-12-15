"""Bounded, read-only probability and exit audit for Original Champion.

This module performs no writes and never changes a trading decision. It uses
chronologically resolved, event-deduplicated observations and reports a
candidate only; promotion remains an explicit, separately validated action.
"""
from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter, defaultdict

DEFAULT_LIMIT = 500
MIN_TRAIN_PER_BUCKET = 8
MIN_HOLDOUT_EVENTS = 30
ENTRY_BANDS = ((0.0, .10), (.10, .30), (.30, .50), (.50, .70),
               (.70, .80), (.80, .90), (.90, .95), (.95, 1.000001))


def _band(price: float) -> int:
    for index, (low, high) in enumerate(ENTRY_BANDS):
        if low <= price < high:
            return index
    return len(ENTRY_BANDS) - 1


def _number(value, default=None):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _context(raw):
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _read_trade_rows(conn: sqlite3.Connection, engine: str, limit: int):
    # Explicit bounded SELECT: no schema migration, PRAGMA mutation, or writes.
    return conn.execute(
        "SELECT id,ticker,COALESCE(NULLIF(event_ticker,''),ticker),strategy,side,"
        "contracts,entry_price,entry_fee,exit_fee,realized_net,fair_value_yes,"
        "opened_at,closed_at,close_reason,entry_context_json "
        "FROM bot_competition_trades WHERE engine=? AND status='closed' "
        "AND market_result IN ('yes','no') AND realized_net IS NOT NULL "
        "ORDER BY closed_at DESC,id DESC LIMIT ?",
        (engine, limit),
    ).fetchall()


def _dedupe_chronologically(rows):
    by_event = {}
    for row in rows:
        key = (str(row[3]), str(row[2]))
        old = by_event.get(key)
        if old is None or (str(row[11]), int(row[0])) < (str(old[11]), int(old[0])):
            by_event[key] = row
    return sorted(by_event.values(), key=lambda row: (str(row[12]), str(row[2]), int(row[0])))


def _price_bin_probability(row, training):
    side_price = _number(row[6], 0.0)
    key = (str(row[4]), _band(side_price))
    samples = training.get(key, ())
    if len(samples) < MIN_TRAIN_PER_BUCKET:
        return None
    # Laplace smoothing; labels are directional wins for the purchased side.
    wins = sum(samples)
    return (wins + 1.0) / (len(samples) + 2.0)


def analyze_original_probability_history(conn: sqlite3.Connection,
                                         *, limit: int = DEFAULT_LIMIT) -> dict:
    """Return bounded historical evidence; this function only executes SELECTs."""
    limit = max(100, min(int(limit), DEFAULT_LIMIT))
    rows = _dedupe_chronologically(_read_trade_rows(conn, "original_champion", limit))
    result = {
        "status": "insufficient_chronological_samples",
        "scope": "Original closed binary trades; first resolved trade per strategy/event",
        "rows_scanned_max": limit,
        "distinct_strategy_events": len(rows),
        "training_events": 0,
        "holdout_events": 0,
        "probability_comparison": {},
        "entry_bands": [],
        "candle_context": {},
        "exit_policy_comparison": {},
        "rejection_reasons": [],
        "promotion": "not_promoted; report is read-only research",
    }
    if len(rows) < 2:
        return result

    split = int(len(rows) * .70)
    holdout = rows[split:]
    if not holdout:
        return result
    holdout_start = str(holdout[0][11])
    train = [row for row in rows[:split] if str(row[12]) < holdout_start]
    result["training_events"] = len(train)
    result["holdout_events"] = len(holdout)

    bins = defaultdict(list)
    for row in train:
        try:
            wins = float(str(row[4]).lower() == str(row[3]).lower())  # corrected below
        except Exception:
            wins = 0.0
        # Directional truth is the official result in column 15 when selected.
        bins[(str(row[4]), _band(_number(row[6], 0.0)))].append(wins)

    # Recompute labels with result joined through the explicit official result.
    # Read bounded result rows in the same event-time order; no outcome is used
    # to choose the side or candidate bucket.
    truth_rows = conn.execute(
        "SELECT id,ticker,COALESCE(NULLIF(event_ticker,''),ticker),strategy,side,"
        "entry_price,market_result,opened_at,closed_at FROM bot_competition_trades "
        "WHERE engine='original_champion' AND status='closed' "
        "AND market_result IN ('yes','no') AND realized_net IS NOT NULL "
        "ORDER BY closed_at DESC,id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    truth = {(int(r[0]), str(r[6]).lower()) for r in truth_rows}
    # Rebuild training buckets using the exact trade id's official outcome.
    bins.clear()
    for row in train:
        label = next((float(outcome == str(row[4]).lower()) for trade_id, outcome in truth
                      if trade_id == int(row[0])), None)
        if label is not None:
            bins[(str(row[4]), _band(_number(row[6], 0.0)))].append(label)

    old_scores, new_scores, candidate_nets = [], [], []
    price_summary = defaultdict(lambda: {"n": 0, "wins": 0, "realized_net": 0.0,
                                         "fees": 0.0, "old_brier": [], "new_brier": []})
    candle = Counter()
    for row in holdout:
        outcome = next((v for trade_id, v in truth if trade_id == int(row[0])), None)
        if outcome not in ("yes", "no"):
            continue
        actual = float(outcome == str(row[4]).lower())
        old_yes = _number(row[10])
        if old_yes is None:
            continue
        old_side = old_yes if str(row[4]).lower() == "yes" else 1.0 - old_yes
        new_side = _price_bin_probability(row, bins)
        old_scores.append((old_side - actual) ** 2)
        band = _band(_number(row[6], 0.0))
        ps = price_summary[(str(row[4]), band)]
        ps["n"] += 1
        ps["wins"] += int(actual)
        ps["realized_net"] += _number(row[9], 0.0)
        ps["fees"] += _number(row[7], 0.0) + _number(row[8], 0.0)
        ps["old_brier"].append((old_side - actual) ** 2)

        ctx = _context(row[14])
        momentum = _number(ctx.get("momentum_3"))
        pattern = str(ctx.get("candlestick_pattern") or ctx.get("pattern") or "unknown")
        candle[f"pattern:{pattern}"] += 1
        candle[f"momentum:{'up' if momentum and momentum > 0 else 'down' if momentum and momentum < 0 else 'unknown'}"] += 1
        if new_side is not None:
            new_scores.append((new_side - actual) ** 2)
            ps["new_brier"].append((new_side - actual) ** 2)
            qty = _number(row[5], 0.0)
            price = _number(row[6], 0.0)
            fee = _number(row[7], 0.0) / qty if qty else 0.0
            # Require candidate net after fees and a conservative 1c slippage stress.
            if new_side - price - fee - .01 > 0:
                candidate_nets.append(_number(row[9], 0.0))

    result["candle_context"] = dict(candle.most_common(20))
    result["entry_bands"] = [
        {"side": key[0], "band": f"{ENTRY_BANDS[key[1]][0]:.0%}-{min(ENTRY_BANDS[key[1]][1],1):.0%}",
         "events": val["n"], "wins": val["wins"],
         "realized_net_after_recorded_costs": round(val["realized_net"], 4),
         "recorded_fees": round(val["fees"], 4),
         "old_brier": round(sum(val["old_brier"]) / len(val["old_brier"]), 6)
         if val["old_brier"] else None,
         "candidate_brier": round(sum(val["new_brier"]) / len(val["new_brier"]), 6)
         if val["new_brier"] else None}
        for key, val in sorted(price_summary.items())
    ]
    if old_scores and new_scores:
        old_brier = sum(old_scores) / len(old_scores)
        new_brier = sum(new_scores) / len(new_scores)
        net = sum(candidate_nets)
        eligible = (len(holdout) >= MIN_HOLDOUT_EVENTS and len(new_scores) >= MIN_HOLDOUT_EVENTS
                    and new_brier <= old_brier - .005 and net > 0)
        result["probability_comparison"] = {
            "paired_holdout_events": len(new_scores),
            "old_brier": round(old_brier, 6),
            "candidate_price_bucket_brier": round(new_brier, 6),
            "brier_improvement": round(old_brier - new_brier, 6),
            "candidate_qualifying_realized_net_after_costs": round(net, 4),
            "positive_net": net > 0,
        }
        result["status"] = "validated_candidate" if eligible else "candidate_not_validated"
        result["promotion"] = "eligible_for_separate_review" if eligible else "not_promoted"
    else:
        result["status"] = "insufficient_bucket_support"

    # Paired exit outcomes are recorded on identical shadow opportunities.
    try:
        exits = conn.execute(
            "SELECT COUNT(*),SUM(hold_net),SUM(quick_exit_net),SUM(trailing_exit_net) "
            "FROM bot_competition_experiments WHERE engine='original_champion' "
            "AND strategy='cross_market_candles' AND status='settled' "
            "AND hold_net IS NOT NULL AND quick_exit_net IS NOT NULL "
            "AND trailing_exit_net IS NOT NULL ORDER BY resolved_at DESC LIMIT ?",
            (limit,),
        ).fetchone()
        result["exit_policy_comparison"] = {
            "paired_events": int(exits[0] or 0),
            "hold_net": round(_number(exits[1], 0.0), 4),
            "quick_exit_net": round(_number(exits[2], 0.0), 4),
            "trailing_exit_net": round(_number(exits[3], 0.0), 4),
            "basis": "same settled shadow opportunities; stored exit costs",
        }
    except sqlite3.OperationalError:
        result["exit_policy_comparison"] = {"status": "exit columns unavailable"}

    try:
        rejected = conn.execute(
            "SELECT reason,COUNT(*) FROM bot_competition_decisions "
            "WHERE engine='original_champion' AND allowed=0 "
            "GROUP BY reason ORDER BY COUNT(*) DESC LIMIT 20"
        ).fetchall()
        result["rejection_reasons"] = [{"reason": str(row[0] or ""),
                                        "count": int(row[1] or 0)} for row in rejected]
    except sqlite3.OperationalError:
        result["rejection_reasons"] = []
    return result
