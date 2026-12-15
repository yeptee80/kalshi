"""Bounded, read-only probability and exit audit for Original Champion.

This module performs no writes and never changes a trading decision. It uses
chronologically resolved, event-deduplicated observations and reports a
candidate only; promotion remains an explicit, separately validated action.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from collections import Counter, defaultdict

DEFAULT_LIMIT = 2500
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


def _timestamp(value):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (TypeError, ValueError, OverflowError):
        return None

def _chronological_split(values, time_fn):
    """Split by time without allowing equal-time events into both folds."""
    if len(values) < 2:
        return len(values)
    split = min(len(values) - 1, max(1, int(len(values) * 0.70)))
    while split > 0 and time_fn(values[split - 1]) == time_fn(values[split]):
        split -= 1
    return split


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
    """Bounded read-only audit of verified trades and settled shadow trials.

    Event groups are split chronologically before fitting. Duplicate engine /
    strategy observations are retained for paired scoring, while probability
    training is deduplicated by event, side, and entry band so copies do not
    overweight the same outcome. This function only executes SELECT queries.
    """
    limit = max(100, min(int(limit), 2500))
    report = {
        "status": "insufficient_chronological_samples",
        "scope": "verified binary outcomes from competition trades and eligible settled experiments",
        "rows_scanned_max_per_source": limit,
        "possible_truncation": {"settled_shadow": False, "completed_trades": False,
                                "unattributed_shadow": False},
        "probability_comparison": {},
        "entry_bands": [],
        "candle_context": {},
        "candle_pattern_validation": [],
        "exit_policy_comparison": {},
        "cross_engine_probability_validation": {},
        "strategy_profitability_validation": [],
        "rejection_reasons": [],
        "promotion": "not_promoted",
    }

    engines = (
        "original_champion", "champion_copy_a", "champion_copy_b",
        "adaptive_intelligence", "technical_quant", "master_brain",
        "aggressive_champion",
    )
    engine_marks = ",".join("?" for _ in engines)
    observations = []
    # Settled, executable, eligible shadow entries retain raw and learned
    # probability estimates and all paired exit-policy fills/costs.
    try:
        exp_rows = conn.execute(
            "SELECT id,engine,ticker,COALESCE(NULLIF(event_ticker,''),ticker),strategy,"
            "lower(side),raw_fair_value_yes,learned_fair_value_yes,entry_fill_price,"
            "entry_fee,entry_slippage,market_result,hold_net,quick_exit_net,"
            "trailing_exit_net,loss_exit_net,created_at,resolved_at,entry_context_json "
            "FROM bot_competition_experiments WHERE engine IN (" + engine_marks + ") "
            "AND status='settled' AND filtered_reason='eligible' "
            "AND market_result IN ('yes','no') AND hold_net IS NOT NULL "
            "AND entry_fill_price>0 AND entry_fill_price<1 "
            "ORDER BY id DESC LIMIT ?",
            (*engines, limit),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        exp_rows = []
        report["cross_engine_probability_validation"] = {
            "status": "experiment_schema_unavailable",
            "reason": str(exc)[:180],
        }

    report["possible_truncation"]["settled_shadow"] = len(exp_rows) >= limit
    for row in exp_rows:
        side = str(row[5] or "").lower()
        outcome = str(row[11] or "").lower()
        raw_yes = _number(row[6])
        learned_yes = _number(row[7])
        price = _number(row[8])
        if (side not in ("yes", "no") or outcome not in ("yes", "no")
                or raw_yes is None or learned_yes is None or price is None):
            continue
        context = _context(row[18])
        observations.append({
            "id": int(row[0]), "engine": str(row[1]), "ticker": str(row[2]),
            "event": str(row[3]), "strategy": str(row[4]), "side": side,
            "price": price, "raw": raw_yes if side == "yes" else 1.0 - raw_yes,
            "current": learned_yes if side == "yes" else 1.0 - learned_yes,
            "outcome": outcome, "label": float(outcome == side),
            "hold": _number(row[12]), "quick": _number(row[13]),
            "trailing": _number(row[14]), "loss": _number(row[15]),
            "created": str(row[16] or ""), "resolved": str(row[17] or ""),
            "context": context, "source": "settled_shadow",
            "fee": _number(row[9], 0.0), "entry_slippage": _number(row[10], 0.0),
        })


    # The legacy shadow table has no engine column. Include its verified settled
    # outcomes as explicitly unattributed evidence; never assign them to Original.
    experiment_event_by_ticker = {}
    for obs in observations:
        experiment_event_by_ticker.setdefault(obs["ticker"], obs["event"])
    unattributed_shadow_rows = []
    try:
        unattributed_shadow_rows = conn.execute(
            "SELECT id,strategy,ticker,side,fair_value,entry_price,entry_fee,quick_exit_pnl,"
            "trailing_exit_pnl,market_result,hold_pnl,created_at,settled_at,market_context_json "
            "FROM bot_shadow_trades WHERE status='settled' AND market_result IN ('yes','no') "
            "AND hold_pnl IS NOT NULL AND entry_price>0 AND entry_price<1 "
            "ORDER BY id DESC LIMIT ?", (limit,),
        ).fetchall()
    except sqlite3.OperationalError:
        unattributed_shadow_rows = []
    report["unattributed_settled_shadow_rows"] = len(unattributed_shadow_rows)
    report["possible_truncation"]["unattributed_shadow"] = len(unattributed_shadow_rows) >= limit
    for row in unattributed_shadow_rows:
        side = str(row[3] or "").lower()
        outcome = str(row[9] or "").lower()
        fair_yes = _number(row[4])
        price = _number(row[5])
        if side not in ("yes", "no") or outcome not in ("yes", "no") or fair_yes is None or price is None:
            continue
        context = _context(row[13])
        features = context.get("features") if isinstance(context.get("features"), dict) else {}
        context = {**context, **features}
        quick = _number(row[7])
        trailing = _number(row[8])
        observations.append({
            "id": int(row[0]), "engine": "unattributed_shadow", "ticker": str(row[2]),
            "event": experiment_event_by_ticker.get(str(row[2]), str(row[2])), "strategy": str(row[1]), "side": side,
            "price": price, "raw": fair_yes if side == "yes" else 1.0 - fair_yes,
            "current": fair_yes if side == "yes" else 1.0 - fair_yes,
            "outcome": outcome, "label": float(outcome == side),
            "hold": float(row[10]) - 0.01,
            "quick": quick - 0.02 if quick is not None else None,
            "trailing": trailing - 0.02 if trailing is not None else None,
            "loss": None, "created": str(row[11] or ""),
            "resolved": str(row[12] or ""), "context": context,
            "source": "unattributed_shadow", "fee": _number(row[6], 0.0),
            "entry_slippage": 0.01,
        })

    # Include completed trades as verified outcomes, including retired engines.
    # They supplement training and profitability reports; duplicated shadow
    # labels from the same event are removed below.
    try:
        trade_rows = conn.execute(
            "SELECT id,engine,ticker,COALESCE(NULLIF(event_ticker,''),ticker),strategy,"
            "lower(side),entry_price,fair_value_yes,market_result,realized_net,entry_fee,"
            "exit_fee,opened_at,closed_at,entry_context_json "
            "FROM bot_competition_trades WHERE engine IN (" + engine_marks + ") "
            "AND status='closed' AND market_result IN ('yes','no') "
            "AND realized_net IS NOT NULL AND entry_price>0 AND entry_price<1 "
            "ORDER BY opened_at,id LIMIT ?",
            (*engines, limit),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        trade_rows = []
        report["strategy_profitability_validation"] = [{
            "status": "trade_schema_unavailable", "reason": str(exc)[:180],
        }]

    trade_observations = []
    report["possible_truncation"]["completed_trades"] = len(trade_rows) >= limit
    for row in trade_rows:
        side = str(row[5] or "").lower()
        outcome = str(row[8] or "").lower()
        fair_yes = _number(row[7])
        price = _number(row[6])
        if side not in ("yes", "no") or outcome not in ("yes", "no") or fair_yes is None or price is None:
            continue
        trade_observations.append({
            "id": int(row[0]), "engine": str(row[1]), "ticker": str(row[2]),
            "event": str(row[3]), "strategy": str(row[4]), "side": side,
            "price": price, "raw": fair_yes if side == "yes" else 1.0 - fair_yes,
            "current": None, "outcome": outcome, "label": float(outcome == side),
            "hold": _number(row[9]), "quick": None, "trailing": None, "loss": None,
            "created": str(row[12] or ""), "resolved": str(row[13] or ""),
            "context": _context(row[14]), "source": "completed_trade",
            "fee": _number(row[10], 0.0) + _number(row[11], 0.0),
            "entry_slippage": None,
        })

    # One observation per source/engine/strategy/event/contract/side; event
    # copies across engines remain for strategy-specific paired diagnostics.
    unique_observations = {}
    for obs in sorted(observations, key=lambda o: (o["created"], o["engine"], o["strategy"], o["ticker"], o["side"])):
        key = (obs["source"], obs["engine"], obs["strategy"], obs["event"], obs["ticker"], obs["side"])
        unique_observations.setdefault(key, obs)
    observations = list(unique_observations.values())
    # Keep the PR #29 Original-only fields while the expanded audit adds all engines.
    original_rows = [o for o in trade_observations if o["engine"] == "original_champion"]
    original_events = {}
    for obs in original_rows:
        key = (obs["strategy"], obs["event"])
        old = original_events.get(key)
        if old is None or (obs["created"], obs["id"]) < (old["created"], old["id"]):
            original_events[key] = obs
    legacy_rows = sorted(original_events.values(), key=lambda o: (o["created"], o["event"], o["id"]))
    legacy_split = _chronological_split(legacy_rows, lambda obs: _timestamp(obs["created"]))
    legacy_train, legacy_test = legacy_rows[:legacy_split], legacy_rows[legacy_split:]
    legacy_test_start = _timestamp(legacy_test[0]["created"]) if legacy_test else None
    legacy_train = [
        obs for obs in legacy_train
        if legacy_test_start is not None
        and _timestamp(obs["resolved"]) is not None
        and _timestamp(obs["resolved"]) < legacy_test_start
    ]
    report["distinct_strategy_events"] = len(legacy_rows)
    report["training_events"] = len(legacy_train)
    report["holdout_events"] = len(legacy_test)
    legacy_bins = defaultdict(list)
    for obs in legacy_train:
        legacy_bins[(obs["side"], _band(obs["price"]))].append(obs["label"])
    legacy_old, legacy_new = [], []
    legacy_candle = Counter()
    for obs in legacy_test:
        actual = obs["label"]
        legacy_old.append((obs["raw"] - actual) ** 2)
        candidate_samples = legacy_bins.get((obs["side"], _band(obs["price"])), [])
        if len(candidate_samples) >= MIN_TRAIN_PER_BUCKET:
            candidate = (sum(candidate_samples) + 1.0) / (len(candidate_samples) + 2.0)
            legacy_new.append((candidate - actual) ** 2)
        pattern = obs["context"].get("candlestick_pattern") or obs["context"].get("pattern") or "unknown"
        legacy_candle["pattern:" + str(pattern)] += 1
        momentum = _number(obs["context"].get("momentum_3"))
        direction = "up" if momentum and momentum > 0 else "down" if momentum and momentum < 0 else "unknown"
        legacy_candle["momentum:" + direction] += 1
    report["candle_context"] = dict(legacy_candle.most_common(20))
    report["probability_comparison"] = {
        "paired_holdout_events": len(legacy_new),
        "old_brier": round(sum(legacy_old)/len(legacy_old), 6) if legacy_old else None,
        "candidate_price_bucket_brier": round(sum(legacy_new)/len(legacy_new), 6) if legacy_new else None,
        "candidate_qualifying_realized_net_after_costs": 0.0,
        "positive_net": False,
        "basis": "Original closed trades; event-deduplicated chronological holdout",
    }
    if len(legacy_rows) < 2:
        report["status"] = "insufficient_chronological_samples"
    # Build one global event-time map. Every row for an event stays on the same
    # side of the split even when several engines or contracts saw that event.
    event_time = {}
    event_stamp = {}
    for obs in observations + trade_observations:
        stamp = _timestamp(obs["created"])
        if stamp is not None and (obs["event"] not in event_time or stamp < event_time[obs["event"]]):
            event_time[obs["event"]] = stamp
            event_stamp[obs["event"]] = obs["created"]
    ordered_events = sorted(event_time, key=lambda event: (event_time[event], event))
    split_at = _chronological_split(ordered_events, lambda event: event_time[event])
    train_events = set(ordered_events[:split_at])
    holdout_events = set(ordered_events[split_at:])
    report["cross_engine_probability_validation"] = {
        "status": "insufficient_chronological_samples",
        "eligible_shadow_rows": sum(o["source"] == "settled_shadow" for o in observations),
        "unattributed_settled_shadow_rows": len(unattributed_shadow_rows),
        "verified_completed_trades": len(trade_observations),
        "distinct_events": len(ordered_events),
        "training_events": len(train_events),
        "holdout_events": len(holdout_events),
        "training_event_max": max((event_stamp[e] for e in train_events), default=None),
        "holdout_event_min": min((event_stamp[e] for e in holdout_events), default=None),
        "engine_scope": list(engines),
        "probabilities": {},
        "promotion": "not_promoted",
    }
    if train_events and holdout_events:
        # Fit empirical directional success by purchased side and executable
        # entry band. Duplicate event outcomes from other engines do not add
        # weight to the model.
        bins = defaultdict(dict)
        unique_train = {}
        holdout_start = min(event_time[e] for e in holdout_events)
        for obs in observations + trade_observations:
            resolved_time = _timestamp(obs["resolved"])
            if (obs["event"] not in train_events or resolved_time is None
                    or resolved_time >= holdout_start):
                continue
            key = (obs["event"], obs["side"], _band(obs["price"]))
            unique_train.setdefault(key, obs["label"])
        for (event, side, band), label in unique_train.items():
            bins[(side, band)][event] = label
        report["cross_engine_probability_validation"]["training_label_event_band_rows"] = len(unique_train)
        report["cross_engine_probability_validation"]["training_events_with_resolved_labels"] = len({
            event for event, side, band in unique_train
        })
        shadow_holdout = [o for o in observations if o["event"] in holdout_events]
        paired = []
        summaries = defaultdict(lambda: {
            "raw": [], "current": [], "candidate": [], "nets": [],
            "events": set(), "yes": 0, "no": 0,
        })
        candle = Counter()
        pattern_groups = defaultdict(dict)
        band_summary = defaultdict(lambda: {
            "events": set(), "opportunities": set(), "wins": 0, "net": 0.0, "fees": 0.0,
            "raw_brier": [], "current_brier": [], "candidate_brier": [],
        })
        candle_opportunities = set()
        for obs in shadow_holdout:
            samples = bins.get((obs["side"], _band(obs["price"])), {})
            if len(samples) < MIN_TRAIN_PER_BUCKET:
                continue
            candidate = (sum(samples.values()) + 1.0) / (len(samples) + 2.0)
            brier_raw = (obs["raw"] - obs["label"]) ** 2
            brier_current = (obs["current"] - obs["label"]) ** 2
            brier_candidate = (candidate - obs["label"]) ** 2
            pair = {**obs, "candidate": candidate, "brier_raw": brier_raw,
                    "brier_current": brier_current, "brier_candidate": brier_candidate}
            paired.append(pair)
            group = summaries[(obs["engine"], obs["strategy"])]
            group["raw"].append(brier_raw)
            group["current"].append(brier_current)
            group["candidate"].append(brier_candidate)
            group["events"].add(obs["event"])
            group[obs["side"]] += 1
            side_probability = candidate
            fee_per_contract = obs["fee"]
            # Prediction becomes an actual shadow entry only if the training
            # estimate clears the executable fill plus recorded costs.
            expected_net = side_probability - obs["price"] - fee_per_contract
            if expected_net > 0:
                group["nets"].append(float(obs["hold"] or 0.0))
            opportunity_key = (obs["event"], obs["ticker"], obs["side"],
                               round(obs["price"], 6))
            band = band_summary[(obs["side"], _band(obs["price"]))]
            band["events"].add(obs["event"])
            if opportunity_key not in band["opportunities"]:
                band["opportunities"].add(opportunity_key)
                band["wins"] += int(obs["label"])
                band["net"] += float(obs["hold"] or 0.0)
                band["fees"] += fee_per_contract
                band["raw_brier"].append(brier_raw)
                band["current_brier"].append(brier_current)
                band["candidate_brier"].append(brier_candidate)

            ctx = obs["context"]
            if opportunity_key in candle_opportunities:
                continue
            candle_opportunities.add(opportunity_key)
            bull = _number(ctx.get("candle_bullish_score"))
            bear = _number(ctx.get("candle_bearish_score"))
            momentum = _number(ctx.get("momentum_3"))
            candle_dir = ("bullish" if bull is not None and bull >= 0.65 and
                          (bear is None or bull > bear) else
                          "bearish" if bear is not None and bear >= 0.65 and
                          (bull is None or bear > bull) else "neutral_or_unknown")
            mom_dir = ("up" if momentum is not None and momentum > 0 else
                       "down" if momentum is not None and momentum < 0 else "unknown")
            candle[f"{obs['side']}:{candle_dir}:momentum_{mom_dir}"] += 1
            candle_payload = ctx.get("candlestick_context") or {}
            for pattern_source, source_report in candle_payload.items():
                frames = source_report.get("by_timeframe") or {} if isinstance(source_report, dict) else {}
                for timeframe, frame in frames.items():
                    for pattern in frame.get("patterns") or ():
                        pattern_key = (str(pattern_source), str(timeframe), str(pattern).lower(),
                                       obs["side"], _band(obs["price"]))
                        pattern_groups[pattern_key].setdefault(opportunity_key, {
                            "win": obs["label"], "net": float(obs["hold"] or 0.0),
                        })

        if paired:
            def mean(values):
                return sum(values) / len(values) if values else None

            # Multiple engines/strategies can observe one executable opportunity.
            # Score it once globally, preferring Original's row and then the
            # engine-attributed settled-shadow source.
            unique_pairs = {}
            for pair in paired:
                key = (pair["event"], pair["ticker"], pair["side"], round(pair["price"], 6))
                priority = (pair["engine"] != "original_champion",
                            pair["source"] != "settled_shadow", pair["created"], pair["id"])
                old = unique_pairs.get(key)
                if old is None or priority < old[0]:
                    unique_pairs[key] = (priority, pair)
            paired_unique = [entry[1] for entry in unique_pairs.values()]
            all_raw = [p["brier_raw"] for p in paired_unique]
            all_current = [p["brier_current"] for p in paired_unique]
            all_candidate = [p["brier_candidate"] for p in paired_unique]
            raw_brier, current_brier, candidate_brier = mean(all_raw), mean(all_current), mean(all_candidate)
            selected_nets = [
                float(p["hold"] or 0.0) for p in paired_unique
                if p["candidate"] - p["price"] - p["fee"] > 0
            ]
            model_net = sum(selected_nets)
            candidate_ready = (
                len({p["event"] for p in paired_unique}) >= MIN_HOLDOUT_EVENTS
                and candidate_brier <= current_brier - 0.005
                and model_net > 0
            )
            report["cross_engine_probability_validation"].update({
                "status": "validated_candidate" if candidate_ready else "candidate_not_validated",
                "paired_holdout_rows": len(paired),
                "paired_unique_opportunities": len(paired_unique),
                "paired_holdout_events": len({p["event"] for p in paired_unique}),
                "raw_strategy_brier": round(raw_brier, 6),
                "current_learned_strategy_brier": round(current_brier, 6),
                "price_band_candidate_brier": round(candidate_brier, 6),
                "candidate_brier_improvement_vs_current": round(current_brier-candidate_brier, 6),
                "candidate_selected_realized_net_after_recorded_costs": round(model_net, 4),
                "positive_net": model_net > 0,
                "probabilities": {
                    f"{engine}/{strategy}": {
                        "paired_rows": len(group["current"]),
                        "distinct_events": len(group["events"]),
                        "yes_rows": group["yes"], "no_rows": group["no"],
                        "raw_brier": round(mean(group["raw"]), 6),
                        "current_brier": round(mean(group["current"]), 6),
                        "candidate_brier": round(mean(group["candidate"]), 6),
                        "candidate_selected_hold_net_after_costs": round(sum(group["nets"]), 4),
                    }
                    for (engine, strategy), group in sorted(summaries.items())
                },
                "promotion": "eligible_for_separate_review" if candidate_ready else "not_promoted",
            })
            report["status"] = "candidate_validated" if candidate_ready else "candidate_not_validated"
            report["promotion"] = report["cross_engine_probability_validation"]["promotion"]
        else:
            report["cross_engine_probability_validation"]["status"] = "insufficient_price_band_support"

        report["entry_bands"] = [
            {"side": side, "band": f"{ENTRY_BANDS[index][0]:.0%}-{min(ENTRY_BANDS[index][1],1):.0%}",
             "distinct_events": len(val["events"]), "opportunities": len(val["opportunities"]),
             "wins": val["wins"],
             "hold_net_after_fees_and_slippage": round(val["net"], 4),
             "recorded_entry_fees": round(val["fees"], 4),
             "raw_brier": round(sum(val["raw_brier"])/len(val["raw_brier"]),6),
             "current_brier": round(sum(val["current_brier"])/len(val["current_brier"]),6),
             "candidate_brier": round(sum(val["candidate_brier"])/len(val["candidate_brier"]),6)}
            for (side, index), val in sorted(band_summary.items())
        ]
        if paired:
            report["candle_context"] = dict(candle.most_common(30))
            report["candle_pattern_validation"] = [
                {
                    "source": key[0], "timeframe": key[1], "pattern": key[2],
                    "side": key[3],
                    "entry_band": str(int(ENTRY_BANDS[key[4]][0] * 100)) + "%-" +
                                  str(int(min(ENTRY_BANDS[key[4]][1], 1) * 100)) + "%",
                    "distinct_events": len(values),
                    "wins": sum(int(value["win"]) for value in values.values()),
                    "hold_net_after_recorded_costs_and_shadow_slippage": round(
                        sum(value["net"] for value in values.values()), 4,
                    ),
                }
                for key, values in sorted(pattern_groups.items(),
                    key=lambda item: (-len(item[1]), item[0]))[:40]
            ]

    # Actual net profitability: chronological event holdout, by engine/strategy.
    profit_groups = defaultdict(list)
    for obs in trade_observations + observations:
        if obs["hold"] is None:
            continue
        profit_groups[(obs["engine"], obs["strategy"])].append(obs)
    profitability = []
    for (engine, strategy), rows in sorted(profit_groups.items()):
        # One row per event for this engine/strategy; prefer actual closed-trade
        # accounting where it exists, otherwise use the eligible shadow hold.
        by_event = {}
        for row in sorted(rows, key=lambda r: (r["source"] != "completed_trade", r["created"], r["ticker"])):
            by_event.setdefault(row["event"], row)
        values = sorted(by_event.values(), key=lambda r: (r["created"], r["event"]))
        split = _chronological_split(values, lambda row: _timestamp(row["created"]))
        train, test = values[:split], values[split:]
        test_start = _timestamp(test[0]["created"]) if test else None
        train = [r for r in train if test_start is not None
                 and _timestamp(r["resolved"]) is not None
                 and _timestamp(r["resolved"]) < test_start]
        train_net = sum(float(r["hold"] or 0) for r in train)
        test_net = sum(float(r["hold"] or 0) for r in test)
        profitability.append({
            "engine": engine, "strategy": strategy, "distinct_events": len(values),
            "training_events": len(train), "holdout_events": len(test),
            "training_net_after_recorded_costs": round(train_net, 4),
            "holdout_net_after_recorded_costs": round(test_net, 4),
            "holdout_average_net_per_event": round(test_net/len(test), 4) if test else None,
            "validated_positive_net": bool(len(values) >= 100 and len(test) >= 30
                                           and train_net > 0 and test_net > 0),
            "basis": "one event per engine/strategy; completed trade preferred; shadow hold otherwise",
        })
    report["strategy_profitability_validation"] = profitability
    report["independently_profitable_strategies"] = [
        row for row in profitability if row["validated_positive_net"]
    ]

    # Paired exit validation. Each policy is scored on identical settled
    # opportunities; missing early-exit trigger means the policy holds to
    # settlement. Stored exit nets already include recorded fills, fees and
    # slippage, so no cost is deducted twice.
    exit_rows = [o for o in observations if o["hold"] is not None]
    by_exit_event = {}
    for o in exit_rows:
        key = (o["event"], o["ticker"], o["side"], round(o["price"], 6))
        old = by_exit_event.get(key)
        priority = (o["engine"] != "original_champion", o["source"] != "settled_shadow",
                    o["created"], o["id"])
        if old is None or priority < old[0]:
            by_exit_event[key] = (priority, o)
    exit_rows = sorted((item[1] for item in by_exit_event.values()),
                        key=lambda r: (r["created"], r["event"]))
    exits_by_event = {}
    for row in exit_rows:
        exits_by_event.setdefault(row["event"], row["created"])
    ordered_exit_events = sorted(exits_by_event, key=lambda e: (exits_by_event[e], e))
    exit_split = _chronological_split(
        ordered_exit_events, lambda event: _timestamp(exits_by_event[event]))
    exit_train_events = set(ordered_exit_events[:exit_split])
    exit_test_events = set(ordered_exit_events[exit_split:])
    exit_test_start = min((_timestamp(exits_by_event[e]) for e in exit_test_events
                           if _timestamp(exits_by_event[e]) is not None), default=None)
    exit_train_rows = [r for r in exit_rows if r["event"] in exit_train_events
                       and exit_test_start is not None
                       and _timestamp(r["resolved"]) is not None
                       and _timestamp(r["resolved"]) < exit_test_start]
    policies = {"quick": "quick", "trailing": "trailing", "loss": "loss"}
    policy_nets = {}
    for name, field in policies.items():
        train_total = 0.0
        hold_total = 0.0
        triggers = 0
        scored = 0
        evaluation_rows = exit_train_rows + [r for r in exit_rows if r["event"] in exit_test_events]
        for row in evaluation_rows:
            value = row[field]
            if value is not None:
                triggers += 1
            net = row["hold"] if value is None else value
            if row in exit_train_rows:
                train_total += float(net)
            elif row["event"] in exit_test_events:
                hold_total += float(net)
                scored += 1
        policy_nets[name] = {"training_net": round(train_total,4),
                             "holdout_net": round(hold_total,4),
                             "paired_holdout_rows": scored, "recorded_exit_triggers": triggers}
    hold_train = sum(float(r["hold"] or 0) for r in exit_train_rows)
    hold_test = sum(float(r["hold"] or 0) for r in exit_rows if r["event"] in exit_test_events)
    trained_policy = max(policy_nets, key=lambda name: policy_nets[name]["training_net"])
    improvement = policy_nets[trained_policy]["holdout_net"] - hold_test
    exit_validated = (len(exit_test_events) >= MIN_HOLDOUT_EVENTS
                      and policy_nets[trained_policy]["training_net"] > hold_train
                      and improvement > 0)
    report["exit_policy_comparison"] = {
        "eligible_settled_shadow_rows": len(exit_rows),
        "distinct_events": len(ordered_exit_events),
        "training_events": len({r["event"] for r in exit_train_rows}),
        "holdout_events": len(exit_test_events),
        "hold_to_settlement": {"training_net": round(hold_train,4),
                               "holdout_net": round(hold_test,4)},
        "early_policy_results": policy_nets,
        "training_selected_policy": trained_policy,
        "selected_policy_holdout_delta_vs_settlement": round(improvement,4),
        "basis": "paired eligible settled experiments; stored exit net already includes fees and slippage",
        "status": "validated_candidate" if exit_validated else "candidate_not_validated",
        "promotion": "eligible_for_separate_review" if exit_validated else "not_promoted",
    }
    # Existing compact rejection diagnostics remain bounded.
    try:
        rejected = conn.execute(
            "SELECT reason,COUNT(*) FROM (SELECT reason FROM bot_competition_decisions "
            "WHERE engine='original_champion' AND allowed=0 ORDER BY rowid DESC LIMIT ?) "
            "GROUP BY reason ORDER BY COUNT(*) DESC LIMIT 20",
            (limit,),
        ).fetchall()
        report["rejection_reasons"] = [{"reason": str(row[0] or ""),
                                        "count": int(row[1] or 0)} for row in rejected]
    except sqlite3.OperationalError:
        report["rejection_reasons"] = []
    return report

