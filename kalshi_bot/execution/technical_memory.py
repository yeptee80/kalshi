"""Technical Quant-only, resolved-outcome learning and shadow diagnostics.

Experience is replayed from the existing paper competition ledger. The model
is never applied to the actual competition entry path; its predictions enter
Technical Quant's isolated shadow strategy only.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any


MIN_FORWARD_SAMPLES = 32
MIN_VALIDATION_SAMPLES = 12
MIN_SHADOW_EDGE = 0.035
MAX_RECENT_RESOLVED_EVENTS = 500


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _json_object(value: Any) -> dict:
    try:
        parsed = json.loads(value or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _features(fair_yes: float, quote_mid: float | None, context: dict,
              category: str) -> dict[str, float]:
    mid = _finite(quote_mid, fair_yes) if quote_mid is not None else fair_yes
    feature_values = {
        "fair_yes": fair_yes,
        "market_mid": mid,
        "fair_minus_market": fair_yes - mid,
        "remaining_hours": min(24.0 * 365, max(0.0, _finite(context.get("remaining_seconds")) / 3600.0)),
        "spread": _finite(context.get("spread")),
        "bid_depth_log": math.log1p(max(0.0, _finite(context.get("bid_depth_top5")))),
        "ask_depth_log": math.log1p(max(0.0, _finite(context.get("ask_depth_top5")))),
        "momentum_3": _finite(context.get("momentum_3")),
        "momentum_10": _finite(context.get("momentum_10")),
        "realized_volatility": _finite(context.get("realized_volatility")),
        "candle_bullish_score": _finite(context.get("candle_bullish_score")),
        "candle_bearish_score": _finite(context.get("candle_bearish_score")),
        "candle_rsi_14": _finite(context.get("candle_rsi_14"), 50.0) / 100.0,
        "candle_atr_pct": _finite(context.get("spot_candle_atr_pct",
                                                context.get("candle_atr_pct"))),
        "depth_imbalance": _finite(context.get("depth_imbalance")),
    }
    token = "".join(char.lower() if char.isalnum() else "_" for char in str(category))[:32]
    feature_values[f"category_{token or 'other'}"] = 1.0
    return feature_values


def _new_model():
    # Original-only production never constructs the retired Technical Quant model.
    from river import linear_model, optim, preprocessing
    return preprocessing.StandardScaler() | linear_model.LogisticRegression(
        optimizer=optim.SGD(0.05), l2=0.01,
    )


@dataclass(frozen=True)
class _Outcome:
    event: str
    strategy: str
    category: str
    observed_at: str
    resolved_at: str
    fair_yes: float
    market_mid: float | None
    result: str
    context: dict
    source: str
    rejected: bool = False

    @property
    def features(self) -> dict[str, float]:
        return _features(self.fair_yes, self.market_mid, self.context, self.category)


class TechnicalQuantMemory:
    """Rebuild a modest River learner from Technical Quant's resolved history."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self._model = None
        self._report: dict = {}

    def _resolved_outcomes(self, as_of: str) -> list[_Outcome]:
        rows: list[tuple[int, _Outcome]] = []
        for row in self.conn.execute(
            "SELECT strategy,category,COALESCE(NULLIF(event_ticker,''),ticker),opened_at,closed_at,"
            "fair_value_yes,entry_market_yes,market_result,entry_context_json,realized_net "
            "FROM bot_competition_trades WHERE engine='technical_quant' AND status='closed' "
            "AND market_result IN ('yes','no') AND closed_at IS NOT NULL AND closed_at<=? "
            "ORDER BY closed_at DESC,id DESC LIMIT ?",
            (as_of, MAX_RECENT_RESOLVED_EVENTS),
        ):
            fair = _finite(row[5], 0.5)
            rows.append((0, _Outcome(
                event=str(row[2] or ""), strategy=str(row[0] or "unknown"),
                category=str(row[1] or "Other"), observed_at=str(row[3] or ""),
                resolved_at=str(row[4] or ""), fair_yes=fair,
                market_mid=_finite(row[6]) if row[6] is not None else None,
                result=str(row[7]).lower(), context=_json_object(row[8]),
                source="completed_trade",
            )))
        for row in self.conn.execute(
            "SELECT strategy,category,COALESCE(NULLIF(event_ticker,''),ticker),created_at,resolved_at,"
            "raw_fair_value_yes,entry_context_json,market_result,filtered_reason "
            "FROM bot_competition_experiments WHERE engine='technical_quant' AND status='settled' "
            "AND market_result IN ('yes','no') AND entry_fill_price IS NOT NULL "
            "AND resolved_at IS NOT NULL AND resolved_at<=? "
            "AND filtered_reason NOT LIKE '%unreliable market data%' "
            "ORDER BY resolved_at DESC,id DESC LIMIT ?",
            (as_of, MAX_RECENT_RESOLVED_EVENTS),
        ):
            context = _json_object(row[6])
            mid = context.get("quote_mid")
            rows.append((1, _Outcome(
                event=str(row[2] or ""), strategy=str(row[0] or "unknown"),
                category=str(row[1] or "Other"), observed_at=str(row[3] or ""),
                resolved_at=str(row[4] or ""), fair_yes=_finite(row[5], 0.5),
                market_mid=_finite(mid) if mid is not None else None,
                result=str(row[7]).lower(), context=context,
                source="rejected_opportunity" if str(row[8] or "") not in ("", "eligible")
                else "shadow_opportunity",
                rejected=str(row[8] or "") not in ("", "eligible"),
            )))
        # One independent label per event. Prefer a completed paper trade over
        # its paired shadow and otherwise keep the first executable observation.
        by_event: dict[str, tuple[int, _Outcome]] = {}
        for priority, sample in sorted(rows, key=lambda item: (
            item[1].resolved_at, item[0], item[1].observed_at, item[1].strategy,
        )):
            previous = by_event.get(sample.event)
            if previous is None or (priority, sample.resolved_at, sample.observed_at) < (
                previous[0], previous[1].resolved_at, previous[1].observed_at,
            ):
                by_event[sample.event] = (priority, sample)
        ordered = sorted((item[1] for item in by_event.values()),
                         key=lambda sample: (sample.resolved_at, sample.event))
        # Keep recent regimes representative while bounding each cycle's fit.
        return ordered[-MAX_RECENT_RESOLVED_EVENTS:]

    @staticmethod
    def _fit(samples: list[_Outcome]):
        model = _new_model()
        for sample in samples:
            model.learn_one(sample.features, sample.result == "yes")
        return model

    @staticmethod
    def _probability(model, features: dict[str, float]) -> float:
        probability = model.predict_proba_one(features).get(True, 0.5)
        return min(0.99, max(0.01, _finite(probability, 0.5)))

    def build(self, as_of: str) -> dict:
        samples = self._resolved_outcomes(as_of)
        n = len(samples)
        split = math.floor(n * 0.70)
        train, holdout = samples[:split], samples[split:]
        validation = {
            "method": "chronological 70/30 split; model sees only older resolved event labels",
            "independent_events": n,
            "train_events": len(train),
            "holdout_events": len(holdout),
            "comparable_market_events": 0,
            "model_brier": None,
            "strategy_fair_brier": None,
            "market_implied_brier": None,
            "improvement_vs_strategy_fair": None,
            "improvement_vs_market": None,
            "validated": False,
        }
        comparable_holdout = [sample for sample in holdout if sample.market_mid is not None]
        validation["comparable_market_events"] = len(comparable_holdout)
        if len(train) >= 20 and len(comparable_holdout) >= MIN_VALIDATION_SAMPLES:
            validator = self._fit(train)
            model_scores, fair_scores, market_scores = [], [], []
            for sample in comparable_holdout:
                truth = 1.0 if sample.result == "yes" else 0.0
                probability = self._probability(validator, sample.features)
                model_scores.append((probability - truth) ** 2)
                fair_scores.append((sample.fair_yes - truth) ** 2)
                market_scores.append((sample.market_mid - truth) ** 2)
            model_brier = sum(model_scores) / len(model_scores)
            fair_brier = sum(fair_scores) / len(fair_scores)
            market_brier = sum(market_scores) / len(market_scores) if market_scores else None
            gain_fair = fair_brier - model_brier
            gain_market = market_brier - model_brier if market_brier is not None else None
            validation.update(
                model_brier=round(model_brier, 6),
                strategy_fair_brier=round(fair_brier, 6),
                market_implied_brier=round(market_brier, 6) if market_brier is not None else None,
                improvement_vs_strategy_fair=round(gain_fair, 6),
                improvement_vs_market=round(gain_market, 6) if gain_market is not None else None,
                validated=(gain_fair >= 0.005 and gain_market is not None and gain_market >= 0.005),
            )
        self._model = self._fit(samples) if n >= MIN_FORWARD_SAMPLES else None
        source_counts = Counter(sample.source for sample in samples)
        groups: dict[tuple[str, str], list[_Outcome]] = defaultdict(list)
        for sample in samples:
            groups[(sample.strategy, sample.category)].append(sample)
        diagnostics = {
            f"{strategy}|{category}": self._outcome_stats(group)
            for (strategy, category), group in sorted(groups.items())
        }
        actual_pnl: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        for strategy, category, closed_at, net, entry_fee, exit_fee in self.conn.execute(
            "SELECT strategy,category,closed_at,realized_net,entry_fee,exit_fee "
            "FROM bot_competition_trades WHERE engine='technical_quant' AND status='closed' "
            "AND closed_at IS NOT NULL AND closed_at<=? ORDER BY closed_at,id", (as_of,),
        ):
            actual_pnl[f"{strategy}|{category}"].append((str(closed_at), _finite(net),
                                                           _finite(entry_fee) + _finite(exit_fee)))
        shadow_pnl: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        for strategy, category, created_at, net, fee, slip in self.conn.execute(
            "WITH resolved AS (SELECT strategy,category,created_at,hold_net,entry_fee,entry_slippage,"
            "ROW_NUMBER() OVER (PARTITION BY strategy,category,"
            "COALESCE(NULLIF(event_ticker,''),ticker) ORDER BY created_at,id) AS event_rank "
            "FROM bot_competition_experiments WHERE engine='technical_quant' AND status='settled' "
            "AND hold_net IS NOT NULL AND resolved_at IS NOT NULL AND resolved_at<=?) "
            "SELECT strategy,category,created_at,hold_net,entry_fee,entry_slippage FROM resolved "
            "WHERE event_rank=1 ORDER BY created_at", (as_of,),
        ):
            shadow_pnl[f"{strategy}|{category}"].append((str(created_at), _finite(net),
                                                           _finite(fee) + _finite(slip)))
        actual_stats = {key: _cost_stats(values) for key, values in sorted(actual_pnl.items())}
        shadow_stats = {key: _cost_stats(values) for key, values in sorted(shadow_pnl.items())}
        recurring_mistakes = {}
        for key, values in {**shadow_stats, **actual_stats}.items():
            tags = []
            if values["net_after_costs"] < 0:
                tags.append("negative_net_after_costs")
            if (values["average_loss"] is not None and values["average_win"] is not None
                    and abs(values["average_loss"]) > values["average_win"]):
                tags.append("average_loss_exceeds_average_win")
            if tags:
                recurring_mistakes[key] = tags
        reason_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for strategy, category, reason, count in self.conn.execute(
            "SELECT strategy,category,filtered_reason,COUNT(*) FROM bot_competition_experiments "
            "WHERE engine='technical_quant' AND filtered_reason NOT IN ('','eligible') "
            "GROUP BY strategy,category,filtered_reason ORDER BY COUNT(*) DESC"
        ):
            reason_counts[f"{strategy}|{category}"][str(reason)] = int(count)
        self._report = {
            "scope": "technical_quant only",
            "experience_store": "existing SQLite completed-trade and resolved-shadow ledger; rebuilt on restart",
            "model": "River StandardScaler + logistic regression; shadow predictions only",
            "source_counts_by_selected_event": dict(source_counts),
            "walk_forward_validation": validation,
            "forward_shadow_predictions": "warming_up" if self._model is None else (
                "shadow_validated" if validation["validated"] else "shadow_exploration_unvalidated"
            ),
            "min_forward_training_events": MIN_FORWARD_SAMPLES,
            "max_recent_training_events": MAX_RECENT_RESOLVED_EVENTS,
            "min_shadow_probability_edge": MIN_SHADOW_EDGE,
            "strategy_category_outcomes": diagnostics,
            "actual_paper_trade_performance_after_fees": actual_stats,
            "settlement_shadow_performance_after_fees_and_slippage": shadow_stats,
            "recurring_loss_patterns": recurring_mistakes,
            "rejection_reasons_by_strategy_category": dict(reason_counts),
            "actual_entry_path_changed": False,
            "master_validation_touched": False,
        }
        return self._report

    def predict_yes(self, fair_yes: float, market_mid: float | None, context: dict,
                    category: str) -> float | None:
        if self._model is None:
            return None
        return self._probability(self._model, _features(fair_yes, market_mid, context, category))

    @staticmethod
    def _outcome_stats(samples: list[_Outcome]) -> dict:
        nets = []
        wins = losses = 0
        for sample in samples:
            truth = sample.result == "yes"
            net = (1.0 - sample.fair_yes if truth else -sample.fair_yes)
            nets.append(net)
            wins += int(net > 0)
            losses += int(net < 0)
        gross_win = sum(value for value in nets if value > 0)
        gross_loss = -sum(value for value in nets if value < 0)
        peak = cumulative = max_drawdown = 0.0
        for value in nets:
            cumulative += value
            peak = max(peak, cumulative)
            max_drawdown = max(max_drawdown, peak - cumulative)
        return {
            "events": len(samples),
            "wins": wins,
            "losses": losses,
            "win_rate": round(wins / len(samples), 4) if samples else None,
            "average_win": round(gross_win / wins, 4) if wins else None,
            "average_loss": round(-gross_loss / losses, 4) if losses else None,
            "profit_factor": round(gross_win / gross_loss, 4) if gross_loss else None,
            "prediction_net_before_costs": round(sum(nets), 4),
            "max_drawdown_before_costs": round(max_drawdown, 4),
            "note": "directional prediction diagnostic, not simulated trade P&L",
        }


def river_memory_strategy_signal(state, min_edge: float = MIN_SHADOW_EDGE):
    """Return a shadow signal only when a prior-outcome model has a real gap."""
    features = state.meta.get("_paper_intelligence") or {}
    probability = features.get("technical_quant_river_probability")
    validation = features.get("technical_quant_river_validation") or "unvalidated"
    if probability is None or state.mid is None:
        return None
    probability = min(0.99, max(0.01, _finite(probability, 0.5)))
    market_yes = min(0.99, max(0.01, _finite(state.mid, 0.5)))
    edge = probability - market_yes
    if abs(edge) < min_edge:
        return None
    side = "yes" if edge > 0 else "no"
    from kalshi_bot.strategies.base import Signal
    return Signal(
        # `fair_value` is consistently the YES probability throughout the
        # arena; candidate review separately evaluates the NO complement.
        state.ticker, side, 1, probability,
        reason=f"Technical Quant River shadow prediction; prior resolved events; validation={validation}",
        strategy="experiment_technical_quant_river_memory",
    )


def _cost_stats(rows: list[tuple[str, float, float]]) -> dict:
    nets = [value[1] for value in sorted(rows, key=lambda row: row[0])]
    wins = [value for value in nets if value > 0]
    losses = [value for value in nets if value < 0]
    gross_wins = sum(wins)
    gross_losses = -sum(losses)
    cumulative = peak = drawdown = 0.0
    for net in nets:
        cumulative += net
        peak = max(peak, cumulative)
        drawdown = max(drawdown, peak - cumulative)
    return {
        "events_or_trades": len(nets),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(nets), 4) if nets else None,
        "average_win": round(gross_wins / len(wins), 4) if wins else None,
        "average_loss": round(sum(losses) / len(losses), 4) if losses else None,
        "profit_factor": round(gross_wins / gross_losses, 4) if gross_losses else None,
        "net_after_costs": round(sum(nets), 4),
        "fees_and_slippage_recorded": round(sum(value[2] for value in rows), 4),
        "max_drawdown": round(drawdown, 4),
    }
