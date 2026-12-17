"""Isolated paper competition using shared, already-fetched data.

The arena never calls the exchange, the main paper executor, or the live-paper
ledger. Each competitor has a separate cash ledger and positions. No strategy
is promoted by this module; Master Brain remains on hold until its strategy has
enough independently resolved events to pass conservative validation.
"""

from __future__ import annotations

import copy
import datetime as dt
import asyncio
import hashlib
import json
import logging
import math
import sqlite3
import time
from collections import Counter

from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.execution.decision_review import _visible_fill, review_candidate
from kalshi_bot.execution.intelligence import predict_yes
from kalshi_bot.execution.probability_audit import analyze_original_probability_history
from kalshi_bot.execution.technical_memory import (
    MIN_SHADOW_EDGE as TECHNICAL_MEMORY_MIN_EDGE,
    TechnicalQuantMemory,
    river_memory_strategy_signal,
)
from kalshi_bot.execution.util import Book, market_accepts_entries, market_close_time, now_iso, parse_market_datetime
from kalshi_bot.strategies import STRATEGIES
from kalshi_bot.strategies.base import Context, MarketState, Signal, Strategy
from kalshi_bot.strategies.cross_market_candles import CrossMarketCandles, CrossMarketCandleEarlyResearch
from kalshi_bot.strategies.tail_seller import TailSellerCheckpointShadow

log = logging.getLogger("kalshi_bot.competition")
ENGINES = (
    "original_champion", "champion_copy_a", "champion_copy_b",
    "adaptive_intelligence", "technical_quant", "master_brain",
    "aggressive_champion",
)
# Adaptive Intelligence is retired. Keep it in ENGINES so its existing
# database account and open trades remain addressable for official settlement,
# but exclude it from scans, entry decisions, learning work, and rankings.
ACTIVE_ENGINES = tuple(engine for engine in ENGINES
                       if engine != "adaptive_intelligence")
# Production retirement is reversible: engine accounts and all historical
# observations remain in the database; only these four receive new entries.
PRODUCTION_ACTIVE_ENGINES = (
    "original_champion",
)
CHAMPION_COPY_LIMITS = {
    "champion_copy_a": {"per_trade_dollars": 25.0, "aggregate_dollars": 100.0,
                        "max_open_positions": 4},
    "champion_copy_b": {"per_trade_dollars": 10.0, "aggregate_dollars": 100.0,
                        "max_open_positions": 10},
    "aggressive_champion": {"per_trade_dollars": 25.0, "aggregate_dollars": 100.0,
                            "max_open_positions": 10},
}
AGGRESSIVE_CHAMPION_DAILY_LOSS_DOLLARS = 100.0
STARTING_CASH = 1000.0
RESERVE_FRACTION = 0.20
TRADE_CAP_FRACTION = 0.03
ORIGINAL_POSITION_CAP_DOLLARS = 10.0
OPEN_CAP_FRACTION = 0.10
DAILY_LOSS_FRACTION = 0.10
TRAIL_ACTIVATION_NET_DOLLARS = 0.20
STRATEGY_LOSS_STREAK_PAUSE = 4
EXPERIMENT_ENTRY_SLIPPAGE = 0.01
EXPERIMENT_EXIT_SLIPPAGE = 0.01
EXPERIMENT_QUICK_NET = 0.05
EXPERIMENT_TRAIL_ACTIVATION = 0.20
EXPERIMENT_TRAIL_GIVEBACK = 0.05
EXPERIMENT_EARLY_LOSS_STOP = -0.10
EXPERIMENT_FIXED_STOPS = {"fixed_10c": 0.10, "fixed_20c": 0.20}
EXPERIMENT_CALIBRATION_LOOKBACK = 500
EXPERIMENTAL_FUNDED_ENGINES = frozenset({
    "champion_copy_a", "champion_copy_b", "adaptive_intelligence",
    "technical_quant", "master_brain", "aggressive_champion",
})
ORIGINAL_PROTECTED_BENCHMARK = "original_champion"


def _shadow_exit_context(market: MarketState, book: Book, side: str,
                         fair_yes: float, entry_fill: float) -> dict:
    """Compact, reproducible context for each shadow entry/hold/exit decision."""
    features = market.meta.get("_paper_intelligence") or {}
    try:
        close = market_close_time(market.meta)
        close_dt = dt.datetime.fromisoformat(str(close).replace("Z", "+00:00")) if close else None
        if close_dt and close_dt.tzinfo is None:
            close_dt = close_dt.replace(tzinfo=dt.UTC)
        seconds = max(0.0, (close_dt - market.ts).total_seconds()) if close_dt else None
    except (TypeError, ValueError, OverflowError):
        seconds = None
    bid_depth = sum(max(0.0, float(size)) for _, size in book.bids[:5])
    ask_depth = sum(max(0.0, float(size)) for _, size in book.asks[:5])
    mid = (book.best_bid + book.best_ask) / 2 if book.best_bid is not None and book.best_ask is not None else None
    side_fair = float(fair_yes) if side == "yes" else 1.0 - float(fair_yes)
    signal_probability = features.get("active_model_yes_probability")
    if signal_probability is not None:
        signal_probability = float(signal_probability) if side == "yes" else 1.0 - float(signal_probability)
    context = {
        "side": side,
        "entry_fill": round(float(entry_fill), 6),
        "entry_side_fair": round(side_fair, 6),
        "entry_model_side_probability": round(signal_probability, 6) if signal_probability is not None else None,
        "remaining_seconds": round(seconds, 1) if seconds is not None else None,
        "quote_mid": round(mid, 6) if mid is not None else None,
        "spread": round(float(book.best_ask - book.best_bid), 6)
        if book.best_ask is not None and book.best_bid is not None else None,
        "bid_depth_top5": round(bid_depth, 3),
        "ask_depth_top5": round(ask_depth, 3),
        "momentum_3": features.get("momentum_3"),
        "momentum_10": features.get("momentum_10"),
        "realized_volatility": features.get("realized_volatility"),
        "candle_bullish_score": features.get("candle_bullish_score"),
        "candle_bearish_score": features.get("candle_bearish_score"),
        "candle_rsi_14": features.get("candle_rsi_14"),
        "candle_atr_pct": features.get("candle_atr_pct"),
        "spot_candle_atr_pct": features.get("spot_candle_atr_pct"),
        "depth_imbalance": features.get("depth_imbalance"),
    }
    for key, value in tuple(context.items()):
        if key == "side" or value is None:
            continue
        try:
            numeric = float(value)
            context[key] = numeric if math.isfinite(numeric) else None
        except (TypeError, ValueError, OverflowError):
            context[key] = None
    return context


def _dynamic_stop_loss(context: dict, entry_fill: float) -> tuple[float, str]:
    """ATR/volatility-aware shadow stop in cents per contract, bounded at 4–20c."""
    atr = context.get("spot_candle_atr_pct")
    if atr is None:
        atr = context.get("candle_atr_pct")
    if atr is None:
        atr = context.get("realized_volatility")
        scaled = float(atr) * 2.0 if atr is not None else 0.10
    else:
        scaled = float(atr) * float(entry_fill) * 1.5
    stop = min(0.20, max(0.04, scaled))
    seconds = context.get("remaining_seconds")
    if seconds is not None and float(seconds) <= 3600:
        stop *= 0.75
    elif seconds is not None and float(seconds) <= 6 * 3600:
        stop *= 0.90
    spread = context.get("spread")
    depth = min(float(context.get("bid_depth_top5") or 0),
                float(context.get("ask_depth_top5") or 0))
    # Low depth/wide markets are vulnerable to an exit not filling near the
    # quote, so the shadow risk budget tightens; slippage is still charged.
    if depth < 5 or (spread is not None and float(spread) >= 0.08):
        stop *= 0.85
    stop = min(0.20, max(0.04, stop))
    return stop, "atr_volatility_time_liquidity_adjusted"


def _original_entry_already_at_stop(market: MarketState, book: Book, side: str,
                                    fair_yes: float, price: float, contracts: int) -> bool:
    """Reject a lot that its unchanged defensive stop would immediately liquidate."""
    if contracts < 1:
        return False
    levels = book.bids if side == "yes" else book.asks
    liquidation = _visible_fill(levels[:5], float(contracts), complement=side == "no")
    if liquidation is None:
        # A missing opposite quote is not proof that the stop has been crossed.
        return False
    exit_price = max(0.0, liquidation - EXPERIMENT_EXIT_SLIPPAGE)
    net_per = (exit_price-price
               -(taker_fee(price, contracts)+taker_fee(exit_price, contracts))/contracts)
    stop, _ = _dynamic_stop_loss(_shadow_exit_context(market, book, side, fair_yes, price), price)
    return net_per <= -stop


def _official_scalar_value(market) -> float | None:
    """Read Kalshi's official scalar dollar payout only when it is valid."""
    if not isinstance(market, dict) or market.get("settlement_value_dollars") is None:
        return None
    try:
        value = float(market["settlement_value_dollars"])
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and 0.0 <= value <= 1.0 else None


def _signal_invalidation(context: dict, entry_context: dict, net: float) -> str | None:
    """Return an auditable invalidation cause from refreshed signal features."""
    side = str(entry_context.get("side") or "yes")
    initial = entry_context.get("entry_model_side_probability")
    current = context.get("entry_model_side_probability")
    if initial is not None and current is not None and float(initial) - float(current) >= 0.10:
        return "model_probability_fell_at_least_10_points"
    opposing = context.get("candle_bearish_score" if side == "yes" else "candle_bullish_score")
    signed_momentum = context.get("momentum_3")
    momentum_opposes = signed_momentum is not None and (
        (side == "yes" and float(signed_momentum) < 0)
        or (side == "no" and float(signed_momentum) > 0)
    )
    if opposing is not None and float(opposing) >= 0.70 and momentum_opposes and net <= 0:
        return "opposing_candlestick_and_momentum_with_nonpositive_net"
    return None


def _adaptive_trail_giveback(context: dict) -> tuple[float, str]:
    atr = context.get("spot_candle_atr_pct")
    if atr is None:
        atr = context.get("candle_atr_pct")
    if atr is None:
        atr = 0.0
    giveback = min(0.12, max(0.03, 0.04 + float(atr) * 0.5))
    seconds = context.get("remaining_seconds")
    if seconds is not None and float(seconds) <= 3600:
        giveback = max(0.025, giveback * 0.70)
    return giveback, "volatility_and_time_adjusted_trailing_giveback"


def _risk_adjusted_contract_count(requested: float, price: float | None,
                                  conservative_net: float | None,
                                  visible_contracts: float) -> int:
    """Only scale a proposed lot down; reject poor net reward per dollar at risk."""
    if price is None or conservative_net is None or not all(
            math.isfinite(float(value)) for value in (price, conservative_net, requested, visible_contracts)):
        return 0
    requested_count = max(0, int(requested))
    visible = max(0, int(visible_contracts))
    if requested_count < 1 or visible < 1 or price <= 0 or conservative_net <= 0:
        return 0
    # Conservative edge already includes probability disagreement, quote width,
    # fees, slippage allowance and an uncertainty haircut from review_candidate.
    # A sub-10% reward/risk opportunity is not allowed to use a full lot. Larger
    # proposed lots are reduced proportionally and never increased.
    reward_risk = float(conservative_net) / max(float(price), 0.05)
    if reward_risk < 0.10:
        return 0
    scale = min(1.0, reward_risk / 0.20)
    # A qualifying single contract cannot be subdivided. Keep the existing
    # reward/risk floor and let the downstream cash/depth gates enforce affordability.
    scaled = max(1, int(math.floor(requested_count * scale)))
    return min(requested_count, visible, scaled)


def _original_risk_adjusted_contract_count(requested: float, price: float | None,
                                           conservative_net: float | None,
                                           visible_contracts: float) -> int:
    """Apply Original's downside scale without growing its one-contract signals.

    A one-contract signal already has no smaller executable size. It may pass
    only with a positive conservative net edge; larger lots use the stricter
    reward-to-risk scaler used by the independently tested engines.
    """
    requested_count = max(0, int(requested))
    visible = max(0, int(visible_contracts))
    if requested_count <= 1:
        if (requested_count and visible and price is not None and conservative_net is not None
                and math.isfinite(float(price)) and math.isfinite(float(conservative_net))
                and float(price) > 0 and float(conservative_net) > 0):
            return min(requested_count, visible)
        return 0
    return _risk_adjusted_contract_count(
        requested_count, price, conservative_net, visible_contracts,
    )


def _review_sized_lot(engine: str, requested: float, cap: int,
                      visible_contracts: float, budget: float,
                      review_options: dict, *,
                      allow_original_one_lot_fallback: bool = False) -> tuple[int, dict]:
    """Find an executable lot using its own depth-weighted price and rounded fee.

    A one-contract fee can be higher per contract than the fee for a larger
    order. Never use that hypothetical fee to veto an otherwise eligible lot.
    Check the existing reward/risk scaler against the actual proposed size,
    not against a different fill. All cash, exposure and review gates remain.
    """
    scaler = (_original_risk_adjusted_contract_count
              if engine == ORIGINAL_PROTECTED_BENCHMARK
              else _risk_adjusted_contract_count)
    requested_count = max(0, int(requested))
    max_contracts = min(max(0, int(cap)), requested_count)
    fallback = review_candidate(**review_options,
                                requested_contracts=max(1, max_contracts))
    for contracts in range(max_contracts, 0, -1):
        review = (fallback if contracts == max_contracts else
                  review_candidate(**review_options, requested_contracts=contracts))
        price = review["executable_entry_price"]
        if not review["allowed"] or price is None:
            continue
        if price * contracts + taker_fee(price, contracts) > budget + 1e-9:
            continue
        # Apply the scaler to the lot actually being tested. Passing the
        # original signal size made the Original one-contract exception
        # unreachable whenever a large high-price signal failed the 10%
        # reward/risk floor, so qualified small lots were rounded to zero.
        risk_cap = scaler(requested_count, price,
                           review["conservative_net_per_contract"], visible_contracts)
        if contracts <= risk_cap:
            return contracts, review
        # Preserve Original's explicitly tested one-contract exception when
        # the full signal size fails reward/risk but this exact one-lot quote
        # still has positive conservative net value.
        if (allow_original_one_lot_fallback
                and engine == ORIGINAL_PROTECTED_BENCHMARK and contracts == 1
                and _original_risk_adjusted_contract_count(
                    1, price, review["conservative_net_per_contract"],
                    visible_contracts,
                ) == 1):
            return 1, review
    if (allow_original_one_lot_fallback and engine == ORIGINAL_PROTECTED_BENCHMARK
            and max_contracts == 0 and requested_count > 0 and visible_contracts >= 1
            and fallback.get("allowed")):
        # A zero preliminary cap can come from a multi-contract reward/risk
        # scaler. Recheck one actual contract, but never exceed real depth,
        # cash budget, or the fee-aware review.
        price = fallback.get("executable_entry_price")
        net = fallback.get("conservative_net_per_contract")
        if (price is not None and net is not None
                and float(price) + taker_fee(float(price), 1) <= budget + 1e-9
                and scaler(1, price, net, visible_contracts) >= 1):
            return 1, fallback
    return 0, fallback


class _OrderBookImbalanceExperiment(Strategy):
    """Shadow-only probability estimate from contemporaneous depth pressure."""
    name = "experiment_order_book_imbalance"

    def generate_signals(self, state: MarketState, ctx: Context) -> list[Signal]:
        features = state.meta.get("_paper_intelligence") or {}
        imbalance = features.get("depth_imbalance")
        mid = state.mid
        if mid is None or imbalance is None:
            return []
        imbalance = max(-1.0, min(1.0, float(imbalance)))
        if abs(imbalance) < 0.20:
            return []
        # Bounded exploratory mapping; this never enters a funded engine.
        fair = max(0.01, min(0.99, float(mid) + 0.08 * imbalance))
        return [Signal(state.ticker, "yes", 1, fair,
                       reason=f"shadow depth imbalance={imbalance:.3f}", strategy=self.name)]


class _CandlestickReversalExperiment(Strategy):
    """Shadow-only reversal study using the validated candle feature pipeline."""
    name = "experiment_candlestick_reversal"

    def generate_signals(self, state: MarketState, ctx: Context) -> list[Signal]:
        features = state.meta.get("_paper_intelligence") or {}
        mid = state.mid
        if mid is None:
            return []
        bullish = float(features.get("candle_bullish_score") or 0.0)
        bearish = float(features.get("candle_bearish_score") or 0.0)
        rsi = features.get("candle_rsi_14")
        if bearish >= 0.65 and bullish <= 0.25:
            fair = max(0.01, float(mid) - 0.025)
            reason = f"shadow bearish candle reversal score={bearish:.3f}"
        elif bullish >= 0.65 and bearish <= 0.25:
            fair = min(0.99, float(mid) + 0.025)
            reason = f"shadow bullish candle reversal score={bullish:.3f}"
        elif rsi is not None and float(rsi) <= 25:
            fair = min(0.99, float(mid) + 0.02)
            reason = f"shadow oversold candle RSI={float(rsi):.1f}"
        elif rsi is not None and float(rsi) >= 75:
            fair = max(0.01, float(mid) - 0.02)
            reason = f"shadow overbought candle RSI={float(rsi):.1f}"
        else:
            return []
        return [Signal(state.ticker, "yes", 1, fair, reason=reason, strategy=self.name)]


class _ProbabilityModelExperiment(Strategy):
    """Shadow-only test of the already-populated paper probability estimate."""
    name = "experiment_probability_model"

    def generate_signals(self, state: MarketState, ctx: Context) -> list[Signal]:
        features = state.meta.get("_paper_intelligence") or {}
        probability = features.get("active_model_yes_probability")
        mid = state.mid
        if probability is None or mid is None:
            return []
        probability = float(probability)
        if not 0.01 <= probability <= 0.99 or abs(probability - float(mid)) < 0.025:
            return []
        return [Signal(state.ticker, "yes", 1, probability,
                       reason="shadow precomputed model probability; both sides scored",
                       strategy=self.name)]


class _TechnicalQuantMemoryExperiment(Strategy):
    """Technical Quant-only, resolved-outcome River model shadow strategy."""
    name = "experiment_technical_quant_river_memory"

    def generate_signals(self, state: MarketState, ctx: Context) -> list[Signal]:
        signal = river_memory_strategy_signal(state, TECHNICAL_MEMORY_MIN_EDGE)
        return [signal] if signal is not None else []


def _nba_prop_family(market: MarketState) -> str | None:
    """Classify supported NBA markets and player-prop families for shadow research."""
    ticker = str(market.meta.get("series_ticker") or market.ticker).upper()
    if not ticker.startswith("KXNBA"):
        return None
    ticker_suffix = " ".join(market.ticker.split("-")[1:])
    text = " ".join((ticker_suffix, str(market.meta.get("title") or ""),
                     str(market.meta.get("subtitle") or ""))).upper()
    if any(token in text for token in ("PRA", "POINTS+REBOUNDS", "POINTS + REBOUNDS",
                                       "POINTS+ASSISTS", "REBOUNDS+ASSISTS", "COMBINED")):
        return "combined_stats"
    if any(token in text for token in ("TOTAL", "OVER/UNDER", "OVER UNDER", " O/U ", "GAME TOTAL")):
        return "totals"
    if any(token in text for token in ("SPREAD", "WINS BY OVER", "MARGIN", "POINT SPREAD")):
        return "alternate_spread"
    if any(token in text for token in ("3PM", "THREE-POINTER", "THREE POINTER", "3-POINTER")):
        return "three_pointers"
    if any(token in text for token in ("BLOCK", "BLK", "BPG")):
        return "blocks"
    if any(token in text for token in ("REBOUND", "REB", "RPG")):
        return "rebounds"
    if any(token in text for token in ("ASSIST", "AST", "APG")):
        return "assists"
    if any(token in text for token in ("POINT", "PTS", "PPG", "SCOR")):
        return "points"
    if any(token in text for token in ("MONEYLINE", "WINNER", "TO WIN", "WIN THE GAME")):
        return "moneyline"
    if ticker.startswith(("KXNBAGAME", "KXNBAMONEYLINE")):
        return "moneyline"
    if ticker.startswith("KXNBASPREAD"):
        return "alternate_spread"
    if ticker.startswith("KXNBATOTAL"):
        return "totals"
    return None


ADAPTIVE_SPORTS_COMBO_EXPERIMENT = "experiment_adaptive_sports_listed_combo"


class _AdaptiveNbaAsymmetricExperiment(Strategy):
    """Adaptive-only shadow probe for low-quote YES/high-quote NO NBA markets."""
    single_sided_shadow_signal = True

    def __init__(self, side: str):
        if side not in {"yes", "no"}:
            raise ValueError("NBA shadow side must be yes or no")
        self.side = side
        self.name = ("experiment_adaptive_nba_low_yes" if side == "yes"
                     else "experiment_adaptive_nba_high_no")

    def generate_signals(self, state: MarketState, ctx: Context) -> list[Signal]:
        family = _nba_prop_family(state)
        features = state.meta.get("_paper_intelligence") or {}
        probability_yes = features.get("active_model_yes_probability")
        if family is None or probability_yes is None or features.get("entry_allowed") is not True:
            return []
        probability_yes = min(0.99, max(0.01, float(probability_yes)))
        # Use the side quote carried by the common market scan.
        quote = features.get("shadow_yes_ask") if self.side == "yes" else (
            1.0 - float(features["shadow_yes_bid"])
            if features.get("shadow_yes_bid") is not None else None
        )
        if quote is None:
            return []
        depth = features.get("shadow_yes_ask_depth" if self.side == "yes"
                             else "shadow_yes_bid_depth")
        if depth is None or float(depth) < 1.0:
            return []
        side_probability = probability_yes if self.side == "yes" else 1.0 - probability_yes
        net_edge = side_probability - float(quote) - taker_fee(float(quote), 1.0) - EXPERIMENT_ENTRY_SLIPPAGE
        if self.side == "yes" and float(quote) > 0.30:
            return []
        if self.side == "no" and float(quote) < 0.70:
            return []
        if net_edge < 0.02:
            return []
        return [Signal(state.ticker, self.side, 1, probability_yes,
                       reason=f"NBA {family} {self.side.upper()} asymmetric quote probe;"
                              f" post-cost edge={net_edge:.4f}; shadow only",
                       strategy=self.name)]


def _duration(state: MarketState) -> str:
    value = state.meta.get("_paper_duration_bucket")
    if value:
        return str(value)
    hours = state.hours_to_close()
    if hours is None:
        return "unknown"
    if hours <= 1:
        return "under_1h"
    if hours <= 24:
        return "1h_to_1d"
    if hours <= 168:
        return "1d_to_7d"
    return "over_7d"


def _entry_price(book: Book, side: str) -> float | None:
    if side == "yes":
        return book.best_ask
    return 1.0 - book.best_bid if book.best_bid is not None else None


def _original_validation_event_key(event: str | None, ticker: str | None) -> str:
    """Deduplicate correlated crypto 15-minute siblings by shared interval."""
    for identifier in (ticker, event):
        parts = str(identifier or "").upper().split("-")
        if (len(parts) >= 2 and parts[0] in {
                "KXBTC15M", "KXETH15M", "KXZEC15M", "KXSOL15M", "KXXRP15M",
                "KXDOGE15M", "KXADA15M", "KXBNB15M", "KXAVAX15M"}
                and parts[1]):
            return "crypto15m:" + parts[1]
    return str(event or ticker or "")


def _original_strategy_has_profitable_holdout(validation: dict | None) -> bool:
    """Allow Original to stand on a strategy's own verified holdout if the
    broad candle model has been disabled for drift.
    """
    if not isinstance(validation, dict):
        return False
    try:
        samples = int(validation.get("samples") or 0)
        holdout = int(validation.get("validation_samples") or 0)
        brier = float(validation.get("frozen_holdout_brier"))
        net = float(validation.get("frozen_holdout_net"))
    except (TypeError, ValueError, OverflowError):
        return False
    return (
        samples >= 100 and holdout >= 30
        and math.isfinite(brier) and brier <= 0.10
        and math.isfinite(net) and net > 0.0
    )


def _original_fresh_candle_model_blend(strategy_probability: float,
                                          model_probability: float | None,
                                          features: dict,
                                          market_mid: float | None) -> float:
    """Let Original's validated combined model inform fresh 50–80c quotes.

    The model is only a bounded vote when the live market quote is tradable and
    market candles are fresh. It can raise or lower the strategy estimate; all
    existing fee, uncertainty, sizing, and risk gates still decide entry.
    """
    if (model_probability is None or market_mid is None
            or not (0.50 <= float(market_mid) <= 0.80
                    or 0.50 <= 1.0 - float(market_mid) <= 0.80)
            or features.get("entry_allowed") is not True):
        return float(strategy_probability)
    try:
        candle_age = float(features.get("candle_age_seconds"))
        model_probability = float(model_probability)
        strategy_probability = float(strategy_probability)
    except (TypeError, ValueError, OverflowError):
        return float(strategy_probability)
    if (not math.isfinite(candle_age) or candle_age > 180
            or not math.isfinite(model_probability)
            or not math.isfinite(strategy_probability)):
        return float(strategy_probability)
    model_probability = min(1.0, max(0.0, model_probability))
    return 0.5 * strategy_probability + 0.5 * model_probability


def _exit_price(book: Book, side: str) -> float | None:
    if side == "yes":
        return book.best_bid
    return 1.0 - book.best_ask if book.best_ask is not None else None


def _market_category(market: MarketState) -> str:
    """Use persisted category metadata, then infer a broad audit label by series."""
    raw = str(market.meta.get("_paper_category") or market.meta.get("category") or "").strip()
    if raw and raw.lower() not in {"other", "unknown", "uncategorized"}:
        return raw
    series = str(market.meta.get("series_ticker") or market.ticker.split("-", 1)[0]).upper()
    if series.startswith((
        "KXNBA", "KXNFL", "KXMLB", "KXNHL", "KXWNBA", "KXNCAAB", "KXNCAAM",
        "KXNCAAF", "KXATP", "KXWTA", "KXUFC", "KXMMA", "KXEPL", "KXMLS",
        "KXSOCCER", "KXCRICKET", "KXTENNIS",
    )):
        return "Sports"
    if series.startswith(("KXBTC", "KXETH", "KXSOL", "KXZEC", "KXDOGE", "KXXRP", "KXADA")):
        return "Crypto"
    if series.startswith(("KXHIGH", "KXLOW", "KXWEATHER", "KXRAIN", "KXSNOW", "KXHURRICANE")):
        return "Climate and Weather"
    if series.startswith(("KXGOLD", "KXSILVER", "KXWTI", "KXOIL", "KXNG")):
        return "Commodities"
    if series.startswith(("KXSP", "KXNASDAQ", "KXDOW", "KXRUSSELL", "KXINX", "KXSTOCK")):
        return "Financials"
    return raw or "Other"


def _requested_category(category: str, ticker: str) -> str:
    """Normalize audit groups requested for standings without hiding indexes."""
    series = ticker.split("-", 1)[0].upper()
    normalized = category.strip().lower()
    if normalized == "sports":
        return "Sports"
    if normalized in {"crypto", "cryptocurrency"}:
        return "Cryptocurrency"
    if normalized == "commodities":
        return "Commodities"
    if normalized in {"stock", "stocks", "equities"} or (
            normalized == "financials" and series.startswith("KXSTOCK")):
        return "Stocks"
    return "Other"


_SPORTS_SERIES_PREFIXES = (
    "KXNBA", "KXNFL", "KXMLB", "KXNHL", "KXWNBA", "KXNCAAB", "KXNCAAM",
    "KXNCAAF", "KXATP", "KXWTA", "KXUFC", "KXMMA", "KXEPL", "KXMLS",
    "KXSOCCER", "KXCRICKET", "KXTENNIS", "KXGOLF", "KXOLYMPICS",
)
_FINANCIAL_SERIES_PREFIXES = (
    "KXBTC", "KXETH", "KXSOL", "KXZEC", "KXDOGE", "KXXRP", "KXADA",
    "KXBNB", "KXAVAX", "KXBTC", "KXGOLD", "KXSILVER", "KXWTI", "KXOIL",
    "KXNG", "KXNATGAS", "KXCOPPER", "KXSP", "KXNASDAQ", "KXDOW", "KXRUSSELL",
    "KXINX", "KXSTOCK", "KXEUR", "KXGBP", "KXJPY", "KXUSDCAD", "KXUSDMXN",
    "KXUSDCNH", "KXUSD", "KXFED", "KXCPI", "KXPCE", "KXGDP", "KXUNEMP",
)


def _market_domain(market: MarketState) -> str:
    """Map a contract to its specialist domain using category and series evidence."""
    ticker = str(market.meta.get("series_ticker") or market.ticker.split("-", 1)[0]).upper()
    category = _market_category(market).strip().casefold()
    if category in {"sports", "sport"} or ticker.startswith(_SPORTS_SERIES_PREFIXES):
        return "sports"
    if (category in {"crypto", "cryptocurrency", "commodities", "financials", "finance",
                     "financial", "stocks", "stock", "equities", "currency", "currencies",
                     "foreign exchange", "fx", "economics", "economic indicators"}
            or ticker.startswith(_FINANCIAL_SERIES_PREFIXES)):
        return "financial"
    return "other"


def _sports_contract_family(market: MarketState | None) -> str | None:
    if market is None or _market_domain(market) != "sports":
        return None
    nba_family = _nba_prop_family(market)
    if nba_family:
        return f"nba_{nba_family}"
    text = " ".join((str(market.meta.get("title") or ""),
                     str(market.meta.get("subtitle") or ""),
                     market.ticker)).upper()
    for token, family in (("SPREAD", "spread"), ("TOTAL", "total"),
                          ("OVER/UNDER", "total"), ("MONEYLINE", "moneyline"),
                          ("WINNER", "moneyline"), ("PLAYER", "player_prop"),
                          ("POINT", "player_prop"), ("REBOUND", "player_prop"),
                          ("ASSIST", "player_prop"), ("BLOCK", "player_prop")):
        if token in text:
            return family
    return "sports_contract"


def _experiment_exit_missing(conn: sqlite3.Connection, row_id: int, name: str) -> bool:
    if name not in {"quick", "trailing", "loss"}:
        raise ValueError("unsupported experiment exit name")
    return conn.execute(
        f"SELECT {name}_exit_net FROM bot_competition_experiments WHERE id=?", (row_id,),
    ).fetchone()[0] is None


class CompetitionArena:
    """Independent, isolated paper traders; no exchange orders are sent here."""

    def __init__(self, conn: sqlite3.Connection, *, experiment_report_interval: float = 0.0,
                 active_engines: tuple[str, ...] = ACTIVE_ENGINES):
        self.conn = conn
        conn.create_function("original_validation_event_key", 2, _original_validation_event_key, deterministic=True)
        # Only known, non-retired engines may receive new work. All seven
        # accounts remain available to the official settlement worker.
        self.active_engines = tuple(dict.fromkeys(
            engine for engine in active_engines if engine in ACTIVE_ENGINES
        ))
        self.retired_engines = tuple(engine for engine in ENGINES
                                     if engine not in self.active_engines)
        # Reporting is read-only; never cache admission, risk, or settlement decisions.
        self._experiment_report_interval = max(0.0, experiment_report_interval)
        self._experiment_report_cache: tuple[float, dict] | None = None
        self._settlement_retry_at: dict[str, float] = {}
        # Ephemeral diagnostics for this run only. Model parameters and training
        # rows remain derived from the persistent, event-deduplicated ledger.
        self._learning_decision_effects: dict[str, dict[str, dict[str, int]]] = {}
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute(
            "INSERT OR IGNORE INTO bot_competition_accounts"
            "(engine,starting_cash,cash,realized_net,fees_paid,high_water_equity,updated_at)"
            " VALUES(?,?,?,0,0,?,?)",
            (ENGINES[0], STARTING_CASH, STARTING_CASH, STARTING_CASH, now_iso()),
        )
        for engine in ENGINES[1:]:
            self.conn.execute(
                "INSERT OR IGNORE INTO bot_competition_accounts"
                "(engine,starting_cash,cash,realized_net,fees_paid,high_water_equity,updated_at)"
                " VALUES(?,?,?,0,0,?,?)",
                (engine, STARTING_CASH, STARTING_CASH, STARTING_CASH, now_iso()),
            )
        self.conn.commit()

    def open_tickers(self, engine_names: tuple[str, ...] | None = None) -> set[str]:
        if engine_names is None:
            engine_names = self.active_engines
        if not engine_names:
            return set()
        return {str(row[0]) for row in self.conn.execute(
            "SELECT DISTINCT ticker FROM bot_competition_trades WHERE status='open' "
            "AND engine IN (" + ",".join("?" for _ in engine_names) + ")",
            engine_names,
        )}

    def monitor_quote(self, ticker: str, book: Book) -> int:
        """Apply the competition exit rule to one shared 2-second quote."""
        return self._mark_and_close(
            [], {ticker: book}, self.active_engines, ticker_filter=ticker,
        )["closed"]

    async def settle_expired(self, client, *, max_positions: int = 5) -> dict:
        """Resolve only expired competition positions from the official market endpoint."""
        get_market = getattr(client, "get_market", None)
        now = dt.datetime.now(dt.UTC).timestamp()
        rows = self.conn.execute(
            "SELECT ticker FROM bot_competition_trades WHERE status='open' "
            "GROUP BY ticker ORDER BY MIN(opened_at)"
        ).fetchall()
        settled = attempted = deferred = errors = 0
        for (ticker_value,) in rows:
            ticker = str(ticker_value)
            if self._settlement_retry_at.get(ticker, 0.0) > now:
                deferred += 1
                continue
            expiry_row = self.conn.execute(
                "SELECT MIN(close_time) FROM bot_competition_trades WHERE ticker=? AND status='open'",
                (ticker,),
            ).fetchone()
            close = expiry_row[0] if expiry_row else None
            if close:
                try:
                    parsed = dt.datetime.fromisoformat(str(close).replace("Z", "+00:00"))
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=dt.UTC)
                    if parsed.timestamp() > now:
                        continue
                except (TypeError, ValueError, OverflowError):
                    pass
            if not callable(get_market) or attempted >= max(1, int(max_positions)):
                deferred += 1
                continue
            attempted += 1
            try:
                result_market = await asyncio.wait_for(get_market(ticker), timeout=8.0)
                if not isinstance(result_market, dict):
                    self._settlement_retry_at[ticker] = now + 60.0
                    errors += 1
                    continue
                returned_ticker = str(result_market.get("ticker") or "")
                if returned_ticker and returned_ticker != ticker:
                    self._settlement_retry_at[ticker] = now + 60.0
                    errors += 1
                    continue
                result = str((result_market or {}).get("result") or "").lower()
                scalar_value = _official_scalar_value(result_market) if result == "scalar" else None
                if result in ("yes", "no", "void") or (
                    result == "scalar" and scalar_value is not None
                    and str(result_market.get("status") or "").lower()
                    in {"settled", "finalized", "determined", "resolved", "closed"}
                ):
                    settled += self._settle_ticker(ticker, result, scalar_value)
                    self._settlement_retry_at.pop(ticker, None)
                else:
                    self._settlement_retry_at[ticker] = now + 60.0
            except asyncio.CancelledError:
                raise
            except Exception:
                errors += 1
                self._settlement_retry_at[ticker] = now + 60.0
        return {"attempted": attempted, "settled": settled, "deferred": deferred, "errors": errors}

    def _settle_ticker(self, ticker: str, result: str,
                       settlement_value: float | None = None) -> int:
        if result == "scalar" and (
            settlement_value is None or not math.isfinite(float(settlement_value))
            or not 0.0 <= float(settlement_value) <= 1.0
        ):
            return 0
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            rows = self.conn.execute(
                "SELECT id,engine,side,contracts,entry_price,entry_fee FROM bot_competition_trades "
                "WHERE ticker=? AND status='open'", (ticker,),
            ).fetchall()
            for trade_id, engine, side, contracts, entry, entry_fee in rows:
                if result == "scalar":
                    payout = float(settlement_value) if side == "yes" else 1.0 - float(settlement_value)
                else:
                    payout = 0.5 if result == "void" else 1.0 if result == side else 0.0
                net = (payout - float(entry)) * float(contracts) - float(entry_fee)
                self.conn.execute(
                    "UPDATE bot_competition_trades SET exit_price=?,realized_net=?,market_result=?,"
                    "closed_at=?,close_reason='official_settlement',status='closed' WHERE id=? AND status='open'",
                    (payout, net, result, now_iso(), trade_id),
                )
                self.conn.execute(
                    "UPDATE bot_competition_accounts SET cash=cash+?,realized_net=realized_net+?,updated_at=? "
                    "WHERE engine=?", (payout * float(contracts), net, now_iso(), engine),
                )
            self.conn.commit()
            return len(rows)
        except Exception:
            self.conn.rollback()
            raise

    @staticmethod
    def strategy_sets(champion: list[Strategy]) -> dict[str, list[Strategy]]:
        def instantiate(names: tuple[str, ...]) -> list[Strategy]:
            return [STRATEGIES[name]() for name in names if name in STRATEGIES]

        def distinct(items: list[Strategy]) -> list[Strategy]:
            seen = set()
            return [item for item in items
                    if not (item.name in seen or seen.add(item.name))]

        # Deliberately different strategy families. Bot 2 gets statistical
        # probability calibration; Bot 3 is technical and momentum focused.
        # The champion's configured strategies remain first and unchanged;
        # adding independent strategy generators broadens candidate coverage,
        # while the common fee/confidence/liquidity/risk review still gates all
        # entries. A losing Technical Quant strategy can be paused by itself
        # without silencing the alternative generators.
        original = distinct(
                [copy.deepcopy(item) for item in champion
                 if not isinstance(item, (CrossMarketCandleEarlyResearch, TailSellerCheckpointShadow))] + instantiate((
                    "cross_market_candles", "perception_gap", "long_horizon_carry", "tail_seller",
                    "politics_favorite", "cumulative_momentum",
                ))
            )
        result = {
            "original_champion": original,
            # Copies receive independent strategy objects and engine-keyed
            # paper records while inheriting the protected Champion's signals.
            "champion_copy_a": copy.deepcopy(original),
            "champion_copy_b": copy.deepcopy(original),
            # Aggressive Champion inherits the incumbent strategy objects and
            # shared calibrated model/features. Its separate engine key keeps
            # all new outcomes and performance statistics independent.
            "aggressive_champion": copy.deepcopy(original),
            # Adaptive is now a financial-market research specialist. Candidate
            # strategies remain shadow-only until independent validation clears
            # the existing promotion gates.
            "adaptive_intelligence": [],
            "technical_quant": instantiate((
                "cross_market_candles", "cumulative_momentum", "expiry_convergence",
                "perception_gap", "long_horizon_carry", "tail_seller", "theta_harvest",
            )),
            # Master receives the union of proposals, then gates every one on
            # its own event-grouped competition validation below.
            "master_brain": [],
        }
        # Isolate the corrected candle-window measurement to Original.
        # Copies already have independent objects with their existing behavior.
        for strategy in result["original_champion"]:
            if isinstance(strategy, CrossMarketCandles):
                strategy.exact_lookback = True
        return result

    @staticmethod
    def experimental_strategy_sets(filtered: dict[str, list[Strategy]]) -> dict[str, list[Strategy]]:
        """Return independent shadow-only variants without widening Master Brain."""
        common = [_OrderBookImbalanceExperiment(), _CandlestickReversalExperiment(),
                  _ProbabilityModelExperiment()]
        original = copy.deepcopy(filtered["original_champion"])
        original.extend(STRATEGIES[name]() for name in (
            "cross_market_candles", "cumulative_momentum", "expiry_convergence",
            "options_rv", "politics_favorite",
            "long_horizon_carry", "theta_harvest", "tail_seller",
        ) if name in STRATEGIES)
        technical = copy.deepcopy(filtered["technical_quant"])
        technical.extend(STRATEGIES[name]() for name in (
            "cross_market_candles", "cumulative_momentum", "expiry_convergence",
            "options_rv", "politics_favorite",
            "long_horizon_carry", "theta_harvest", "tail_seller",
        ) if name in STRATEGIES)
        result = {
            "original_champion": original + copy.deepcopy(common),
            "champion_copy_a": copy.deepcopy(original) + copy.deepcopy(common),
            "champion_copy_b": copy.deepcopy(original) + copy.deepcopy(common),
            "aggressive_champion": copy.deepcopy(original) + copy.deepcopy(common),
            "technical_quant": technical + copy.deepcopy(common)
            + [_TechnicalQuantMemoryExperiment()],
            # Shadow observations let Master evaluate every candidate family
            # independently; they never count as its validation trades.
            "master_brain": copy.deepcopy(filtered.get("master_brain", [])),
        }
        # Only Original evaluates the checkpoint comparator. Keep it out of
        # retired bots and every funded strategy set.
        result["original_champion"].extend((TailSellerCheckpointShadow(), CrossMarketCandleEarlyResearch()))
        for engine, strategies in result.items():
            seen = set()
            result[engine] = [strategy for strategy in strategies
                              if not (strategy.name in seen or seen.add(strategy.name))]
            # Shadow variants of the other engines must remain unchanged too.
            if engine != "original_champion":
                for strategy in result[engine]:
                    if isinstance(strategy, CrossMarketCandles):
                        strategy.exact_lookback = False
        return result

    def _master_validation_audit(self) -> dict:
        """Evaluate all six competitors with one sample per strategy/event.

        Multiple accounts can act on the same event. Those records remain
        visible in the audit, but only the earliest resolved observation enters
        the pooled promotion sample. Existing chronological gates are intact.
        """
        source_engines = (
            "original_champion", "champion_copy_a", "champion_copy_b",
            "technical_quant", "aggressive_champion",
        )
        slots = ",".join("?" for _ in source_engines)
        rows = self.conn.execute(
            "SELECT strategy,COALESCE(NULLIF(event_ticker,''),ticker),closed_at,realized_net,"
            "fair_value_yes,entry_market_yes,market_result FROM bot_competition_trades "
            f"WHERE status='closed' AND market_result IN ('yes','no') AND engine IN ({slots}) "
            "ORDER BY closed_at,id",
            source_engines,
        ).fetchall()
        grouped: dict[str, dict[str, tuple]] = {}
        rows_by_strategy: dict[str, int] = Counter()
        for row in rows:
            rows_by_strategy[str(row[0])] += 1
            # One outcome per independent event prevents sibling contracts or
            # correlated accounts from inflating evidence.
            grouped.setdefault(str(row[0]), {}).setdefault(str(row[1]), row)
        audit = {}
        for strategy, events in grouped.items():
            sample = sorted(events.values(), key=lambda item: item[2])
            split = max(12, int(math.floor(len(sample) * 0.70)))
            train, holdout = sample[:split], sample[split:]

            def score(items):
                if not items:
                    return 0.0, 1.0, 1.0
                briers, market_briers, pnls = [], [], []
                for item in items:
                    truth = 1.0 if item[6] == "yes" else 0.0
                    p = float(item[4])
                    briers.append((p - truth) ** 2)
                    if item[5] is not None:
                        market_briers.append((float(item[5]) - truth) ** 2)
                    pnls.append(float(item[3] or 0.0))
                return (sum(pnls), sum(briers) / len(briers),
                        sum(market_briers) / len(market_briers) if market_briers else 1.0)

            train_pnl, train_brier, train_market_brier = score(train)
            hold_pnl, model_brier, market_brier = score(holdout)
            failures = []
            if len(sample) < 20:
                failures.append("fewer_than_20_distinct_official_events")
            if len(holdout) < 5:
                failures.append("fewer_than_5_chronological_holdout_events")
            if train_pnl <= 0:
                failures.append("training_net_not_positive")
            if hold_pnl <= 0:
                failures.append("holdout_net_not_positive")
            if model_brier >= market_brier:
                failures.append("holdout_brier_does_not_beat_market")
            audit[strategy] = {
                "distinct_events": len(sample),
                "resolved_trade_rows_before_event_dedup": rows_by_strategy[strategy],
                "correlated_rows_excluded": rows_by_strategy[strategy] - len(sample),
                "training_events": len(train),
                "holdout_events": len(holdout),
                "training_net_after_fees": round(train_pnl, 6),
                "holdout_net_after_fees": round(hold_pnl, 6),
                "holdout_model_brier": round(model_brier, 6),
                "holdout_market_brier": round(market_brier, 6),
                "training_model_brier": round(train_brier, 6),
                "training_market_brier": round(train_market_brier, 6),
                "eligible": not failures,
                "failed_gates": failures,
            }
        validated = sorted(name for name, result in audit.items() if result["eligible"])
        return {
            "source_engines": list(source_engines),
            "deduplication": "one earliest official outcome per strategy and event across all six competitors",
            "split": "chronological 70/30; training split retains minimum 12 events",
            "minimum_distinct_events": 20,
            "requirements": [
                "positive training and holdout net after fees",
                "holdout probability Brier score below market Brier score",
            ],
            "strategies": audit,
            "validated_strategies": validated,
        }

    def _master_validated(self) -> list[str]:
        return self._master_validation_audit()["validated_strategies"]

    def _master_source_validation_audit(self) -> dict:
        """Explain the stricter source-family gate used for Master shadow votes."""
        source_engines = (
            "original_champion", "champion_copy_a", "champion_copy_b",
            "technical_quant", "aggressive_champion",
        )
        slots = ",".join("?" for _ in source_engines)
        rows = self.conn.execute(
            "SELECT engine,strategy,COALESCE(NULLIF(event_ticker,''),ticker),"
            "closed_at,realized_net,fair_value_yes,entry_market_yes,market_result "
            f"FROM bot_competition_trades WHERE engine IN ({slots}) "
            "AND status='closed' AND market_result IN ('yes','no') "
            "AND entry_market_yes IS NOT NULL ORDER BY closed_at,id", source_engines,
        ).fetchall()
        groups = {}
        engine_event_counts = Counter()
        correlated_event_engines: dict[tuple[str, str], set[str]] = {}
        for row in rows:
            groups.setdefault((row[0], row[1]), {}).setdefault(row[2], row)
            engine_event_counts[row[0]] += 1
            correlated_event_engines.setdefault((row[1], row[2]), set()).add(row[0])
        audit = {}
        for (engine, strategy), events in groups.items():
            sample = list(events.values())
            split = len(sample) * 7 // 10
            train, holdout = sample[:split], sample[split:]
            def metrics(part):
                if not part:
                    return 0.0, 0.0
                gain = sum((float(row[6]) - (row[7] == 'yes')) ** 2 -
                           (float(row[5]) - (row[7] == 'yes')) ** 2
                           for row in part) / len(part)
                return sum(float(row[4] or 0.0) for row in part), gain
            train_net, train_gain = metrics(train)
            holdout_net, holdout_gain = metrics(holdout)
            failed = []
            if len(train) < 14:
                failed.append("fewer_than_14_training_events")
            if len(holdout) < 6:
                failed.append("fewer_than_6_chronological_holdout_events")
            if train_net <= 0:
                failed.append("training_net_after_fees_not_positive")
            if holdout_net <= 0:
                failed.append("holdout_net_after_fees_not_positive")
            if train_gain <= 0:
                failed.append("training_brier_does_not_beat_market")
            if holdout_gain <= 0:
                failed.append("holdout_brier_does_not_beat_market")
            audit[f"{engine}:{strategy}"] = {
                "engine": engine, "strategy": strategy,
                "distinct_events": len(sample),
                "training_events": len(train), "holdout_events": len(holdout),
                "training_net_after_fees": round(train_net, 6),
                "holdout_net_after_fees": round(holdout_net, 6),
                "training_brier_gain_vs_market": round(train_gain, 6),
                "holdout_brier_gain_vs_market": round(holdout_gain, 6),
                "eligible": not failed, "failed_gates": failed,
            }
        validated = {}
        for item in audit.values():
            if item["eligible"]:
                validated.setdefault(item["strategy"], {})[item["engine"]] = {
                    "events": item["distinct_events"],
                    "holdout_net": item["holdout_net_after_fees"],
                    "holdout_brier_gain": item["holdout_brier_gain_vs_market"],
                }
        return {
            "source_engines": list(source_engines),
            "engine_resolved_event_rows": {
                engine: engine_event_counts[engine] for engine in source_engines
            },
            "cross_engine_correlated_event_duplicates": sum(
                len(engines) - 1 for engines in correlated_event_engines.values()
                if len(engines) > 1
            ),
            "deduplication": "one earliest closed resolved trade per engine, strategy and event",
            "chronological_split": "70/30",
            "requirements": [
                "at least 14 training and 6 holdout events",
                "positive training and holdout net after fees",
                "model Brier beats market in both windows",
            ],
            "source_families": audit,
            "validated_source_families": validated,
        }

    def _unified_shadow_calibration(self, strategy, event, probability):
        """Promote pooled corrections only on resolved, fee-aware holdout evidence."""
        rows = self.conn.execute(
            "WITH verified AS (SELECT original_validation_event_key(event_ticker,ticker) event_key,"
            "created_at observed_at,resolved_at,raw_fair_value_yes fair,market_result result,"
            "side,entry_fill_price fill,entry_fee fee,hold_net net,engine,'shadow' source,id "
            "FROM bot_competition_experiments WHERE engine IN "
            "('original_champion','champion_copy_a','champion_copy_b','technical_quant') "
            "AND strategy=? AND status='settled' AND market_result IN ('yes','no') "
            "AND raw_fair_value_yes IS NOT NULL AND resolved_at IS NOT NULL "
            "UNION ALL SELECT original_validation_event_key(t.event_ticker,t.ticker),t.opened_at,"
            "MAX(t.closed_at,v.resolved_at),t.fair_value_yes,t.market_result,t.side,"
            "NULL,NULL,NULL,t.engine,'completed',t.id "
            "FROM bot_competition_trades t JOIN (SELECT ticker,market_result,MIN(resolved_at) resolved_at "
            "FROM bot_competition_experiments WHERE status='settled' AND resolved_at IS NOT NULL "
            "GROUP BY ticker,market_result) v ON v.ticker=t.ticker AND v.market_result=t.market_result "
            "WHERE t.engine IN ('original_champion','champion_copy_a','champion_copy_b','technical_quant') "
            "AND t.strategy=? AND t.status='closed' AND t.market_result IN ('yes','no') "
            "AND t.fair_value_yes IS NOT NULL AND t.closed_at IS NOT NULL "
            "UNION ALL SELECT original_validation_event_key(m.event_ticker,d.ticker),d.created_at,"
            "v.resolved_at,d.fair_value_yes,lower(m.result),d.side,NULL,NULL,NULL,d.engine,'rejected',d.id "
            "FROM bot_competition_decisions d JOIN markets m ON m.ticker=d.ticker "
            "JOIN (SELECT ticker,market_result,MIN(resolved_at) resolved_at FROM bot_competition_experiments "
            "WHERE status='settled' AND resolved_at IS NOT NULL GROUP BY ticker,market_result) v "
            "ON v.ticker=d.ticker AND v.market_result=lower(m.result) "
            "WHERE d.engine IN ('original_champion','champion_copy_a','champion_copy_b','technical_quant') "
            "AND d.strategy=? AND d.allowed=0 AND d.fair_value_yes IS NOT NULL "
            "AND lower(m.result) IN ('yes','no')), ranked AS (SELECT *,ROW_NUMBER() OVER "
            "(PARTITION BY event_key ORDER BY observed_at,source,engine,id) rn FROM verified "
            "WHERE julianday(observed_at)<julianday(resolved_at) AND julianday(resolved_at)<=julianday(\'now\')) "
            "SELECT event_key,observed_at,resolved_at,fair,result,side,fill,fee,net,engine,source "
            "FROM ranked WHERE rn=1 ORDER BY julianday(observed_at) DESC LIMIT ?",
            (strategy, strategy, strategy, EXPERIMENT_CALIBRATION_LOOKBACK),
        ).fetchall()
        rows = sorted(rows, key=lambda r: (dt.datetime.fromisoformat(r[1]), r[0]))
        split = len(rows) * 7 // 10
        holdout = rows[split:]
        train = [r for r in rows[:split] if holdout and dt.datetime.fromisoformat(r[2]) < dt.datetime.fromisoformat(holdout[0][1])]
        source_counts = Counter(str(r[9]) for r in rows)
        status = {"samples": len(rows), "validation_samples": len(holdout),
                  "completed_trade_samples": sum(r[10] == "completed" for r in rows),
                  "rejected_opportunity_samples": sum(r[10] == "rejected" for r in rows),
                  "verified_shadow_samples": sum(r[10] == "shadow" for r in rows),
                  "own_engine_samples": source_counts[ORIGINAL_PROTECTED_BENCHMARK],
                  "inherited_original_samples": sum(
                      count for source, count in source_counts.items()
                      if source != ORIGINAL_PROTECTED_BENCHMARK
                  ),
                  "combined_samples_by_engine": dict(source_counts),
                  "active": False,
                  "candidate_status": "insufficient_chronological_samples",
                  "holdout_brier_gain": None, "frozen_holdout_brier": None,
                  "updated_holdout_brier": None, "correction": 0.0,
                  "applied_to_current_event": False}
        if len(train) < 28 or len(holdout) < 12:
            return probability, status
        correction = max(-0.10, min(0.10, sum(
            (r[4] == "yes") - float(r[3]) for r in train) / len(train)))
        def score(delta):
            brier = net = 0.0
            for r in holdout:
                p = max(0.01, min(0.99, float(r[3]) + delta))
                brier += (p - (r[4] == "yes")) ** 2
                side_p = p if r[5] == "yes" else 1 - p
                if all(r[i] is not None for i in (6, 7, 8)) and side_p - float(r[6]) - float(r[7]) >= 0.025:
                    net += float(r[8])
            return brier / len(holdout), net
        frozen, base_net = score(0)
        updated, adaptive_net = score(correction)
        status.update(frozen_holdout_brier=frozen, updated_holdout_brier=updated,
                      holdout_brier_gain=frozen-updated,
                      frozen_holdout_net=base_net, updated_holdout_net=adaptive_net)
        if frozen-updated <= 0.005 or adaptive_net <= base_net or adaptive_net <= 0:
            status["candidate_status"] = "rejected_holdout_accuracy_or_net_not_improved"
            return probability, status
        status.update(active=True, correction=correction,
                      candidate_status="validated_for_unseen_events")
        if any(r[0] == _original_validation_event_key(event, event) for r in rows):
            status["candidate_status"] = "validated_but_blocked_same_event"
            return probability, status
        status["applied_to_current_event"] = True
        return max(0.01, min(0.99, probability + correction)), status

    def _calibrate_probability(self, engine: str, strategy: str, event: str,
                               probability: float) -> tuple[float, dict]:
        """Learn a bounded bias from independently resolved outcomes.

        Rejected opportunities use the official market result and the fair/market
        probabilities recorded when the decision was made. Both sources are
        grouped by event, trained on older data, and must improve a later holdout.
        Only observations from the evaluated engine contribute to this calibration.
        """
        if engine == ORIGINAL_PROTECTED_BENCHMARK:
            return self._unified_shadow_calibration(strategy, event, probability)
        rows = self.conn.execute(
            "WITH outcomes AS ("
            " SELECT engine source_engine,COALESCE(NULLIF(event_ticker,''),ticker) event_key,"
            " closed_at observed_at,fair_value_yes,market_result,'completed_trade' source,id row_id "
            " FROM bot_competition_trades WHERE engine=? AND strategy=?"
            " AND status='closed' AND market_result IN ('yes','no')"
            " UNION ALL"
            " SELECT d.engine,COALESCE(NULLIF(m.event_ticker,''),d.ticker),d.created_at,"
            " d.fair_value_yes,lower(m.result),'rejected_opportunity',d.id"
            " FROM bot_competition_decisions d JOIN markets m ON m.ticker=d.ticker"
            " WHERE d.engine=? AND d.strategy=? AND d.allowed=0"
            " AND lower(COALESCE(m.result,'')) IN ('yes','no') AND d.fair_value_yes IS NOT NULL"
            "), deduplicated AS (SELECT *,ROW_NUMBER() OVER (PARTITION BY event_key "
            " ORDER BY observed_at,row_id) event_rank FROM outcomes)"
            " SELECT event_key,observed_at,fair_value_yes,market_result,source,source_engine"
            " FROM deduplicated WHERE event_rank=1 ORDER BY observed_at DESC,event_key DESC LIMIT ?",
            (engine, strategy, engine, strategy,
             EXPERIMENT_CALIBRATION_LOOKBACK),
        ).fetchall()
        history = sorted(rows, key=lambda row: (row[1], row[0]))
        history_events = {str(row[0]) for row in history}
        n = len(history)
        split = int(math.floor(n * 0.70))
        validation = history[split:]
        sources = Counter(str(row[4]) for row in history)
        status = {"samples": n, "completed_trade_samples": int(sources["completed_trade"]),
                  "rejected_opportunity_samples": int(sources["rejected_opportunity"]),
                  "own_engine_samples": sum(row[5] == engine for row in history),
                  "inherited_original_samples": 0,
                  "validation_samples": len(validation),
                  "active": False, "candidate_status": "insufficient_chronological_samples",
                  "holdout_brier_gain": None, "frozen_holdout_brier": None,
                  "updated_holdout_brier": None, "correction": 0.0,
                  "applied_to_current_event": False}
        if n < 40 or split < 28 or len(validation) < 12:
            return probability, status
        train = history[:split]
        residuals = [(1.0 if row[3] == "yes" else 0.0) - float(row[2]) for row in train]
        # A modest bound prevents a small calibration sample from overwhelming
        # the strategy's current evidence.
        correction = max(-0.10, min(0.10, sum(residuals) / len(residuals)))
        raw_brier = corrected_brier = 0.0
        for row in validation:
            truth = 1.0 if row[3] == "yes" else 0.0
            raw = float(row[2])
            corrected = max(0.01, min(0.99, raw + correction))
            raw_brier += (raw - truth) ** 2
            corrected_brier += (corrected - truth) ** 2
        gain = (raw_brier - corrected_brier) / len(validation)
        status["frozen_holdout_brier"] = raw_brier / len(validation)
        status["updated_holdout_brier"] = corrected_brier / len(validation)
        status["holdout_brier_gain"] = gain
        if gain <= 0.005:
            status["candidate_status"] = "rejected_holdout_brier_not_improved"
            return probability, status
        status.update(active=True, candidate_status="validated_for_unseen_events",
                       correction=correction)
        current = str(event or "")
        if current and current in history_events:
            status["candidate_status"] = "validated_but_blocked_same_event"
            return probability, status
        status["applied_to_current_event"] = True
        return max(0.01, min(0.99, probability + correction)), status

    def _loss_streak(self, engine: str, strategy: str) -> int:
        rows = self.conn.execute(
            "SELECT realized_net FROM bot_competition_trades WHERE engine=? AND strategy=? "
            "AND status='closed' ORDER BY closed_at DESC,id DESC LIMIT ?",
            (engine, strategy, STRATEGY_LOSS_STREAK_PAUSE),
        ).fetchall()
        streak = 0
        for (net,) in rows:
            if float(net or 0.0) >= 0.0:
                break
            streak += 1
        return streak

    def _shadow_strategy_holdout(self, strategy: str) -> dict:
        """Test shadow-only strategy P/L on distinct settled events, chronologically."""
        rows = self.conn.execute(
            "SELECT COALESCE(NULLIF(m.event_ticker,''),t.ticker),t.created_at,t.hold_pnl "
            "FROM bot_shadow_trades t LEFT JOIN markets m ON m.ticker=t.ticker "
            "WHERE t.strategy=? AND t.status='settled' AND t.hold_pnl IS NOT NULL "
            "AND t.market_result IN ('yes','no') ORDER BY t.created_at,t.id", (strategy,),
        ).fetchall()
        events: dict[str, tuple] = {}
        for row in rows:
            events.setdefault(str(row[0]), row)
        sample = sorted(events.values(), key=lambda row: row[1])
        split = int(math.floor(len(sample) * 0.70))
        train, holdout = sample[:split], sample[split:]
        train_net = sum(float(row[2] or 0.0) for row in train)
        holdout_net = sum(float(row[2] or 0.0) for row in holdout)
        valid = len(sample) >= 20 and len(holdout) >= 6 and train_net > 0 and holdout_net > 0
        return {"distinct_events": len(sample), "train_events": len(train),
                "holdout_events": len(holdout), "train_net": round(train_net, 4),
                "holdout_net": round(holdout_net, 4), "positive_holdout": valid}

    def _original_loss_recovery_holdout(self, strategy: str) -> dict:
        """Require fresh, independent evidence after Original's latest loss.

        Old profitable observations cannot override a new losing streak.
        Use only Original's first executable observation time per event.
        When both sides are observed at that time, pick the higher estimated
        net using entry-time information, never settlement outcomes. A later
        observation must not replace an earlier unresolved selection.
        A training outcome must be known before the holdout starts.
        """
        cutoff = self.conn.execute(
            "SELECT MAX(julianday(closed_at)) FROM bot_competition_trades "
            "WHERE engine=? AND strategy=? AND status='closed' AND realized_net<0",
            (ORIGINAL_PROTECTED_BENCHMARK, strategy),
        ).fetchone()[0]
        rows = self.conn.execute(
            "WITH eligible AS (SELECT id,original_validation_event_key(event_ticker,ticker) event_key,"
            "julianday(created_at) observed,julianday(resolved_at) resolved,hold_net,"
            "status,market_result,"
            "(CASE WHEN side='yes' THEN raw_fair_value_yes ELSE 1-raw_fair_value_yes END)"
            "-entry_fill_price-COALESCE(entry_fee,0)-0.01 expected_net "
            "FROM bot_competition_experiments WHERE engine=? AND strategy=? "
            "AND entry_fill_price>0 AND entry_fill_price<1 AND visible_contracts>=1 "
            "AND side IN ('yes','no') AND raw_fair_value_yes BETWEEN 0 AND 1 "
            "AND julianday(created_at) IS NOT NULL),"
            "ranked AS (SELECT *,ROW_NUMBER() OVER(PARTITION BY event_key "
            "ORDER BY observed,expected_net DESC,id) rn FROM eligible) "
            "SELECT event_key,observed,resolved,hold_net FROM ranked "
            "WHERE rn=1 AND observed>? AND expected_net>0 "
            "AND status='settled' AND hold_net IS NOT NULL "
            "AND market_result IN ('yes','no') AND observed<resolved "
            "AND resolved<=julianday('now') ORDER BY observed,event_key",
            (ORIGINAL_PROTECTED_BENCHMARK, strategy, cutoff),
        ).fetchall()
        split = len(rows) * 7 // 10
        holdout = rows[split:]
        train = [row for row in rows[:split] if holdout and row[2] < holdout[0][1]]
        # hold_net includes recorded entry fees/slippage; stress another cent.
        train_net = sum(float(row[3]) - 0.01 for row in train)
        holdout_net = sum(float(row[3]) - 0.01 for row in holdout)
        valid = (len(train) >= 14 and len(holdout) >= 6
                 and train_net > 0 and holdout_net > 0)
        return {"distinct_events": len(rows), "train_events": len(train),
                "holdout_events": len(holdout), "train_net": round(train_net, 4),
                "holdout_net": round(holdout_net, 4), "positive_holdout": valid,
                "validation_scope": "original_only_after_latest_loss"}

    def _original_tail_seller_shadow_replay(self) -> dict:
        """Compare checkpoint/current entries and risk policies on the same event quotes.

        Tail Seller generates NO only. Alternate YES shadow observations are
        useful for general learning but are not Tail Seller trades.
        Pair only same-ticker, same-side observations in the same five-minute
        bucket that were recorded within five seconds at the same executable
        fill. Outcomes must be officially settled and resolved by now. Keep one
        observation per event, split chronologically, and exclude training
        labels that resolve after the holdout begins. Position-size replay
        recomputes quantity-dependent fees for the $10 and 25-contract lots.
        """
        limit = 2500
        max_contracts = 25
        dollar_cap = ORIGINAL_POSITION_CAP_DOLLARS
        pairing_tolerance_days = 5.0 / 86400.0

        def recent(strategy: str) -> list[dict]:
            rows = self.conn.execute(
                "SELECT ticker,COALESCE(NULLIF(event_ticker,''),ticker),time_bucket,"
                "julianday(created_at),julianday(resolved_at),hold_net,status,market_result,"
                "side,entry_quote,entry_fill_price,entry_fee,entry_slippage,exit_variants_json,visible_contracts "
                "FROM bot_competition_experiments WHERE engine=? AND strategy=? AND side='no' "
                "ORDER BY created_at DESC,id DESC LIMIT ?",
                (ORIGINAL_PROTECTED_BENCHMARK, strategy, limit),
            ).fetchall()
            return [{
                "ticker": str(row[0]), "event": str(row[1]), "bucket": int(row[2]),
                "observed": float(row[3]) if row[3] is not None else None,
                "resolved": float(row[4]) if row[4] is not None else None,
                "unit_net": float(row[5]) if row[5] is not None else None,
                "status": str(row[6]), "result": str(row[7] or ""),
                "side": str(row[8] or ""), "quote": float(row[9]) if row[9] is not None else None,
                "fill": float(row[10]) if row[10] is not None else None,
                "entry_fee": float(row[11] or 0.0), "entry_slippage": float(row[12] or 0.0),
                "exit_variants": str(row[13] or "{}"),
                "visible": max(0, int(float(row[14] or 0))),
            } for row in rows]

        checkpoint = recent("tail_seller_checkpoint_shadow")
        current = recent("tail_seller")
        now_jd = self.conn.execute("SELECT julianday('now')").fetchone()[0]

        # Count fresh executable opportunities separately from settled pairs so
        # the report shows collection progress before outcomes mature.
        checkpoint_keys = {(r["ticker"], r["bucket"]) for r in checkpoint}
        current_keys = {(r["ticker"], r["bucket"]) for r in current}
        current_by_bucket: dict[tuple[str, int], list[tuple[int, dict]]] = {}
        for index, row in enumerate(current):
            current_by_bucket.setdefault((row["ticker"], row["bucket"]), []).append((index, row))
        used_current: set[int] = set()
        paired = []
        for old in checkpoint:
            key = (old["ticker"], old["bucket"])
            candidates = current_by_bucket.get(key, ())
            if old["observed"] is None or old["side"] != "no":
                continue
            best = None
            for index, new in candidates:
                if index in used_current or new["observed"] is None:
                    continue
                gap = abs(old["observed"] - new["observed"])
                if (gap > pairing_tolerance_days or new["side"] != old["side"]
                        or new["event"] != old["event"]):
                    continue
                if (old["fill"] is None or new["fill"] is None
                        or not 0 < old["fill"] < 1 or not 0 < new["fill"] < 1
                        or old["visible"] < 1 or new["visible"] < 1
                        or abs(old["fill"] - new["fill"]) > 1e-6):
                    continue
                if gap < (best[0] if best is not None else float("inf")):
                    best = (gap, index, new)
            if best is None:
                continue
            _, index, new = best
            used_current.add(index)
            # Select executable matched opportunities before looking at labels.
            # Otherwise a later settled observation can replace an earlier
            # unresolved opportunity and bias event-level validation.
            if max(old["observed"], new["observed"]) > now_jd:
                continue
            paired.append({
                "event": old["event"], "ticker": old["ticker"], "side": old["side"],
                "result": old["result"],
                "observed": max(old["observed"], new["observed"]),
                "checkpoint": old, "current": new,
            })

        event_rows = {}
        for row in sorted(paired, key=lambda item: (item["observed"], item["event"], item["ticker"])):
            event_rows.setdefault(row["event"], row)
        sample = []
        for row in event_rows.values():
            old, new = row["checkpoint"], row["current"]
            if (old["resolved"] is None or new["resolved"] is None
                    or old["unit_net"] is None or new["unit_net"] is None
                    or old["result"] not in {"yes", "no"}
                    or new["result"] != old["result"]
                    or old["status"] != "settled" or new["status"] != "settled"
                    or max(old["resolved"], new["resolved"]) > now_jd
                    or row["observed"] >= min(old["resolved"], new["resolved"])):
                continue
            sample.append({
                **row,
                "resolved": max(old["resolved"], new["resolved"]),
                "checkpoint_net": old["unit_net"] - 0.01,
                "current_net": new["unit_net"] - 0.01,
            })
        split = len(sample) * 7 // 10
        holdout = sample[split:]
        holdout_start = holdout[0]["observed"] if holdout else None
        train = [row for row in sample[:split]
                 if holdout_start is not None and row["resolved"] < holdout_start]

        def capped_quantity(row: dict) -> int:
            fill = row.get("fill")
            quote = row.get("quote")
            if (fill is None or quote is None
                    or not 0.0 < fill < 1.0 or not 0.0 < quote < 1.0):
                return 0
            # Match PR #32's per-contract worst-case sizing rule, then also
            # enforce the aggregate fee-aware budget at the observed stressed fill.
            unit_risk = float(quote) + taker_fee(float(quote), 1)
            signal_cap = (min(max_contracts, int(dollar_cap / unit_risk))
                          if unit_risk > 0 else 0)
            for quantity in range(min(signal_cap, row["visible"]), 0, -1):
                if fill * quantity + taker_fee(fill, quantity) <= dollar_cap + 1e-9:
                    return quantity
            return 0

        def sized_net(row: dict, which: str, quantity: int) -> float:
            source = row[which]
            fill = source.get("fill")
            if fill is None or quantity < 1:
                return 0.0
            payout = float(row["side"] == row["result"])
            # fill already includes recorded entry slippage; add the same extra
            # one-cent stress used by the checkpoint replay for each contract.
            return (payout - float(fill) - 0.01) * quantity - taker_fee(float(fill), quantity)

        def position_validation(name: str, size_fn) -> dict:
            def measure(group):
                net = sum(size_fn(row) for row in group)
                contracts = sum(size_fn(row, quantity_only=True) for row in group)
                return {"events": len(group), "contracts": contracts,
                        "net_after_fees_and_extra_slippage": round(net, 4)}
            training = measure(train)
            test = measure(holdout)
            passed = (len(train) >= 14 and len(holdout) >= 6
                      and training["net_after_fees_and_extra_slippage"] > 0
                      and test["net_after_fees_and_extra_slippage"] > 0)
            return {"training": training, "holdout": test,
                    "positive_independent_validation": passed}

        def checkpoint_25(row, quantity_only=False):
            quantity = min(max_contracts, row["checkpoint"]["visible"])
            return quantity if quantity_only else sized_net(row, "checkpoint", quantity)

        def checkpoint_10(row, quantity_only=False):
            quantity = capped_quantity(row["checkpoint"])
            return quantity if quantity_only else sized_net(row, "checkpoint", quantity)

        def current_10(row, quantity_only=False):
            quantity = capped_quantity(row["current"])
            return quantity if quantity_only else sized_net(row, "current", quantity)

        position_size_validation = {
            "checkpoint_25_contracts": position_validation("checkpoint_25", checkpoint_25),
            "checkpoint_with_10_dollar_cap": position_validation("checkpoint_10", checkpoint_10),
            "current_with_10_dollar_cap": position_validation("current_10", current_10),
        }

        def first_executable_by_event(rows: list[dict]) -> list[dict]:
            first = {}
            for row in sorted(rows, key=lambda item: (item["observed"] or float("inf"), item["ticker"])):
                if (row["observed"] is None or row["observed"] > now_jd
                        or row["fill"] is None or not 0 < row["fill"] < 1
                        or row["quote"] is None or not 0 < row["quote"] < 1
                        or row["visible"] < 1):
                    continue
                first.setdefault(row["event"], row)
            return list(first.values())

        # Matched fills isolate execution-policy differences, but omit
        # opportunities generated by only one strategy. Report those as well
        # using a common time split fixed before looking at settlement labels.
        old_first = first_executable_by_event(checkpoint)
        current_first = first_executable_by_event(current)
        independent_events = {}
        for row in old_first + current_first:
            independent_events[row["event"]] = min(
                row["observed"], independent_events.get(row["event"], row["observed"]),
            )
        ordered_events = sorted(independent_events, key=lambda event: (independent_events[event], event))
        independent_split = len(ordered_events) * 7 // 10
        independent_holdout = set(ordered_events[independent_split:])
        independent_cutoff = (independent_events[ordered_events[independent_split]]
                              if independent_split < len(ordered_events) else None)

        def independent_policy(rows: list[dict]) -> dict:
            training, test = [], []
            unknown = 0
            for row in rows:
                if (row["status"] != "settled" or row["result"] not in {"yes", "no"}
                        or row["resolved"] is None or row["resolved"] > now_jd
                        or row["observed"] >= row["resolved"]):
                    unknown += 1
                    continue
                quantity = capped_quantity(row)
                if quantity < 1:
                    continue
                net = (float(row["result"] == "no") - row["fill"] - 0.01) * quantity
                net -= taker_fee(row["fill"], quantity)
                if row["event"] in independent_holdout:
                    test.append(net)
                elif independent_cutoff is not None and row["resolved"] < independent_cutoff:
                    training.append(net)
            def measure(nets):
                return {"events": len(nets), "wins": sum(net > 0 for net in nets),
                        "losses": sum(net < 0 for net in nets),
                        "net_after_fees_and_extra_slippage": round(sum(nets), 4)}
            return {
                "first_executable_events": len(rows), "unresolved_or_invalid": unknown,
                "training": measure(training), "holdout": measure(test),
                "positive_independent_validation": (
                    len(training) >= 14 and len(test) >= 6
                    and sum(training) > 0 and sum(test) > 0),
            }

        independent_entry_validation = {
            "checkpoint_with_10_dollar_cap": independent_policy(old_first),
            "current_with_10_dollar_cap": independent_policy(current_first),
            "union_distinct_events": len(ordered_events),
            "scope": "NO only; all opportunities including unmatched; first executable per event; common chronological split",
        }

        def exit_validation(policy: str) -> dict:
            def measure(group):
                baseline = candidate = 0.0
                changed = 0
                for row in group:
                    hold_net = row["current_net"]
                    try:
                        variants = json.loads(row["current"]["exit_variants"])
                    except (TypeError, ValueError):
                        variants = {}
                    variant = variants.get(policy)
                    if isinstance(variant, dict) and variant.get("net") is not None:
                        candidate += float(variant["net"]) - 0.01
                        changed += 1
                    else:
                        candidate += hold_net
                    baseline += hold_net
                return {"events": len(group), "triggered_events": changed,
                        "hold_net": round(baseline, 4),
                        "policy_net_after_fees_and_extra_slippage": round(candidate, 4),
                        "delta_vs_settlement": round(candidate - baseline, 4)}
            training = measure(train)
            test = measure(holdout)
            passed = (len(train) >= 14 and len(holdout) >= 6
                      and training["triggered_events"] > 0
                      and test["triggered_events"] > 0
                      and training["delta_vs_settlement"] > 0
                      and test["delta_vs_settlement"] > 0)
            return {"training": training, "holdout": test,
                    "positive_independent_improvement": passed}

        exit_policy_validation = {
            policy: exit_validation(policy)
            for policy in ("dynamic_stop", "signal_invalidation", "adaptive_trailing")
        }

        checkpoint_train = sum(row["checkpoint_net"] for row in train)
        current_train = sum(row["current_net"] for row in train)
        checkpoint_holdout = sum(row["checkpoint_net"] for row in holdout)
        current_holdout = sum(row["current_net"] for row in holdout)
        current_valid = position_size_validation["current_with_10_dollar_cap"][
            "positive_independent_validation"
        ]
        return {
            "scope": "Original only; same ticker, side, five-minute bucket, <=5s and identical executable fill; one event",
            "checkpoint_opportunities": len(checkpoint),
            "current_opportunities": len(current),
            "checkpoint_only_opportunities": len(checkpoint_keys - current_keys),
            "current_only_opportunities": len(current_keys - checkpoint_keys),
            "paired_distinct_events": len(sample),
            "unresolved_or_invalid_first_pairs": len(event_rows) - len(sample),
            "train_events": len(train),
            "holdout_events": len(holdout),
            "checkpoint_train_net_after_costs_and_extra_cent": round(checkpoint_train, 4),
            "current_train_net_after_costs_and_extra_cent": round(current_train, 4),
            "checkpoint_holdout_net_after_costs_and_extra_cent": round(checkpoint_holdout, 4),
            "current_holdout_net_after_costs_and_extra_cent": round(current_holdout, 4),
            "current_minus_checkpoint_holdout": round(current_holdout-checkpoint_holdout, 4),
            "position_size_validation": position_size_validation,
            "independent_entry_validation": independent_entry_validation,
            "exit_policy_validation": exit_policy_validation,
            "positive_independent_holdout": current_valid,
            "promotion": "none; checkpoint and current variants remain shadow-only",
            "rows_per_variant_max": limit,
        }

    @staticmethod
    def _shared_market_feed(states: list[MarketState], books: dict[str, Book]) -> dict:
        """Summarize the exact same quote universe passed to every engine."""
        feed: dict[str, tuple[str, bool, bool]] = {}
        for market in states:
            if market.meta.get("_paper_position_only"):
                continue
            book = books.get(market.ticker)
            if book is None:
                continue
            yes_quote = _entry_price(book, "yes") is not None
            no_quote = _entry_price(book, "no") is not None
            if not (yes_quote or no_quote):
                continue
            category = _market_category(market)
            feed[str(market.ticker)] = (category, yes_quote, no_quote)
        category_counts = Counter(row[0] for row in feed.values())
        tickers = sorted(feed)
        return {
            "unique_markets": len(tickers),
            "yes_entry_quotes": sum(int(row[1]) for row in feed.values()),
            "no_entry_quotes": sum(int(row[2]) for row in feed.values()),
            "both_sides_quoted": sum(int(row[1] and row[2]) for row in feed.values()),
            "categories": dict(sorted(category_counts.items())),
            "ticker_set_sha256": hashlib.sha256("\n".join(tickers).encode()).hexdigest(),
            "storage_note": "per-cycle aggregate only; no extra per-market rows are stored",
        }

    def _adaptive_listed_sports_combos(self, states: list[MarketState],
                                       books: dict[str, Book]) -> list[tuple]:
        """Build shadow observations only for exact-listed supported sports combos.

        Marginals must exist for every constituent and the exact combo must have
        a current executable quote and visible depth. This is not a funded path.
        Same-event parlays are omitted until enough matched leg history exists;
        up to 55 legs are accepted only when that exact Kalshi combo is listed.
        """
        market_by_ticker = {item.ticker: item for item in states}
        try:
            listings = self.conn.execute(
                "SELECT ticker,selected_legs_json FROM bot_kalshi_combo_markets "
                "ORDER BY updated_at DESC,ticker"
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        proposals = []
        for ticker, raw_legs in listings:
            combo = market_by_ticker.get(str(ticker))
            combo_book = books.get(str(ticker))
            if (combo is None or combo_book is None or combo_book.best_ask is None
                    or _sports_contract_family(combo) is None):
                continue
            combo_features = combo.meta.get("_paper_intelligence") or {}
            if combo_features.get("entry_allowed") is not True:
                continue
            combo_depth = sum(max(0.0, float(size)) for _, size in combo_book.asks[:5])
            if combo_depth < 1.0:
                continue
            try:
                legs = json.loads(raw_legs or "[]")
            except (TypeError, ValueError):
                continue
            if not isinstance(legs, list) or len(legs) < 2 or len(legs) > 55:
                continue
            probabilities, events, families = [], set(), set()
            valid = True
            for leg in legs:
                if not isinstance(leg, dict):
                    valid = False
                    break
                constituent_ticker = str(leg.get("market_ticker") or leg.get("ticker") or "")
                constituent = market_by_ticker.get(constituent_ticker)
                side = str(leg.get("side") or "").lower()
                family = _sports_contract_family(constituent)
                if constituent is None or side not in {"yes", "no"} or family is None:
                    valid = False
                    break
                features = constituent.meta.get("_paper_intelligence") or {}
                probability_yes = features.get("active_model_yes_probability")
                if features.get("entry_allowed") is not True or probability_yes is None:
                    valid = False
                    break
                try:
                    probability_yes = float(probability_yes)
                except (TypeError, ValueError, OverflowError):
                    valid = False
                    break
                if not math.isfinite(probability_yes) or not 0.0 < probability_yes < 1.0:
                    valid = False
                    break
                probabilities.append(float(probability_yes) if side == "yes"
                                     else 1.0 - float(probability_yes))
                events.add(str(constituent.meta.get("event_ticker") or constituent.ticker))
                families.add(family)
                side_book = books.get(constituent.ticker)
                side_levels = ((side_book.asks if side == "yes" else side_book.bids)
                               if side_book is not None else [])
                if not side_levels or float(side_levels[0][1]) < 1.0:
                    valid = False
                    break
            # An independence estimate across same-game props is misleading;
            # only study parlays with distinct events until correlation history
            # supports a same-game model.
            if not valid or len(events) != len(legs):
                continue
            joint_probability = math.prod(probabilities)
            clone = copy.copy(combo)
            clone.meta = dict(combo.meta)
            features = dict(combo_features)
            combo_fill = min(0.999, float(combo_book.best_ask) + EXPERIMENT_ENTRY_SLIPPAGE)
            combo_fee = taker_fee(combo_fill, 1.0)
            features["adaptive_sports_combo_research"] = {
                "listed_exact_combo": True,
                "leg_count": len(legs),
                "constituent_categories": sorted(families),
                "sports_reference_requirements": {
                    "injury_data": "included only when present in the matched market snapshot",
                    "lineup_data": "included only when present in the matched market snapshot",
                    "player_performance": "included only when present in the matched market snapshot",
                    "unavailable_inputs_are_not_imputed": True,
                },
                "probability_yes_independence_diagnostic": round(joint_probability, 8),
                "dependence_assumption": "distinct-event independence; same-event legs excluded",
                "entry_quote": float(combo_book.best_ask),
                "entry_fill_with_slippage": round(combo_fill, 6),
                "slippage_allowance": EXPERIMENT_ENTRY_SLIPPAGE,
                "taker_fee_per_contract": round(combo_fee, 6),
                "expected_net_per_contract_under_independence": round(
                    joint_probability - combo_fill - combo_fee, 6),
                "one_contract_top_ask_depth": round(combo_depth, 3),
                "exceeds_25_legs": len(legs) > 25,
                "exact_listing_is_evidence_of_support": True,
            }
            clone.meta["_paper_intelligence"] = features
            clone.meta["title"] = str(combo.meta.get("title") or f"Listed sports combo ({len(legs)} legs)")
            signal = Signal(
                str(ticker), "yes", 1, joint_probability,
                reason=f"exact listed sports combo shadow; legs={len(legs)};"
                       " distinct-event independence diagnostic; no account entry",
                strategy=ADAPTIVE_SPORTS_COMBO_EXPERIMENT,
            )
            proposals.append((clone, combo_book, signal, joint_probability))
        return proposals

    def _mark_and_close(self, states: list[MarketState], books: dict[str, Book],
                        engine_names: tuple[str, ...] | None = None, *,
                        ticker_filter: str | None = None) -> dict:
        by_ticker = {market.ticker: market for market in states}
        pnl = Counter()
        sql = (
            "SELECT id,engine,ticker,side,contracts,entry_price,entry_fee,"
            "peak_net_per_contract,trail_activated,fair_value_yes,hold_decision_count,"
            "hold_reason_counts_json,entry_context_json,close_time FROM bot_competition_trades WHERE status='open'"
        )
        params: tuple = ()
        if engine_names is not None:
            if not engine_names:
                return {"closed": 0, "open_mark_pnl": {}}
            sql += " AND engine IN (" + ",".join("?" for _ in engine_names) + ")"
            params = engine_names
        if ticker_filter is not None:
            sql += " AND ticker=?"
            params += (ticker_filter,)
        rows = self.conn.execute(sql, params).fetchall()
        closed = 0
        closed_positions: set[tuple[str, str]] = set()
        observed_at = dt.datetime.now(dt.UTC)
        for row in rows:
            (trade_id, engine, ticker, side, contracts, entry, entry_fee, peak, activated,
             fair_yes, hold_count, hold_reasons_json, entry_context_json, close_time) = row
            market = by_ticker.get(ticker)
            book = books.get(ticker)
            result = str(market.meta.get("result") or "").lower() if market else ""
            scalar_value = _official_scalar_value(market.meta) if result == "scalar" and market else None
            official_result = result in ("yes", "no", "void") or (
                result == "scalar" and scalar_value is not None
                and str(market.meta.get("status") or "").lower()
                in {"settled", "finalized", "determined", "resolved", "closed"}
            )
            if book is None and not official_result:
                reasons = json.loads(hold_reasons_json or "{}")
                reasons["missing_market_quote"] = int(reasons.get("missing_market_quote", 0)) + 1
                self.conn.execute(
                    "UPDATE bot_competition_trades SET hold_decision_count=?,last_hold_reason=?,"
                    "hold_reason_counts_json=?,last_decision_context_json=? WHERE id=? AND status='open'",
                    (int(hold_count or 0) + 1, "missing_market_quote", json.dumps(reasons, sort_keys=True),
                     json.dumps({"reason": "missing_market_quote", "observed_at": now_iso()}, sort_keys=True),
                     trade_id),
                )
                continue
            exit_price = _exit_price(book, side) if book is not None else None
            close_reason = ""
            exit_fee = 0.0
            hold_reason = ""
            next_peak = float(peak)
            expiry = parse_market_datetime(close_time)
            net_per = None
            if official_result:
                exit_price = (0.5 if result == "void" else
                              (scalar_value if side == "yes" else 1.0 - scalar_value)
                              if result == "scalar" else
                              1.0 if (result == side) else 0.0)
                close_reason = "official_settlement"
            elif result == "scalar":
                # A terminal scalar result without an official payout value is
                # not an executable quote; leave the position untouched.
                hold_reason = "official_scalar_value_missing_or_unverified"
            elif expiry is not None and expiry <= observed_at:
                exit_price = None
                hold_reason = "awaiting_official_settlement"
            elif exit_price is not None:
                exit_levels = book.bids if side == "yes" else book.asks
                liquidation = _visible_fill(exit_levels[:5], float(contracts), complement=side == "no")
                enough_exit_depth = liquidation is not None
                if enough_exit_depth:
                    exit_price = max(0.0, liquidation - EXPERIMENT_EXIT_SLIPPAGE)
                net_per = (exit_price - float(entry)
                           - (float(entry_fee) + taker_fee(exit_price, float(contracts)))
                           / float(contracts))
                if enough_exit_depth:
                    next_peak = max(float(peak), net_per)
                is_experiment = engine in EXPERIMENTAL_FUNDED_ENGINES
                is_original_repaired = engine == ORIGINAL_PROTECTED_BENCHMARK
                has_repaired_protection = is_experiment or is_original_repaired
                position_peak = next_peak * float(contracts)
                active = bool(activated) or (
                    (position_peak if has_repaired_protection else next_peak)
                    >= TRAIL_ACTIVATION_NET_DOLLARS
                )
                trail_giveback = (max(0.05, 0.25 * max(0.0, position_peak))
                                  if has_repaired_protection else
                                  max(0.05, 0.25 * max(0.0, next_peak)))
                entry_context = {}
                try:
                    entry_context = json.loads(entry_context_json or "{}")
                except (TypeError, ValueError):
                    pass
                current_features = (market.meta.get("_paper_intelligence") or {}
                                    if market is not None else {})
                current_fair = current_features.get("active_model_yes_probability")
                if current_fair is None:
                    current_fair = fair_yes if fair_yes is not None else 0.5
                context_now = (_shadow_exit_context(
                    market, book, str(side), float(current_fair), float(entry),
                ) if market is not None else entry_context)
                if market is None:
                    context_now = {
                        **entry_context,
                        "remaining_seconds": (expiry - observed_at).total_seconds() if expiry else None,
                        "spread": (book.best_ask - book.best_bid
                                   if book.best_ask is not None and book.best_bid is not None else None),
                        "bid_depth_top5": sum(size for _, size in book.bids[:5]),
                        "ask_depth_top5": sum(size for _, size in book.asks[:5]),
                    }
                dynamic_stop, _ = _dynamic_stop_loss(context_now, float(entry))
                invalidation = (_signal_invalidation(context_now, entry_context, net_per)
                                if market is not None else None)
                if (has_repaired_protection and invalidation and enough_exit_depth):
                    prefix = "original" if is_original_repaired else "experimental"
                    close_reason = f"{prefix}_signal_invalidation:{invalidation}"
                elif (has_repaired_protection and net_per <= -dynamic_stop
                        and enough_exit_depth):
                    close_reason = ("original_dynamic_loss_protection" if is_original_repaired
                                    else "experimental_dynamic_loss_protection")
                elif (active and (
                      ((next_peak - net_per) * float(contracts) >= trail_giveback)
                      if has_repaired_protection else (net_per <= next_peak - trail_giveback)
                      )
                      and (not has_repaired_protection or enough_exit_depth)):
                    close_reason = "trailing_reversal_after_activation"
                elif active:
                    hold_reason = "trailing_active_floor_not_crossed"
                    if has_repaired_protection and not enough_exit_depth:
                        hold_reason = "trailing_active_exit_liquidity_below_position_size"
                elif has_repaired_protection and net_per <= -dynamic_stop:
                    hold_reason = "dynamic_loss_trigger_waiting_for_exit_liquidity"
                else:
                    hold_reason = "trailing_not_activated; waiting_for_net_gain_threshold"
                if active and not bool(activated):
                    self.conn.execute(
                        "UPDATE bot_competition_trades SET peak_net_per_contract=?,trail_activated=1 WHERE id=?",
                        (next_peak, trade_id),
                    )
                elif next_peak > float(peak):
                    self.conn.execute(
                        "UPDATE bot_competition_trades SET peak_net_per_contract=? WHERE id=?",
                        (next_peak, trade_id),
                    )
            elif exit_price is None:
                hold_reason = "no_executable_exit_quote"
            if not close_reason or exit_price is None:
                if exit_price is not None:
                    pnl[engine] += (exit_price - float(entry)) * float(contracts) - float(entry_fee)
                reasons = json.loads(hold_reasons_json or "{}")
                if hold_reason:
                    reasons[hold_reason] = int(reasons.get(hold_reason, 0)) + 1
                    context = (_shadow_exit_context(
                        market, book, side, float(fair_yes or 0.5), float(entry),
                    ) if market is not None else {})
                    context.update({"reason": hold_reason, "net_per_contract": round(net_per, 6)
                                    if net_per is not None else None,
                                    "peak_net_per_contract": round(next_peak, 6),
                                    "observed_at": now_iso()})
                    self.conn.execute(
                        "UPDATE bot_competition_trades SET hold_decision_count=?,last_hold_reason=?,"
                        "hold_reason_counts_json=?,last_decision_context_json=? "
                        "WHERE id=? AND status='open'",
                        (int(hold_count or 0) + 1, hold_reason, json.dumps(reasons, sort_keys=True),
                         json.dumps(context, sort_keys=True, separators=(",", ":")), trade_id),
                    )
                continue

            if close_reason != "official_settlement":
                exit_fee = taker_fee(float(exit_price), float(contracts))
            gross = (float(exit_price) - float(entry)) * float(contracts)
            net = gross - float(entry_fee) - exit_fee
            self.conn.execute(
                    "UPDATE bot_competition_trades SET exit_price=?,exit_fee=?,realized_net=?,market_result=?,"
                "closed_at=?,close_reason=?,exit_reason_detail=?,status='closed' WHERE id=? AND status='open'",
                (exit_price, exit_fee, net, result if close_reason == "official_settlement" else None,
                 now_iso(), close_reason, json.dumps({
                     "reason": close_reason, "exit_quote": exit_price,
                     "exit_fee": exit_fee, "realized_net": round(net, 6),
                     "market_result": result or None,
                     "peak_net_per_contract": round(next_peak, 6),
                 }, sort_keys=True), trade_id),
            )
            self.conn.execute(
                "UPDATE bot_competition_accounts SET cash=cash+?,realized_net=realized_net+?,"
                "fees_paid=fees_paid+?,updated_at=? WHERE engine=?",
                (float(exit_price) * float(contracts) - exit_fee, net, exit_fee, now_iso(), engine),
            )
            closed += 1
            closed_positions.add((str(engine), str(ticker)))
        self.conn.commit()
        return {"closed": closed, "open_mark_pnl": dict(pnl), "closed_positions": closed_positions}

    def _equity(self, engine: str, books: dict[str, Book]) -> tuple[float, float, float]:
        row = self.conn.execute(
            "SELECT cash FROM bot_competition_accounts WHERE engine=?", (engine,),
        ).fetchone()
        cash = float(row[0])
        mark_value = 0.0
        exposure = 0.0
        for ticker, side, contracts, entry in self.conn.execute(
            "SELECT ticker,side,contracts,entry_price FROM bot_competition_trades "
            "WHERE engine=? AND status='open'", (engine,),
        ):
            book = books.get(ticker)
            px = _exit_price(book, side) if book else None
            mark_value += float(contracts) * (float(px) if px is not None else float(entry))
            exposure += float(contracts) * float(entry)
        return cash + mark_value, exposure, mark_value

    def _refresh_daily_baselines(self, books: dict[str, Book],
                                 engine_names: tuple[str, ...] | None = None) -> None:
        day = dt.datetime.now(dt.UTC).date().isoformat()
        for engine in (ENGINES if engine_names is None else engine_names):
            row = self.conn.execute(
                "SELECT day_key FROM bot_competition_accounts WHERE engine=?", (engine,),
            ).fetchone()
            if row and row[0] != day:
                equity, _, _ = self._equity(engine, books)
                self.conn.execute(
                    "UPDATE bot_competition_accounts SET day_key=?,day_start_equity=?,updated_at=? "
                    "WHERE engine=?", (day, equity, now_iso(), engine),
                )
        self.conn.commit()

    def _candidates(self, engine: str, market: MarketState, book: Book,
                    strategy_set: list[Strategy], ctx: Context,
                    active_model: dict | None, approved_master: set[str],
                    candle_effects: Counter | None = None, *,
                    use_learning: bool = True,
                    relax_strategy_filters: bool = False) -> list[tuple]:
        proposals = []
        for strategy in strategy_set:
            features = market.meta.get("_paper_intelligence") or {}
            if strategy.name == "cross_market_candles":
                features.pop("candlestick_decision_veto", None)
            try:
                signals = strategy.generate_signals(market, ctx)
            except Exception:
                log.exception("competition strategy failed engine=%s strategy=%s", engine, strategy.name)
                continue
            if strategy.name == "cross_market_candles" and candle_effects is not None:
                veto = features.pop("candlestick_decision_veto", None)
                if veto:
                    candle_effects["candlestick_vetoes"] += 1
                elif signals:
                    candle_effects["candlestick_supported_signals"] += len(signals)
            for sig in signals or []:
                if use_learning:
                    probability = predict_yes(
                        active_model,
                        {**(market.meta.get("_paper_intelligence") or {}),
                         "strategy_probability": float(sig.fair_value)},
                    )
                    raw_fair = float(sig.fair_value)
                    fair, learning_status = self._calibrate_probability(
                        engine, sig.strategy,
                        str(market.meta.get("event_ticker") or market.ticker),
                        raw_fair,
                    )
                else:
                    probability = None
                    fair = float(sig.fair_value)
                    raw_fair = fair
                    learning_status = None
                # Original's validated combined model was only used as a
                # separate veto. Let it inform mid-priced executable quotes when
                # market candles are fresh; it may move fair
                # value either way, and the existing entry gates remain intact.
                if engine == ORIGINAL_PROTECTED_BENCHMARK:
                    pre_model_fair = fair
                    features = market.meta.get("_paper_intelligence") or {}
                    market_reference = market.mid
                    if market_reference is None:
                        market_reference = (market.yes_bid if market.yes_bid is not None
                                            else market.yes_ask)
                    fair = _original_fresh_candle_model_blend(
                        fair, probability, features, market_reference,
                    )
                    if probability is not None and abs(fair - pre_model_fair) > 1e-12:
                        log.info(
                            "ORIGINAL VALIDATED MODEL UPDATE ticker=%s yes_mid=%s candle_age_seconds=%s "
                            "strategy_yes_probability=%.6f model_yes_probability=%.6f updated_yes_probability=%.6f",
                            market.ticker, market.mid, features.get("candle_age_seconds"),
                            pre_model_fair, float(probability), fair,
                        )
                # Adaptive Intelligence retains its separately calibrated model vote.
                if engine == "adaptive_intelligence" and probability is not None:
                    fair = 0.5 * fair + 0.5 * float(probability)
                    raw_fair = 0.5 * raw_fair + 0.5 * float(probability)
                original_strategy_validated = (
                    engine == ORIGINAL_PROTECTED_BENCHMARK
                    and _original_strategy_has_profitable_holdout(learning_status)
                )
                # Strategy signals express a YES probability regardless of the
                # requested side. Review both executable contracts so that a
                # directional strategy cannot hide a better NO/YES alternative.
                # The portfolio loop records both reviews and can fund at most
                # one side per engine and ticker.
                river_sides = None
                if (engine == "technical_quant" and relax_strategy_filters
                        and strategy.name == "experiment_technical_quant_river_memory"):
                    river_sides = set(features.get("technical_quant_river_eligible_sides") or [])
                single_sided = (getattr(strategy, "single_sided_shadow_signal", False)
                                or str(sig.strategy) == ADAPTIVE_SPORTS_COMBO_EXPERIMENT)
                available_sides = tuple(
                    side for side, levels in (("yes", book.asks), ("no", book.bids))
                    if levels
                )
                candidate_sides = (
                    (str(sig.side),)
                    if single_sided and str(sig.side) in available_sides
                    else (() if single_sided else available_sides)
                )
                for side in candidate_sides:
                    if river_sides is not None and side not in river_sides:
                        continue
                    proposals.append((
                        type(sig)(
                            ticker=sig.ticker, side=side, contracts=sig.contracts,
                            fair_value=fair, limit_price=sig.limit_price,
                            reason=sig.reason, strategy=sig.strategy,
                        ),
                        fair, probability, original_strategy_validated,
                    ))
                    if use_learning and learning_status is not None:
                        # Compare the frozen and updated estimates on this same
                        # unseen quote using the exact entry-review gate (fees,
                        # spread, depth, slippage and uncertainty included).
                        # This is a counterfactual gate crossing, not a claim
                        # that the full portfolio/risk selector changed action.
                        model_for_review = (
                            probability if ((engine not in ("champion_copy_a", "original_champion") or (_entry_price(book, side) or 0) >= 0.85 or max(fair, 1.0-fair, raw_fair, 1.0-raw_fair) >= 0.95) and (engine in EXPERIMENTAL_FUNDED_ENGINES
                                            or engine == ORIGINAL_PROTECTED_BENCHMARK))
                            else None
                        )
                        min_edge = 0.005 if engine == ORIGINAL_PROTECTED_BENCHMARK else 0.01
                        model_gate_required = (
                            engine in EXPERIMENTAL_FUNDED_ENGINES
                            or (engine == ORIGINAL_PROTECTED_BENCHMARK
                                and not original_strategy_validated)
                        )
                        review_flags = {
                            "require_validated_model_for_expensive_contract": model_gate_required,
                            "require_validated_model_for_high_confidence": model_gate_required,
                        }
                        frozen_review = review_candidate(
                            side=side, strategy_yes_probability=raw_fair,
                            model_yes_probability=model_for_review, book=book,
                            requested_contracts=1.0, minimum_net_edge=min_edge,
                            **review_flags,
                        )
                        updated_review = review_candidate(
                            side=side, strategy_yes_probability=fair,
                            model_yes_probability=model_for_review, book=book,
                            requested_contracts=1.0, minimum_net_edge=min_edge,
                            **review_flags,
                        )
                        effect = self._learning_decision_effects.setdefault(
                            engine, {}).setdefault(str(sig.strategy),
                            {"reviewed_unseen_sides": 0, "probability_updates": 0,
                             "fee_aware_entry_review_crossings": 0},
                        )
                        effect["reviewed_unseen_sides"] += 1
                        if abs(fair - raw_fair) > 1e-12:
                            effect["probability_updates"] += 1
                        if bool(frozen_review["allowed"]) != bool(updated_review["allowed"]):
                            effect["fee_aware_entry_review_crossings"] += 1
        # Underlying bars exist before the contract opens. Use the already
        # validated probability model, not an invented momentum-to-probability
        # mapping. Both executable sides still pass the normal portfolio gates.
        if (engine == ORIGINAL_PROTECTED_BENCHMARK and use_learning
                and self._loss_streak(engine, "early_underlying_momentum") < STRATEGY_LOSS_STREAK_PAUSE):
            features = market.meta.get("_paper_intelligence") or {}
            remaining = market.hours_to_close()
            if (market.meta.get("_paper_market_type") == "15_minute"
                    and remaining is not None and 0 < remaining <= 0.25
                    and features.get("entry_allowed") is True
                    and features.get("underlying_asset")
                    and features.get("spot_threshold_distance_pct") is not None):
                moves = [features.get(f"spot_momentum_{minutes}m") for minutes in (1, 2, 4)]
                probability = predict_yes(active_model, features)
                if (probability is not None and moves[0] is not None and moves[1] is not None
                        and moves[0] * moves[1] > 0):
                    for side in ("yes", "no"):
                        review = review_candidate(
                            side=side, strategy_yes_probability=probability,
                            model_yes_probability=probability, book=book,
                            requested_contracts=1, minimum_net_edge=0.005,
                            require_validated_model_for_expensive_contract=True,
                            require_validated_model_for_high_confidence=True,
                        )
                        if review["allowed"]:
                            proposals.append((Signal(
                                market.ticker, side, 1, probability,
                                reason=f"validated model with fresh underlying 1/2/4m momentum {moves}",
                                strategy="early_underlying_momentum",
                            ), probability, probability, False))
        # Keep Adaptive's direct model candidate in independent research only.
        # Its former funded path was sports-specific; financial replacements
        # must accumulate shadow evidence before they can receive capital.
        if engine == "adaptive_intelligence" and relax_strategy_filters:
            features = market.meta.get("_paper_intelligence") or {}
            model_probability = predict_yes(active_model, features)
            if (model_probability is not None and (relax_strategy_filters
                    or features.get("entry_allowed") is True)
                    and market.mid is not None):
                model_probability = min(0.99, max(0.01, float(model_probability)))
                # This is an explicit model strategy, not a copied signal from
                # another competitor. It is independently reviewed on both
                # contracts using current executable depth and fee estimates.
                from kalshi_bot.strategies.base import Signal
                for side in ("yes", "no"):
                    proposals.append((
                        Signal(market.ticker, side, 5, model_probability,
                               reason="validated adaptive model edge; both contracts reviewed",
                               strategy="adaptive_model_edge"),
                        model_probability, model_probability, False,
                    ))
        return proposals

    def _experiment_probability(self, engine: str, strategy: str, event: str,
                                probability: float, *,
                                history_cache: dict | None = None) -> tuple[float, dict]:
        """Learn a small independent calibration from this variant's resolved samples."""
        key = (engine, strategy)
        rows = history_cache.get(key) if history_cache is not None else None
        if rows is None:
            rows = self.conn.execute(
                "WITH deduplicated AS (SELECT COALESCE(NULLIF(event_ticker,''),ticker) event_key,"
                "created_at,raw_fair_value_yes,market_result,ROW_NUMBER() OVER (PARTITION BY "
                "COALESCE(NULLIF(event_ticker,''),ticker) ORDER BY created_at,id) AS event_rank "
                "FROM bot_competition_experiments WHERE engine=? AND strategy=? AND status='settled' "
                "AND market_result IN ('yes','no') AND raw_fair_value_yes IS NOT NULL) "
                "SELECT event_key,created_at,raw_fair_value_yes,market_result FROM deduplicated "
                "WHERE event_rank=1 ORDER BY created_at DESC,event_key DESC LIMIT ?",
                (engine, strategy, EXPERIMENT_CALIBRATION_LOOKBACK),
            ).fetchall()
            if history_cache is not None:
                history_cache[key] = rows
        history = sorted(rows, key=lambda row: (row[1], row[0]))
        split = int(math.floor(len(history) * 0.70))
        train, holdout = history[:split], history[split:]
        result = {"samples": len(history), "validation_samples": len(holdout),
                  "active": False, "candidate_status": "insufficient_chronological_samples",
                  "frozen_holdout_brier": None, "updated_holdout_brier": None,
                  "holdout_brier_gain": None, "correction": 0.0}
        if len(train) < 28 or len(holdout) < 12:
            return probability, result
        correction = max(-0.10, min(0.10, sum(
            (1.0 if row[3] == "yes" else 0.0) - float(row[2]) for row in train
        ) / len(train)))
        raw_brier = corrected_brier = 0.0
        for row in holdout:
            truth = 1.0 if row[3] == "yes" else 0.0
            raw = float(row[2])
            corrected = max(0.01, min(0.99, raw + correction))
            raw_brier += (raw - truth) ** 2
            corrected_brier += (corrected - truth) ** 2
        gain = (raw_brier - corrected_brier) / len(holdout)
        result["frozen_holdout_brier"] = round(raw_brier / len(holdout), 6)
        result["updated_holdout_brier"] = round(corrected_brier / len(holdout), 6)
        result["holdout_brier_gain"] = round(gain, 6)
        if gain <= 0.005 or (event and any(str(row[0]) == event for row in history)):
            result["candidate_status"] = (
                "rejected_holdout_brier_not_improved" if gain <= 0.005
                else "validated_but_blocked_same_event"
            )
            return probability, result
        result.update(active=True, candidate_status="validated_for_unseen_events",
                      correction=round(correction, 6))
        return max(0.01, min(0.99, probability + correction)), result

    def _experiment_close_fill(self, quote: float, fee_basis: float = 1.0) -> tuple[float, float, float]:
        fill = max(0.0, float(quote) - EXPERIMENT_EXIT_SLIPPAGE)
        slippage = max(0.0, float(quote) - fill)
        fee = taker_fee(fill, fee_basis)
        return fill, fee, slippage

    def _update_experiments(self, states: list[MarketState], books: dict[str, Book],
                            engine_names: tuple[str, ...] | None = None) -> int:
        """Mark independent shadow exit variants on the same executable quote path."""
        by_ticker = {market.ticker: market for market in states}
        sql = (
            "SELECT id,engine,ticker,side,entry_fill_price,entry_fee,best_net,market_result,"
            "entry_context_json,exit_variants_json,exit_observation_count,exit_hold_reasons_json "
            "FROM bot_competition_experiments WHERE status='pending' AND entry_fill_price IS NOT NULL"
        )
        params: tuple = ()
        if engine_names is not None:
            if not engine_names:
                return 0
            sql += " AND engine IN (" + ",".join("?" for _ in engine_names) + ")"
            params = engine_names
        # The historical payloads are large. Use a covering index to identify
        # distinct pending tickers first; only load observation JSON for
        # markets with a live observation or an official outcome. The exact
        # same raw official payload still determines settlement.
        filters = sql[sql.index(" WHERE "):]
        groups = self.conn.execute(
            "SELECT ticker,COUNT(*),MAX(lower(COALESCE(market_result,'')) "
            "IN ('yes','no','void','scalar')) FROM bot_competition_experiments "
            "INDEXED BY idx_competition_experiments_pending_ticker"
            + filters + " GROUP BY ticker", params,
        ).fetchall()
        examined = sum(int(row[1]) for row in groups)
        official_cache: dict[str, dict] = {}

        def official_payload(ticker: str) -> dict:
            if ticker not in official_cache:
                settled = self.conn.execute(
                    "SELECT raw FROM markets WHERE ticker=?", (ticker,),
                ).fetchone()
                try:
                    from kalshi_bot.data.store import decode_market_payload
                    payload = decode_market_payload(settled[0]) or {} if settled else {}
                    official_cache[ticker] = (
                        payload if str(payload.get("result") or "").lower()
                        in ("yes", "no", "void", "scalar") else {}
                    )
                except (TypeError, ValueError, json.JSONDecodeError):
                    official_cache[ticker] = {}
            return official_cache[ticker]

        def pending_pages():
            for ticker, _count, has_stored_result in groups:
                if (str(ticker) not in by_ticker and not has_stored_result
                        and not official_payload(str(ticker))):
                    continue
                last_id = 0
                while True:
                    page = self.conn.execute(
                        sql + " AND ticker=? AND id>? ORDER BY id LIMIT 256",
                        (*params, ticker, last_id),
                    ).fetchall()
                    if not page:
                        break
                    last_id = page[-1][0]
                    yield from page

        for row in pending_pages():
            (experiment_id, engine, ticker, side, entry, entry_fee, best, old_result,
             entry_context_json, exit_variants_json, observation_count, hold_reasons_json) = row
            market = by_ticker.get(str(ticker))
            result = str((market.meta.get("result") if market else old_result) or "").lower()
            resolved_meta = market.meta if market else {}
            if result not in ("yes", "no", "void", "scalar"):
                resolved_meta = official_payload(str(ticker))
                result = str(resolved_meta.get("result") or "").lower()
            scalar_value = _official_scalar_value(resolved_meta) if result == "scalar" else None
            scalar_terminal = (result == "scalar" and scalar_value is not None
                               and str(resolved_meta.get("status") or "").lower()
                               in {"settled", "finalized", "determined", "resolved", "closed"})
            if result in ("yes", "no", "void") or scalar_terminal:
                if result == "void":
                    payout = 0.5
                elif result == "scalar":
                    payout = scalar_value if side == "yes" else 1.0 - scalar_value
                else:
                    payout = 1.0 if result == side else 0.0
                hold_net = payout - float(entry) - float(entry_fee)
                self.conn.execute(
                    "UPDATE bot_competition_experiments SET market_result=?,hold_net=?,"
                    "hold_exit_price=?,status='settled',resolved_at=? WHERE id=?",
                    (result, hold_net, payout, now_iso(), experiment_id),
                )
                continue
            if result == "scalar":
                reasons = json.loads(hold_reasons_json or "{}")
                reasons["official_scalar_value_unverified"] = int(
                    reasons.get("official_scalar_value_unverified", 0)
                ) + 1
                self.conn.execute(
                    "UPDATE bot_competition_experiments SET exit_observation_count=?,"
                    "exit_hold_reasons_json=? WHERE id=?",
                    (int(observation_count or 0) + 1,
                     json.dumps(reasons, sort_keys=True), experiment_id),
                )
                continue
            book = books.get(str(ticker))
            # A scan of a different ticker is not an observation of this
            # experiment. Don't repeatedly rewrite historical shadow rows
            # just to increment a missing-quote counter. Official outcomes
            # above are still checked even when no quote is available.
            if market is None:
                continue
            if book is None:
                reasons = json.loads(hold_reasons_json or "{}")
                reasons["missing_market_quote"] = int(reasons.get("missing_market_quote", 0)) + 1
                self.conn.execute(
                    "UPDATE bot_competition_experiments SET exit_observation_count=?,"
                    "exit_hold_reasons_json=? WHERE id=?",
                    (int(observation_count or 0) + 1, json.dumps(reasons, sort_keys=True), experiment_id),
                )
                continue
            quote = _exit_price(book, str(side))
            if quote is None:
                reasons = json.loads(hold_reasons_json or "{}")
                reasons["no_executable_exit_quote"] = int(reasons.get("no_executable_exit_quote", 0)) + 1
                self.conn.execute(
                    "UPDATE bot_competition_experiments SET exit_observation_count=?,"
                    "exit_hold_reasons_json=? WHERE id=?",
                    (int(observation_count or 0) + 1, json.dumps(reasons, sort_keys=True), experiment_id),
                )
                continue
            fill, exit_fee, exit_slip = self._experiment_close_fill(quote)
            net = fill - float(entry) - float(entry_fee) - exit_fee
            peak = max(float(best) if best is not None else float("-inf"), net)
            features = market.meta.get("_paper_intelligence") or {}
            current_fair = features.get("active_model_yes_probability")
            if current_fair is None:
                current_fair = json.loads(entry_context_json or "{}").get("entry_fair_yes", 0.5)
            context_now = _shadow_exit_context(
                market, book, str(side), float(current_fair), float(entry),
            )
            entry_context = json.loads(entry_context_json or "{}")
            variants = json.loads(exit_variants_json or "{}")
            hold_reasons = json.loads(hold_reasons_json or "{}")
            updates = {"best_net": peak, "exit_observation_count": int(observation_count or 0) + 1}
            triggered = []

            def record_variant(name: str, reason: str) -> None:
                if name in variants:
                    return
                variants[name] = {
                    "net": round(net, 6), "quote": round(float(quote), 6),
                    "fill": round(fill, 6), "fee": round(exit_fee, 6),
                    "slippage": round(exit_slip, 6), "reason": reason,
                    "observed_at": market.ts.isoformat(), "context": context_now,
                }
                triggered.append(name)

            for name, net_value, trigger in (
                ("quick", net, net >= EXPERIMENT_QUICK_NET),
                ("loss", net, net <= EXPERIMENT_EARLY_LOSS_STOP),
                ("trailing", net, peak >= EXPERIMENT_TRAIL_ACTIVATION
                 and peak - net >= EXPERIMENT_TRAIL_GIVEBACK and net >= 0.01),
            ):
                if trigger and _experiment_exit_missing(self.conn, experiment_id, name):
                    updates[f"{name}_exit_net"] = net_value
                    updates[f"{name}_exit_quote"] = float(quote)
                    updates[f"{name}_exit_fill"] = fill
                    updates[f"{name}_exit_fee"] = exit_fee
                    updates[f"{name}_exit_slippage"] = exit_slip
                    reason = ("quick_net_profit_threshold" if name == "quick" else
                              "fixed_10c_legacy_shadow_loss_threshold" if name == "loss" else
                              "fixed_20c_activation_then_5c_giveback_legacy_shadow")
                    record_variant({"quick": "quick_exit", "loss": "legacy_early_loss",
                                    "trailing": "legacy_trailing_exit"}[name], reason)

            for name, stop in EXPERIMENT_FIXED_STOPS.items():
                if net <= -float(stop):
                    record_variant(name, f"fixed_net_loss_threshold_{int(stop * 100)}c")
            dynamic_stop, dynamic_reason = _dynamic_stop_loss(context_now, float(entry))
            if net <= -dynamic_stop:
                record_variant("dynamic_stop", f"{dynamic_reason};loss_budget={dynamic_stop:.4f}")
            invalidation = _signal_invalidation(context_now, entry_context, net)
            if invalidation:
                record_variant("signal_invalidation", invalidation)
            adaptive_giveback, trail_reason = _adaptive_trail_giveback(context_now)
            if (peak >= EXPERIMENT_TRAIL_ACTIVATION and peak - net >= adaptive_giveback
                    and net >= 0.01):
                record_variant("adaptive_trailing", f"{trail_reason};giveback={adaptive_giveback:.4f}")

            hold_reason = ("exit_variant_triggered:" + ",".join(triggered)
                           if triggered else "quote_valid_signal_not_invalidated")
            hold_reasons[hold_reason] = int(hold_reasons.get(hold_reason, 0)) + 1
            updates["exit_variants_json"] = json.dumps(variants, sort_keys=True, separators=(",", ":"))
            updates["exit_hold_reasons_json"] = json.dumps(hold_reasons, sort_keys=True)
            assignments = ",".join(f"{column}=?" for column in updates)
            self.conn.execute(
                f"UPDATE bot_competition_experiments SET {assignments} WHERE id=?",
                (*updates.values(), experiment_id),
            )
        if examined:
            self.conn.commit()
        return examined

    def _record_experiment(self, engine: str, market: MarketState, book: Book,
                           signal, raw_fair: float, filter_reason: str,
                           observed_at: dt.datetime, *,
                           history_cache: dict | None = None) -> str:
        """Record one unfiltered one-contract paper observation with stressed fills."""
        side = str(signal.side)
        levels = book.asks if side == "yes" else book.bids
        quote = _entry_price(book, side)
        visible = max(0.0, float(levels[0][1])) if levels else 0.0
        bucket = int(observed_at.timestamp()) // 300
        event = str(market.meta.get("event_ticker") or market.ticker)
        learned, _ = self._experiment_probability(
            engine, str(signal.strategy), event, float(raw_fair),
            history_cache=history_cache,
        )
        features = market.meta.get("_paper_intelligence") or {}
        if features.get("entry_allowed") is False:
            status = "blocked"
            fill = None
            fee = slippage = 0.0
            filter_reason = "unreliable market data"
        elif quote is None or visible < 1.0:
            status = "blocked"
            fill = None
            fee = slippage = 0.0
            filter_reason = filter_reason or "no executable top-of-book quote or less than one contract visible"
        else:
            fill = float(quote) + EXPERIMENT_ENTRY_SLIPPAGE
            if fill >= 1.0:
                status = "blocked"
                fill = None
                fee = slippage = 0.0
                filter_reason = filter_reason or "entry slippage leaves no executable price below payout"
            else:
                status = "pending"
                fee = taker_fee(fill, 1.0)
                slippage = EXPERIMENT_ENTRY_SLIPPAGE
        title = str(market.meta.get("title") or market.meta.get("subtitle") or market.ticker)[:160]
        context = _shadow_exit_context(market, book, side, float(raw_fair), float(fill or 0.0))
        context["entry_fair_yes"] = float(raw_fair)
        context["entry_strategy"] = str(signal.strategy)
        context["entry_filter_result"] = str(filter_reason or "eligible")
        if features.get("adaptive_sports_combo_research"):
            context["listed_combo_research"] = features["adaptive_sports_combo_research"]
        if str(signal.strategy) == "experiment_technical_quant_river_memory":
            features = market.meta.get("_paper_intelligence") or {}
            context["river_expected_net_per_contract"] = (features.get(
                "technical_quant_river_expected_net_per_contract", {},
            ).get(side))
            context["river_execution_gate"] = features.get("technical_quant_river_execution_gate")
            context["river_probability_yes"] = features.get("technical_quant_river_probability")
            context["river_eligible_sides"] = features.get("technical_quant_river_eligible_sides", [])
        self.conn.execute(
            "INSERT OR IGNORE INTO bot_competition_experiments"
            "(engine,ticker,contract_name,side,strategy,category,duration_bucket,event_ticker,time_bucket,"
            "raw_fair_value_yes,learned_fair_value_yes,entry_quote,entry_fill_price,entry_fee,entry_slippage,"
            "visible_contracts,filtered_reason,status,created_at,entry_reason,entry_context_json) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (engine, market.ticker, title, side, str(signal.strategy), _requested_category(
                _market_category(market), market.ticker), _duration(market), event, bucket,
             float(raw_fair), learned, quote, fill, fee, slippage, visible, str(filter_reason)[:180],
             status, observed_at.isoformat(), str(signal.reason or "unspecified_strategy_signal")[:240],
             json.dumps(context, sort_keys=True, separators=(",", ":"))),
        )
        return status

    def _scheduled_experiment_report(self, technical_memory: dict | None = None) -> dict:
        """Reuse only the expensive historical report, not trading intelligence."""
        stamp = time.monotonic()
        cached = self._experiment_report_cache
        if cached is None or stamp - cached[0] >= self._experiment_report_interval:
            report = self._experiment_report()
            # Stamp after completion so a slow first calculation doesn't cause
            # an immediate, redundant regeneration in the very next cycle.
            cached = (time.monotonic(), report)
            self._experiment_report_cache = cached
        return {**cached[1], "technical_quant_learning": technical_memory or {},
                "historical_report_age_seconds": round(max(0.0, time.monotonic() - cached[0]), 3)}

    def _experiment_report(self, technical_memory: dict | None = None) -> dict:
        performance = {}
        for row in self.conn.execute(
            "WITH resolved AS (SELECT engine,strategy,category,hold_net,entry_fee,entry_slippage,"
            "entry_fill_price,quick_exit_net,trailing_exit_net,loss_exit_net,quick_exit_fill,"
            "trailing_exit_fill,loss_exit_fill,quick_exit_fee,trailing_exit_fee,loss_exit_fee,"
            "quick_exit_slippage,trailing_exit_slippage,loss_exit_slippage,"
            "ROW_NUMBER() OVER (PARTITION BY engine,strategy,category,"
            "COALESCE(NULLIF(event_ticker,''),ticker) ORDER BY created_at,id) AS event_rank "
            "FROM bot_competition_experiments WHERE status='settled') "
            "SELECT r.engine,r.strategy,r.category,"
            "(SELECT COUNT(*) FROM bot_competition_experiments x WHERE x.engine=r.engine "
            "AND x.strategy=r.strategy AND x.category=r.category),COUNT(*),"
            "SUM(r.hold_net>0),SUM(r.hold_net<0),COALESCE(SUM(r.hold_net),0),"
            "AVG(CASE WHEN r.hold_net>0 THEN r.hold_net END),"
            "AVG(CASE WHEN r.hold_net<0 THEN r.hold_net END),COALESCE(SUM(r.entry_fee),0),"
            "COALESCE(SUM(r.entry_slippage),0),AVG(r.entry_fill_price),AVG(r.quick_exit_net),"
            "AVG(r.trailing_exit_net),AVG(r.loss_exit_net),SUM(r.quick_exit_net IS NOT NULL),"
            "SUM(r.trailing_exit_net IS NOT NULL),SUM(r.loss_exit_net IS NOT NULL),"
            "AVG(r.quick_exit_fill),AVG(r.trailing_exit_fill),AVG(r.loss_exit_fill),"
            "COALESCE(SUM(r.quick_exit_fee),0),COALESCE(SUM(r.trailing_exit_fee),0),"
            "COALESCE(SUM(r.loss_exit_fee),0),COALESCE(SUM(r.quick_exit_slippage),0),"
            "COALESCE(SUM(r.trailing_exit_slippage),0),COALESCE(SUM(r.loss_exit_slippage),0) "
            "FROM resolved r WHERE r.event_rank=1 GROUP BY r.engine,r.strategy,r.category "
            "ORDER BY r.engine,r.strategy,r.category"
        ):
            engine, strategy, category = str(row[0]), str(row[1]), str(row[2])
            performance.setdefault(engine, {}).setdefault(strategy, {})[category] = {
                "raw_signals": int(row[3] or 0), "distinct_settled_events": int(row[4] or 0),
                "wins": int(row[5] or 0), "losses": int(row[6] or 0),
                "hold_net_after_fees_and_entry_slippage": round(float(row[7] or 0), 4),
                "average_win": round(float(row[8]), 4) if row[8] is not None else None,
                "average_loss": round(float(row[9]), 4) if row[9] is not None else None,
                "entry_fees": round(float(row[10] or 0), 4),
                "entry_slippage_cost": round(float(row[11] or 0), 4),
                "average_entry_fill": round(float(row[12]), 4) if row[12] is not None else None,
                "quick_exit_mean_net": round(float(row[13]), 4) if row[13] is not None else None,
                "trailing_exit_mean_net": round(float(row[14]), 4) if row[14] is not None else None,
                "early_loss_exit_mean_net": round(float(row[15]), 4) if row[15] is not None else None,
                "quick_exit_samples": int(row[16] or 0),
                "trailing_exit_samples": int(row[17] or 0),
                "early_loss_exit_samples": int(row[18] or 0),
                "average_quick_exit_fill": round(float(row[19]), 4) if row[19] is not None else None,
                "average_trailing_exit_fill": round(float(row[20]), 4) if row[20] is not None else None,
                "average_early_loss_exit_fill": round(float(row[21]), 4) if row[21] is not None else None,
                "quick_exit_fees": round(float(row[22] or 0), 4),
                "trailing_exit_fees": round(float(row[23] or 0), 4),
                "early_loss_exit_fees": round(float(row[24] or 0), 4),
                "quick_exit_slippage_cost": round(float(row[25] or 0), 4),
                "trailing_exit_slippage_cost": round(float(row[26] or 0), 4),
                "early_loss_exit_slippage_cost": round(float(row[27] or 0), 4),
            }
        filter_rejections = {}
        for row in self.conn.execute(
            "SELECT engine,strategy,filtered_reason,COUNT(*) FROM bot_competition_experiments "
            "WHERE filtered_reason<>'' AND filtered_reason<>'eligible' "
            "GROUP BY engine,strategy,filtered_reason "
            "ORDER BY engine,strategy,COUNT(*) DESC"
        ):
            engine, strategy = str(row[0]), str(row[1])
            filter_rejections.setdefault(engine, {}).setdefault(strategy, {})[str(row[2])] = int(row[3])
        rejected_outcomes = {}
        for row in self.conn.execute(
            "WITH rejected AS (SELECT engine,strategy,hold_net,"
            "ROW_NUMBER() OVER (PARTITION BY engine,strategy,"
            "COALESCE(NULLIF(event_ticker,''),ticker),side ORDER BY created_at,id) AS event_rank "
            "FROM bot_competition_experiments WHERE status='settled' AND filtered_reason<>'' "
            "AND filtered_reason<>'eligible') SELECT engine,strategy,COUNT(*),SUM(hold_net>0),"
            "COALESCE(SUM(hold_net),0) FROM rejected WHERE event_rank=1 GROUP BY engine,strategy"
        ):
            rejected_outcomes.setdefault(str(row[0]), {})[str(row[1])] = {
                "resolved_rejected_signals": int(row[2] or 0),
                "positive_net_after_costs": int(row[3] or 0),
                "counterfactual_net_after_costs": round(float(row[4] or 0), 4),
            }
        learning = {}
        for row in self.conn.execute(
            "SELECT DISTINCT engine,strategy FROM bot_competition_experiments"
        ):
            engine, strategy = str(row[0]), str(row[1])
            _, status = self._experiment_probability(engine, strategy, "", 0.5)
            learning.setdefault(engine, {})[strategy] = status
        # Pair every exit variant with settlement on the same independent event
        # sample. Rank only events where that variant actually triggered, so an
        # earlier duplicate observation cannot hide a later valid comparison.
        paired_exits = {}
        variant_sql = [
            ("quick_exit", "quick_exit_net"), ("trailing_exit", "trailing_exit_net"),
            ("early_loss_exit", "loss_exit_net"),
        ] + [(name, f"json_extract(exit_variants_json, '$.{name}.net')")
             for name in (*EXPERIMENT_FIXED_STOPS.keys(), "dynamic_stop",
                          "signal_invalidation", "adaptive_trailing")]
        selects = [
            "SELECT engine,strategy,category,COALESCE(NULLIF(event_ticker,''),ticker) event_key,"
            f"ticker,side,'{name}' method,{value_sql} exit_net,hold_net,created_at,id "
            "FROM bot_competition_experiments WHERE status='settled'"
            for name, value_sql in variant_sql
        ]
        for row in self.conn.execute(
            "WITH choices AS (" + " UNION ALL ".join(selects) + "), ranked AS ("
            "SELECT *,ROW_NUMBER() OVER (PARTITION BY engine,strategy,category,method,event_key,ticker,side "
            "ORDER BY created_at,id) AS event_rank FROM choices WHERE exit_net IS NOT NULL) "
            "SELECT engine,strategy,category,method,COUNT(*),AVG(exit_net),AVG(hold_net),"
            "AVG(exit_net-hold_net),SUM(exit_net),SUM(hold_net) FROM ranked WHERE event_rank=1 "
            "GROUP BY engine,strategy,category,method ORDER BY engine,strategy,category,method"
        ):
            engine, strategy, category, method = map(str, row[:4])
            paired_exits.setdefault(engine, {}).setdefault(strategy, {}).setdefault(category, {})[method] = {
                "same_opportunity_samples": int(row[4] or 0),
                "exit_mean_net": round(float(row[5]), 4) if row[5] is not None else None,
                "hold_mean_net_on_same_opportunities": round(float(row[6]), 4) if row[6] is not None else None,
                "exit_minus_hold_mean_net": round(float(row[7]), 4) if row[7] is not None else None,
                "exit_total_net": round(float(row[8] or 0), 4),
                "hold_total_net_on_same_opportunities": round(float(row[9] or 0), 4),
            }
        # Measure earlier entry against the next recorded executable shadow
        # observation for the same event, side, strategy, and bot. The event
        # outcome is held fixed, while entry quote, fees, and one-cent slippage
        # are charged separately at each timestamp.
        entry_timing = {}
        timing_rows = self.conn.execute(
            "WITH ordered AS (SELECT engine,strategy,category,ticker,"
            "COALESCE(NULLIF(event_ticker,''),ticker) event_key,side,created_at,entry_fill_price,"
            "entry_fee,entry_slippage,market_result,raw_fair_value_yes,"
            "ROW_NUMBER() OVER (PARTITION BY engine,strategy,category,ticker,side "
            "ORDER BY created_at,id) seq "
            "FROM bot_competition_experiments WHERE status='settled' AND market_result IN ('yes','no') "
            "AND entry_fill_price IS NOT NULL), pairs AS (SELECT a.engine,a.strategy,a.category,"
            "a.event_key,a.ticker,a.side,a.entry_fill_price early_fill,a.entry_fee early_fee,"
            "a.entry_slippage early_slip,a.raw_fair_value_yes early_fair,a.market_result,"
            "b.entry_fill_price later_fill,b.entry_fee later_fee,b.entry_slippage later_slip,"
            "b.raw_fair_value_yes later_fair FROM ordered a JOIN ordered b ON a.engine=b.engine "
            "AND a.strategy=b.strategy AND a.category=b.category AND a.event_key=b.event_key "
            "AND a.ticker=b.ticker AND a.side=b.side AND a.seq=1 AND b.seq=2) "
            "SELECT engine,strategy,category,COUNT(*),AVG(early_fill),AVG(later_fill),"
            "AVG((CASE WHEN market_result='yes' THEN 1.0 ELSE 0.0 END-early_fair)*"
            "(CASE WHEN market_result='yes' THEN 1.0 ELSE 0.0 END-early_fair)),"
            "AVG((CASE WHEN market_result='yes' THEN 1.0 ELSE 0.0 END-later_fair)*"
            "(CASE WHEN market_result='yes' THEN 1.0 ELSE 0.0 END-later_fair)),"
            "AVG((CASE WHEN market_result=side THEN 1.0 ELSE 0.0 END)-early_fill-early_fee),"
            "AVG((CASE WHEN market_result=side THEN 1.0 ELSE 0.0 END)-later_fill-later_fee) "
            "FROM pairs GROUP BY engine,strategy,category ORDER BY engine,strategy,category"
        )
        for row in timing_rows:
            engine, strategy, category = map(str, row[:3])
            entry_timing.setdefault(engine, {}).setdefault(strategy, {})[category] = {
                "same_event_side_samples": int(row[3] or 0),
                "first_observation_average_entry_fill": round(float(row[4]), 4),
                "one_observation_later_average_entry_fill": round(float(row[5]), 4),
                "first_observation_yes_probability_brier": round(float(row[6]), 4),
                "one_observation_later_yes_probability_brier": round(float(row[7]), 4),
                "first_observation_settlement_mean_net": round(float(row[8]), 4),
                "one_observation_later_settlement_mean_net": round(float(row[9]), 4),
                "comparison": "chronological first versus second executable shadow observation; outcome matched",
            }
        return {"performance_by_strategy_and_category": performance,
                "filter_rejections_by_strategy": filter_rejections,
                "resolved_rejected_opportunities": rejected_outcomes,
                "independent_learning": learning,
                "adaptive_matched_exit_comparison": paired_exits.get("adaptive_intelligence", {}),
                "paired_exit_comparison_by_engine": paired_exits,
                "entry_timing_comparison_by_engine": entry_timing,
                "original_checkpoint_tail_replay": self._original_tail_seller_shadow_replay(),
                "technical_quant_learning": technical_memory or {},
                "adaptive_exit_activation": "disabled; comparison is shadow-only"}

    def _copy_b_loss_audit(self) -> dict:
        """Read-only Copy B audit; predeclared variants, event-disjoint holdout."""
        engine = "champion_copy_b"
        losses = self.conn.execute(
            "SELECT strategy,category,close_reason,COUNT(*),SUM(realized_net),"
            "AVG(entry_price) FROM bot_competition_trades "
            "WHERE engine=? AND status='closed' AND realized_net<0 "
            "GROUP BY strategy,category,close_reason", (engine,),
        ).fetchall()
        rows = self.conn.execute(
            "WITH ranked AS (SELECT *,ROW_NUMBER() OVER (PARTITION BY "
            "COALESCE(NULLIF(event_ticker,''),ticker) ORDER BY created_at,id) rn "
            "FROM bot_competition_experiments WHERE engine=? AND status='settled' "
            "AND filtered_reason='eligible' AND hold_net IS NOT NULL) "
            "SELECT hold_net,exit_variants_json,raw_fair_value_yes,side,entry_fill_price,"
            "entry_fee,created_at,resolved_at FROM ranked WHERE rn=1 "
            "ORDER BY created_at,id", (engine,),
        ).fetchall()
        split = len(rows) * 2 // 3
        holdout = rows[split:]
        # Exclude unresolved-at-cutoff training events to prevent lookahead.
        training = [r for r in rows[:split] if holdout and r[7] and r[7] < holdout[0][6]]
        variants = {}
        for name in ("fixed_10c", "fixed_20c", "dynamic_stop",
                     "signal_invalidation", "adaptive_trailing", "minimum_edge_3c"):
            def measure(group):
                baseline = candidate = 0.0
                changed = 0
                for hold, raw, fair, side, fill, fee, _, _ in group:
                    net = float(hold)
                    if name == "minimum_edge_3c":
                        probability = float(fair) if side == "yes" else 1.0 - float(fair)
                        if probability - float(fill) - float(fee) < 0.03:
                            net = 0.0
                            changed += 1
                    else:
                        variant = json.loads(raw or "{}").get(name)
                        if variant and variant.get("net") is not None:
                            net = float(variant["net"])
                            changed += 1
                    baseline += float(hold)
                    candidate += net
                return {"events": len(group), "changed": changed,
                        "baseline_net": round(baseline, 6),
                        "candidate_net": round(candidate, 6),
                        "improvement": round(candidate - baseline, 6)}
            train, test = measure(training), measure(holdout)
            variants[name] = {"training": train, "holdout": test,
                "passes_research_gate": all(
                    x["events"] >= 20 and x["changed"] >= 5
                    and x["candidate_net"] > 0 and x["improvement"] > 0
                    for x in (train, test))}
        return {"paper_only": True, "activation": "shadow_only",
                "baseline": "hold_to_settlement; not actual trade replay",
                "loss_groups": [{"strategy": r[0], "category": r[1],
                    "reason": r[2], "count": r[3], "net": round(r[4], 4),
                    "mean_entry": round(r[5], 4)} for r in losses],
                "variants": variants}

    def _copy_a_reward_audit(self, engine: str = "champion_copy_a", *, consensus: bool = False,
                             require_drawdown_improvement: bool = False) -> dict:
        """Read-only Copy A audit; predeclared variants, event-disjoint holdout."""
        losses = self.conn.execute(
            "SELECT strategy,category,close_reason,COUNT(*),SUM(realized_net),"
            "AVG(entry_price) FROM bot_competition_trades "
            "WHERE engine=? AND status='closed' AND realized_net<0 "
            "GROUP BY strategy,category,close_reason", (engine,),
        ).fetchall()
        rows = self.conn.execute(
            "WITH ranked AS (SELECT *,ROW_NUMBER() OVER (PARTITION BY "
            "COALESCE(NULLIF(event_ticker,''),ticker) ORDER BY created_at,id) rn "
            "FROM bot_competition_experiments WHERE engine=? AND status='settled' "
            "AND " + ("strategy='experiment_master_consensus'" if consensus else "filtered_reason='eligible'") + " AND hold_net IS NOT NULL) "
            "SELECT hold_net,exit_variants_json,raw_fair_value_yes,side,entry_fill_price,"
            "entry_fee,created_at,resolved_at FROM ranked WHERE rn=1 "
            "ORDER BY created_at,id", (engine,),
        ).fetchall()
        split = len(rows) * 2 // 3
        holdout = rows[split:]
        # Exclude unresolved-at-cutoff training events to prevent lookahead.
        training = [r for r in rows[:split] if holdout and r[7] and r[7] < holdout[0][6]]
        variants = {}
        for name in ("fixed_10c", "fixed_20c", "dynamic_stop",
                     "signal_invalidation", "adaptive_trailing", "minimum_edge_3c",
                     "minimum_reward_risk_025", "minimum_reward_risk_050"):
            def measure(group):
                baseline_values: list[float] = []
                candidate_values: list[float] = []
                changed = 0
                for hold, raw, fair, side, fill, fee, _, _ in group:
                    net = float(hold)
                    if name == "minimum_edge_3c":
                        probability = float(fair) if side == "yes" else 1.0 - float(fair)
                        if probability - float(fill) - float(fee) < 0.03:
                            net = 0.0
                            changed += 1
                    elif name.startswith("minimum_reward_risk_"):
                        threshold = 0.25 if name.endswith("025") else 0.50
                        cost = float(fill) + float(fee)
                        # Maximum settlement profit / maximum loss, after entry costs.
                        if (1.0 - cost) / max(cost, 1e-9) < threshold:
                            net = 0.0
                            changed += 1
                    else:
                        variant = json.loads(raw or "{}").get(name)
                        if variant and variant.get("net") is not None:
                            net = float(variant["net"])
                            changed += 1
                    baseline_values.append(float(hold))
                    candidate_values.append(net)
                def max_drawdown(values):
                    equity = peak = drawdown = 0.0
                    for value in values:
                        equity += value
                        peak = max(peak, equity)
                        drawdown = max(drawdown, peak - equity)
                    return drawdown
                baseline, candidate = sum(baseline_values), sum(candidate_values)
                return {"events": len(group), "changed": changed,
                        "baseline_net": round(baseline, 6),
                        "candidate_net": round(candidate, 6),
                        "improvement": round(candidate - baseline, 6),
                        **({"baseline_max_drawdown": round(max_drawdown(baseline_values), 6),
                            "candidate_max_drawdown": round(max_drawdown(candidate_values), 6)}
                           if require_drawdown_improvement else {})}
            train, test = measure(training), measure(holdout)
            drawdown_ok = (not require_drawdown_improvement or
                           (train.get("candidate_max_drawdown", float("inf"))
                            < train.get("baseline_max_drawdown", 0.0)
                            and test.get("candidate_max_drawdown", float("inf"))
                            < test.get("baseline_max_drawdown", 0.0)))
            variants[name] = {"training": train, "holdout": test,
                "passes_research_gate": all(
                    x["events"] >= 20 and x["changed"] >= 5
                    and x["candidate_net"] > 0 and x["improvement"] > 0
                    for x in (train, test)) and drawdown_ok}
        return {"paper_only": True, "activation": "shadow_only",
                "baseline": "hold_to_settlement; not actual trade replay",
                "loss_groups": [{"strategy": r[0], "category": r[1],
                    "reason": r[2], "count": r[3], "net": round(r[4], 4),
                    "mean_entry": round(r[5], 4)} for r in losses],
                "variants": variants}

    def _adaptive_backfill_learning_labels(self) -> int:
        """Attach cached official outcomes to closed trades, never re-settle cash."""
        cursor = self.conn.execute(
            "UPDATE bot_competition_trades SET market_result=("
            "SELECT CASE WHEN lower(o.result) IN ('yes','no','void','scalar') "
            "THEN lower(o.result) ELSE lower(m.result) END "
            "FROM markets m LEFT JOIN bot_adaptive_official_outcomes o ON o.ticker=m.ticker "
            "WHERE m.ticker=bot_competition_trades.ticker"
            ") WHERE engine='adaptive_intelligence' AND status='closed' "
            "AND COALESCE(market_result,'')='' AND EXISTS("
            "SELECT 1 FROM markets m LEFT JOIN bot_adaptive_official_outcomes o ON o.ticker=m.ticker "
            "WHERE m.ticker=bot_competition_trades.ticker "
            "AND (lower(m.result) IN ('yes','no','void','scalar') "
            "OR lower(o.result) IN ('yes','no','void','scalar'))"
            ")"
        )
        # The markets cache is capacity-bounded, so outcomes fetched for an old
        # trade are also applied directly from the dedicated durable outcome cache.
        cached = self.conn.execute(
            "UPDATE bot_competition_trades SET market_result=(SELECT lower(o.result) "
            "FROM bot_adaptive_official_outcomes o WHERE o.ticker=bot_competition_trades.ticker) "
            "WHERE engine='adaptive_intelligence' AND status='closed' "
            "AND COALESCE(market_result,'')='' AND EXISTS(SELECT 1 "
            "FROM bot_adaptive_official_outcomes o WHERE o.ticker=bot_competition_trades.ticker "
            "AND lower(o.result) IN ('yes','no','void','scalar'))"
        )
        self.conn.commit()
        return max(0, int(cursor.rowcount)) + max(0, int(cached.rowcount))

    async def recover_adaptive_official_outcomes(self, client, *, max_markets: int = 5) -> dict:
        """Fetch and cache official outcomes for Adaptive early exits only.

        This is enrichment for the learning/audit rows. It cannot change a
        competition account, position, fill, or cash ledger. The Kalshi client
        provides shared rate limiting, Retry-After handling, and bounded retry;
        the per-ticker retry time survives restarts in SQLite.
        """
        get_market = getattr(client, "get_market", None)
        if not callable(get_market):
            return {"attempted": 0, "cached": 0, "labeled": 0, "deferred": 0,
                    "errors": 1, "reason": "public market lookup unavailable"}
        now = dt.datetime.now(dt.UTC)
        now_text = now.isoformat(timespec="seconds")
        cached_labels = self._adaptive_backfill_learning_labels()
        candidates = self.conn.execute(
            "SELECT t.ticker,COALESCE(o.attempts,0) FROM bot_competition_trades t "
            "LEFT JOIN bot_adaptive_official_outcomes o ON o.ticker=t.ticker "
            "WHERE t.engine='adaptive_intelligence' AND t.status='closed' "
            "AND t.realized_net IS NOT NULL AND (COALESCE(t.market_result,'')='' OR "
            "(lower(t.market_result)='scalar' AND o.settlement_value IS NULL)) "
            "AND (o.ticker IS NULL OR lower(o.result) NOT IN ('yes','no','void','scalar')) "
            "AND (COALESCE(o.next_retry_at,'')='' OR o.next_retry_at<=?) "
            "GROUP BY t.ticker,COALESCE(o.attempts,0) ORDER BY MIN(t.closed_at),t.ticker LIMIT ?",
            (now_text, max(1, min(20, int(max_markets)))),
        ).fetchall()
        cached = deferred = errors = attempted = 0
        for ticker_value, old_attempts in candidates:
            ticker = str(ticker_value)
            attempted += 1
            try:
                market = await asyncio.wait_for(get_market(ticker), timeout=12.0)
                if not isinstance(market, dict) or str(market.get("ticker") or "") != ticker:
                    raise ValueError("official response ticker missing or mismatched")
                status = str(market.get("status") or "").lower()
                result = str(market.get("result") or "").lower()
                scalar = _official_scalar_value(market) if result == "scalar" else None
                terminal = status in {"settled", "finalized", "determined", "resolved", "closed"}
                valid_result = result in {"yes", "no", "void"} or (result == "scalar" and scalar is not None)
                if not (terminal and valid_result):
                    attempts = int(old_attempts or 0) + 1
                    retry_seconds = min(21_600, 300 * (2 ** min(6, max(0, attempts - 1))))
                    retry_at = (now + dt.timedelta(seconds=retry_seconds)).isoformat(timespec="seconds")
                    self.conn.execute(
                        "INSERT INTO bot_adaptive_official_outcomes"
                        "(ticker,result,settlement_value,market_status,fetched_at,attempts,next_retry_at,last_error) "
                        "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(ticker) DO UPDATE SET "
                        "result=excluded.result,settlement_value=excluded.settlement_value,"
                        "market_status=excluded.market_status,fetched_at=excluded.fetched_at,"
                        "attempts=excluded.attempts,next_retry_at=excluded.next_retry_at,"
                        "last_error=excluded.last_error",
                        (ticker, "", None, status, now_text, attempts, retry_at,
                         "official outcome not finalized"),
                    )
                    deferred += 1
                    continue
                self.conn.execute(
                    "INSERT INTO bot_adaptive_official_outcomes"
                    "(ticker,result,settlement_value,market_status,fetched_at,attempts,next_retry_at,last_error) "
                    "VALUES(?,?,?,?,?,?,?, '') ON CONFLICT(ticker) DO UPDATE SET "
                    "result=excluded.result,settlement_value=excluded.settlement_value,"
                    "market_status=excluded.market_status,fetched_at=excluded.fetched_at,"
                    "attempts=excluded.attempts,next_retry_at='',last_error=''",
                    (ticker, result, scalar, status, now_text, int(old_attempts or 0) + 1, ""),
                )
                # Keep the ordinary market cache useful when the row already
                # exists. The dedicated cache above remains authoritative even
                # when bounded catalog storage has evicted this ticker.
                self.conn.execute(
                    "UPDATE markets SET status=?,result=?,raw=?,fetched_at=datetime('now') "
                    "WHERE ticker=?",
                    (status, result, json.dumps(market, separators=(",", ":")), ticker),
                )
                cached += 1
            except asyncio.CancelledError:
                self.conn.commit()
                raise
            except Exception as exc:
                attempts = int(old_attempts or 0) + 1
                retry_seconds = min(21_600, 60 * (2 ** min(8, max(0, attempts - 1))))
                retry_at = (now + dt.timedelta(seconds=retry_seconds)).isoformat(timespec="seconds")
                self.conn.execute(
                    "INSERT INTO bot_adaptive_official_outcomes"
                    "(ticker,result,settlement_value,market_status,fetched_at,attempts,next_retry_at,last_error) "
                    "VALUES(?,?,NULL,'',?,?,?,?) ON CONFLICT(ticker) DO UPDATE SET "
                    "fetched_at=excluded.fetched_at,attempts=excluded.attempts,"
                    "next_retry_at=excluded.next_retry_at,last_error=excluded.last_error",
                    (ticker, "", now_text, attempts, retry_at,
                     f"{type(exc).__name__}: {exc}"[:240]),
                )
                errors += 1
            self.conn.commit()
        labeled = cached_labels + self._adaptive_backfill_learning_labels()
        remaining = self.conn.execute(
                    "SELECT COUNT(*) AS positions,COUNT(DISTINCT t.ticker) AS tickers "
                    "FROM bot_competition_trades t "
                    "LEFT JOIN bot_adaptive_official_outcomes o ON o.ticker=t.ticker "
                    "WHERE t.engine='adaptive_intelligence' AND t.status='closed' "
                    "AND t.realized_net IS NOT NULL AND (COALESCE(t.market_result,'')='' OR "
                    "(lower(t.market_result)='scalar' AND o.settlement_value IS NULL)) "
                    "AND (o.ticker IS NULL OR lower(o.result) NOT IN ('yes','no','void','scalar'))"
                ).fetchone()
        return {"attempted": attempted, "cached": cached, "labeled": labeled,
                "deferred": deferred, "errors": errors,
                "remaining_positions": int(remaining["positions"] or 0),
                "remaining_tickers": int(remaining["tickers"] or 0)}

    def _adaptive_loss_quarantine(self) -> dict:
        """Quarantine strategies with sustained realized losses across independent events.

        Early exits count as economic outcomes, not binary prediction labels.
        Keep researching rejected proposals; recovery requires explicit review
        rather than recycling an unrelated shared shadow strategy. The gate is
        recalculated as outstanding positions close.
        """
        rows = self.conn.execute(
            "SELECT strategy,COALESCE(NULLIF(event_ticker,''),ticker),"
            "SUM(realized_net),MAX(closed_at) FROM bot_competition_trades "
            "WHERE engine='adaptive_intelligence' AND status='closed' "
            "AND realized_net IS NOT NULL GROUP BY strategy,2 ORDER BY 4,2"
        ).fetchall()
        groups = {}
        for strategy, event, net, closed_at in rows:
            groups.setdefault(strategy, []).append(float(net))
        result = {}
        for strategy, values in groups.items():
            if len(values) < 20:
                continue
            split = len(values) * 7 // 10
            train, holdout = sum(values[:split]), sum(values[split:])
            if train < 0 and holdout < 0:
                result[strategy] = {
                    "events": len(values), "training_net": round(train, 4),
                    "holdout_net": round(holdout, 4),
                    "activation": "shadow_only_pending_independent_review",
                }
        return result

    def _adaptive_exit_vs_official_hold(self) -> dict:
        """Compare each labeled Adaptive close with holding that same fill to settlement.

        This uses the same entry, side, contracts, and official binary result. It is
        a terminal-outcome counterfactual, not a quote-path replay: it cannot say
        whether an intermediate exit would have been executable at the observed
        time. Unlabeled early exits are reported separately rather than guessed.
        """
        rows = self.conn.execute(
            "SELECT t.strategy,COALESCE(NULLIF(t.event_ticker,''),t.ticker),t.ticker,t.side,t.contracts,"
            "t.entry_price,t.entry_fee,t.exit_fee,t.realized_net,t.close_reason,"
            "COALESCE(NULLIF(t.market_result,''),NULLIF(o.result,'')),o.settlement_value "
            "FROM bot_competition_trades t LEFT JOIN bot_adaptive_official_outcomes o ON o.ticker=t.ticker "
            "WHERE t.engine='adaptive_intelligence' AND t.status='closed' "
            "AND realized_net IS NOT NULL ORDER BY closed_at,id"
        ).fetchall()
        groups: dict[str, dict] = {}
        total_labeled = 0
        total_unlabeled = 0
        for (strategy, event, ticker, side, contracts, entry, entry_fee, exit_fee,
             actual_net, close_reason, result, settlement_value) in rows:
            reason = str(close_reason or "unknown")
            side = str(side or "").lower()
            result = str(result or "").lower()
            group = groups.setdefault(reason, {
                "positions": 0, "labeled_positions": 0, "events": {},
                "actual_net_after_fees": 0.0, "hold_to_settlement_net": 0.0,
                "hold_positive_positions": 0, "actual_positive_positions": 0,
            })
            group["positions"] += 1
            group["actual_net_after_fees"] += float(actual_net or 0.0)
            if side not in {"yes", "no"} or result not in {"yes", "no", "void", "scalar"}:
                total_unlabeled += 1
                continue
            if result == "scalar" and settlement_value is None:
                total_unlabeled += 1
                continue
            total_labeled += 1
            group["labeled_positions"] += 1
            if result == "scalar":
                yes_payout = float(settlement_value)
                payout = yes_payout if side == "yes" else 1.0 - yes_payout
            elif result == "void":
                payout = 0.5
            else:
                payout = 1.0 if result == side else 0.0
            hold_net = (payout - float(entry or 0.0)) * float(contracts or 0.0) - float(entry_fee or 0.0)
            group["hold_to_settlement_net"] += hold_net
            group["hold_positive_positions"] += int(hold_net > 0.0)
            group["actual_positive_positions"] += int(float(actual_net or 0.0) > 0.0)
            event_key = (str(strategy or "unknown"), str(event or ticker))
            event_totals = group["events"].setdefault(event_key, [0.0, 0.0, 0])
            event_totals[0] += float(actual_net or 0.0)
            event_totals[1] += hold_net
            event_totals[2] += 1

        by_reason = {}
        for reason, group in groups.items():
            events = list(group["events"].values())
            actual = float(group["actual_net_after_fees"])
            hold = float(group["hold_to_settlement_net"])
            by_reason[reason] = {
                "positions": group["positions"],
                "labeled_positions": group["labeled_positions"],
                "unlabeled_positions": group["positions"] - group["labeled_positions"],
                "unique_strategy_events": len(events),
                "actual_net_all_positions": round(actual, 4),
                "actual_net_labeled_positions": round(sum(e[0] for e in events), 4),
                "hold_to_settlement_net_labeled_positions": round(hold, 4),
                "hold_minus_actual_labeled_positions": round(hold - sum(e[0] for e in events), 4),
                "hold_would_be_positive_positions": group["hold_positive_positions"],
                "actual_positive_labeled_positions": group["actual_positive_positions"],
                "event_aggregated_hold_minus_actual": round(sum(e[1] - e[0] for e in events), 4),
            }
        return {
            "method": "same completed fills held to cached official binary settlement; actual exit includes recorded fees; settlement counterfactual subtracts entry cost and entry fee; no path replay",
            "closed_positions": len(rows),
            "officially_labeled_positions": total_labeled,
            "unlabeled_positions_not_guessed": total_unlabeled,
            "by_exit_reason": by_reason,
        }

    def _adaptive_calibration_holdout(self) -> dict:
        """Compare an event-disjoint calibrated blend with the market baseline."""
        rows = self.conn.execute(
            "SELECT COALESCE(NULLIF(t.event_ticker,''),t.ticker),t.closed_at,"
            "t.fair_value_yes,t.entry_market_yes,"
            "COALESCE(NULLIF(t.market_result,''),NULLIF(o.result,'')) "
            "FROM bot_competition_trades t LEFT JOIN bot_adaptive_official_outcomes o "
            "ON o.ticker=t.ticker WHERE t.engine='adaptive_intelligence' "
            "AND t.status='closed' AND COALESCE(NULLIF(t.market_result,''),NULLIF(o.result,'')) "
            "IN ('yes','no') AND t.entry_market_yes IS NOT NULL "
            "ORDER BY t.closed_at,t.id"
        ).fetchall()
        unique = {}
        for row in rows:
            unique.setdefault(str(row[0]), row)
        sample = sorted(unique.values(), key=lambda row: (row[1], row[0]))
        split = int(math.floor(len(sample) * 0.70))
        training, holdout = sample[:split], sample[split:]
        if len(training) < 28 or len(holdout) < 20:
            return {"events": len(sample), "training_events": len(training),
                    "holdout_events": len(holdout), "activation": "shadow_only_insufficient_holdout",
                    "market_baseline_brier": None, "raw_model_brier": None,
                    "calibrated_brier": None, "calibrated_weight": None,
                    "beats_market_baseline": False}

        # Pick the blend weight using only earlier events. A zero weight is
        # the contemporaneous Kalshi market probability; one is Adaptive raw.
        def truth(row):
            return 1.0 if str(row[4]).lower() == "yes" else 0.0

        candidates = [i / 20.0 for i in range(21)]
        def brier(group, weight):
            return sum((weight * float(r[2]) + (1.0 - weight) * float(r[3]) - truth(r)) ** 2
                        for r in group) / len(group)
        weight = min(candidates, key=lambda candidate: (brier(training, candidate), candidate))
        raw = brier(holdout, 1.0)
        market = brier(holdout, 0.0)
        calibrated = brier(holdout, weight)
        beats = len(holdout) >= 20 and calibrated + 0.005 < market and calibrated + 0.005 < raw
        return {"events": len(sample), "training_events": len(training),
                "holdout_events": len(holdout), "calibrated_weight": round(weight, 4),
                "market_baseline_brier": round(market, 6),
                "raw_model_brier": round(raw, 6),
                "calibrated_brier": round(calibrated, 6),
                "beats_market_baseline": beats,
                "activation": "shadow_only_pending_profit_and_drawdown_validation"}

    def _adaptive_sports_data_audit(self) -> dict:
        """Read-only freshness and coverage summary for existing free snapshots."""
        now = dt.datetime.now(dt.UTC)
        rows = self.conn.execute(
            "SELECT ticker,event_ticker,observed_at,market_key,line,yes_probability,"
            "bookmaker_count,source FROM bot_sports_reference_snapshots "
            "ORDER BY observed_at DESC,id DESC"
        ).fetchall()
        fresh = stale = invalid = 0
        newest_age = None
        categories = Counter()
        for row in rows:
            try:
                observed = dt.datetime.fromisoformat(str(row[2]).replace("Z", "+00:00"))
                age = max(0.0, (now - observed).total_seconds())
            except (TypeError, ValueError):
                age = float("inf")
            newest_age = age if newest_age is None else min(newest_age, age)
            is_valid = (0.0 <= float(row[5]) <= 1.0 and int(row[6]) >= 2
                        and str(row[7]) == "The Odds API")
            invalid += int(not is_valid)
            fresh += int(is_valid and age <= 900.0)
            stale += int(is_valid and age > 900.0)
            categories[str(row[3] or "unknown")] += 1
        health = self.conn.execute(
            "SELECT status,detail,checked_at FROM bot_external_source_health "
            "WHERE source='the_odds_api'"
        ).fetchone()
        return {"stored_snapshots": len(rows), "fresh_valid_under_15m": fresh,
                "stale_valid_over_15m": stale, "invalid_or_insufficient_bookmakers": invalid,
                "newest_snapshot_age_seconds": (round(newest_age, 1)
                                                  if newest_age is not None else None),
                "market_keys": dict(categories),
                "provider_health": ({"status": health[0], "detail": health[1],
                                     "checked_at": health[2]} if health else None),
                "paid_or_extra_requests_made_by_audit": 0}

    def _adaptive_decision_audit(self, books: dict[str, Book]) -> dict:
        """Audit early versus later results and independent sports forecasts."""
        engine = "adaptive_intelligence"
        rows = self.conn.execute(
            "SELECT ticker,strategy,side,entry_price,realized_net,close_reason,"
            "fair_value_yes,entry_market_yes,market_result,event_ticker "
            "FROM bot_competition_trades WHERE engine=? AND status='closed' "
            "ORDER BY closed_at,id", (engine,),
        ).fetchall()
        def summarize(group):
            return {"trades": len(group), "wins": sum(r[4] > 0 for r in group),
                    "losses": sum(r[4] < 0 for r in group),
                    "net": round(sum(r[4] for r in group), 4)}
        first = [{"ticker": r[0], "strategy": r[1], "side": r[2],
                  "entry": r[3], "net": r[4], "exit": r[5]} for r in rows[:4]]
        groups = {}
        for r in rows[4:]:
            key = (r[1], r[5])
            groups.setdefault(key, []).append(r)
        unique = {}
        for r in rows:
            if r[8] in ("yes", "no") and r[7] is not None:
                unique.setdefault(r[9] or r[0], r)
        calibration = {}
        for strategy in sorted({r[1] for r in unique.values()}):
            samples = [r for r in unique.values() if r[1] == strategy]
            n = len(samples)
            calibration[strategy] = {"events": n,
                "forecast_brier": round(sum((r[6] - (r[8] == "yes"))**2 for r in samples)/n, 6),
                "market_brier": round(sum((r[7] - (r[8] == "yes"))**2 for r in samples)/n, 6)}
        exposure = self.conn.execute(
            "SELECT COALESCE(NULLIF(event_ticker,''),ticker),COUNT(*),"
            "SUM(contracts*entry_price+entry_fee) FROM bot_competition_trades "
            "WHERE engine=? AND status='open' GROUP BY 1 ORDER BY 3 DESC", (engine,),
        ).fetchall()
        equity, current_exposure, _ = self._equity(engine, books)
        limit = max(0.0, equity*(1-RESERVE_FRACTION)*OPEN_CAP_FRACTION)
        return {"paper_only": True, "first_four": first, "later": summarize(rows[4:]),
                "later_groups": [{"strategy": k[0], "exit": k[1], **summarize(v)}
                                 for k,v in sorted(groups.items())],
                "independent_event_calibration": calibration,
                "open_events": len(exposure), "open_positions": sum(r[1] for r in exposure),
                "top_event_exposure": [{"event": r[0], "positions": r[1], "cost": round(r[2],4)}
                                       for r in exposure[:5]],
                "current_exposure": round(current_exposure,4), "limit": round(limit,4),
                "within_limit": current_exposure <= limit + 1e-8,
                "shadow_validation": self._copy_a_reward_audit(
                    engine, require_drawdown_improvement=True)["variants"],
                "loss_quarantine": self._adaptive_loss_quarantine(),
                "same_position_exit_vs_official_hold": self._adaptive_exit_vs_official_hold(),
                "probability_calibration_holdout": self._adaptive_calibration_holdout(),
                "sports_data_quality": self._adaptive_sports_data_audit(),
                "activation": "shadow_only"}

    def _master_source_weights(self) -> dict:
        """Use only resolved, event-deduplicated competitor evidence."""
        return self._master_source_validation_audit()["validated_source_families"]

    def _master_consensus_shadow(self, market, book, proposals, weights):
        """One vote per strategy family, never per correlated account."""
        votes = {}
        for sig, fair, *_ in proposals:
            if sig.strategy in weights:
                votes.setdefault(sig.strategy,float(fair))
        if len(votes)<2 or (market.meta.get("_paper_intelligence") or {}).get("entry_allowed") is False:
            return []
        fair = sum(votes.values())/len(votes)
        result = []
        for side in ("yes","no"):
            # Require agreement across independent strategy families, not copies.
            if not all((p>0.5 if side=="yes" else p<0.5) for p in votes.values()):
                continue
            review = review_candidate(side=side,strategy_yes_probability=fair,
                model_yes_probability=None,book=book,requested_contracts=1,
                minimum_net_edge=0.01)
            if review["allowed"]:
                result.append((market,book,Signal(market.ticker,side,1,fair,
                    reason="validated strategy-family consensus; shadow only",
                    strategy="experiment_master_consensus"),fair))
        return result

    def run(self, states: list[MarketState], books: dict[str, Book], context: Context,
            champion_strategies: list[Strategy], active_model: dict | None, *,
            engine_names: tuple[str, ...] = ACTIVE_ENGINES,
            include_audits: bool = True) -> dict:
        """Mark existing positions, then simulate bounded, fee-aware new entries."""
        self._learning_decision_effects = {}
        engine_names = tuple(engine for engine in engine_names if engine in self.active_engines)
        closed = self._mark_and_close(states, books, engine_names)
        self._update_experiments(states, books, engine_names)
        # This synchronous run inserts only pending/blocked experiment rows
        # after settlement; the settled history is identical for every shadow
        # candidate of the same engine/strategy. Never share across runs.
        experiment_history_cache: dict = {}
        self._refresh_daily_baselines(books, engine_names)
        shared_feed = self._shared_market_feed(states, books)
        sets = self.strategy_sets(champion_strategies)
        for engine in ACTIVE_ENGINES:
            sets.setdefault(engine, [])
        # Master evaluates an independent union, but only validated strategies
        # can receive capital. At startup the correct action is to wait.
        if "master_brain" in engine_names and not sets["master_brain"]:
            names = sorted({name for values in sets.values() for strategy in values
                            for name in (strategy.name,)})
            sets["master_brain"] = [STRATEGIES[name]() for name in names if name in STRATEGIES]
        unfiltered_sets = self.experimental_strategy_sets(sets)
        # No new combo observations are created. Existing combo positions still
        # pass through _mark_and_close above and can settle from official data.
        technical_memory = TechnicalQuantMemory(self.conn)
        technical_memory_report = (technical_memory.build(now_iso())
                                   if "technical_quant" in engine_names else {})
        master_validation_audit = (
            self._master_validation_audit() if "master_brain" in engine_names else {})
        master_source_validation_audit = (
            self._master_source_validation_audit() if "master_brain" in engine_names else {})
        approved_master = set(master_validation_audit.get("validated_strategies", []))
        master_weights = master_source_validation_audit.get("validated_source_families", {})
        adaptive_quarantine = {}
        summary = {engine: {"signals": 0, "entries": 0, "rejected": 0,
                            "reason_counts": Counter(), "paused_after_loss_streak": {},
                            "specialist_scope_markets": 0,
                            "out_of_scope_market_domains": Counter(),
                            "candlestick_effects": Counter(),
                             "shadow_candlestick_effects": Counter(),
                            "unfiltered_shadow_signals": 0,
                            "unfiltered_shadow_executable": 0,
                            "unfiltered_shadow_blocked": 0} for engine in self.active_engines}
        entry_time = dt.datetime.now(dt.UTC)
        for engine in engine_names:
            if engine != "master_brain":
                active_strategies = []
                for strategy in sets[engine]:
                    streak = self._loss_streak(engine, strategy.name)
                    if streak >= STRATEGY_LOSS_STREAK_PAUSE:
                        shadow = (
                            self._original_loss_recovery_holdout(strategy.name)
                            if engine == ORIGINAL_PROTECTED_BENCHMARK
                            else self._shadow_strategy_holdout(strategy.name)
                        )
                        if engine == ORIGINAL_PROTECTED_BENCHMARK and include_audits:
                            log.info("ORIGINAL LOSS RECOVERY strategy=%s streak=%d evidence=%s",
                                     strategy.name, streak, json.dumps(shadow, sort_keys=True))
                        if not shadow["positive_holdout"]:
                            summary[engine]["paused_after_loss_streak"][strategy.name] = {
                                "consecutive_losses": streak, "shadow_holdout": shadow,
                            }
                            continue
                    active_strategies.append(strategy)
                sets[engine] = active_strategies
            ctx = copy.copy(context)
            ctx.positions = {ticker: contracts for ticker, contracts in self.conn.execute(
                "SELECT ticker,contracts FROM bot_competition_trades WHERE engine=? AND status='open'",
                (engine,),
            )}
            proposals = []
            unfiltered_proposals = []
            candidate_decisions = {}
            active_strategy_names = {strategy.name for strategy in sets[engine]}
            for market in states:
                book = books.get(market.ticker)
                if (book is None or market.meta.get("_paper_position_only")
                        or not market_accepts_entries(market.meta, entry_time)):
                    continue
                domain = _market_domain(market)
                if (domain == "sports"
                        or (engine in {"original_champion", "champion_copy_a", "champion_copy_b",
                                       "aggressive_champion", "technical_quant", "adaptive_intelligence"}
                            and domain != "financial")):
                    summary[engine]["out_of_scope_market_domains"][domain] += 1
                    continue
                summary[engine]["specialist_scope_markets"] += 1
                research_market = market
                if engine == "technical_quant":
                    # Feed only Technical Quant's shadow model a forecast built
                    # from outcomes resolved before this cycle. The benchmark
                    # bots and every funded entry path see the original object.
                    research_market = copy.copy(market)
                    research_market.meta = dict(market.meta)
                    research_features = dict(market.meta.get("_paper_intelligence") or {})
                    fair_yes = research_features.get("active_model_yes_probability")
                    if fair_yes is None:
                        fair_yes = market.mid if market.mid is not None else 0.5
                    fair_yes = min(0.99, max(0.01, float(fair_yes)))
                    entry_quote = _entry_price(book, "yes")
                    context_snapshot = _shadow_exit_context(
                        market, book, "yes", fair_yes,
                        entry_quote if entry_quote is not None else fair_yes,
                    )
                    memory_probability = technical_memory.predict_yes(
                        fair_yes, market.mid, context_snapshot, _market_category(market),
                    )
                    research_features["technical_quant_river_probability"] = memory_probability
                    # Shadow candidates are screened against the executable
                    # contract quote, one-contract depth, entry slippage and
                    # the actual taker fee before a paper observation is made.
                    # The shared market and funded strategies are untouched.
                    eligible_sides = []
                    expected_net = {}
                    if memory_probability is not None:
                        for side in ("yes", "no"):
                            quote = _entry_price(book, side)
                            levels = book.asks if side == "yes" else book.bids
                            visible = max(0.0, float(levels[0][1])) if levels else 0.0
                            if quote is None or visible < 1.0:
                                continue
                            fill = float(quote) + EXPERIMENT_ENTRY_SLIPPAGE
                            if not 0.0 < fill < 1.0:
                                continue
                            side_probability = memory_probability if side == "yes" else 1.0 - memory_probability
                            net = side_probability - fill - taker_fee(fill, 1.0)
                            expected_net[side] = round(net, 6)
                            if net >= TECHNICAL_MEMORY_MIN_EDGE:
                                eligible_sides.append(side)
                    research_features["technical_quant_river_eligible_sides"] = eligible_sides
                    research_features["technical_quant_river_expected_net_per_contract"] = expected_net
                    research_features["technical_quant_river_execution_gate"] = {
                        "entry_slippage": EXPERIMENT_ENTRY_SLIPPAGE,
                        "minimum_visible_contracts": 1.0,
                        "minimum_expected_net_per_contract": TECHNICAL_MEMORY_MIN_EDGE,
                    }
                    validation = technical_memory_report["walk_forward_validation"]
                    research_features["technical_quant_river_validation"] = (
                        "passed" if validation["validated"] else "exploratory_unvalidated"
                    )
                    research_market.meta["_paper_intelligence"] = research_features
                elif engine == "adaptive_intelligence":
                    # Financial-only candidate features are isolated from the
                    # shared market object while Adaptive research stays shadow.
                    research_market = copy.copy(market)
                    research_market.meta = dict(market.meta)
                    research_features = dict(market.meta.get("_paper_intelligence") or {})
                    research_features.update({
                        "shadow_yes_bid": book.best_bid,
                        "shadow_yes_ask": book.best_ask,
                        "shadow_yes_bid_depth": sum(max(0.0, float(size))
                                                     for _, size in book.bids[:5]),
                        "shadow_yes_ask_depth": sum(max(0.0, float(size))
                                                     for _, size in book.asks[:5]),
                    })
                    research_market.meta["_paper_intelligence"] = research_features
                shadow_candidates = self._candidates(
                    engine, research_market, book, unfiltered_sets[engine], ctx, active_model,
                    approved_master, summary[engine]["shadow_candlestick_effects"],
                    use_learning=False, relax_strategy_filters=True,
                )
                if engine == "master_brain":
                    unfiltered_proposals.extend(self._master_consensus_shadow(
                        research_market, book, shadow_candidates, master_weights))
                for sig, fair, _, _ in shadow_candidates:
                    unfiltered_proposals.append((research_market, book, sig, fair))
                for sig, fair, model_probability, original_strategy_validated in self._candidates(
                    engine, market, book, sets[engine], ctx, active_model, approved_master,
                    summary[engine]["candlestick_effects"],
                ):
                    summary[engine]["signals"] += 1
                    side_levels = book.asks if sig.side == "yes" else book.bids
                    visible_contracts = sum(max(0.0, float(size)) for _, size in side_levels)
                    account = self.conn.execute(
                        "SELECT cash FROM bot_competition_accounts WHERE engine=?", (engine,),
                    ).fetchone()
                    cash = float(account[0])
                    equity, open_exposure, open_mark_value = self._equity(engine, books)
                    available = max(0.0, equity * (1.0 - RESERVE_FRACTION))
                    executable_price = _entry_price(book, sig.side)
                    risk = CHAMPION_COPY_LIMITS.get(engine)
                    open_entry_fees = 0.0
                    if engine == "aggressive_champion":
                        open_entry_fees = float(self.conn.execute(
                            "SELECT COALESCE(SUM(entry_fee),0) FROM bot_competition_trades "
                            "WHERE engine=? AND status='open'", (engine,),
                        ).fetchone()[0])
                    risk_exposure = open_exposure + open_entry_fees
                    daily_risk_headroom = float("inf")
                    if engine == "aggressive_champion":
                        day_start_equity = float(self.conn.execute(
                            "SELECT day_start_equity FROM bot_competition_accounts WHERE engine=?",
                            (engine,),
                        ).fetchone()[0])
                        daily_loss_to_date = max(0.0, day_start_equity - equity)
                        # Reserve the entire marked value of open positions as
                        # remaining downside; new positions cannot put the
                        # account's modeled same-day worst case past $100.
                        daily_risk_headroom = max(
                            0.0, AGGRESSIVE_CHAMPION_DAILY_LOSS_DOLLARS
                            - daily_loss_to_date - open_mark_value,
                        )
                    if risk:
                        aggregate_limit = min(float(risk["aggregate_dollars"]), equity * 0.10)
                        sizing_budget = min(float(risk["per_trade_dollars"]),
                                             max(0.0, aggregate_limit - risk_exposure),
                                             available, cash, daily_risk_headroom)
                    else:
                        aggregate_limit = available * OPEN_CAP_FRACTION
                        sizing_budget = min(available * TRADE_CAP_FRACTION,
                                            max(0.0, aggregate_limit - open_exposure), cash)
                    if engine == ORIGINAL_PROTECTED_BENCHMARK:
                        sizing_budget = min(sizing_budget, ORIGINAL_POSITION_CAP_DOLLARS)
                    # Best price alone gives an upper bound; the actual
                    # rounded order fee and weighted fill are checked below.
                    max_affordable = (int(sizing_budget / max(executable_price, 1e-9))
                                      if executable_price is not None else 0)
                    # Review the actual planned fill size. If the requested
                    # strategy lot exceeds risk budget or visible depth, scale
                    # down to the safe executable integer quantity first.
                    planned_contracts = min(
                        max(0, int(float(sig.contracts))),
                        max_affordable,
                        max(0, int(visible_contracts)),
                    )
                    review_options = dict(
                        side=sig.side, strategy_yes_probability=fair,
                        model_yes_probability=(
                            model_probability if ((engine not in ("champion_copy_a", "original_champion") or (executable_price or 0) >= 0.85 or max(fair, 1.0-fair) >= 0.95) and (engine in EXPERIMENTAL_FUNDED_ENGINES
                                                 or engine == ORIGINAL_PROTECTED_BENCHMARK)) else None
                        ),
                        book=book,
                        # Original keeps its existing smaller positive-edge
                        # floor; independent probability, reward/risk and
                        # liquidity checks scale down or reject the exposure.
                        minimum_net_edge=0.005 if engine == "original_champion" else 0.01,
                        require_validated_model_for_expensive_contract=(
                            engine in EXPERIMENTAL_FUNDED_ENGINES
                            or (engine == ORIGINAL_PROTECTED_BENCHMARK
                                and not original_strategy_validated)
                        ),
                        require_validated_model_for_high_confidence=(
                            engine in EXPERIMENTAL_FUNDED_ENGINES
                            or (engine == ORIGINAL_PROTECTED_BENCHMARK
                                and not original_strategy_validated)
                        ),
                    )
                    if (engine in EXPERIMENTAL_FUNDED_ENGINES
                            or engine == ORIGINAL_PROTECTED_BENCHMARK):
                        planned_contracts, review = _review_sized_lot(
                            engine, float(sig.contracts), planned_contracts,
                            visible_contracts, sizing_budget, review_options,
                            allow_original_one_lot_fallback=(
                                engine == ORIGINAL_PROTECTED_BENCHMARK
                                and str(sig.strategy) == "tail_seller"
                            ),
                        )
                    else:
                        review = review_candidate(**review_options, requested_contracts=max(1, planned_contracts))
                    features = market.meta.get("_paper_intelligence") or {}
                    if features.get("entry_allowed") is False:
                        review["allowed"] = False
                        review["failure_modes"] = list(review.get("failure_modes") or [])
                        review["failure_modes"].append("unreliable market data")
                    proposals.append((float(review.get("conservative_net_per_contract") or -1),
                                      market, book, sig, fair, review, planned_contracts, review_options))
            if not proposals:
                log.info("PAPER ENTRY INACTIVITY engine=%s states=%d financial_scope=%d "
                         "out_of_scope=%s active_strategies=%s paused=%s shadow_candidates=%d candle_effects=%s shadow_candle_effects=%s",
                         engine, len(states), summary[engine]["specialist_scope_markets"],
                         dict(summary[engine]["out_of_scope_market_domains"]),
                         sorted(active_strategy_names),
                         sorted(summary[engine]["paused_after_loss_streak"]),
                         len(unfiltered_proposals), dict(summary[engine]["candlestick_effects"]),
                         dict(summary[engine]["shadow_candlestick_effects"]))
            if engine == ORIGINAL_PROTECTED_BENCHMARK:
                # Prefer qualified mid-price entries at comparable net edge.
                # Never turn a rejected proposal into an eligible one.
                proposals.sort(key=lambda item: (
                    bool(item[5]["allowed"] and item[6] > 0),
                    item[0] + (0.005 if 0.50 <= (item[5].get("executable_entry_price") or 0) <= 0.80 else 0.0),
                    item[0],
                ), reverse=True)
            else:
                proposals.sort(key=lambda item: item[0], reverse=True)
            selected = set()
            for _, market, book, sig, fair, review, planned_contracts, review_options in proposals:
                account = self.conn.execute(
                    "SELECT cash FROM bot_competition_accounts WHERE engine=?", (engine,),
                ).fetchone()
                cash = float(account[0])
                equity, open_exposure, open_mark_value = self._equity(engine, books)
                available = max(0.0, equity * (1.0 - RESERVE_FRACTION))
                risk = CHAMPION_COPY_LIMITS.get(engine)
                open_entry_fees = 0.0
                if engine == "aggressive_champion":
                    open_entry_fees = float(self.conn.execute(
                        "SELECT COALESCE(SUM(entry_fee),0) FROM bot_competition_trades "
                        "WHERE engine=? AND status='open'", (engine,),
                    ).fetchone()[0])
                risk_exposure = open_exposure + open_entry_fees
                daily_risk_headroom = float("inf")
                if engine == "aggressive_champion":
                    day_start_equity = float(self.conn.execute(
                        "SELECT day_start_equity FROM bot_competition_accounts WHERE engine=?",
                        (engine,),
                    ).fetchone()[0])
                    daily_loss_to_date = max(0.0, day_start_equity - equity)
                    daily_risk_headroom = max(
                        0.0, AGGRESSIVE_CHAMPION_DAILY_LOSS_DOLLARS
                        - daily_loss_to_date - open_mark_value,
                    )
                aggregate_limit = (min(float(risk["aggregate_dollars"]), equity * 0.10)
                                   if risk else available * OPEN_CAP_FRACTION)
                current_open_positions = int(self.conn.execute(
                    "SELECT COUNT(*) FROM bot_competition_trades WHERE engine=? AND status='open'",
                    (engine,),
                ).fetchone()[0])
                price = _entry_price(book, sig.side)
                reason = "eligible"
                if engine == "adaptive_intelligence" and sig.strategy in adaptive_quarantine:
                    reason = "adaptive_sustained_loss_quarantine"
                elif engine == "master_brain" and sig.strategy not in approved_master:
                    reason = "master_requires_20_independent_positive_resolved_events"
                elif not review["allowed"]:
                    reason = ";".join(review.get("failure_modes") or ["entry_review_rejected"])
                elif price is None:
                    reason = "no_executable_entry_quote"
                elif (engine == ORIGINAL_PROTECTED_BENCHMARK
                      and (engine, market.ticker) in closed.get("closed_positions", ())):
                    reason = "original_position_closed_this_cycle"
                elif market.ticker in selected:
                    reason = "alternate_side_not_selected"
                elif self.conn.execute(
                    "SELECT 1 FROM bot_competition_trades WHERE engine=? AND ticker=? AND status='open'",
                    (engine, market.ticker),
                ).fetchone():
                    reason = "position_already_open"
                elif risk and current_open_positions >= int(risk["max_open_positions"]):
                    reason = "bot_max_positions_reached"
                else:
                    day_start_equity = float(self.conn.execute(
                        "SELECT day_start_equity FROM bot_competition_accounts WHERE engine=?",
                        (engine,),
                    ).fetchone()[0])
                    daily_loss_limit = (
                        AGGRESSIVE_CHAMPION_DAILY_LOSS_DOLLARS
                        if engine == "aggressive_champion"
                        else day_start_equity * DAILY_LOSS_FRACTION
                    )
                    if day_start_equity - equity >= daily_loss_limit:
                        reason = "competition_daily_loss_stop"
                    elif risk_exposure >= aggregate_limit:
                        reason = "competition_aggregate_exposure_cap"
                    elif price >= cash:
                        reason = "insufficient_competition_cash"
                if (reason == "eligible" and planned_contracts < 1
                        and not (engine == ORIGINAL_PROTECTED_BENCHMARK
                                 and str(sig.strategy) == "tail_seller")):
                    reason = "risk_size_or_visible_depth_below_one_contract"
                contracts = 0
                if reason == "eligible" and price is not None:
                    if risk:
                        max_cost = min(float(risk["per_trade_dollars"]),
                                       aggregate_limit - risk_exposure, cash, available,
                                       daily_risk_headroom)
                    else:
                        max_cost = min(available * TRADE_CAP_FRACTION,
                                       aggregate_limit - open_exposure,
                                       cash, aggregate_limit)
                    if engine == ORIGINAL_PROTECTED_BENCHMARK:
                        max_cost = min(max_cost, ORIGINAL_POSITION_CAP_DOLLARS)
                    # Use integral contract counts to make the competition's
                    # cash ledger exact and avoid assuming fractional fills.
                    contracts = min(int(max(0, planned_contracts)),
                                    int(max(0.0, max_cost) / max(_entry_price(book, sig.side) or price, 1e-9)),
                                    int(review.get("filled_visible_contracts") or 0))
                    if (engine in EXPERIMENTAL_FUNDED_ENGINES
                            or engine == ORIGINAL_PROTECTED_BENCHMARK):
                        # Earlier entries can change the remaining budget.
                        # Re-review the newly affordable lot with the same gates.
                        contracts, review = _review_sized_lot(
                            engine, float(sig.contracts), contracts,
                            int(review.get("filled_visible_contracts") or 0),
                            max_cost, review_options,
                            allow_original_one_lot_fallback=(
                                engine == ORIGINAL_PROTECTED_BENCHMARK
                                and str(sig.strategy) == "tail_seller"
                            ),
                        )
                        price = review["executable_entry_price"]
                    else:
                        while contracts > 0:
                            review = review_candidate(**review_options, requested_contracts=contracts)
                            price = review["executable_entry_price"]
                            if price is not None and price * contracts + taker_fee(price, contracts) <= max_cost + 1e-9:
                                break
                            contracts -= 1
                    if contracts < 1:
                        reason = "risk_size_below_one_contract"
                    elif not review["allowed"]:
                        reason = ";".join(review["failure_modes"] or ["entry_review_rejected"])
                if (reason == "eligible" and engine == ORIGINAL_PROTECTED_BENCHMARK
                        and contracts >= 1 and price is not None
                        and _original_entry_already_at_stop(market, book, sig.side, fair, price, contracts)):
                    reason = "original_entry_already_at_dynamic_stop"
                allowed = reason == "eligible" and contracts > 0
                if allowed:
                    fee = taker_fee(price, contracts)
                    cost = price * contracts + fee
                    if engine == ORIGINAL_PROTECTED_BENCHMARK and cost > ORIGINAL_POSITION_CAP_DOLLARS + 1e-9:
                        reason, allowed = "original_position_cap_recheck_failed", False
                    elif cost > cash + 1e-8:
                        reason, allowed = "competition_cash_recheck_failed", False
                candidate_decisions[(market.ticker, sig.side, sig.strategy)] = {
                    "allowed": bool(allowed), "reason": reason,
                }
                self.conn.execute(
                    "INSERT OR IGNORE INTO bot_competition_decisions"
                    "(engine,ticker,time_bucket,side,strategy,allowed,reason,expected_net_per_contract,"
                    "fair_value_yes,entry_market_yes,created_at,predicted_side_probability,"
                    "executable_entry_price,expected_profit_per_contract,fee_per_contract,"
                    "slippage_buffer_per_contract,decision_contracts,quote_width) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (engine, market.ticker, int(market.ts.timestamp()) // 300, sig.side,
                     sig.strategy, int(allowed), reason, review.get("conservative_net_per_contract"),
                     fair, (book.best_bid + book.best_ask) / 2
                     if book.best_bid is not None and book.best_ask is not None else market.mid,
                     now_iso(), review.get("conservative_side_probability"),
                     review.get("executable_entry_price"), review.get("expected_net_per_contract"),
                     review.get("fee_per_contract"), review.get("slippage_buffer_per_contract"),
                     int(contracts if allowed else 0), (
                         book.best_ask - book.best_bid
                         if book.best_bid is not None and book.best_ask is not None else None
                     )),
                )
                if allowed:
                    self.conn.execute(
                        "INSERT INTO bot_competition_trades"
                        "(engine,ticker,contract_name,side,contracts,entry_price,entry_fee,strategy,category,"
                        "duration_bucket,event_ticker,fair_value_yes,entry_market_yes,close_time,opened_at,status,"
                        "entry_reason,entry_context_json) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'open',?,?)",
                        (engine, market.ticker,
                         str(market.meta.get("title") or market.meta.get("subtitle") or market.ticker)[:160],
                         sig.side, contracts, price, fee, sig.strategy,
                         _market_category(market),
                         _duration(market), str(market.meta.get("event_ticker") or ""), fair,
                         (book.best_bid + book.best_ask) / 2
                         if book.best_bid is not None and book.best_ask is not None else None,
                         market_close_time(market.meta),
                         now_iso(), str(sig.reason or "unspecified_strategy_signal")[:240],
                         json.dumps({**_shadow_exit_context(market, book, sig.side, fair, price),
                                     "strategy": sig.strategy,
                                     "conservative_net_edge": review.get("conservative_net_per_contract")},
                                    sort_keys=True, separators=(",", ":"))),
                    )
                    self.conn.execute(
                        "UPDATE bot_competition_accounts SET cash=cash-?,fees_paid=fees_paid+?,updated_at=? "
                        "WHERE engine=?", (cost, fee, now_iso(), engine),
                    )
                    summary[engine]["entries"] += 1
                    selected.add(market.ticker)
                if not allowed:
                    summary[engine]["rejected"] += 1
                    summary[engine]["reason_counts"][reason] += 1
                    log.info(
                        "PAPER ENTRY REJECTION DETAIL engine=%s candidate=%s",
                        engine, json.dumps({
                            "ticker": market.ticker,
                            "strategy": sig.strategy,
                            "side": sig.side,
                            "predicted_probability": review.get("conservative_side_probability"),
                            "strategy_probability": review.get("strategy_side_probability"),
                            "validated_model_probability": review.get("validated_model_side_probability"),
                            "executable_price": review.get("executable_entry_price"),
                            "expected_profit_per_contract": review.get("expected_net_per_contract"),
                            "conservative_expected_profit_per_contract": review.get("conservative_net_per_contract"),
                            "entry_fee_per_contract": review.get("fee_per_contract"),
                            "slippage_buffer_per_contract": review.get("slippage_buffer_per_contract"),
                            "planned_contracts": int(max(0, planned_contracts)),
                            "reason": reason,
                        }, sort_keys=True, separators=(",", ":")),
                    )
            if summary[engine]["rejected"]:
                log.info("PAPER ENTRY REJECTION AUDIT engine=%s signals=%d entries=%d reasons=%s",
                         engine, len(proposals), summary[engine]["entries"],
                         dict(summary[engine]["reason_counts"]))
            paused_names = set(summary[engine]["paused_after_loss_streak"])
            for market, book, sig, raw_fair in unfiltered_proposals:
                decision = candidate_decisions.get((market.ticker, sig.side, sig.strategy))
                if decision is None:
                    reason = ("strategy_paused_after_loss_streak" if sig.strategy in paused_names
                              else "not_generated_by_filtered_strategy_set")
                else:
                    reason = decision["reason"]
                result = self._record_experiment(
                    engine, market, book, sig, float(sig.fair_value), reason, market.ts,
                    history_cache=experiment_history_cache,
                )
                summary[engine]["unfiltered_shadow_signals"] += 1
                if result == "pending":
                    summary[engine]["unfiltered_shadow_executable"] += 1
                else:
                    summary[engine]["unfiltered_shadow_blocked"] += 1
            # Each bot receives a durable, isolated equity/high-water update.
            equity, _, _ = self._equity(engine, books)
            self.conn.execute(
                "UPDATE bot_competition_accounts SET high_water_equity=MAX(high_water_equity,?),updated_at=? "
                "WHERE engine=?", (equity, now_iso(), engine),
            )
        self.conn.commit()
        if not include_audits:
            return {"engines": summary}
        if "master_brain" in engine_names and len(engine_names) > 1:
            log.info("MASTER VALIDATION AUDIT %s", json.dumps(
                master_validation_audit, sort_keys=True, separators=(",", ":")))
            log.info("MASTER SOURCE GATE AUDIT %s", json.dumps(
                master_source_validation_audit, sort_keys=True, separators=(",", ":")))
            log.info("MASTER CONSENSUS AUDIT %s", json.dumps({
                "paper_only":True,"activation":"shadow_only",
                "validated_source_families":master_weights,
                "consensus_generation_status": (
                    "no_source_families_passed_validation"
                    if not master_weights else "source_family_consensus_observed_in_shadow"),
                "shadow_validation":self._copy_a_reward_audit("master_brain", consensus=True)["variants"],
            },sort_keys=True,separators=(",",":")))
        if "champion_copy_a" in engine_names and len(engine_names) > 1:
            log.info("COPY A REWARD AUDIT %s", json.dumps(
                self._copy_a_reward_audit(), sort_keys=True, separators=(",", ":")))
        if "champion_copy_b" in engine_names and len(engine_names) > 1:
            log.info("COPY B LOSS AUDIT %s", json.dumps(
                self._copy_b_loss_audit(), sort_keys=True, separators=(",", ":")))
        retired_reports = {}
        for retired in self.retired_engines:
            retired_account = self.conn.execute(
                "SELECT cash,realized_net,fees_paid FROM bot_competition_accounts "
                "WHERE engine=?", (retired,),
            ).fetchone()
            retired_trades = self.conn.execute(
                "SELECT COUNT(*),SUM(status='closed'),SUM(status='open') "
                "FROM bot_competition_trades WHERE engine=?", (retired,),
            ).fetchone()
            retired_strategies = [str(row[0]) for row in self.conn.execute(
                "SELECT DISTINCT strategy FROM bot_competition_trades "
                "WHERE engine=? ORDER BY strategy", (retired,),
            )]
            retired_reports[retired] = {
                "status": "settlement_only",
                "cash": float(retired_account[0]) if retired_account else None,
                "realized_net": float(retired_account[1]) if retired_account else None,
                "fees_paid": float(retired_account[2]) if retired_account else None,
                "trade_rows": int(retired_trades[0] or 0),
                "closed_positions": int(retired_trades[1] or 0),
                "open_positions": int(retired_trades[2] or 0),
                "archived_strategies": retired_strategies,
            }
        return {"status": "running", "paper_only": True, "closed": closed["closed"],
                "retired_engines": retired_reports,
                "master_validated_strategies": sorted(approved_master),
                "master_status": ("retired_settlement_only" if "master_brain" not in self.active_engines
                                  else "active" if approved_master
                                  else "research_hold_insufficient_validation"),
                "master_validation_audit": master_validation_audit,
                "master_source_validation_audit": master_source_validation_audit,
                "engines": {name: {**item,
                                   "reason_counts": dict(item["reason_counts"]),
                                   "out_of_scope_market_domains": dict(
                                       item["out_of_scope_market_domains"])}
                            for name, item in summary.items()},
                "shared_market_feed": shared_feed,
                "unfiltered_shadow": self._scheduled_experiment_report(technical_memory_report),
                "leaderboard": self.leaderboard(books, shared_feed)}

    def leaderboard(self, books: dict[str, Book], shared_feed: dict | None = None) -> dict:
        report = {}
        for engine in self.active_engines:
            equity, exposure, mark = self._equity(engine, books)
            account = self.conn.execute(
                "SELECT starting_cash,realized_net,fees_paid,high_water_equity "
                "FROM bot_competition_accounts WHERE engine=?", (engine,),
            ).fetchone()
            completed = self.conn.execute(
                "SELECT COUNT(*),SUM(realized_net>0),SUM(realized_net<0),"
                "AVG(CASE WHEN realized_net>0 THEN realized_net END),"
                "AVG(CASE WHEN realized_net<0 THEN realized_net END),"
                "SUM(CASE WHEN realized_net>0 THEN realized_net ELSE 0 END),"
                "-SUM(CASE WHEN realized_net<0 THEN realized_net ELSE 0 END) "
                "FROM bot_competition_trades WHERE engine=? AND status='closed'", (engine,),
            ).fetchone()
            daily = self._period_net(engine, 1)
            weekly = self._period_net(engine, 7)
            monthly = self._period_net(engine, 30)
            decisions = self.conn.execute(
                "SELECT COUNT(*),SUM(allowed=0),"
                "SUM(CASE WHEN side='yes' THEN 1 ELSE 0 END),"
                "SUM(CASE WHEN side='no' THEN 1 ELSE 0 END),COUNT(DISTINCT ticker) "
                "FROM bot_competition_decisions WHERE engine=?",
                (engine,),
            ).fetchone()
            available_after_reserve = max(0.0, equity * (1.0 - RESERVE_FRACTION))
            risk = CHAMPION_COPY_LIMITS.get(engine)
            reported_exposure = exposure
            if engine == "aggressive_champion":
                reported_exposure += float(self.conn.execute(
                    "SELECT COALESCE(SUM(entry_fee),0) FROM bot_competition_trades "
                    "WHERE engine=? AND status='open'", (engine,),
                ).fetchone()[0])
            open_exposure_limit = (min(float(risk["aggregate_dollars"]), equity * 0.10)
                                   if risk else available_after_reserve * OPEN_CAP_FRACTION)
            risk_profile = (dict(risk) if risk else {
                "per_trade_fraction_of_available": TRADE_CAP_FRACTION,
                "aggregate_fraction_of_available": OPEN_CAP_FRACTION,
                "max_open_positions": None,
            })
            if engine == "aggressive_champion":
                risk_profile["daily_loss_limit_dollars"] = (
                    AGGRESSIVE_CHAMPION_DAILY_LOSS_DOLLARS
                )
                risk_profile["scan_interval_seconds"] = 15
                risk_profile["strategy_inheritance"] = "original_champion"
                risk_profile["historical_learning_inheritance"] = (
                    "none; shared market model used as an entry guard"
                )
            if engine == ORIGINAL_PROTECTED_BENCHMARK:
                risk_profile.update({
                    "position_size_policy": "down_only_conservative_net_reward_risk_and_visible_depth",
                    "expensive_or_extreme_probability_requires_validated_model": True,
                    "early_loss_and_reversal_exits": True,
                    "trail_activation_net_position_dollars": TRAIL_ACTIVATION_NET_DOLLARS,
                })
            trailing = self.conn.execute(
                "SELECT SUM(CASE WHEN trail_activated=1 THEN 1 ELSE 0 END),"
                "SUM(CASE WHEN status='open' AND trail_activated=1 THEN 1 ELSE 0 END),"
                "SUM(CASE WHEN close_reason='trailing_reversal_after_activation' THEN 1 ELSE 0 END) "
                "FROM bot_competition_trades WHERE engine=?", (engine,),
            ).fetchone()
            trailing_returns = {}
            for row in self.conn.execute(
                "SELECT CASE WHEN close_reason='trailing_reversal_after_activation' "
                "THEN 'trailing_exit' ELSE 'other_exit' END AS exit_type,COUNT(*),"
                "COALESCE(SUM(realized_net),0),SUM(realized_net>0),SUM(realized_net<0),"
                "AVG(realized_net) FROM bot_competition_trades "
                "WHERE engine=? AND status='closed' GROUP BY exit_type", (engine,),
            ):
                trailing_returns[str(row[0])] = {
                    "closed_trades": int(row[1] or 0),
                    "net_pnl_after_fees": round(float(row[2] or 0), 4),
                    "wins": int(row[3] or 0), "losses": int(row[4] or 0),
                    "mean_net_per_trade": round(float(row[5] or 0), 4),
                }
            validation = self.conn.execute(
                "WITH ordered AS (SELECT fair_value_yes p,entry_market_yes q,"
                "CASE WHEN market_result='yes' THEN 1.0 ELSE 0.0 END y,"
                "ROW_NUMBER() OVER (ORDER BY closed_at,id) rn,"
                "COUNT(*) OVER () n FROM bot_competition_trades WHERE engine=? "
                "AND market_result IN ('yes','no') AND fair_value_yes IS NOT NULL), "
                "scored AS (SELECT *, (p-y)*(p-y) model_error, (q-y)*(q-y) market_error "
                "FROM ordered) SELECT COUNT(*),AVG(model_error),AVG(market_error),"
                "AVG(CASE WHEN (p>=0.5)=y THEN 1.0 ELSE 0.0 END),"
                "AVG(CASE WHEN rn<=CAST(n/2 AS INTEGER) THEN model_error END),"
                "AVG(CASE WHEN rn>CAST(n/2 AS INTEGER) THEN model_error END) FROM scored",
                (engine,),
            ).fetchone()
            sample_count = int(validation[0] or 0)
            model_brier = float(validation[1]) if validation[1] is not None else None
            market_brier = float(validation[2]) if validation[2] is not None else None
            accuracy = float(validation[3]) if validation[3] is not None else None
            earlier_brier = float(validation[4]) if validation[4] is not None else None
            later_brier = float(validation[5]) if validation[5] is not None else None
            learning_improvement = (earlier_brier - later_brier
                                    if earlier_brier is not None and later_brier is not None
                                    else None)
            by_category = self._pnl_groups(engine, "category")
            by_requested_category = self._requested_category_groups(engine)
            by_duration = self._pnl_groups(engine, "duration_bucket")
            strategy_results = self._pnl_groups(engine, "strategy")
            probability_learning = {}
            for (strategy_name,) in self.conn.execute(
                "SELECT DISTINCT strategy FROM bot_competition_trades WHERE engine=?", (engine,),
            ):
                _, learned = self._calibrate_probability(engine, str(strategy_name), "", 0.5)
                probability_learning[str(strategy_name)] = learned
            recurring = [
                {"reason": str(row[0]), "count": int(row[1])}
                for row in self.conn.execute(
                    "SELECT reason,COUNT(*) FROM bot_competition_decisions WHERE engine=? AND allowed=0 "
                    "GROUP BY reason ORDER BY COUNT(*) DESC", (engine,),
                )
            ]
            rejection_by_strategy: dict[str, list[dict]] = {}
            for row in self.conn.execute(
                "SELECT strategy,reason,COUNT(*) AS count FROM bot_competition_decisions "
                "WHERE engine=? AND allowed=0 GROUP BY strategy,reason "
                "ORDER BY strategy,COUNT(*) DESC,reason", (engine,),
            ):
                rejection_by_strategy.setdefault(str(row[0] or "unknown"), []).append(
                    {"reason": str(row[1]), "count": int(row[2])}
                )
            try:
                missed = self.conn.execute(
                    "SELECT COUNT(*),COALESCE(SUM(d.expected_net_per_contract),0) "
                    "FROM bot_competition_decisions d JOIN markets m ON m.ticker=d.ticker "
                    "WHERE d.engine=? AND d.allowed=0 AND d.expected_net_per_contract>0 "
                    "AND lower(COALESCE(m.result,''))=d.side", (engine,),
                ).fetchone()
                missed_profitable = {"resolved_winning_rejections": int(missed[0] or 0),
                                     "positive_entry_edge_sum": round(float(missed[1] or 0), 4),
                                     "label": "resolved outcomes matched side; stored entry edge was positive"}
            except sqlite3.OperationalError:
                missed_profitable = {"resolved_winning_rejections": None,
                                     "positive_entry_edge_sum": None,
                                     "label": "market outcome table unavailable"}
            probability_research = {}
            if engine == ORIGINAL_PROTECTED_BENCHMARK:
                probability_research = analyze_original_probability_history(self.conn)
                log.info("ORIGINAL PROBABILITY RESEARCH %s", json.dumps(
                    probability_research, sort_keys=True, separators=(",", ":"),
                ))
            report[engine] = {
                "probability_research": probability_research,
                "equity": round(equity, 4), "realized_net": round(float(account[1]), 4),
                "unrealized_net_estimate": round(equity - float(account[0]) - float(account[1]), 4),
                "fees_paid": round(float(account[2]), 4), "open_exposure": round(reported_exposure, 4),
                "open_exposure_limit": round(open_exposure_limit, 4),
                "exposure_within_current_limit": reported_exposure <= open_exposure_limit + 1e-8,
                "risk_profile": risk_profile,
                "shared_market_feed": shared_feed or {},
                "trailing_positions_activated": int(trailing[0] or 0),
                "trailing_open_positions": int(trailing[1] or 0),
                "trailing_exits_completed": int(trailing[2] or 0),
                "returns_by_exit_type": trailing_returns,
                "open_positions": int(self.conn.execute(
                    "SELECT COUNT(*) FROM bot_competition_trades WHERE engine=? AND status='open'",
                    (engine,),
                ).fetchone()[0]),
                "closed_trades": int(completed[0] or 0), "wins": int(completed[1] or 0),
                "losses": int(completed[2] or 0), "average_win": completed[3],
                "average_loss": completed[4],
                "win_loss_sizing_audit": self._outcome_sizing_diagnostics(engine),
                "profit_factor": (float(completed[5] or 0) / float(completed[6])
                                  if completed[6] else None),
                "max_drawdown_from_realized_path": self._max_drawdown(engine),
                "daily_net": daily, "weekly_net": weekly, "monthly_net": monthly,
                "rejected_decisions": int(decisions[1] or 0),
                "decision_count": int(decisions[0] or 0),
                "yes_opportunities_evaluated": int(decisions[2] or 0),
                "no_opportunities_evaluated": int(decisions[3] or 0),
                "unique_markets_evaluated": int(decisions[4] or 0),
                "settled_predictions": sample_count, "prediction_accuracy": accuracy,
                "prediction_brier": model_brier, "market_implied_brier": market_brier,
                "learning_improvement_brier": learning_improvement,
                "resolved_learning_coverage": self._resolved_learning_coverage(engine),
                "prediction_confidence_calibration": self._confidence_calibration(engine),
                "performance_by_category": by_category,
                "performance_by_requested_category": by_requested_category,
                "losing_trade_diagnostics": self._loss_diagnostics(engine),
                "open_exposure_by_event_and_category": self._open_exposure_groups(engine),
                "performance_by_duration": by_duration,
                "strategy_performance": strategy_results,
                "strategy_probability_learning": probability_learning,
                "learning_decision_effects": self._learning_decision_effects.get(engine, {}),
                "learning_validation_method": (
                    "frozen versus updated probability on chronological event-deduplicated holdout; "
                    "no correction applied to an event already in learning history"
                ),
                "strategy_validation_results": {
                    name: {"closed_trades": value["closed"], "net_pnl_after_fees": value["net_pnl"],
                           "wins": value["wins"], "losses": value["losses"],
                           "master_eligible": name in self._master_validated()}
                    for name, value in strategy_results.items()
                },
                "missed_profitable_opportunities": missed_profitable,
                "recurring_rejection_reasons": recurring,
                "rejection_reasons_by_strategy": rejection_by_strategy,
                "recent_trade_records": self._recent_trade_records(engine),
                "master_training_not_promoted_without_20_positive_distinct_markets": True,
            }
        return report

    def _requested_category_groups(self, engine: str) -> dict:
        groups: dict[str, dict] = {}
        rows = self.conn.execute(
            "SELECT ticker,category,COUNT(*),COALESCE(SUM(realized_net),0),"
            "SUM(realized_net>0),SUM(realized_net<0) FROM bot_competition_trades "
            "WHERE engine=? AND status='closed' GROUP BY ticker,category", (engine,),
        )
        for ticker, category, count, net, wins, losses in rows:
            name = _requested_category(str(category or "Other"), str(ticker))
            result = groups.setdefault(name, {"closed": 0, "net_pnl_after_fees": 0.0,
                                              "wins": 0, "losses": 0})
            result["closed"] += int(count or 0)
            result["net_pnl_after_fees"] += float(net or 0.0)
            result["wins"] += int(wins or 0)
            result["losses"] += int(losses or 0)
        for result in groups.values():
            result["net_pnl_after_fees"] = round(result["net_pnl_after_fees"], 4)
        return groups

    def _resolved_learning_coverage(self, engine: str) -> dict:
        """Count official binary labels once per strategy/event; report scalar separately."""
        rows = self.conn.execute(
            "SELECT strategy,COALESCE(NULLIF(event_ticker,''),ticker) event_key,"
            "market_result,COUNT(*) AS n FROM bot_competition_trades WHERE engine=? "
            "AND status='closed' AND market_result IN ('yes','no','scalar') "
            "GROUP BY strategy,event_key,market_result", (engine,),
        ).fetchall()
        binary_rows = sum(int(row[3]) for row in rows if row[2] in ("yes", "no"))
        binary_events = {(str(row[0]), str(row[1])) for row in rows
                         if row[2] in ("yes", "no")}
        scalar_rows = sum(int(row[3]) for row in rows if row[2] == "scalar")
        return {
            "eligible_binary_trade_rows": binary_rows,
            "unique_strategy_event_labels": len(binary_events),
            "duplicate_trade_labels_collapsed": max(0, binary_rows - len(binary_events)),
            "scalar_outcomes_excluded_from_binary_probability_learning": scalar_rows,
            "deduplication_key": "engine + strategy + official event; one directional label",
        }

    def _confidence_calibration(self, engine: str) -> dict:
        """Audit directional forecast confidence against unique official outcomes."""
        rows = self.conn.execute(
            "WITH ranked AS (SELECT fair_value_yes,side,market_result,realized_net,"
            "ROW_NUMBER() OVER (PARTITION BY COALESCE(NULLIF(event_ticker,''),ticker) "
            "ORDER BY closed_at,id) AS rn FROM bot_competition_trades WHERE engine=? "
            "AND status='closed' AND market_result IN ('yes','no')) "
            "SELECT fair_value_yes,side,market_result,realized_net FROM ranked WHERE rn=1",
            (engine,),
        ).fetchall()
        bounds = ((0.0, 0.60), (0.60, 0.80), (0.80, 0.90),
                  (0.90, 0.95), (0.95, 0.99), (0.99, 1.000001))
        bins = []
        for low, high in bounds:
            selected = []
            for row in rows:
                fair, side, result = float(row[0]), str(row[1]), str(row[2])
                confidence = fair if side == "yes" else 1.0 - fair
                if low <= confidence < high:
                    selected.append((confidence, float(result == side), float(row[3] or 0.0)))
            if selected:
                bins.append({
                    "confidence_range": f"{low:.2f}-{min(high, 1.0):.2f}",
                    "unique_events": len(selected),
                    "mean_predicted_side_probability": round(sum(x[0] for x in selected) / len(selected), 6),
                    "empirical_side_win_rate": round(sum(x[1] for x in selected) / len(selected), 6),
                    "overconfidence_gap": round(
                        sum(x[0] - x[1] for x in selected) / len(selected), 6),
                    "mean_realized_net": round(sum(x[2] for x in selected) / len(selected), 6),
                })
        return {"unique_official_binary_events": len(rows), "confidence_bins": bins,
                "method": "one earliest closed trade per event; directional side probability"}

    def _recent_original_loss_audit(self) -> list[dict]:
        """Read-only audit of the latest three losses, including known terminal outcomes."""
        rows = self.conn.execute(
            "SELECT t.id,t.ticker,t.strategy,t.category,t.side,t.contracts,t.entry_price,"
            "t.entry_fee,t.exit_price,t.exit_fee,t.realized_net,t.fair_value_yes,"
            "t.entry_reason,t.entry_context_json,t.close_reason,t.opened_at,t.closed_at,"
            "t.market_result,m.result,o.result,o.settlement_value "
            "FROM bot_competition_trades t LEFT JOIN markets m ON m.ticker=t.ticker "
            "LEFT JOIN bot_adaptive_official_outcomes o ON o.ticker=t.ticker "
            "WHERE t.engine='original_champion' AND t.status='closed' AND t.realized_net<0 "
            "ORDER BY t.closed_at DESC,t.id DESC LIMIT 3"
        ).fetchall()
        audit = []
        for (trade_id,ticker,strategy,category,side,contracts,entry,entry_fee,exit_price,
             exit_fee,net,fair_yes,entry_reason,raw_context,close_reason,opened,closed,
             stored_result,market_result,cached_result,scalar) in rows:
            results = {str(r).lower() for r in (stored_result,market_result,cached_result)
                       if str(r).lower() in {"yes","no","void","scalar"}}
            result = next(iter(results)) if len(results) == 1 else None
            payout = None
            if result in {"yes","no"}:
                payout = float(result == side)
            elif result == "void":
                payout = 0.5
            elif result == "scalar":
                if close_reason == "official_settlement" and exit_price is not None:
                    payout = float(exit_price)
                elif scalar is not None and 0 <= float(scalar) <= 1:
                    payout = float(scalar) if side == "yes" else 1.0-float(scalar)
            try:
                context = json.loads(raw_context or "{}")
            except (TypeError,ValueError):
                context = {}
            if not isinstance(context,dict):
                context = {}
            hold_net = ((payout-float(entry))*float(contracts)-float(entry_fee)
                        if payout is not None else None)
            audit.append({
                "trade_id":trade_id,"ticker":ticker,"strategy":strategy,"category":category,
                "side":side,"contracts":contracts,"entry_price":entry,"entry_fee":entry_fee,
                "exit_price":exit_price,"exit_fee":exit_fee,"realized_net":net,
                "predicted_side_probability":(float(fair_yes) if side == "yes" else 1-float(fair_yes))
                    if fair_yes is not None else None,
                "entry_reason":entry_reason,"entry_context":context,"close_reason":close_reason,
                "opened_at":opened,"closed_at":closed,"official_result":result,
                "outcome_status":"conflicting" if len(results)>1 else "known" if payout is not None else "unverified",
                "hold_to_settlement_net":round(hold_net,6) if hold_net is not None else None,
            })
        return audit

    def _loss_diagnostics(self, engine: str) -> list[dict]:
        """Summarize realized loss causes without changing trading decisions."""
        if engine == ORIGINAL_PROTECTED_BENCHMARK:
            audit = self._recent_original_loss_audit()
            if audit != getattr(self, "_last_original_loss_audit", None):
                log.info("ORIGINAL RECENT LOSS AUDIT %s", json.dumps(audit, sort_keys=True))
                self._last_original_loss_audit = audit
        rows = self.conn.execute(
            "SELECT category,strategy,COALESCE(NULLIF(close_reason,''),'unknown'),COUNT(*),"
            "SUM(realized_net),AVG(realized_net),AVG(entry_fee+exit_fee),"
            "AVG((julianday(closed_at)-julianday(opened_at))*24),MIN(realized_net) "
            "FROM bot_competition_trades WHERE engine=? AND status='closed' AND realized_net<0 "
            "GROUP BY category,strategy,close_reason ORDER BY SUM(realized_net),COUNT(*) DESC",
            (engine,),
        ).fetchall()
        return [{"category": str(row[0] or "Other"), "strategy": str(row[1] or "unknown"),
                 "exit_type": str(row[2]), "losing_trades": int(row[3] or 0),
                 "net_loss_after_fees": round(float(row[4] or 0), 4),
                 "average_loss_after_fees": round(float(row[5] or 0), 4),
                 "average_fees_per_trade": round(float(row[6] or 0), 4),
                 "average_holding_hours": round(float(row[7]), 3) if row[7] is not None else None,
                 "worst_trade_net": round(float(row[8] or 0), 4)} for row in rows]

    def _outcome_sizing_diagnostics(self, engine: str) -> dict:
        """Compare filled size, price, probability, costs and payout limits by result."""
        rows = self.conn.execute(
            "SELECT side,contracts,entry_price,entry_fee,exit_fee,realized_net,"
            "fair_value_yes,entry_context_json,COALESCE(close_reason,'unknown') "
            "FROM bot_competition_trades WHERE engine=? AND status='closed' "
            "AND realized_net IS NOT NULL ORDER BY closed_at,id", (engine,),
        ).fetchall()
        groups: dict[str, list[dict]] = {"wins": [], "losses": [], "breakeven": []}
        for side, qty, price, entry_fee, exit_fee, net, fair_yes, raw_context, reason in rows:
            side = str(side or "yes")
            qty, price = float(qty or 0), float(price or 0)
            entry_fee, exit_fee = float(entry_fee or 0), float(exit_fee or 0)
            costs = entry_fee + exit_fee
            try:
                context = json.loads(raw_context or "{}")
            except (TypeError, ValueError):
                context = {}
            probability = ((float(fair_yes) if side == "yes" else 1.0 - float(fair_yes))
                           if fair_yes is not None else None)
            row = {
                "contracts": qty,
                "entry_price": price,
                "entry_notional": qty * price,
                "round_trip_fees": costs,
                "side_probability": probability,
                "expected_edge_at_entry": probability - price - (entry_fee / qty if qty else 0)
                if probability is not None else None,
                "maximum_net_profit_at_payout": max(0.0, qty * (1.0 - price) - costs),
                "maximum_loss_including_entry_fees": qty * price + entry_fee,
                "entry_spread": context.get("spread"),
                "visible_depth_top5": context.get(
                    "ask_depth_top5" if side == "yes" else "bid_depth_top5"
                ),
                "realized_net": float(net),
                "exit_reason": str(reason),
            }
            bucket = "wins" if float(net) > 0 else "losses" if float(net) < 0 else "breakeven"
            groups[bucket].append(row)
        report = {}
        for bucket, items in groups.items():
            def avg(field: str):
                values = [float(item[field]) for item in items if item[field] is not None]
                return round(sum(values) / len(values), 6) if values else None
            report[bucket] = {
                "trades": len(items),
                "average_contracts": avg("contracts"),
                "average_entry_price": avg("entry_price"),
                "average_entry_notional": avg("entry_notional"),
                "average_predicted_side_probability": avg("side_probability"),
                "average_expected_edge_at_entry": avg("expected_edge_at_entry"),
                "average_maximum_net_profit_at_payout": avg("maximum_net_profit_at_payout"),
                "average_maximum_loss_including_entry_fees": avg("maximum_loss_including_entry_fees"),
                "average_round_trip_fees": avg("round_trip_fees"),
                "average_entry_spread": avg("entry_spread"),
                "average_visible_depth_top5": avg("visible_depth_top5"),
                "average_realized_net": avg("realized_net"),
                "exit_reasons": dict(sorted(Counter(item["exit_reason"] for item in items).items())),
            }
        report["method"] = "all completed trades grouped by realized net; payout/loss are entry-time bounds"
        return report

    def _open_exposure_groups(self, engine: str) -> dict:
        groups: dict[str, float] = {}
        for event, category, exposure in self.conn.execute(
            "SELECT COALESCE(NULLIF(event_ticker,''),ticker),category,"
            "SUM(contracts*entry_price) FROM bot_competition_trades "
            "WHERE engine=? AND status='open' "
            "GROUP BY COALESCE(NULLIF(event_ticker,''),ticker),category", (engine,),
        ):
            groups[f"{category or 'Other'}|{event}"] = round(float(exposure or 0), 4)
        return dict(sorted(groups.items(), key=lambda item: item[1], reverse=True)[:20])

    def _recent_trade_records(self, engine: str, limit: int = 10) -> list[dict]:
        rows = self.conn.execute(
            "SELECT t.ticker,COALESCE(NULLIF(t.contract_name,''),m.title,t.ticker),t.side,"
            "t.contracts,t.entry_price,t.exit_price,t.entry_fee,t.exit_fee,t.realized_net,t.status,"
            "t.strategy,t.category,t.opened_at,t.closed_at,t.close_reason,t.fair_value_yes "
            "FROM bot_competition_trades t "
            "LEFT JOIN markets m ON m.ticker=t.ticker WHERE t.engine=? "
            "ORDER BY COALESCE(t.closed_at,t.opened_at) DESC,t.id DESC LIMIT ?",
            (engine, max(1, int(limit))),
        ).fetchall()
        return [{"ticker": str(row[0]), "contract_name": str(row[1] or row[0]),
                 "direction": str(row[2]).upper(), "contracts": round(float(row[3]), 4),
                 "entry_price": round(float(row[4]), 4),
                 "exit_price": round(float(row[5]), 4) if row[5] is not None else None,
                 "entry_fee": round(float(row[6] or 0), 4),
                 "exit_fee": round(float(row[7] or 0), 4),
                 "net_pnl_after_fees": round(float(row[8]), 4) if row[8] is not None else None,
                 "status": str(row[9]), "strategy": str(row[10]), "category": str(row[11]),
                 "opened_at": str(row[12]), "closed_at": str(row[13]) if row[13] else None,
                 "exit_reason": str(row[14] or "open"),
                 "predicted_yes_probability": round(float(row[15]), 6)
                 if row[15] is not None else None,
                 "entry_notional": round(float(row[3]) * float(row[4]), 4),
                 "max_profit_at_payout_before_exit_fees": round(
                     max(0.0, float(row[3]) * (1.0 - float(row[4])) - float(row[6] or 0)), 4),
                 "max_loss_including_entry_fee": round(
                     float(row[3]) * float(row[4]) + float(row[6] or 0), 4)}
                for row in rows]

    def _pnl_groups(self, engine: str, key: str) -> dict:
        # key is an internal allowlisted column name.
        if key not in {"category", "duration_bucket", "strategy"}:
            return {}
        return {
            str(row[0]): {"closed": int(row[1] or 0), "net_pnl": round(float(row[2] or 0), 4),
                          "wins": int(row[3] or 0), "losses": int(row[4] or 0)}
            for row in self.conn.execute(
                f"SELECT {key},COUNT(*),SUM(realized_net),SUM(realized_net>0),SUM(realized_net<0) "
                "FROM bot_competition_trades WHERE engine=? AND status='closed' GROUP BY " + key,
                (engine,),
            )
        }

    def _period_net(self, engine: str, days: int) -> float:
        return float(self.conn.execute(
            "SELECT COALESCE(SUM(realized_net),0) FROM bot_competition_trades "
            "WHERE engine=? AND status='closed' AND closed_at>=datetime('now',?)",
            (engine, f"-{int(days)} days"),
        ).fetchone()[0])

    def _max_drawdown(self, engine: str) -> float:
        rows = self.conn.execute(
            "SELECT realized_net FROM bot_competition_trades WHERE engine=? AND status='closed' "
            "ORDER BY closed_at,id", (engine,),
        )
        equity = peak = STARTING_CASH
        worst = 0.0
        for (net,) in rows:
            equity += float(net or 0.0)
            peak = max(peak, equity)
            worst = max(worst, (peak - equity) / peak if peak else 0.0)
        return round(worst, 6)

