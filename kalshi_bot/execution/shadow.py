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
) -> int:
    """Resolve shadow holds when the venue publishes the market result."""
    result = str(result or "").lower()
    if result not in ("yes", "no", "void"):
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


def shadow_research_report(conn: sqlite3.Connection) -> dict:
    """Report raw and event-deduplicated counterfactual performance.

    Repeated minute snapshots and sibling contracts from one event are highly
    correlated. For the overall metric, retain only the first settled row per
    event. Strategy attribution separately retains the first row per strategy
    and event. The report never changes execution or training data.
    """
    rows = conn.execute(
        "SELECT t.id,t.strategy,t.ticker,t.side,t.entry_price,t.entry_fee,t.hold_pnl,"
        "t.market_result,t.signal_bucket,t.created_at,COALESCE(NULLIF(m.event_ticker,''),t.ticker) event_key "
        "FROM bot_shadow_trades t LEFT JOIN markets m ON m.ticker=t.ticker "
        "WHERE t.status='settled' AND t.market_result IN ('yes','no') "
        "AND t.hold_pnl IS NOT NULL AND t.entry_price IS NOT NULL "
        "ORDER BY t.created_at,t.signal_bucket,t.id"
    ).fetchall()
    if not rows:
        return {"raw_observations": 0, "deduplicated_events": 0,
                "raw_hold_net": 0.0, "deduplicated_hold_net": 0.0,
                "market_implied_brier": None, "strategies": []}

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
        strategy_report.append({"strategy": strategy, **summarize(sample_rows)})
    return {
        "raw_observations": len(rows),
        "deduplicated_events": len(event_first),
        "raw_hold_net": raw_net,
        "deduplicated_hold_net": sum(float(row["hold_pnl"]) for row in event_first.values()),
        "market_implied_brier": summarize(list(event_first.values()))["market_implied_brier"],
        "strategies": strategy_report,
    }
