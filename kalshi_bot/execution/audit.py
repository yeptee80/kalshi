"""Read-only audits of completed simulated trades and their forecast evidence."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict


def trade_outcome_audit(conn: sqlite3.Connection) -> dict:
    rows = conn.execute(
        "SELECT id,ts,strategy,ticker,outcome,realized_pnl,fees,details_json "
        "FROM bot_trade_outcomes WHERE mode='paper' ORDER BY ts,id"
    ).fetchall()
    if not rows:
        return {"trades": 0, "wins": 0, "losses": 0, "net_after_fees": 0.0,
                "fees": 0.0, "max_drawdown": 0.0, "loss_reasons": {},
                "entry_price_buckets": {}, "strategies": [],
                "settlement_forecast_brier": None, "market_implied_brier": None}

    reasons = Counter()
    buckets: dict[str, list[float]] = defaultdict(list)
    strategies: dict[str, list[dict]] = defaultdict(list)
    cumulative = peak = max_drawdown = 0.0
    predictions, market_probabilities, labels = [], [], []
    total_net = total_fees = 0.0
    wins = losses = 0
    for row in rows:
        net, fees = float(row["realized_pnl"] or 0.0), float(row["fees"] or 0.0)
        total_net += net
        total_fees += fees
        wins += int(net > 0)
        losses += int(net < 0)
        cumulative += net
        peak = max(peak, cumulative)
        max_drawdown = max(max_drawdown, peak - cumulative)
        try:
            details = json.loads(row["details_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            details = {}
        reason = str(details.get("loss_analysis") or
                     ("fees_eroded_gross_profit" if net < 0 and fees else
                      "net_loss_reason_unavailable" if net < 0 else "profitable_close"))
        if net < 0:
            reasons[reason] += 1
        entry = details.get("entry_contract_price")
        if entry is None:
            entry = details.get("entry_yes_price_basis")
        try:
            entry = float(entry)
        except (TypeError, ValueError):
            entry = None
        if entry is not None and 0.0 < entry < 1.0:
            bucket = ("under_50c" if entry < 0.50 else "50_to_70c" if entry < 0.70
                      else "70_to_85c" if entry < 0.85 else "85c_or_more")
            buckets[bucket].append(net)
        strategies[str(row["strategy"] or "unknown")].append({"net": net, "fee": fees})

        if str(details.get("settlement_result") or "").lower() in ("yes", "no"):
            label = 1 if details["settlement_result"] == "yes" else 0
            try:
                predicted = float(details.get("predicted_yes_probability"))
                if 0.0 <= predicted <= 1.0:
                    predictions.append((predicted, label))
            except (TypeError, ValueError):
                pass
            try:
                market_probability = float(details.get("entry_market_price"))
                if 0.0 <= market_probability <= 1.0:
                    market_probabilities.append((market_probability, label))
            except (TypeError, ValueError):
                pass

    def brier(items):
        return (sum((p - y) ** 2 for p, y in items) / len(items) if items else None)

    strategy_rows = []
    for name, sample in sorted(strategies.items()):
        net = sum(item["net"] for item in sample)
        strategy_rows.append({"strategy": name, "trades": len(sample),
                              "net_after_fees": net,
                              "fees": sum(item["fee"] for item in sample),
                              "wins": sum(item["net"] > 0 for item in sample),
                              "losses": sum(item["net"] < 0 for item in sample)})
    return {
        "trades": len(rows), "wins": wins, "losses": losses,
        "net_after_fees": total_net, "fees": total_fees,
        "max_drawdown": max_drawdown, "loss_reasons": dict(reasons),
        "entry_price_buckets": {
            name: {"trades": len(values), "net_after_fees": sum(values),
                   "mean_net": sum(values) / len(values)}
            for name, values in sorted(buckets.items())
        },
        "strategies": strategy_rows,
        "settlement_forecast_samples": len(predictions),
        "settlement_forecast_brier": brier(predictions),
        "market_implied_samples": len(market_probabilities),
        "market_implied_brier": brier(market_probabilities),
    }
