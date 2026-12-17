"""Original-only paper validation. No network, credentials, orders or Railway.

Use --backup with a local exported SQLite database; the source is opened
read-only and copied into an automatically removed temporary database.
Use --candles with public market/candlestick captures from the Kalshi API.
Historical quotes have no executable size; replay is explicitly quote-only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile

from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.execution import state
from kalshi_bot.execution.competition import CompetitionArena, ORIGINAL_POSITION_CAP_DOLLARS
from kalshi_bot.strategies.base import Context, MarketState
from kalshi_bot.strategies.cross_market_candles import CrossMarketCandles, CrossMarketCandleEarlyResearch


def audit_backup(path: Path) -> dict:
    """Use a consistent read-only snapshot; never migrate the original DB."""
    if not path.is_file():
        raise FileNotFoundError(path)
    with tempfile.TemporaryDirectory(prefix="original-offline-") as directory:
        copy = Path(directory) / "copy.db"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            # Refuse an unrelated SQLite file rather than silently make a new account.
            if not source.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                  "AND name='bot_competition_accounts'").fetchone():
                raise ValueError("Not an Original Champion competition database")
            if not source.execute("SELECT 1 FROM bot_competition_accounts "
                                  "WHERE engine='original_champion'").fetchone():
                raise ValueError("Original Champion account is missing")
            with closing(sqlite3.connect(copy)) as destination:
                source.backup(destination)
        with closing(state.connect(copy)) as conn:
            arena = CompetitionArena(conn, active_engines=("original_champion",))
            account = dict(conn.execute("SELECT cash,realized_net,fees_paid FROM "
                                        "bot_competition_accounts WHERE engine='original_champion'").fetchone())
            counts = dict(conn.execute(
                "SELECT COUNT(*) closed, SUM(CASE WHEN realized_net>0 THEN 1 ELSE 0 END) wins, "
                "SUM(CASE WHEN realized_net<0 THEN 1 ELSE 0 END) losses "
                "FROM bot_competition_trades WHERE engine='original_champion' AND status='closed'").fetchone())
            return {"mode": "offline_copy_read_only_source", "account": account, "closed_trades": counts,
                    "tail_seller_streak": arena._loss_streak("original_champion", "tail_seller"),
                    "tail_seller_recovery": arena._original_loss_recovery_holdout("tail_seller"),
                    "candles_recovery": arena._original_loss_recovery_holdout("cross_market_candles"),
                    "tail_seller_replay": arena._original_tail_seller_shadow_replay()}


def _number(obj: dict, name: str):
    value = obj.get(name + "_dollars", obj.get(name))
    try:
        return float(value) if value is not None else None
    except (ValueError, TypeError):
        return None


def _timestamp(value: str) -> int:
    return int(dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())


def replay_candles(captures: list[dict], *, early_research: bool = False) -> dict:
    """Exact Original four-minute strategy, sampled at completed minute closes.

    First qualifying strategy signal per shared 15m interval is selected before
    looking at settlement; no fake orderbook depth, no real or simulated orders.
    Compare holding against an illustrative 8c defensive exit; a quote is not
    proof it would fill. Both models include rounded order fees and slippage.
    """
    windows = defaultdict(dict)
    for capture in captures:
        m = capture["market"]
        close = _timestamp(m["close_time"])
        ticker = m["ticker"]
        bars = {}
        for row in capture.get("candlesticks", []):
            stamp = int(row["end_period_ts"])
            if stamp <= close - 60 and stamp >= close - 900:
                bars[stamp] = row
        if bars:
            windows[close][ticker] = (capture, bars)
    strategy = CrossMarketCandleEarlyResearch() if early_research else CrossMarketCandles()
    strategy.exact_lookback = True
    examples = []
    checked = 0
    for close, assets in sorted(windows.items()):
        if len(assets) < 2:
            continue
        selected = None
        for stamp in range(close - 600, close - 59, 60):
            context = {}
            for ticker, (capture, bars) in assets.items():
                context[ticker] = [
                    {"end_ts": t - 60, "period_minutes": 1, "close": price,
                     "event_ticker": capture["market"]["event_ticker"],
                     "series_ticker": capture["series"]}
                    for t, bar in sorted(bars.items()) if t <= stamp
                    and (price := _number(bar.get("price", {}), "close")) is not None
                ]
            candidates = []
            for ticker, (capture, bars) in sorted(assets.items()):
                if stamp not in bars:
                    continue
                bar = bars[stamp]
                bid = _number(bar.get("yes_bid", {}), "close")
                ask = _number(bar.get("yes_ask", {}), "close")
                if bid is None or ask is None or not 0 <= bid <= ask <= 1:
                    continue
                checked += 1
                m = capture["market"]
                market = MarketState(ticker, dt.datetime.fromtimestamp(stamp, dt.UTC), bid, ask,
                                     _number(bar.get("price", {}), "close"),
                                     meta={"event_ticker": m["event_ticker"], "series_ticker": capture["series"],
                                           "_paper_category": "Crypto", "_paper_market_type": "15_minute",
                                           "close_time": m["close_time"]})
                for signal in strategy.generate_signals(market, Context(market_candles=context)):
                    price = ask if signal.side == "yes" else 1 - bid
                    fill = price + .01
                    if not 0 < fill < 1:
                        continue
                    probability = signal.fair_value if signal.side == "yes" else 1 - signal.fair_value
                    edge = probability - fill - taker_fee(fill, 1)
                    if early_research or edge > 0:
                        candidates.append((edge, ticker, signal.side, fill))
            if candidates:
                # Selection is based only on information available at this minute.
                selected = max(candidates, key=lambda x: (x[0], x[1]))
                break
        if selected is None:
            continue
        _, ticker, side, fill = selected
        capture, bars = assets[ticker]
        result = capture["market"].get("result")
        settlement = capture["market"].get("settlement_ts")
        try:
            resolved_at = _timestamp(settlement) if settlement else None
        except (ValueError, TypeError):
            resolved_at = None
        if (result not in {"yes", "no"} or resolved_at is None
                or resolved_at < close or resolved_at > int(dt.datetime.now(dt.UTC).timestamp())):
            continue
        # Explicitly one contract: historical candles do not establish depth.
        hold = float(result == side) - fill - taker_fee(fill, 1) - .01
        stop = hold
        triggered = False
        for t, bar in sorted(bars.items()):
            if t <= stamp or t >= close:
                continue
            opposite = _number(bar.get("yes_bid" if side == "yes" else "yes_ask", {}), "close")
            if opposite is None:
                continue
            exit_price = max(0, (opposite if side == "yes" else 1 - opposite) - .01)
            if not 0 < exit_price < 1:
                continue
            net = exit_price - fill - taker_fee(fill, 1) - taker_fee(exit_price, 1) - .01
            if net <= -.08:
                stop, triggered = net, True
                break
        examples.append({"ticker": ticker, "window_close": close, "entry_time": stamp,
                         "side": side, "entry_fill": fill, "settlement_time": resolved_at, "hold_net": hold,
                         "defensive_net": stop, "stop_triggered": triggered})
    split = len(examples) * 7 // 10
    holdout = examples[split:]
    training = [row for row in examples[:split] if holdout and row["settlement_time"] < holdout[0]["entry_time"]]
    def measure(rows):
        return {"events": len(rows), "wins": sum(r["hold_net"] > 0 for r in rows),
                "losses": sum(r["hold_net"] < 0 for r in rows),
                "hold_net": round(sum(r["hold_net"] for r in rows), 4),
                "defensive_net": round(sum(r["defensive_net"] for r in rows), 4),
                "stop_triggers": sum(r["stop_triggered"] for r in rows)}
    return {"mode": "historical_quote_only_not_paper_fills", "market_captures": len(captures), "strategy": strategy.name,
            "windows_with_sibling_bars": sum(len(a) >= 2 for a in windows.values()),
            "quote_evaluations": checked, "training": measure(training),
            "holdout": measure(holdout), "total": measure(examples),
            "position_cap_dollars": ORIGINAL_POSITION_CAP_DOLLARS,
            "promotion": "none; quote-only research is not independent execution validation",
            "examples": examples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backup", type=Path)
    group.add_argument("--candles", type=Path)
    parser.add_argument("--early-research", action="store_true", help="quote-only pre-fee momentum observations")
    args = parser.parse_args()
    if args.backup and args.early_research:
        parser.error("--early-research requires --candles")
    report = audit_backup(args.backup) if args.backup else replay_candles(
        json.loads(args.candles.read_text()), early_research=args.early_research)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
