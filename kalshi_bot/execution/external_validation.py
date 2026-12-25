"""Score timestamped external references against resolved paper markets."""

from __future__ import annotations

import datetime as dt
import re
import sqlite3


def _timestamp(value: str | None) -> dt.datetime | None:
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.UTC)
    except (TypeError, ValueError):
        return None


def _number(value) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _crypto_threshold(market: dict) -> tuple[str, float] | None:
    """Return only explicit, unambiguous above/below threshold contracts."""
    series = str(market.get("series_ticker") or market.get("ticker", "").split("-", 1)[0]).upper()
    if series not in ("KXBTC15M", "KXETH15M"):
        return None
    title = " ".join(str(market.get(k) or "") for k in ("title", "subtitle", "yes_sub_title", "yes_title"))
    normalized = title.lower()
    direction = "above" if re.search(r"\b(above|over|at least|greater than)\b", normalized) else (
        "below" if re.search(r"\b(below|under|at most|less than)\b", normalized) else None
    )
    if not direction:
        return None
    threshold = _number(market.get("floor_strike"))
    if threshold is None:
        threshold = _number(market.get("cap_strike"))
    if threshold is None:
        match = re.search(
            r"\b(?:above|over|at least|greater than|below|under|at most|less than)\s*\$?([0-9][0-9,]*(?:\.\d+)?)",
            title, re.I,
        )
        if match:
            try:
                threshold = float(match.group(1).replace(",", ""))
            except ValueError:
                return None
    return (direction, threshold) if threshold is not None else None


def validate_resolved_market(conn: sqlite3.Connection, market: dict, result: str) -> int:
    """Persist exact-market sportsbook Brier scores and crypto spot agreement.

    This stores observations only. It never turns external prices into an
    invented probability, nor uses post-close observations to score a signal.
    """
    result = str(result or "").lower()
    if result not in ("yes", "no"):
        return 0
    ticker = str(market.get("ticker") or "")
    if not ticker:
        return 0
    close_at = _timestamp(market.get("close_time")) or dt.datetime.now(dt.UTC)
    close_iso = close_at.isoformat()
    actual = 1.0 if result == "yes" else 0.0
    created_at = dt.datetime.now(dt.UTC).isoformat()
    inserted = 0

    refs = conn.execute(
        "SELECT observed_at,yes_probability FROM bot_sports_reference_snapshots WHERE ticker=? ORDER BY id DESC LIMIT 100",
        (ticker,),
    ).fetchall()
    eligible = [(stamp, _number(prob)) for stamp, prob in ((r["observed_at"], r["yes_probability"]) for r in refs)
                if _timestamp(stamp) is not None and _timestamp(stamp) <= close_at and _number(prob) is not None]
    if eligible:
        stamp, probability = max(eligible, key=lambda item: _timestamp(item[0]))
        if 0.0 <= probability <= 1.0:
            cur = conn.execute(
                "INSERT OR IGNORE INTO bot_external_signal_validation(source,ticker,signal_at,metric,predicted_yes,actual_result,score,details,created_at) "
                "VALUES('the_odds_api',?,?,'brier',?,?,?,?,?)",
                (ticker, stamp, probability, result, (probability - actual) ** 2,
                 "Exact ticker reference; Brier score; snapshot at or before close", created_at),
            )
            inserted += cur.rowcount

    threshold = _crypto_threshold(market)
    if threshold:
        asset = "BTC" if str(market.get("series_ticker") or ticker.split("-", 1)[0]).upper() == "KXBTC15M" else "ETH"
        rows = conn.execute(
            "SELECT source,candle_ts,close FROM bot_external_candles WHERE asset=? AND candle_ts<=? AND candle_ts>=? "
            "ORDER BY candle_ts DESC",
            (asset, int(close_at.timestamp()), int(close_at.timestamp()) - 120),
        ).fetchall()
        seen_sources = set()
        direction, strike = threshold
        for row in rows:
            source = str(row["source"])
            if source in seen_sources:
                continue
            seen_sources.add(source)
            spot = float(row["close"])
            predicted_yes = 1.0 if (spot >= strike if direction == "above" else spot <= strike) else 0.0
            cur = conn.execute(
                "INSERT OR IGNORE INTO bot_external_signal_validation(source,ticker,signal_at,metric,predicted_yes,actual_result,score,details,created_at) "
                "VALUES(?,?,?,'accuracy',?,?,?,?,?)",
                (source, ticker, dt.datetime.fromtimestamp(int(row["candle_ts"]), dt.UTC).isoformat(),
                 predicted_yes, result, float(predicted_yes == actual),
                 f"Exact BTC/ETH 15m threshold classification; spot={spot:g}; strike={strike:g}; close={close_iso}",
                 created_at),
            )
            inserted += cur.rowcount
    conn.commit()
    return inserted


def validation_summary(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT source,metric,COUNT(*) AS samples,AVG(score) AS average_score "
        "FROM bot_external_signal_validation GROUP BY source,metric ORDER BY source,metric"
    ).fetchall()
    return [dict(row) for row in rows]
