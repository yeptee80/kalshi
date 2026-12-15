
"""Kalshi market collection and 15-minute market discovery.

Commands:
    python -m kalshi_bot.data.collector snapshot
    python -m kalshi_bot.data.collector discover-15m
    python -m kalshi_bot.data.collector backfill
    python -m kalshi_bot.data.collector backfill-historical

Public market data only. No real-money orders.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import datetime as dt
import json
import sqlite3
from collections import Counter

from kalshi_bot.api.client import KalshiClient
from kalshi_bot.data.store import connect, dollars, encode_market_payload
from kalshi_bot.execution import state


WEATHER_SERIES = [
    "KXHIGHNY",
    "KXHIGHCHI",
    "KXHIGHMIA",
    "KXHIGHAUS",
    "KXHIGHDEN",
    "KXHIGHLAX",
    "KXHIGHPHIL",
]

ECON_SERIES = [
    "KXFED",
    "KXCPIYOY",
    "KXCPI",
    "KXPAYROLLS",
    "KXU3",
]

TARGET_SERIES = WEATHER_SERIES + ECON_SERIES

HIST_ECON_SERIES = ECON_SERIES + [
    "KXGDP",
    "KXJOBLESS",
]

WORLD_SERIES = [
    "KXVENEZDEFACTO",
    "KXISRAELPM",
    "KXNEXTNATOSECGEN",
    "KXPRESTAIWAN",
    "KXTAIWANLVL4",
    "KXUKRAINEEU",
    "KXZELENSKYPUTIN",
    "KXIRANDEMOCRACY",
]

SPORTS_CULTURE_SERIES = [
    "KXMLBGAME",
    "KXWNBAGAME",
    "KXATPMATCH",
    "KXUFCFIGHT",
    "KXNETFLIXRANKMOVIE",
    "KXALBUMEQUIV",
    "KXAPRPOTUS",
    "KXTRUTHSOCIAL",
]

CRYPTO_WORDS = (
    "bitcoin",
    "btc",
    "ethereum",
    "ether",
    "eth",
    "solana",
    "sol",
    "crypto",
)

SPORTS_SERIES_PREFIXES = (
    "KXNBA", "KXNFL", "KXMLB", "KXNHL", "KXWNBA", "KXNCAAB",
    "KXNCAAF", "KXATP", "KXWTA", "KXUFC", "KXMMA", "KXEPL",
    "KXMLS", "KXSOCCER", "KXCRICKET", "KXTENNIS",
)


def sports_market_kind(market: dict, series: dict | None = None) -> str | None:
    """Classify supported sports contracts without assuming a fair value."""
    text = _market_text(market)
    series_ticker = str((series or {}).get("ticker") or market.get("series_ticker") or "").upper()
    series_title = _series_text(series or {})
    combined = f"{text} {series_ticker.lower()} {series_title}"
    looks_sports = (
        str((series or {}).get("category") or market.get("category") or "").lower() == "sports"
        or series_ticker.startswith(SPORTS_SERIES_PREFIXES)
    )
    if not looks_sports:
        return None
    if any(word in combined for word in (
        "player prop", "player points", "player rebounds", "player assists",
        "player threes", "player strikeouts", "player passing", "player rushing",
        "player receiving", "player shots", "player goals", "player saves",
        "player to score", "player scorer", "player touchdowns",
    )):
        return "player_prop"
    if any(word in combined for word in ("alternate spread", "alt spread", "altspread", "alternative spread")):
        return "alternative_spread"
    if any(word in combined for word in ("spread", "run line", "puck line", "point line")):
        return "spread"
    if any(word in combined for word in ("alternate total", "alternate totals", "alternative total", "alternative totals", "alt total", "alttotal")):
        return "alternative_total"
    if any(word in combined for word in ("total", "over/under", "over under", "over ", "under ")):
        return "total"
    if any(word in combined for word in ("moneyline", "money line", "game winner", "match winner", "to win")):
        return "moneyline"
    if series_ticker.endswith(("GAME", "FIGHT", "MATCH")):
        return "moneyline"
    return None

FIFTEEN_MINUTE_WORDS = (
    "15 minute",
    "15-minute",
    "15 min",
    "15min",
    "15m",
    "quarter hour",
    "quarter-hour",
)
FIFTEEN_MINUTE_PATTERN = re.compile(r"\b(?:15|fifteen)[ _-]*(?:minutes?|mins?|m)\b", re.I)
REQUIRED_FIFTEEN_MINUTE_SERIES = {"KXBTC15M", "KXETH15M", "KXSOL15M", "KXZEC15M"}


def is_fifteen_minute_series(series: dict) -> bool:
    ticker = str(series.get("ticker") or "").upper()
    return (ticker in REQUIRED_FIFTEEN_MINUTE_SERIES
            or ticker.endswith("15M")
            or any(FIFTEEN_MINUTE_PATTERN.search(str(series.get(k) or ""))
                   for k in ("title", "frequency")))


def _iso_to_ts(iso: str | None) -> int | None:
    if not iso:
        return None
    try:
        return int(
            dt.datetime.fromisoformat(
                iso.replace("Z", "+00:00")
            ).timestamp()
        )
    except (ValueError, TypeError):
        return None


def _market_close_ts(market: dict) -> int | None:
    """Resolve Kalshi's documented and legacy close-time aliases."""
    return _iso_to_ts(
        market.get("close_time") or market.get("expected_expiration_time")
        or market.get("expiration_time") or market.get("latest_expiration_time")
    )


def _duration_minutes(market: dict) -> float | None:
    """Duration between market open and close, if known."""
    start = _iso_to_ts(market.get("open_time"))
    end = _market_close_ts(market)

    if start is None or end is None or end <= start:
        return None

    return (end - start) / 60.0


def _market_text(market: dict) -> str:
    fields = (
        "ticker",
        "event_ticker",
        "title",
        "subtitle",
        "yes_sub_title",
        "no_sub_title",
    )
    return " ".join(
        str(market.get(field) or "")
        for field in fields
    ).lower()


def _series_text(series: dict) -> str:
    return " ".join(
        str(series.get(field) or "")
        for field in (
            "ticker",
            "title",
            "category",
            "frequency",
        )
    ).lower()


def is_crypto_market(market: dict) -> bool:
    text = _market_text(market)
    return any(word in text for word in CRYPTO_WORDS)


def is_fifteen_minute_market(
    market: dict,
    series: dict | None = None,
) -> bool:
    """Find explicitly labeled 15-minute markets.

    Opening-to-closing duration is not used by itself:
    some markets open well before their 15-minute
    observation window.
    """
    text = _market_text(market)

    if series:
        text += " " + _series_text(series)

    return any(
        word in text
        for word in FIFTEEN_MINUTE_WORDS
    )


def upsert_market(
    conn: sqlite3.Connection,
    m: dict,
    series_ticker: str,
) -> None:
    conn.execute(
        """INSERT INTO markets (
            ticker, event_ticker, series_ticker,
            title, subtitle, market_type,
            strike_type, floor_strike, cap_strike,
            open_time, close_time, expiration_time,
            status, result, last_price, volume,
            open_interest, liquidity, raw
        )
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(ticker) DO UPDATE SET
            status=excluded.status,
            result=excluded.result,
            open_time=excluded.open_time,
            close_time=excluded.close_time,
            expiration_time=excluded.expiration_time,
            last_price=excluded.last_price,
            volume=excluded.volume,
            open_interest=excluded.open_interest,
            liquidity=excluded.liquidity,
            raw=excluded.raw,
            fetched_at=datetime('now')
        WHERE markets.raw IS NOT excluded.raw
           OR markets.status IS NOT excluded.status
           OR markets.result IS NOT excluded.result
           OR markets.open_time IS NOT excluded.open_time
           OR markets.close_time IS NOT excluded.close_time
           OR markets.expiration_time IS NOT excluded.expiration_time
           OR markets.last_price IS NOT excluded.last_price
           OR markets.volume IS NOT excluded.volume
           OR markets.open_interest IS NOT excluded.open_interest
           OR markets.liquidity IS NOT excluded.liquidity""",
        (
            m["ticker"],
            m.get("event_ticker"),
            series_ticker,
            m.get("title"),
            m.get("yes_sub_title") or m.get("subtitle"),
            m.get("market_type"),
            m.get("strike_type"),
            m.get("floor_strike"),
            m.get("cap_strike"),
            m.get("open_time"),
            (m.get("close_time") or m.get("expected_expiration_time")
             or m.get("expiration_time") or m.get("latest_expiration_time")),
            (m.get("expiration_time") or m.get("latest_expiration_time")),
            m.get("status"),
            m.get("result"),
            dollars(
                m.get("last_price_dollars")
                or m.get("last_price")
            ),
            float(
                m.get("volume_fp")
                or m.get("volume")
                or 0
            ),
            float(
                m.get("open_interest_fp")
                or m.get("open_interest")
                or 0
            ),
            (
                dollars(m.get("liquidity_dollars"))
                if m.get("liquidity_dollars")
                else m.get("liquidity")
            ),
            encode_market_payload(m),
        ),
    )


async def collect_markets(
    client: KalshiClient,
    conn: sqlite3.Connection,
    series_ticker: str,
    status: str | None = None,
) -> list[dict]:
    """Collect and store markets from one series."""
    out = []
    cursor = None

    while True:
        response = await client.get_markets(
            series_ticker=series_ticker,
            status=status,
            limit=1000,
            cursor=cursor,
        )

        markets = response.get("markets", [])

        for market in markets:
            upsert_market(
                conn, market, series_ticker
            )

        out.extend(markets)
        cursor = response.get("cursor")

        if not cursor or not markets:
            break

    conn.commit()
    return out


async def discover_fifteen_minute_markets(
    client: KalshiClient,
    conn: sqlite3.Connection | None = None,
    max_pages: int = 1000,
    include_supported_sports: bool = False,
) -> list[dict]:
    """Discover explicitly labeled 15-minute markets.

    Scans paginated open markets across categories, then explicitly queries
    every catalog series identified as 15-minute (including the original
    KXBTC15M/KXETH15M series). Targeted series queries recover short-dated
    markets even when global pagination/filter ordering would miss them.
    """
    found = {}
    cursor = None
    pages = 0

    series_error = None
    try:
        series_list = await client.get_series_list()
    except Exception as exc:
        series_error = type(exc).__name__
        print(f"Series lookup unavailable ({series_error}); using global market scan only.", flush=True)
        series_list = []

    series_lookup = {
        s.get("ticker"): s
        for s in series_list
        if s.get("ticker")
    }

    seen_cursors = set()
    observed: dict[str, dict] = {}
    rejection_reasons = Counter()
    now_ts = int(dt.datetime.now(dt.UTC).timestamp())
    close_window_pages = 0
    close_window_markets = 0
    # Restore the original scanner's efficient all-category short-market lane.
    # The close-time window is intentionally not combined with status=open;
    # Kalshi's API can omit markets when those filters are combined.
    close_cursor = None
    close_seen_cursors = set()
    for _ in range(max_pages):
        response = await client.get_markets(
            min_close_ts=now_ts,
            max_close_ts=now_ts + 15 * 60,
            limit=1000,
            cursor=close_cursor,
        )
        batch = response.get("markets", [])
        close_window_pages += 1
        close_window_markets += len(batch)
        for market in batch:
            ticker = market.get("ticker")
            if ticker:
                observed[ticker] = market
            else:
                rejection_reasons["missing_ticker"] += 1
        next_cursor = response.get("cursor")
        if not next_cursor or not batch:
            close_cursor = None
            break
        if next_cursor in close_seen_cursors:
            rejection_reasons["repeated_close_window_cursor"] += 1
            break
        close_seen_cursors.add(next_cursor)
        close_cursor = next_cursor
    close_window_page_limit_hit = bool(close_cursor)

    # Capture upcoming/opening-soon markets into a persistent watchlist. These
    # rows are observations only and never reach the paper executor until open.
    upcoming_pages = 0
    upcoming_cursor = None
    upcoming_seen_cursors = set()
    for _ in range(min(max_pages, 3)):
        response = await client.get_markets(
            status="unopened", limit=1000, cursor=upcoming_cursor,
        )
        batch = response.get("markets", [])
        upcoming_pages += 1
        for market in batch:
            ticker = market.get("ticker")
            if ticker:
                observed[ticker] = market
            else:
                rejection_reasons["missing_ticker"] += 1
        next_cursor = response.get("cursor")
        if not next_cursor or not batch:
            upcoming_cursor = None
            break
        if next_cursor in upcoming_seen_cursors:
            rejection_reasons["repeated_upcoming_cursor"] += 1
            upcoming_cursor = None
            break
        upcoming_seen_cursors.add(next_cursor)
        upcoming_cursor = next_cursor
    upcoming_page_limit_hit = bool(upcoming_cursor)

    while pages < max_pages:
        response = await client.get_markets(
            status="open",
            limit=1000,
            cursor=cursor,
        )

        markets = response.get("markets", [])
        pages += 1

        for market in markets:
            ticker = market.get("ticker")
            if not ticker:
                rejection_reasons["missing_ticker"] += 1
                continue
            observed[ticker] = market

        cursor = response.get("cursor")

        if not cursor or not markets:
            cursor = None
            break
        if cursor in seen_cursors:
            rejection_reasons["repeated_cursor"] += 1
            cursor = None
            break
        seen_cursors.add(cursor)

    global_page_limit_hit = bool(cursor)

    # Restore the original bot's series-first discovery lane. This targets
    # series identified by catalog metadata plus the known BTC/ETH 15m series.
    short_series = set(REQUIRED_FIFTEEN_MINUTE_SERIES)
    short_series.update(ticker for ticker, series in series_lookup.items()
                        if is_fifteen_minute_series(series))
    targeted_series = set(short_series)
    if include_supported_sports:
        targeted_series.update(
            ticker for ticker, series in series_lookup.items()
            if str(series.get("category") or "").lower() == "sports"
            or ticker.upper().startswith(SPORTS_SERIES_PREFIXES)
        )
    targeted_pages = 0
    targeted_series_counts = {}
    for series_ticker in sorted(targeted_series):
        cursor = None
        seen_series_cursors = set()
        for _ in range(max_pages):
            response = await client.get_markets(series_ticker=series_ticker, status="open",
                                                limit=1000, cursor=cursor)
            batch = response.get("markets", [])
            targeted_pages += 1
            targeted_series_counts[series_ticker] = targeted_series_counts.get(series_ticker, 0) + len(batch)
            for market in batch:
                ticker = market.get("ticker")
                if ticker:
                    observed[ticker] = market
                else:
                    rejection_reasons["missing_ticker"] += 1
            next_cursor = response.get("cursor")
            if not next_cursor or not batch:
                cursor = None
                break
            if next_cursor in seen_series_cursors:
                rejection_reasons["repeated_series_cursor"] += 1
                break
            seen_series_cursors.add(next_cursor)
            cursor = next_cursor
        else:
            rejection_reasons["targeted_series_page_limit"] += 1

    # Targeted upcoming queries guarantee that a pre-open contract in a
    # short-duration series is not lost behind unrelated unopened markets.
    targeted_upcoming_pages = 0
    targeted_upcoming_series_counts = {}
    for series_ticker in sorted(short_series):
        response = await client.get_markets(
            series_ticker=series_ticker, status="unopened", limit=1000,
        )
        batch = response.get("markets", [])
        targeted_upcoming_pages += 1
        targeted_upcoming_series_counts[series_ticker] = len(batch)
        for market in batch:
            ticker = market.get("ticker")
            if ticker:
                observed[ticker] = market
            else:
                rejection_reasons["missing_ticker"] += 1

    total_discovered = len(observed)
    classified = {}
    upcoming = {}
    now_ts = int(dt.datetime.now(dt.UTC).timestamp())
    for ticker, market in observed.items():
        series_ticker = str(market.get("series_ticker") or ticker.split("-")[0])
        series = series_lookup.get(series_ticker, {})
        market["series_ticker"] = series_ticker
        is_short = (series_ticker.upper() in REQUIRED_FIFTEEN_MINUTE_SERIES
                    or is_fifteen_minute_market(market, series)
                    or _duration_minutes(market) == 15)
        sports_kind = sports_market_kind(market, series) if include_supported_sports else None
        if not is_short and sports_kind is None:
            rejection_reasons["not_short_interval_or_supported_sports"] += 1
            continue
        classified[ticker] = market
        market["_paper_category"] = series.get("category") or market.get("category")
        if sports_kind:
            market["_paper_market_type"] = sports_kind
        else:
            market["_paper_market_type"] = "15_minute"
        status = str(market.get("status") or "open").lower()
        open_ts = _iso_to_ts(market.get("open_time"))
        preopen = status in ("unopened", "initialized", "pending") or (
            status in ("open", "active") and open_ts is not None and open_ts > now_ts
        )
        close_ts = _market_close_ts(market)
        if preopen and (close_ts is None or close_ts > now_ts):
            upcoming[ticker] = market
            if conn is not None:
                state.record_upcoming_market(conn, market)
            continue
        if status not in ("open", "active"):
            rejection_reasons["not_open"] += 1
            continue
        if close_ts is not None and close_ts <= now_ts:
            rejection_reasons["expired_or_closing"] += 1
            continue
        market["_paper_newly_opened"] = bool(
            (conn is not None and state.mark_upcoming_market_open(conn, ticker))
            or (open_ts is not None and 0 <= now_ts - open_ts <= 10 * 60)
        )
        found[ticker] = market
        if conn is not None:
            upsert_market(conn, market, series_ticker)

    # Apply identical filters to global and targeted results.
    filtered_count = len(classified)
    eligible = {}
    for ticker, market in found.items():
        status = str(market.get("status") or "open").lower()
        close_ts = _market_close_ts(market)
        if status in ("open", "active") and not (close_ts is not None and close_ts <= int(dt.datetime.now(dt.UTC).timestamp())):
            eligible[ticker] = market
    found = eligible

    if conn is not None:
        conn.commit()

    results = list(found.values())

    results.sort(
        key=lambda m: (
            not bool(m.get("_paper_newly_opened")),
            m.get("_paper_market_type") != "15_minute",
            not is_crypto_market(m),
            -(float(
                m.get("volume_fp")
                or m.get("volume")
                or 0
            )),
        )
    )

    print(
        f"Discovery: unique={total_discovered} open_market_pages={pages} targeted_series_pages={targeted_pages} upcoming_pages={upcoming_pages}"
    )
    print(f"Filtered={filtered_count} eligible={len(results)} upcoming={len(upcoming)} rejected={dict(rejection_reasons)}")

    if global_page_limit_hit:
        print(
            "Warning: page limit reached; "
            "discovery may be incomplete."
        )

    crypto_count = sum(
        is_crypto_market(m)
        for m in results
    )
    btc_count = sum("btc" in _market_text(m) or "bitcoin" in _market_text(m) for m in results)
    eth_count = sum("eth" in _market_text(m) or "ethereum" in _market_text(m) for m in results)

    print(
        f"Crypto candidates: {crypto_count}"
    )
    print(
        f"Other candidates: "
        f"{len(results) - crypto_count}"
    )
    print(f"BTC/Bitcoin candidates: {btc_count}; ETH/Ethereum candidates: {eth_count}")

    report = {"total_discovered": total_discovered, "filtered": filtered_count,
              "eligible": len(results), "rejection_reasons": dict(rejection_reasons),
              "global_pages": pages, "targeted_series_pages": targeted_pages,
              "close_window_pages": close_window_pages,
              "close_window_markets": close_window_markets,
              "close_window_page_limit_hit": close_window_page_limit_hit,
              "targeted_series_count": len(targeted_series),
              "targeted_series_counts": targeted_series_counts,
              "upcoming_pages": upcoming_pages,
              "targeted_upcoming_pages": targeted_upcoming_pages,
              "targeted_upcoming_series_counts": targeted_upcoming_series_counts,
              "upcoming_page_limit_hit": upcoming_page_limit_hit,
              "upcoming_markets": len(upcoming),
              "newly_opened_markets": sum(bool(m.get("_paper_newly_opened")) for m in results),
              "page_limit_hit": global_page_limit_hit or close_window_page_limit_hit or upcoming_page_limit_hit,
              "series_lookup_error": series_error,
              "category_counts": dict(Counter(m.get("_paper_category") or "Uncategorized" for m in observed.values()))}
    try:
        client.last_market_discovery_report = report
    except Exception:
        pass

    for market in results[:50]:
        category = (
            "CRYPTO"
            if is_crypto_market(market)
            else "OTHER"
        )

        print(
            f"[{category}] "
            f"{market.get('ticker')} | "
            f"{market.get('title', '')}"
        )

    return results


async def collect_candles(
    client: KalshiClient,
    conn: sqlite3.Connection,
    series_ticker: str,
    market: dict,
    period_minutes: int = 60,
) -> int:
    open_ts = _iso_to_ts(
        market.get("open_time")
    )
    close_ts = _market_close_ts(market)

    if not open_ts or not close_ts:
        return 0

    now_ts = int(
        dt.datetime.now(dt.UTC).timestamp()
    )
    end = min(close_ts, now_ts)

    try:
        candles = await client.get_candlesticks(
            series_ticker,
            market["ticker"],
            open_ts,
            end,
            period_minutes,
        )
    except Exception:
        return 0

    rows = []

    for candle in candles:
        price = candle.get("price", {})

        rows.append((
            market["ticker"],
            period_minutes,
            candle["end_period_ts"],
            dollars(price.get("open_dollars")),
            dollars(price.get("high_dollars")),
            dollars(price.get("low_dollars")),
            dollars(price.get("close_dollars")),
            dollars(price.get("mean_dollars")),
            dollars(
                (candle.get("yes_bid") or {})
                .get("close_dollars")
            ),
            dollars(
                (candle.get("yes_ask") or {})
                .get("close_dollars")
            ),
            float(
                candle.get("volume_fp")
                or candle.get("volume")
                or 0
            ),
            float(
                candle.get("open_interest_fp")
                or candle.get("open_interest")
                or 0
            ),
        ))

    conn.executemany(
        """INSERT OR REPLACE INTO candles (
            market_ticker, period_minutes, end_ts,
            open, high, low, close, mean,
            yes_bid_close, yes_ask_close,
            volume, open_interest
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        rows,
    )

    conn.commit()
    return len(rows)


async def backfill(
    series_list: list[str],
    days: int,
    period_minutes: int = 60,
    max_markets: int | None = None,
    requests_per_second: float = 8.0,
) -> None:
    conn = connect()
    conn.execute("PRAGMA busy_timeout=30000")

    client = KalshiClient(
        requests_per_second=requests_per_second
    )

    cutoff = (
        dt.datetime.now(dt.UTC)
        - dt.timedelta(days=days)
    )

    try:
        for series_ticker in series_list:
            markets = await collect_markets(
                client, conn, series_ticker
            )

            recent = [
                m for m in markets
                if (
                    _market_close_ts(m) or 0
                ) >= cutoff.timestamp()
            ]

            print(
                f"{series_ticker}: "
                f"{len(recent)} recent markets"
            )

            if (
                max_markets is not None
                and len(recent) > max_markets
            ):
                recent.sort(
                    key=lambda m: (
                        m.get("close_time") or ""
                    ),
                    reverse=True,
                )
                recent = recent[:max_markets]

            count = 0

            for market in recent:
                count += await collect_candles(
                    client,
                    conn,
                    series_ticker,
                    market,
                    period_minutes,
                )

            print(
                f"{series_ticker}: "
                f"{count} candles stored"
            )
    finally:
        await client.aclose()
        conn.close()


async def collect_historical_markets(
    client: KalshiClient,
    conn: sqlite3.Connection,
    series_ticker: str,
) -> list[dict]:
    out = []
    cursor = None

    while True:
        response = (
            await client.get_historical_markets(
                series_ticker=series_ticker,
                limit=1000,
                cursor=cursor,
            )
        )

        markets = response.get("markets", [])

        for market in markets:
            upsert_market(
                conn, market, series_ticker
            )

        out.extend(markets)
        cursor = response.get("cursor")

        if not cursor or not markets:
            break

    conn.commit()
    return out


async def collect_historical_candles(
    client: KalshiClient,
    conn: sqlite3.Connection,
    market: dict,
    period_minutes: int = 60,
) -> int:
    open_ts = _iso_to_ts(
        market.get("open_time")
    )
    close_ts = _market_close_ts(market)

    if not open_ts or not close_ts:
        return 0

    rows = []
    step = period_minutes * 60 * 4900

    for chunk_start in range(
        open_ts, close_ts, step
    ):
        chunk_end = min(
            chunk_start + step, close_ts
        )

        try:
            candles = (
                await client.get_historical_candlesticks(
                    market["ticker"],
                    chunk_start,
                    chunk_end,
                    period_minutes,
                )
            )
        except Exception:
            continue

        for candle in candles:
            price = candle.get("price", {})
            bid = candle.get("yes_bid") or {}
            ask = candle.get("yes_ask") or {}

            rows.append((
                market["ticker"],
                period_minutes,
                candle["end_period_ts"],
                dollars(
                    price.get("open_dollars")
                    or price.get("open")
                ),
                dollars(
                    price.get("high_dollars")
                    or price.get("high")
                ),
                dollars(
                    price.get("low_dollars")
                    or price.get("low")
                ),
                dollars(
                    price.get("close_dollars")
                    or price.get("close")
                ),
                dollars(
                    price.get("mean_dollars")
                    or price.get("mean")
                ),
                dollars(
                    bid.get("close_dollars")
                    or bid.get("close")
                ),
                dollars(
                    ask.get("close_dollars")
                    or ask.get("close")
                ),
                float(
                    candle.get("volume_fp")
                    or candle.get("volume")
                    or 0
                ),
                float(
                    candle.get("open_interest_fp")
                    or candle.get("open_interest")
                    or 0
                ),
            ))

    conn.executemany(
        """INSERT OR REPLACE INTO candles (
            market_ticker, period_minutes, end_ts,
            open, high, low, close, mean,
            yes_bid_close, yes_ask_close,
            volume, open_interest
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        rows,
    )

    conn.commit()
    return len(rows)


async def backfill_historical(
    series_list: list[str],
    days: int | None = None,
    period_minutes: int = 60,
    max_markets: int | None = None,
    requests_per_second: float = 8.0,
) -> None:
    conn = connect()
    conn.execute("PRAGMA busy_timeout=30000")

    client = KalshiClient(
        requests_per_second=requests_per_second
    )

    try:
        cutoff = await client.get_historical_cutoff()
        print(
            f"Historical tier cutoff: {cutoff}"
        )

        min_close = (
            (
                dt.datetime.now(dt.UTC)
                - dt.timedelta(days=days)
            ).timestamp()
            if days else 0
        )

        for series_ticker in series_list:
            markets = (
                await collect_historical_markets(
                    client, conn, series_ticker
                )
            )

            settled = [
                m for m in markets
                if m.get("result") in (
                    "yes", "no"
                )
                and (
                    _market_close_ts(m) or 0
                ) >= min_close
            ]

            if (
                max_markets is not None
                and len(settled) > max_markets
            ):
                settled.sort(
                    key=lambda m: (
                        m.get("close_time") or ""
                    ),
                    reverse=True,
                )
                settled = settled[:max_markets]

            count = 0

            for market in settled:
                count += (
                    await collect_historical_candles(
                        client,
                        conn,
                        market,
                        period_minutes,
                    )
                )

            print(
                f"{series_ticker}: "
                f"{count} historical candles stored"
            )
    finally:
        await client.aclose()
        conn.close()


async def snapshot() -> None:
    conn = connect()
    client = KalshiClient()

    try:
        for series_ticker in TARGET_SERIES:
            markets = await collect_markets(
                client,
                conn,
                series_ticker,
                status="open",
            )

            print(
                f"{series_ticker}: "
                f"{len(markets)} open markets"
            )
    finally:
        await client.aclose()
        conn.close()


async def discover_command() -> None:
    conn = connect()
    client = KalshiClient()

    try:
        await discover_fifteen_minute_markets(
            client, conn
        )
    finally:
        await client.aclose()
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(
        dest="cmd", required=True
    )

    bf = sub.add_parser("backfill")

    bf.add_argument(
        "--series",
        nargs="*",
        default=(
            TARGET_SERIES
            + SPORTS_CULTURE_SERIES
        ),
    )
    bf.add_argument(
        "--days", type=int, default=90
    )
    bf.add_argument(
        "--period",
        type=int,
        default=60,
        choices=[1, 60, 1440],
    )
    bf.add_argument(
        "--max-markets",
        type=int,
        default=None,
    )
    bf.add_argument(
        "--rps",
        type=float,
        default=8.0,
    )

    bh = sub.add_parser(
        "backfill-historical"
    )
    bh.add_argument(
        "--series",
        nargs="*",
        default=HIST_ECON_SERIES,
    )
    bh.add_argument(
        "--days",
        type=int,
        default=None,
    )
    bh.add_argument(
        "--period",
        type=int,
        default=60,
        choices=[1, 60, 1440],
    )
    bh.add_argument(
        "--max-markets",
        type=int,
        default=None,
    )
    bh.add_argument(
        "--rps",
        type=float,
        default=8.0,
    )

    sub.add_parser("snapshot")
    sub.add_parser("discover-15m")

    args = parser.parse_args()

    if args.cmd == "backfill":
        asyncio.run(
            backfill(
                args.series,
                args.days,
                args.period,
                args.max_markets,
                args.rps,
            )
        )

    elif args.cmd == "backfill-historical":
        asyncio.run(
            backfill_historical(
                args.series,
                args.days,
                args.period,
                args.max_markets,
                args.rps,
            )
        )

    elif args.cmd == "discover-15m":
        asyncio.run(discover_command())

    else:
        asyncio.run(snapshot())


if __name__ == "__main__":
    main()
