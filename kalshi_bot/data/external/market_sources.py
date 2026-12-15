"""Read-only cross-platform market data.

All adapters in this module use public GET endpoints. They do not authenticate
to accounts, submit orders, or move funds. Missing providers remain missing;
the aggregate is withheld unless two venues return fresh observations.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from statistics import median
from typing import Any

import httpx

CRYPTO_PRODUCTS = {
    "BTC": {"coinbase": "BTC-USD", "kraken": "XBTUSD", "binance_us": "BTCUSDT"},
    "ETH": {"coinbase": "ETH-USD", "kraken": "ETHUSD", "binance_us": "ETHUSDT"},
    "SOL": {"coinbase": "SOL-USD", "kraken": "SOLUSD", "binance_us": "SOLUSDT"},
    "ZEC": {"coinbase": "ZEC-USD", "kraken": "ZECUSD", "binance_us": "ZECUSDT"},
}
CRYPTO_URLS = {
    "coinbase": "https://api.coinbase.com/api/v3/brokerage/market/products/{symbol}/candles",
    "kraken": "https://api.kraken.com/0/public/OHLC",
    "binance_us": "https://api.binance.us/api/v3/klines",
}
POLYMARKET_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
# Twelve hours guarantees at least two fully completed 4-hour bars regardless
# of the current offset inside a 4-hour bucket. Ten hours can straddle three
# buckets while leaving only one eligible completed aggregate.
CANDLE_BOOTSTRAP_HOURS = 12
CANDLE_BOOTSTRAP_MINIMUM_BUCKETS = 2
CANDLE_BOOTSTRAP_MINUTES_PER_BUCKET = 180
CANDLE_BOOTSTRAP_RETRY_SECONDS = 900


def _iso(ts: int | float) -> str:
    return dt.datetime.fromtimestamp(float(ts), dt.UTC).isoformat()


def _normalize_candle(source: str, asset: str, row: Any) -> dict[str, Any] | None:
    try:
        if source == "coinbase":
            ts = int(row["start"])
            values = {name: float(row[name]) for name in ("open", "high", "low", "close", "volume")}
        elif source == "kraken":
            ts = int(row[0])
            values = {"open": float(row[1]), "high": float(row[2]), "low": float(row[3]),
                      "close": float(row[4]), "volume": float(row[6])}
        elif source == "binance_us":
            ts = int(row[0]) // 1000
            values = {"open": float(row[1]), "high": float(row[2]), "low": float(row[3]),
                      "close": float(row[4]), "volume": float(row[5])}
        else:
            return None
        if min(values["open"], values["high"], values["low"], values["close"]) <= 0:
            return None
        if values["low"] > min(values["open"], values["close"]) or values["high"] < max(values["open"], values["close"]):
            return None
        return {"source": source, "asset": asset, "candle_ts": ts,
                "observed_at": _iso(ts), **values}
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        return None


async def fetch_crypto_candles(
    source: str, asset: str, *, client: httpx.AsyncClient | None = None,
    lookback_minutes: int = 6,
) -> list[dict[str, Any]]:
    """Fetch recent 1-minute candles, optionally backfilling a bounded window."""
    asset = asset.upper()
    if source not in CRYPTO_URLS or asset not in CRYPTO_PRODUCTS:
        raise ValueError("Unsupported exchange or crypto asset")
    symbol = CRYPTO_PRODUCTS[asset][source]
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=12, trust_env=False)
    now = int(dt.datetime.now(dt.UTC).timestamp())
    lookback_minutes = max(1, min(int(lookback_minutes), 1000))
    start = now - lookback_minutes * 60
    try:
        if source == "coinbase":
            response = await client.get(
                CRYPTO_URLS[source].format(symbol=symbol),
                params={"start": start, "end": now, "granularity": "ONE_MINUTE",
                        "limit": min(300, lookback_minutes + 2)},
            )
            response.raise_for_status()
            rows = response.json().get("candles") or []
        elif source == "kraken":
            response = await client.get(
                CRYPTO_URLS[source],
                params={"pair": symbol, "interval": 1, "since": start},
            )
            response.raise_for_status()
            data = response.json()
            if data.get("error"):
                raise RuntimeError("Kraken returned API errors")
            result = data.get("result") or {}
            key = next((k for k in result if k != "last"), None)
            rows = result.get(key, []) if key else []
        else:
            response = await client.get(
                CRYPTO_URLS[source],
                params={"symbol": symbol, "interval": "1m",
                        "startTime": start * 1000, "endTime": now * 1000,
                        "limit": min(1000, lookback_minutes + 2)},
            )
            response.raise_for_status()
            rows = response.json()
        normalized = [c for row in rows if (c := _normalize_candle(source, asset, row))]
        cutoff = start - 60
        return sorted((c for c in normalized if cutoff <= c["candle_ts"] <= now + 2),
                      key=lambda c: c["candle_ts"])
    finally:
        if own_client:
            await client.aclose()


def _four_hour_history_coverage(conn, asset: str, now_ts: int) -> tuple[int, int]:
    """Return the number of adequately covered 4h buckets and total minute bars."""
    params = (asset, now_ts - CANDLE_BOOTSTRAP_HOURS * 3600)
    rows = conn.execute(
        "SELECT CAST(candle_ts / 14400 AS INTEGER) AS bucket,COUNT(DISTINCT candle_ts) AS bars "
        "FROM bot_external_candles WHERE source='binance_us' AND asset=? AND candle_ts>=? "
        "GROUP BY bucket",
        params,
    ).fetchall()
    covered = sum(int(row["bars"]) >= CANDLE_BOOTSTRAP_MINUTES_PER_BUCKET for row in rows)
    total = sum(int(row["bars"]) for row in rows)
    return covered, total


def _polymarket_price(row: dict[str, Any]) -> float | None:
    raw = row.get("outcomePrices")
    try:
        prices = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(prices, list) and prices:
            price = float(prices[0])
            return price if 0.0 <= price <= 1.0 else None
    except (ValueError, TypeError):
        return None
    return None


async def fetch_polymarket_markets(
    *, client: httpx.AsyncClient | None = None, limit: int = 100,
) -> list[dict[str, Any]]:
    """Fetch active public market metadata and prices; no CLOB auth is used."""
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=15, trust_env=False)
    try:
        response = await client.get(
            POLYMARKET_MARKETS_URL,
            params={"active": "true", "closed": "false", "limit": min(200, max(1, limit)),
                    "order": "volume24hr", "ascending": "false"},
        )
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise ValueError("Unexpected Polymarket markets response")
        observed = dt.datetime.now(dt.UTC).isoformat()
        out = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            title = str(row.get("question") or row.get("title") or "")
            search = f"{title} {row.get('slug') or ''}".lower()
            is_crypto = any(word in search for word in ("bitcoin", "btc", "ethereum", "ether", "eth", "solana", "sol"))
            is_sports = any(word in search for word in ("nba", "nfl", "mlb", "nhl", "wnba", "premier league", "soccer", "tennis", "ufc", "ncaa"))
            if not (is_crypto or is_sports):
                continue
            out.append({"source": "polymarket", "external_id": str(row.get("id") or row.get("conditionId") or ""),
                        "condition_id": row.get("conditionId"), "slug": row.get("slug"),
                        "title": title, "category": row.get("category"),
                        "market_price": _polymarket_price(row), "observed_at": observed,
                        "source_updated_at": row.get("updatedAt") or row.get("updated_at"),
                        "volume": row.get("volume24hr") or row.get("volumeNum"),
                        "url": f"https://polymarket.com/event/{row.get('slug')}" if row.get("slug") else None})
        return out
    finally:
        if own_client:
            await client.aclose()


async def refresh_public_market_sources(
    conn, *, client: httpx.AsyncClient | None = None, refresh_seconds: int = 60,
    polymarket_refresh_seconds: int = 300,
) -> dict[str, Any]:
    """Poll public venue data, persist every source result and fresh aggregates."""
    from kalshi_bot.execution import state

    own_client = client is None
    client = client or httpx.AsyncClient(timeout=15, trust_env=False)
    now = dt.datetime.now(dt.UTC)
    source_results: dict[str, Any] = {}
    previous = state.get_status(conn, "external_last_refresh", "") or ""
    if previous:
        try:
            last = dt.datetime.fromisoformat(previous.replace("Z", "+00:00"))
            age = (now - last).total_seconds()
            if 0 <= age < refresh_seconds:
                if own_client:
                    await client.aclose()
                return {"updated": False, "reason": "refresh interval", "age_seconds": age}
        except ValueError:
            pass
    tasks = [(source, asset) for asset in CRYPTO_PRODUCTS for source in CRYPTO_URLS]
    async def poll(source: str, asset: str):
        try:
            rows = await fetch_crypto_candles(source, asset, client=client)
            return source, asset, rows, None
        except Exception as exc:
            return source, asset, [], f"{type(exc).__name__}: {str(exc)[:160]}"
    try:
        outcomes = await asyncio.gather(*(poll(source, asset) for source, asset in tasks))
        for source, asset, rows, error in outcomes:
            status, message = ("ok", f"{len(rows)} fresh candles") if rows else ("error", error or "no fresh candles")
            source_results[f"{source}:{asset}"] = status
            for candle in rows:
                conn.execute(
                    "INSERT INTO bot_external_candles(source,asset,candle_ts,observed_at,open,high,low,close,volume) "
                    "VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(source,asset,candle_ts) DO UPDATE SET "
                    "observed_at=excluded.observed_at,open=excluded.open,high=excluded.high,low=excluded.low,"
                    "close=excluded.close,volume=excluded.volume",
                    (source, asset, candle["candle_ts"], candle["observed_at"], candle["open"], candle["high"],
                     candle["low"], candle["close"], candle["volume"]),
                )
            conn.execute(
                "INSERT INTO bot_external_source_health(source,checked_at,status,detail) VALUES(?,?,?,?) "
                "ON CONFLICT(source) DO UPDATE SET checked_at=excluded.checked_at,status=excluded.status,detail=excluded.detail",
                (f"{source}:{asset}", now.isoformat(), status, message),
            )

        # A cold start or newly supported asset otherwise needs many hours of
        # minute polls before 4-hour analysis becomes available. Bootstrap a
        # single 12-hour window only when stored Binance.US history is short;
        # the retry key keeps provider outages from causing a request each scan.
        history_bootstrap: dict[str, Any] = {}
        for asset in CRYPTO_PRODUCTS:
            covered_buckets, count = _four_hour_history_coverage(conn, asset, int(now.timestamp()))
            if covered_buckets >= CANDLE_BOOTSTRAP_MINIMUM_BUCKETS:
                continue
            retry_key = f"external_history_bootstrap_attempt:{asset}"
            previous_attempt = state.get_status(conn, retry_key, "") or ""
            if previous_attempt:
                try:
                    elapsed = (now - dt.datetime.fromisoformat(previous_attempt.replace("Z", "+00:00"))).total_seconds()
                    if 0 <= elapsed < CANDLE_BOOTSTRAP_RETRY_SECONDS:
                        history_bootstrap[asset] = {
                            "status": "cooldown", "covered_4h_buckets": covered_buckets,
                            "stored_minutes": count,
                            "retry_after_seconds": round(CANDLE_BOOTSTRAP_RETRY_SECONDS - elapsed),
                        }
                        continue
                except ValueError:
                    pass
            state.set_status(conn, retry_key, now.isoformat())
            try:
                rows = await fetch_crypto_candles(
                    "binance_us", asset, client=client,
                    lookback_minutes=CANDLE_BOOTSTRAP_HOURS * 60,
                )
                for candle in rows:
                    conn.execute(
                        "INSERT INTO bot_external_candles(source,asset,candle_ts,observed_at,open,high,low,close,volume) "
                        "VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(source,asset,candle_ts) DO UPDATE SET "
                        "observed_at=excluded.observed_at,open=excluded.open,high=excluded.high,low=excluded.low,"
                        "close=excluded.close,volume=excluded.volume",
                        ("binance_us", asset, candle["candle_ts"], candle["observed_at"],
                         candle["open"], candle["high"], candle["low"], candle["close"], candle["volume"]),
                    )
                covered_buckets, total = _four_hour_history_coverage(conn, asset, int(now.timestamp()))
                status = "ok" if covered_buckets >= CANDLE_BOOTSTRAP_MINIMUM_BUCKETS else "partial"
                message = (f"history bootstrap {status}: {covered_buckets} covered 4-hour buckets, "
                           f"{total} stored 1-minute bars")
                conn.execute(
                    "UPDATE bot_external_source_health SET checked_at=?,status=?,detail=? WHERE source=?",
                    (now.isoformat(), status, message, f"binance_us:{asset}"),
                )
                history_bootstrap[asset] = {"status": status, "new_rows": len(rows),
                                            "covered_4h_buckets": covered_buckets,
                                            "stored_minutes": total}
            except Exception as exc:
                message = f"history bootstrap failed: {type(exc).__name__}"
                conn.execute(
                    "UPDATE bot_external_source_health SET checked_at=?,status='error',detail=? WHERE source=?",
                    (now.isoformat(), message, f"binance_us:{asset}"),
                )
                history_bootstrap[asset] = {"status": "error",
                                            "covered_4h_buckets": covered_buckets,
                                            "stored_minutes": count,
                                            "error": type(exc).__name__}

        previous = state.get_status(conn, "polymarket_last_refresh", "") or ""
        refresh_polymarket = True
        if previous:
            try:
                refresh_polymarket = (now - dt.datetime.fromisoformat(previous.replace("Z", "+00:00"))).total_seconds() >= polymarket_refresh_seconds
            except ValueError:
                pass
        if refresh_polymarket:
            try:
                markets = await fetch_polymarket_markets(client=client)
                for market in markets:
                    conn.execute(
                        "INSERT INTO bot_external_markets(source,external_id,slug,title,category,market_price,volume,observed_at,source_updated_at,payload_json) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(source,external_id) DO UPDATE SET "
                        "slug=excluded.slug,title=excluded.title,category=excluded.category,market_price=excluded.market_price,"
                        "volume=excluded.volume,observed_at=excluded.observed_at,source_updated_at=excluded.source_updated_at,payload_json=excluded.payload_json",
                        ("polymarket", market["external_id"], market["slug"], market["title"], market["category"],
                         market["market_price"], _safe_float(market.get("volume")), market["observed_at"],
                         market["source_updated_at"], json.dumps(market, separators=(",", ":"))),
                    )
                conn.execute(
                    "INSERT INTO bot_external_source_health(source,checked_at,status,detail) VALUES(?,?,?,?) "
                    "ON CONFLICT(source) DO UPDATE SET checked_at=excluded.checked_at,status=excluded.status,detail=excluded.detail",
                    ("polymarket", now.isoformat(), "ok", f"{len(markets)} filtered markets"),
                )
                state.set_status(conn, "polymarket_last_refresh", now.isoformat())
                source_results["polymarket"] = "ok"
            except Exception as exc:
                conn.execute(
                    "INSERT INTO bot_external_source_health(source,checked_at,status,detail) VALUES(?,?,?,?) "
                    "ON CONFLICT(source) DO UPDATE SET checked_at=excluded.checked_at,status=excluded.status,detail=excluded.detail",
                    ("polymarket", now.isoformat(), "error", f"{type(exc).__name__}: {str(exc)[:160]}"),
                )
                source_results["polymarket"] = "error"

        # Persist a robust venue median per asset. At least two distinct venues
        # must have a candle no older than 90 seconds before it's usable.
        aggregate = {}
        for asset in CRYPTO_PRODUCTS:
            rows = conn.execute(
                "SELECT source,close,candle_ts FROM (SELECT source,close,candle_ts,ROW_NUMBER() OVER (PARTITION BY source ORDER BY candle_ts DESC) rn "
                "FROM bot_external_candles WHERE asset=? AND candle_ts>=?) WHERE rn=1",
                (asset, int(now.timestamp()) - 90),
            ).fetchall()
            if len(rows) >= 2:
                aggregate[asset] = {"price": median(float(row["close"]) for row in rows),
                                    "venue_count": len(rows), "sources": [row["source"] for row in rows],
                                    "observed_at": _iso(max(int(row["candle_ts"]) for row in rows))}
        for source, asset in tasks:
            conn.execute("DELETE FROM bot_external_candles WHERE source=? AND asset=? AND candle_ts<?",
                         (source, asset, int(now.timestamp()) - 86400))
        conn.execute("DELETE FROM bot_external_markets WHERE observed_at<?", ((now-dt.timedelta(days=14)).isoformat(),))
        state.set_status(conn, "external_last_refresh", now.isoformat())
        conn.commit()
        return {"updated": True, "sources": source_results, "aggregates": aggregate,
                "history_bootstrap": history_bootstrap}
    finally:
        if own_client:
            await client.aclose()


def _safe_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
