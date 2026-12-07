from __future__ import annotations

import datetime as dt
import httpx
import pytest

from kalshi_bot.data.external.market_sources import (
    CRYPTO_PRODUCTS,
    CRYPTO_URLS,
    fetch_crypto_candles,
    fetch_polymarket_markets,
    refresh_public_market_sources,
)
from kalshi_bot.execution import state


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["coinbase", "kraken", "binance_us"])
async def test_crypto_adapters_normalize_public_candles(source):
    ts = int(dt.datetime.now(dt.UTC).timestamp())
    if source == "coinbase":
        payload = {"candles": [{"start": str(ts), "open": "100", "high": "102", "low": "99", "close": "101", "volume": "4"}]}
    elif source == "kraken":
        payload = {"error": [], "result": {"XXBTZUSD": [[ts, "100", "102", "99", "101", "0", "4", "1"]], "last": ts}}
    else:
        payload = [[ts*1000, "100", "102", "99", "101", "4", 0, "0", 0, "0", "0", "0"]]
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))) as client:
        candles = await fetch_crypto_candles(source, "BTC", client=client)
    assert len(candles) == 1
    assert candles[0]["close"] == 101.0
    assert candles[0]["source"] == source


@pytest.mark.asyncio
async def test_polymarket_public_market_parse():
    payload = [{"id": "m1", "question": "Will Bitcoin be above 100?", "slug": "btc-test",
                "active": True, "outcomePrices": '["0.3", "0.7"]', "volume24hr": "50"}]
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))) as client:
        markets = await fetch_polymarket_markets(client=client)
    assert len(markets) == 1
    assert markets[0]["market_price"] == 0.3


@pytest.mark.asyncio
async def test_refresh_persists_connection_health_and_two_venue_aggregate(tmp_path):
    now = int(dt.datetime.now(dt.UTC).timestamp())
    def handler(request):
        host = request.url.host
        if "coinbase" in host:
            payload = {"candles": [{"start": str(now), "open": "100", "high": "101", "low": "99", "close": "100", "volume": "5"}]}
        elif "kraken" in host:
            payload = {"error": [], "result": {"XXBTZUSD": [[now, "100", "101", "99", "102", "0", "2", "1"]], "last": now}}
        elif "binance.us" in host:
            payload = [[now*1000, "100", "101", "99", "101", "3", 0, "0", 0, "0", "0", "0"]]
        elif "polymarket" in host:
            payload = []
        else:
            return httpx.Response(404)
        return httpx.Response(200, json=payload)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    conn = state.connect(tmp_path / "state.db")
    result = await refresh_public_market_sources(conn, client=client)
    assert result["updated"] is True
    assert result["sources"]["coinbase:BTC"] == "ok"
    assert conn.execute("SELECT COUNT(*) FROM bot_external_source_health").fetchone()[0] == len(CRYPTO_PRODUCTS) * len(CRYPTO_URLS) + 1
    # Current timestamps in the real-time freshness gate are intentionally not
    # fabricated by this fixture; persisted normalized observations are tested.
    assert conn.execute("SELECT COUNT(*) FROM bot_external_candles").fetchone()[0] >= 1
    await client.aclose()
    conn.close()


@pytest.mark.asyncio
async def test_refresh_bootstraps_new_asset_history_once_for_higher_timeframes(tmp_path):
    now = int(dt.datetime.now(dt.UTC).timestamp())
    history_requests = []

    def handler(request):
        host = request.url.host
        params = dict(request.url.params)
        if "binance.us" in host:
            if int(params.get("limit", "0")) > 10:
                history_requests.append(request)
                end = int(params["endTime"]) // 1000
                start = int(params["startTime"]) // 1000
                rows = []
                for stamp in range(start // 60 * 60, end - 60, 60):
                    rows.append([stamp * 1000, "100", "101", "99", "100", "2", 0, "0", 0, "0", "0", "0"])
                payload = rows
            else:
                payload = [[now * 1000, "100", "101", "99", "100", "2", 0, "0", 0, "0", "0", "0"]]
        elif "coinbase" in host:
            payload = {"candles": [{"start": str(now), "open": "100", "high": "101", "low": "99", "close": "100", "volume": "2"}]}
        elif "kraken" in host:
            payload = {"error": [], "result": {"XXBTZUSD": [[now, "100", "101", "99", "100", "0", "2", "1"]], "last": now}}
        elif "polymarket" in host:
            payload = []
        else:
            return httpx.Response(404)
        return httpx.Response(200, json=payload)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    conn = state.connect(tmp_path / "history-bootstrap.db")
    result = await refresh_public_market_sources(conn, client=client)

    # Every newly supported asset begins with enough Binance.US minute data to
    # build completed 1m, 5m, 15m, 1h, and 4h bars after a cold start.
    assert len(history_requests) == len(CRYPTO_PRODUCTS)
    assert set(result["history_bootstrap"]) == set(CRYPTO_PRODUCTS)
    assert all(item["status"] == "ok" for item in result["history_bootstrap"].values())
    for asset in CRYPTO_PRODUCTS:
        rows = conn.execute(
            "SELECT candle_ts,open,high,low,close,volume FROM bot_external_candles "
            "WHERE source='binance_us' AND asset=? ORDER BY candle_ts", (asset,),
        ).fetchall()
        assert len(rows) >= 450
        from kalshi_bot.strategies.candle_analysis import analyze_candles
        report = analyze_candles([dict(row) | {"end_ts": row["candle_ts"], "source_count": 1}
                                  for row in rows], observed_at=float(now))
        assert {1, 5, 15, 60, 240}.issubset(report["timeframes_minutes"])

    # A second refresh uses its stored attempt timestamp and avoids another
    # history request while regular fresh quote candles continue.
    await refresh_public_market_sources(conn, client=client)
    assert len(history_requests) == len(CRYPTO_PRODUCTS)
    await client.aclose()
    conn.close()


@pytest.mark.parametrize(
    ("asset", "ticker"),
    [
        ("BTC", "KXBTC15M-27JAN010000-50000"),
        ("ETH", "KXETH15M-27JAN010000-2500"),
        ("SOL", "KXCRYPTOLEAD15M-27JAN010000-SOL"),
        ("ZEC", "KXZEC15M-27JAN010000-50"),
    ],
)
def test_spot_matcher_supports_active_crypto_assets(tmp_path, asset, ticker):
    from kalshi_bot.execution.engine import _fresh_crypto_spot

    conn = state.connect(tmp_path / f"{asset.lower()}.db")
    now = int(dt.datetime.now(dt.UTC).timestamp())
    for source, price in (("coinbase", 100.0), ("kraken", 101.0)):
        conn.execute(
            "INSERT INTO bot_external_candles(source,asset,candle_ts,observed_at,open,high,low,close,volume) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (source, asset, now, dt.datetime.now(dt.UTC).isoformat(),
             price, price + 1, price - 1, price, 10),
        )
    found_asset, spot = _fresh_crypto_spot(
        conn, {"ticker": ticker, "series_ticker": ticker.split("-", 1)[0]}, now,
    )
    assert found_asset == asset
    assert spot == pytest.approx(100.5)
    conn.close()
