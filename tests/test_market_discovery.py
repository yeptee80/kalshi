from __future__ import annotations

import pytest

from kalshi_bot.data.collector import discover_fifteen_minute_markets, is_fifteen_minute_series


class PagedMarketClient:
    def __init__(self):
        self.last_market_discovery_report = None
        self.requests = []

    async def get_series_list(self):
        return [
            {"ticker": "KXBTC15M", "title": "Bitcoin 15 Minute", "category": "Crypto"},
            {"ticker": "KXETH15M", "frequency": "15m", "category": "Crypto"},
            {"ticker": "KXNFLGAME", "category": "Sports"},
        ]

    async def get_markets(self, *, series_ticker=None, status=None, min_close_ts=None,
                          max_close_ts=None, limit=1000, cursor=None):
        self.requests.append((series_ticker, cursor))
        if series_ticker == "KXBTC15M":
            return {"markets": [market("KXBTC15M-BTC-YES"), market("KXBTC15M-BTC-NO")], "cursor": None}
        if series_ticker == "KXETH15M":
            return {"markets": [market("KXETH15M-ETH-YES")], "cursor": None}
        if cursor is None:
            return {"markets": [market("KXOTHER-EVENT", "General open market")], "cursor": "page-2"}
        return {"markets": [market("KXBTC15M-BTC-YES"), market("KXNFLGAME-EVENT", "Football game winner")], "cursor": None}


def market(ticker, title="Bitcoin price in 15 minutes"):
    return {"ticker": ticker, "series_ticker": ticker.split("-", 1)[0],
            "title": title, "status": "open", "close_time": "2099-01-01T00:00:00Z",
            "volume_fp": "100"}


@pytest.mark.asyncio
async def test_discovery_paginates_and_restores_targeted_btc_eth_series():
    client = PagedMarketClient()
    results = await discover_fifteen_minute_markets(client, include_supported_sports=True)
    by_ticker = {item["ticker"]: item for item in results}
    report = client.last_market_discovery_report

    assert report["total_discovered"] == 5
    assert report["filtered"] == 4
    assert report["eligible"] == 4
    assert report["rejection_reasons"]["not_short_interval_or_supported_sports"] == 1
    assert by_ticker["KXBTC15M-BTC-NO"]["_paper_market_type"] == "15_minute"
    assert by_ticker["KXETH15M-ETH-YES"]["_paper_market_type"] == "15_minute"
    assert by_ticker["KXNFLGAME-EVENT"]["_paper_market_type"] == "moneyline"
    assert report["global_pages"] == 2
    assert report["targeted_series_pages"] == 4
    assert report["targeted_series_count"] == 3
    assert report["close_window_pages"] == 2
    assert report["close_window_page_limit_hit"] is False
    assert ("KXBTC15M", None) in client.requests
    assert ("KXETH15M", None) in client.requests
    assert ("KXNFLGAME", None) in client.requests


def test_series_detection_uses_original_series_ticker_and_frequency_metadata():
    assert is_fifteen_minute_series({"ticker": "KXBTC15M"})
    assert is_fifteen_minute_series({"ticker": "KXTEST", "frequency": "Every 15 minutes"})
    assert not is_fifteen_minute_series({"ticker": "KXTEST", "frequency": "Daily"})
