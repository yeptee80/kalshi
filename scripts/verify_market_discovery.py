"""One-shot live, read-only paper-scanner coverage diagnostic."""
from __future__ import annotations

import asyncio
import json
import os
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kalshi_bot.api.client import KalshiClient
from kalshi_bot.data.collector import discover_fifteen_minute_markets


async def main() -> int:
    raw_max_pages = os.environ.get("MARKET_DISCOVERY_MAX_PAGES", "10")
    try:
        max_pages = max(1, min(50, int(raw_max_pages)))
    except ValueError:
        raise SystemExit("MARKET_DISCOVERY_MAX_PAGES must be an integer from 1 to 50")

    client = KalshiClient()
    try:
        markets = await discover_fifteen_minute_markets(
            client, max_pages=max_pages, include_supported_sports=True,
        )
        report = dict(getattr(client, "last_market_discovery_report", {}))
        report["max_pages_configured"] = max_pages
        report["market_types"] = dict(Counter(m.get("_paper_market_type", "other") for m in markets))
        report["btc_15m_tickers"] = [m["ticker"] for m in markets if m.get("series_ticker", "").upper() == "KXBTC15M"]
        report["eth_15m_tickers"] = [m["ticker"] for m in markets if m.get("series_ticker", "").upper() == "KXETH15M"]
        series_counts = report.get("targeted_series_counts", {})
        report["btc_eth_series_market_counts"] = {
            key: series_counts.get(key, 0) for key in ("KXBTC15M", "KXETH15M")
        }
        sports = [m["ticker"] for m in markets if m.get("_paper_market_type") != "15_minute"]
        report["sports_market_count"] = len(sports)
        report["sports_ticker_sample"] = sports[:20]
        print("LIVE_MARKET_DISCOVERY=" + json.dumps(report, sort_keys=True), flush=True)
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
