"""Network smoke check for public read-only exchange/reference endpoints."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kalshi_bot.data.external.market_sources import fetch_crypto_candles, fetch_polymarket_markets


async def main() -> int:
    results = {}
    async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
        for source in ("coinbase", "kraken", "binance_us"):
            try:
                rows = await fetch_crypto_candles(source, "BTC", client=client)
                results[source] = {"connected": bool(rows), "records": len(rows)}
            except Exception as exc:
                results[source] = {"connected": False, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}
        try:
            rows = await fetch_polymarket_markets(client=client, limit=20)
            results["polymarket"] = {"connected": True, "records": len(rows)}
        except Exception as exc:
            results["polymarket"] = {"connected": False, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}
    print(json.dumps(results, sort_keys=True))
    # Smoke check logs provider failures without making external outages fail
    # the main deterministic unit-test job.
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
