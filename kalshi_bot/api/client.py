"""Public Kalshi market-data client for the paper-only bot.

Portfolio and order endpoints are deliberately inaccessible. Prices are
parsed from the ``*_dollars`` string fields alongside legacy cent integers.
"""

from __future__ import annotations

import asyncio
import email.utils
import datetime as dt
import time
from pathlib import Path
from typing import Any

import httpx

PROD_BASE = "https://external-api.kalshi.com/trade-api/v2"
PROD_BASE_NEW = PROD_BASE
DEMO_BASE = "https://external-api.demo.kalshi.co/trade-api/v2"


class KalshiAPIError(Exception):
    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        super().__init__(f"Kalshi API {status}: {body[:300]}")


class KalshiClient:
    """Async client. Instantiate without credentials for public market data."""

    def __init__(
        self,
        api_key_id: str | None = None,
        private_key_path: Path | str | None = None,
        base_url: str = PROD_BASE,
        requests_per_second: float = 3.0,
        retry_base_seconds: float = 0.5,
        retry_max_seconds: float = 20.0,
        request_timeout_seconds: float = 10.0,
    ):
        if api_key_id or private_key_path:
            raise RuntimeError(
                "REFUSED: credentials are not accepted by this paper-only client"
            )
        self.base_url = base_url.rstrip("/")
        # Ignore ambient proxy variables: this client only reads public market data,
        # and some runtimes inject SOCKS proxies without the optional socksio package.
        timeout = max(1.0, float(request_timeout_seconds))
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(5.0, timeout), pool=min(5.0, timeout)),
            trust_env=False,
        )
        self._min_interval = 1.0 / max(0.1, requests_per_second)
        self._retry_base_seconds = max(0.001, retry_base_seconds)
        self._retry_max_seconds = max(self._retry_base_seconds, retry_max_seconds)
        self._last_request = 0.0
        self._backoff_until = 0.0
        self.request_stats = {
            "requests": 0, "successful_responses": 0, "rate_limited": 0,
            "retries": 0, "timeouts": 0,
        }
        self._throttle_lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self._client.aclose()

    # -- transport ----------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if method.upper() != "GET" or path.startswith("/portfolio/"):
            raise RuntimeError(
                "REFUSED: this paper-only client permits public market-data GETs only"
            )
        url = self.base_url + path
        last_response = None
        for attempt in range(4):
            await self._wait_for_slot()
            try:
                resp = await self._client.request(
                    method, url, params=params, json=json
                )
                self.request_stats["requests"] += 1
            except httpx.TimeoutException:
                self.request_stats["timeouts"] += 1
                if attempt == 3:
                    raise
                self.request_stats["retries"] += 1
                await self._set_backoff(attempt)
                continue
            except httpx.TransportError:
                if attempt == 3:
                    raise
                self.request_stats["retries"] += 1
                await self._set_backoff(attempt)
                continue
            last_response = resp
            if resp.status_code == 429 or resp.status_code >= 500:
                self.request_stats["retries"] += int(attempt < 3)
                if resp.status_code == 429:
                    self.request_stats["rate_limited"] += 1
                retry_after = self._retry_after_seconds(resp)
                await self._set_backoff(attempt, retry_after)
                if attempt < 3:
                    continue
                break
            if resp.status_code >= 400:
                raise KalshiAPIError(resp.status_code, resp.text)
            self.request_stats["successful_responses"] += 1
            return resp.json()
        if last_response is not None:
            raise KalshiAPIError(last_response.status_code, last_response.text)
        raise KalshiAPIError(503, "request failed after retries")

    async def _wait_for_slot(self) -> None:
        """One shared pacing gate and Retry-After backoff for every endpoint."""
        async with self._throttle_lock:
            now = time.monotonic()
            wait = max(self._backoff_until - now, self._min_interval - (now - self._last_request), 0.0)
            if wait:
                await asyncio.sleep(wait)
            self._last_request = time.monotonic()

    async def _set_backoff(self, attempt: int, retry_after: float | None = None) -> None:
        exponential = min(self._retry_max_seconds, self._retry_base_seconds * (2 ** attempt))
        delay = min(self._retry_max_seconds, max(exponential, retry_after or 0.0))
        async with self._throttle_lock:
            self._backoff_until = max(self._backoff_until, time.monotonic() + delay)

    @staticmethod
    def _retry_after_seconds(resp: httpx.Response) -> float | None:
        value = resp.headers.get("Retry-After")
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                retry_at = email.utils.parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=dt.UTC)
                return max(0.0, (retry_at - dt.datetime.now(dt.UTC)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                return None

    # -- public market data ---------------------------------------------------

    async def get_exchange_status(self) -> dict:
        return await self._request("GET", "/exchange/status")

    async def get_series_list(self, category: str | None = None) -> list[dict]:
        params = {"category": category} if category else None
        return (await self._request("GET", "/series", params=params))["series"]

    async def get_series(self, series_ticker: str) -> dict:
        return (await self._request("GET", f"/series/{series_ticker}"))["series"]

    async def get_events(
        self,
        series_ticker: str | None = None,
        status: str | None = None,
        with_nested_markets: bool = False,
        limit: int = 100,
        cursor: str | None = None,
    ) -> dict:
        params: dict[str, Any] = {"limit": limit}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if status:
            params["status"] = status
        if with_nested_markets:
            params["with_nested_markets"] = "true"
        if cursor:
            params["cursor"] = cursor
        return await self._request("GET", "/events", params=params)

    async def get_multivariate_events(
        self,
        *,
        collection_ticker: str | None = None,
        with_nested_markets: bool = True,
        limit: int = 200,
        cursor: str | None = None,
    ) -> dict:
        """Read listed combo markets only. This method cannot create or quote combos."""
        params: dict[str, Any] = {"limit": limit}
        if collection_ticker:
            params["collection_ticker"] = collection_ticker
        if with_nested_markets:
            params["with_nested_markets"] = "true"
        if cursor:
            params["cursor"] = cursor
        return await self._request("GET", "/events/multivariate", params=params)

    async def get_markets(
        self,
        series_ticker: str | None = None,
        event_ticker: str | None = None,
        status: str | None = None,
        tickers: list[str] | None = None,
        min_close_ts: int | None = None,
        max_close_ts: int | None = None,
        limit: int = 100,
        cursor: str | None = None,
        *,
        mve_filter: str | None = None,
    ) -> dict:
        params: dict[str, Any] = {"limit": limit}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if event_ticker:
            params["event_ticker"] = event_ticker
        if status:
            params["status"] = status
        if tickers:
            params["tickers"] = ",".join(tickers)
        if min_close_ts is not None:
            params["min_close_ts"] = min_close_ts
        if max_close_ts is not None:
            params["max_close_ts"] = max_close_ts
        if cursor:
            params["cursor"] = cursor
        if mve_filter is not None:
            params["mve_filter"] = mve_filter
        return await self._request("GET", "/markets", params=params)

    async def get_market(self, ticker: str) -> dict:
        return (await self._request("GET", f"/markets/{ticker}"))["market"]

    async def get_orderbook(self, ticker: str, depth: int = 20) -> dict:
        return await self._request(
            "GET", f"/markets/{ticker}/orderbook", params={"depth": depth}
        )

    async def get_trades(
        self,
        ticker: str | None = None,
        limit: int = 100,
        cursor: str | None = None,
        min_ts: int | None = None,
        max_ts: int | None = None,
    ) -> dict:
        params: dict[str, Any] = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        if cursor:
            params["cursor"] = cursor
        if min_ts:
            params["min_ts"] = min_ts
        if max_ts:
            params["max_ts"] = max_ts
        return await self._request("GET", "/markets/trades", params=params)

    async def get_candlesticks(
        self,
        series_ticker: str,
        market_ticker: str,
        start_ts: int,
        end_ts: int,
        period_interval: int = 60,
    ) -> list[dict]:
        """period_interval in minutes: 1, 60, or 1440."""
        resp = await self._request(
            "GET",
            f"/series/{series_ticker}/markets/{market_ticker}/candlesticks",
            params={
                "start_ts": start_ts,
                "end_ts": end_ts,
                "period_interval": period_interval,
            },
        )
        return resp["candlesticks"]

    # -- historical tier (public; markets settled before the live rolling window) --

    async def get_historical_cutoff(self) -> dict:
        """Thresholds separating the historical tier from the live API."""
        return await self._request("GET", "/historical/cutoff")

    async def get_historical_markets(
        self,
        series_ticker: str | None = None,
        event_ticker: str | None = None,
        limit: int = 1000,
        cursor: str | None = None,
    ) -> dict:
        params: dict[str, Any] = {"limit": limit}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if event_ticker:
            params["event_ticker"] = event_ticker
        if cursor:
            params["cursor"] = cursor
        return await self._request("GET", "/historical/markets", params=params)

    async def get_historical_candlesticks(
        self,
        market_ticker: str,
        start_ts: int,
        end_ts: int,
        period_interval: int = 60,
    ) -> list[dict]:
        """period_interval in minutes: 1, 60, or 1440. Unlike the live endpoint,
        prices come back as plain decimal strings without the ``_dollars`` suffix."""
        resp = await self._request(
            "GET",
            f"/historical/markets/{market_ticker}/candlesticks",
            params={
                "start_ts": start_ts,
                "end_ts": end_ts,
                "period_interval": period_interval,
            },
        )
        return resp["candlesticks"]

    # -- authenticated: portfolio & orders ------------------------------------

    async def get_balance(self) -> dict:
        return await self._request("GET", "/portfolio/balance")

    async def get_positions(self, **params: Any) -> dict:
        return await self._request("GET", "/portfolio/positions", params=params or None)

    async def get_fills(self, **params: Any) -> dict:
        return await self._request("GET", "/portfolio/fills", params=params or None)

    async def get_orders(self, **params: Any) -> dict:
        return await self._request("GET", "/portfolio/orders", params=params or None)

    async def create_order(
        self,
        ticker: str,
        side: str,  # "bid" = buy YES exposure, "ask" = sell YES (single-book V2 model)
        count: float,
        price: float,  # yes price in dollars, e.g. 0.87
        time_in_force: str = "good_till_canceled",
        client_order_id: str | None = None,
        expiration_time: int | None = None,
        post_only: bool = False,
        reduce_only: bool = False,
    ) -> dict:
        raise RuntimeError("REFUSED: real or demo orders are disabled in this paper-only bot")

    async def cancel_order(self, order_id: str) -> dict:
        raise RuntimeError("REFUSED: exchange orders are disabled in this paper-only bot")
