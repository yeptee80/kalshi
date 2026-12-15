from __future__ import annotations

from kalshi_bot.execution.engine import _historical_crypto_candles


class _Rows:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class _Connection:
    def __init__(self, rows):
        self.rows = rows

    def execute(self, _query, _params):
        return _Rows(self.rows)


def test_historical_crypto_candles_preserve_single_source_gaps_with_provenance():
    conn = _Connection([
        {"candle_ts": 1_000, "source": "coinbase", "open": 100, "high": 103,
         "low": 99, "close": 102, "volume": 10},
        {"candle_ts": 1_000, "source": "kraken", "open": 101, "high": 104,
         "low": 100, "close": 103, "volume": 12},
        {"candle_ts": 1_060, "source": "coinbase", "open": 103, "high": 105,
         "low": 102, "close": 104, "volume": 11},
    ])

    candles = _historical_crypto_candles(conn, "BTC", 1_200)

    assert len(candles) == 2
    assert candles[0]["end_ts"] == 1_000
    assert candles[0]["source_count"] == 2
    assert candles[0]["consensus"] is True
    assert candles[0]["close"] == 102.5
    assert candles[1]["source_count"] == 1
    assert candles[1]["consensus"] is False
