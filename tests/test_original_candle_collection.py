"""Regression coverage for Original's fixed-budget candle collection lane."""
import json

import pytest

from kalshi_bot.execution import state
from kalshi_bot.execution.engine import (
    _original_candle_lane,
    _record_original_fast_candle,
    _original_fast_scan_model,
)
from kalshi_bot.execution.util import Book
from kalshi_bot.strategies.cross_market_candles import CrossMarketCandles


def market(ticker):
    return {"ticker": ticker, "event_ticker": ticker.rsplit("-", 1)[0],
            "_paper_market_type": "15_minute", "_paper_category": "Crypto"}


def test_candle_lane_reserves_at_most_four_and_preserves_failed_retry():
    markets = [market(f"KXBTC15M-{i}-30") for i in range(8)]
    markets.append({"ticker": "KXWTI-OTHER", "_paper_category": "Commodities"})
    attempted = {m["ticker"]: 900.0 for m in markets}
    sampled = {m["ticker"]: 901.0 for m in markets[:6]}
    # Successful observations can be refreshed after one minute; failed
    # quotes cannot displace them until the normal 120-second retry.
    lane = _original_candle_lane(markets, attempted, sampled, 970.0, 10)
    assert len(lane) == 4
    assert all(m in markets[:6] for m in lane)
    assert len(_original_candle_lane(markets, attempted, sampled, 970.0, 2)) == 2
    assert not _original_candle_lane(markets, attempted, sampled, 950.0, 10)
    assert len(_original_candle_lane(markets[6:], attempted, sampled, 1021.0, 10)) == 2


def test_fresh_fast_candles_produce_completed_lookback_without_fake_samples(tmp_path):
    conn = state.connect(tmp_path / "fast-candle.db")
    m = market("KXBTC15M-26DEC150030-30")
    start = 1800000000
    for i in range(5):
        mid = .4 + .01 * i
        book = Book(bids=[(mid-.005, 10)], asks=[(mid+.005, 10)])
        assert _record_original_fast_candle(conn,m,book,start+60*i,
                                            reused=False,throttled=False)
    baseline = state.recent_live_candles(conn,start,ticker=m["ticker"])[m["ticker"]]
    assert len(baseline) == 5
    assert CrossMarketCandles._exact_change(baseline,start+5*60,4) == pytest.approx(.04)
    good = Book(bids=[(.5,10)],asks=[(.51,10)])
    assert not _record_original_fast_candle(conn,m,good,start+300,reused=True,throttled=False)
    assert not _record_original_fast_candle(conn,m,good,start+300,reused=False,throttled=True)
    assert not _record_original_fast_candle(conn,m,Book(bids=[(.5,10)]),start+300,
                                            reused=False,throttled=False)
    assert not _record_original_fast_candle(conn,m,Book(bids=[(.6,10)],asks=[(.5,10)]),
                                            start+300,reused=False,throttled=False)
    assert not _record_original_fast_candle(conn,{"ticker":"KXWTI-OTHER"},good,start+300,
                                            reused=False,throttled=False)
    assert state.recent_live_candles(conn,start,ticker=m["ticker"])[m["ticker"]] == baseline
    conn.close()


def test_fast_scan_cannot_use_model_rejected_by_latest_persisted_report(tmp_path):
    conn = state.connect(tmp_path / "fast-model.db")
    model = {"validated": True, "live_eligible": True}
    state.set_status(conn,"adaptive_market_model_training",json.dumps({
        "status":"rejected", "active_model_live_eligible":False,
    }))
    checked = _original_fast_scan_model(conn,model)
    assert checked["live_eligible"] is False
    assert model["live_eligible"] is True  # no overwrite of stored model
    assert _original_fast_scan_model(conn,[]) == {}
    state.set_status(conn,"adaptive_market_model_training",json.dumps({"status":"accepted"}))
    assert _original_fast_scan_model(conn,model)["live_eligible"] is True
    conn.close()
