from __future__ import annotations

import pytest
import httpx

from kalshi_bot.data.collector import sports_market_kind
from kalshi_bot.data.external.sports_reference import flatten_event_odds, match_market_reference, update_market_references
from kalshi_bot.execution import state
from kalshi_bot.config import Settings


@pytest.fixture
def event():
    books = []
    for key, home_price, away_price in (("book_a", 1.91, 1.91), ("book_b", 1.95, 1.87)):
        books.append({
            "key": key,
            "title": key,
            "markets": [
                {"key": "h2h", "outcomes": [
                    {"name": "New York Jets", "price": home_price},
                    {"name": "Buffalo Bills", "price": away_price},
                ]},
                {"key": "spreads", "outcomes": [
                    {"name": "New York Jets", "point": -3.5, "price": 1.91},
                    {"name": "Buffalo Bills", "point": 3.5, "price": 1.91},
                ]},
                {"key": "totals", "outcomes": [
                    {"name": "Over", "point": 44.5, "price": 1.90},
                    {"name": "Under", "point": 44.5, "price": 1.92},
                ]},
                {"key": "alternate_spreads", "outcomes": [
                    {"name": "New York Jets", "point": -6.5, "price": 2.25},
                    {"name": "Buffalo Bills", "point": 6.5, "price": 1.62},
                ]},
                {"key": "alternate_totals", "outcomes": [
                    {"name": "Over", "point": 48.5, "price": 2.20},
                    {"name": "Under", "point": 48.5, "price": 1.65},
                ]},
            ],
        })
    return {"id": "event-1", "sport_key": "americanfootball_nfl",
            "commence_time": "2026-12-03T01:15:00Z", "home_team": "New York Jets",
            "away_team": "Buffalo Bills", "bookmakers": books}


@pytest.mark.parametrize(
    ("title", "subtitle", "kind", "line", "market_key", "selection"),
    [
        ("Buffalo Bills at New York Jets", "New York Jets", "moneyline", None, "h2h", "New York Jets"),
        ("Buffalo Bills at New York Jets spread", "New York Jets -3.5", "spread", 3.5, "spreads", "New York Jets"),
        ("Buffalo Bills at New York Jets alternative spread", "New York Jets -6.5", "alternative_spread", 6.5, "alternate_spreads", "New York Jets"),
        ("Buffalo Bills at New York Jets total", "Over 44.5", "total", 44.5, "totals", "Over"),
        ("Buffalo Bills at New York Jets alternate total", "Under 48.5", "alternative_total", 48.5, "alternate_totals", "Under"),
    ],
)
def test_exact_line_and_team_matching(event, title, subtitle, kind, line, market_key, selection):
    rows = flatten_event_odds(event)
    market = {"ticker": "KXNFLGAME-X", "series_ticker": "KXNFLGAME",
              "event_ticker": "KXNFLGAME-26DEC02NYJBUF", "title": title,
              "yes_sub_title": subtitle, "_paper_market_type": kind,
              "floor_strike": line}
    matched = match_market_reference(market, event, rows)
    assert matched is not None
    assert matched["line"] == line
    assert matched["market_key"] == market_key
    assert matched["selection"] == selection
    assert matched["bookmaker_count"] == 2
    assert 0.0 < matched["probability"] < 1.0


def test_market_match_fails_closed_on_missing_opponent_name(event):
    rows = flatten_event_odds(event)
    market = {"ticker": "KXNFLGAME-X", "series_ticker": "KXNFLGAME",
              "title": "New York Jets -3.5", "yes_sub_title": "New York Jets -3.5",
              "_paper_market_type": "spread", "floor_strike": 3.5}
    assert match_market_reference(market, event, rows) is None


def test_sports_kind_includes_alt_totals():
    market = {"ticker": "KXNBAGAME-X", "series_ticker": "KXNBAGAME",
              "title": "Alternative total over 220.5"}
    assert sports_market_kind(market) == "alternative_total"


@pytest.mark.asyncio
async def test_sports_odds_refresh_makes_request_for_discovered_supported_league(tmp_path):
    requested = []

    def handler(request):
        requested.append(request)
        return httpx.Response(200, json=[], headers={"x-requests-last": "1", "x-requests-remaining": "24"})

    conn = state.connect(tmp_path / "odds.db")
    market = {"ticker": "KXNFLGAME-EXAMPLE", "series_ticker": "KXNFLGAME",
              "title": "Example matchup", "_paper_market_type": "moneyline"}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        empty = await update_market_references(conn, "test-key-not-logged", [], client=client)
        result = await update_market_references(conn, "test-key-not-logged", [market], client=client)
        cooled = await update_market_references(conn, "test-key-not-logged", [market], client=client)
    assert empty["reason"] == "no supported sports markets"
    assert len(requested) == 1
    assert requested[0].url.path.endswith("/sports/americanfootball_nfl/odds")
    assert result["updated"] is True
    assert result["sports"] == ["americanfootball_nfl"]
    assert result["requests"][0]["credits"] == 1
    assert cooled["reason"] == "refresh interval"
    assert len(requested) == 1
    conn.close()


@pytest.mark.asyncio
async def test_successful_sportsbook_credits_persist_before_later_request_fails(tmp_path):
    requested = []

    def handler(request):
        requested.append(request.url.path)
        if len(requested) == 2:
            return httpx.Response(503, json={"error": "temporary outage"})
        return httpx.Response(200, json=[], headers={"x-requests-last": "3"})

    conn = state.connect(tmp_path / "partial-odds.db")
    markets = [
        {"ticker": "KXNFLGAME-A", "series_ticker": "KXNFLGAME", "_paper_market_type": "moneyline"},
        {"ticker": "KXNBAGAME-B", "series_ticker": "KXNBAGAME", "_paper_market_type": "moneyline"},
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await update_market_references(conn, "test-only-key", markets, client=client)

    used = conn.execute(
        "SELECT credits_used FROM bot_sports_api_usage WHERE usage_day=date('now')"
    ).fetchone()
    assert used is not None and used["credits_used"] == 3
    successful_sport = requested[0].split("/sports/")[1].split("/")[0]
    assert state.get_status(conn, f"sports_odds_last_sport:{successful_sport}")
    conn.close()


def test_railway_odds_environment_name_maps_to_settings(monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "test-secret-value")
    settings = Settings(_env_file=None)
    assert settings.odds_api_key == "test-secret-value"

