"""Sportsbook references with exact game/market/line matching.

The Odds API is optional. This module never supplies a fallback probability:
missing or ambiguous team/line matches stay unmatched. Each provider's prices
are de-vigged within the exact two-way/three-way market before consensus.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import unicodedata
from collections import defaultdict
from statistics import median
from typing import Any

import httpx

from kalshi_bot.data.collector import sports_market_kind

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
STANDARD_MARKETS = ("h2h", "spreads", "totals")
ALTERNATE_MARKETS = ("alternate_spreads", "alternate_totals")
PLAYER_PROP_MARKETS = {
    "points/rebounds/assists": "player_points_rebounds_assists",
    "points + rebounds + assists": "player_points_rebounds_assists",
    "points + rebounds": "player_points_rebounds",
    "points + assists": "player_points_assists",
    "rebounds + assists": "player_rebounds_assists",
    "passing yards": "player_pass_yds", "pass yards": "player_pass_yds",
    "passing touchdowns": "player_pass_tds", "pass touchdowns": "player_pass_tds",
    "rushing yards": "player_rush_yds", "receiving yards": "player_reception_yds",
    "receptions": "player_receptions", "strikeouts": "pitcher_strikeouts",
    "shots on goal": "player_shots_on_goal", "three pointers": "player_threes",
    "3 pointers": "player_threes", "threes": "player_threes",
    "rebounds": "player_rebounds", "assists": "player_assists",
    "points": "player_points", "goals": "player_goals", "shots": "player_shots",
}
SPORT_SERIES = {
    "KXNFL": "americanfootball_nfl",
    "KXNCAAF": "americanfootball_ncaaf",
    "KXNCAAB": "basketball_ncaab",
    "KXNBA": "basketball_nba",
    "KXWNBA": "basketball_wnba",
    "KXMLB": "baseball_mlb",
    "KXNHL": "icehockey_nhl",
    "KXEPL": "soccer_epl",
    "KXMLS": "soccer_usa_mls",
    "KXATP": "tennis_atp",
    "KXWTA": "tennis_wta",
}


def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def decimal_probability(decimal_odds: float) -> float | None:
    if decimal_odds <= 1.0:
        return None
    return 1.0 / decimal_odds


def _market_group_key(market_key: str, outcome: dict[str, Any]) -> tuple[str, float | None, str]:
    point = outcome.get("point")
    try:
        point = float(point) if point is not None else None
    except (TypeError, ValueError):
        point = None
    if market_key == "h2h":
        return market_key, None, ""
    player = normalize_name(str(outcome.get("description") or "")) if market_key.startswith(("player_", "pitcher_", "batter_")) else ""
    if point is None:
        return market_key, None, player
    line = abs(point) if market_key in ("spreads", "alternate_spreads") else point
    return market_key, round(line, 4), player


def flatten_event_odds(event: dict[str, Any]) -> list[dict[str, Any]]:
    """Return source odds and per-book de-vig probabilities, preserving line keys."""
    out: list[dict[str, Any]] = []
    teams = {normalize_name(x) for x in (event.get("home_team"), event.get("away_team")) if x}
    if len(teams) != 2:
        return out
    for book in event.get("bookmakers") or []:
        for market in book.get("markets") or []:
            key = str(market.get("key") or "")
            if key not in STANDARD_MARKETS + ALTERNATE_MARKETS and not key.startswith(("player_", "pitcher_", "batter_")):
                continue
            groups: dict[tuple[str, float | None, str], list[dict[str, Any]]] = defaultdict(list)
            for outcome in market.get("outcomes") or []:
                try:
                    odds = float(outcome.get("price"))
                except (TypeError, ValueError):
                    continue
                implied = decimal_probability(odds)
                if implied is None or not outcome.get("name"):
                    continue
                group_key = _market_group_key(key, outcome)
                groups[group_key].append({**outcome, "decimal_odds": odds, "implied": implied})
            for (market_key, line, _), outcomes in groups.items():
                if len(outcomes) < 2:
                    continue
                # Only complete paired groups are valid references. H2H can be 2 or 3 way.
                total = sum(o["implied"] for o in outcomes)
                if not 0.0 < total:
                    continue
                if market_key != "h2h" and len(outcomes) != 2:
                    continue
                for outcome in outcomes:
                    raw_point = outcome.get("point")
                    out.append({
                        "sport_key": event.get("sport_key"),
                        "event_id": event.get("id"),
                        "commence_time": event.get("commence_time"),
                        "home_team": event.get("home_team"),
                        "away_team": event.get("away_team"),
                        "bookmaker": book.get("key"),
                        "bookmaker_title": book.get("title"),
                        "last_update": market.get("last_update") or book.get("last_update"),
                        "market_key": market_key,
                        "line": line,
                        "point": float(raw_point) if raw_point is not None else None,
                        "outcome": str(outcome["name"]),
                        "player_name": str(outcome.get("description") or "") or None,
                        "decimal_odds": outcome["decimal_odds"],
                        "implied_probability": outcome["implied"],
                        "devig_probability": outcome["implied"] / total,
                        "book_overround": total - 1.0,
                    })
    return out


async def fetch_sport_odds(
    api_key: str,
    sport_key: str,
    *,
    markets: tuple[str, ...] = STANDARD_MARKETS,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Fetch one sport's upcoming/live main odds; returns rows and credits used."""
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=25, trust_env=False)
    try:
        response = await client.get(
            f"{ODDS_API_BASE}/sports/{sport_key}/odds",
            params={
                "apiKey": api_key,
                "regions": "us",
                "markets": ",".join(markets),
                "oddsFormat": "decimal",
                "dateFormat": "iso",
            },
        )
        response.raise_for_status()
        try:
            credits = int(response.headers.get("x-requests-last", len(markets)))
        except (TypeError, ValueError):
            credits = len(markets)
        rows = [row for event in response.json() for row in flatten_event_odds(event)]
        return rows, max(0, credits)
    finally:
        if own_client:
            await client.aclose()


async def fetch_event_odds(
    api_key: str,
    sport_key: str,
    event_id: str,
    *,
    markets: tuple[str, ...] = ALTERNATE_MARKETS,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Fetch additional/alternate lines for one event when provider supports them."""
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=25, trust_env=False)
    try:
        response = await client.get(
            f"{ODDS_API_BASE}/sports/{sport_key}/events/{event_id}/odds",
            params={
                "apiKey": api_key,
                "regions": "us",
                "markets": ",".join(markets),
                "oddsFormat": "decimal",
                "dateFormat": "iso",
            },
        )
        response.raise_for_status()
        try:
            credits = int(response.headers.get("x-requests-last", len(markets)))
        except (TypeError, ValueError):
            credits = len(markets)
        return flatten_event_odds(response.json()), max(0, credits)
    finally:
        if own_client:
            await client.aclose()


def _team_is_named(team: str, text: str) -> bool:
    name = normalize_name(team)
    haystack = f" {normalize_name(text)} "
    return bool(name and f" {name} " in haystack)


def _line_from_market(market: dict[str, Any], text: str) -> float | None:
    for field in ("floor_strike", "cap_strike"):
        try:
            if market.get(field) is not None:
                return float(market[field])
        except (TypeError, ValueError):
            pass
    # Read an explicit line from the contract text. Do not parse dates/tickers.
    found = re.findall(r"(?<![A-Za-z0-9])([+-]?\d{1,3}(?:\.\d+)?)", text)
    if not found:
        return None
    try:
        return float(found[-1])
    except ValueError:
        return None


def _selected_outcome_name(market: dict[str, Any], event: dict[str, Any], kind: str) -> str | None:
    title = str(market.get("yes_sub_title") or market.get("yes_title")
                or market.get("subtitle") or market.get("title") or "")
    normalized = normalize_name(title)
    candidates = [event.get("home_team"), event.get("away_team")]
    matches = [team for team in candidates if team and _team_is_named(team, title)]
    if len(matches) == 1:
        return str(matches[0])
    if kind in ("total", "alternative_total", "player_prop"):
        if "over" in normalized:
            return "Over"
        if "under" in normalized:
            return "Under"
    return None


def _player_prop_key(market: dict[str, Any]) -> str | None:
    raw = " ".join(str(market.get(k) or "") for k in
                    ("ticker", "title", "subtitle", "yes_sub_title", "event_title"))
    text = normalize_name(raw)
    alternative = any(word in text.split() for word in ("alt", "alternate", "alternative")) or bool(re.search(r"\d\s*\+", raw))
    base = next((value for needle, value in sorted(PLAYER_PROP_MARKETS.items(), key=lambda p: -len(p[0]))
                 if normalize_name(needle) in text), None)
    if not base:
        return None
    return base + "_alternate" if alternative else base


def match_market_reference(
    market: dict[str, Any],
    event: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    min_bookmakers: int = 2,
) -> dict[str, Any] | None:
    """Match only exact event, outcome, market class, and numeric line references."""
    kind = market.get("_paper_market_type") or sports_market_kind(market)
    keys = {
        "moneyline": ("h2h",), "spread": ("spreads",),
        "alternative_spread": ("alternate_spreads",),
        "total": ("totals",), "alternative_total": ("alternate_totals",),
        "player_prop": ((_player_prop_key(market),) if _player_prop_key(market) else None),
    }.get(str(kind))
    if not keys:
        return None
    market_text = " ".join(str(market.get(k) or "") for k in ("yes_sub_title", "title", "subtitle", "event_title"))
    if not event.get("home_team") or not event.get("away_team"):
        return None
    # The Kalshi market itself must identify both teams. The provider event's
    # names cannot be used to validate itself; that would make every game match.
    if not _team_is_named(str(event["home_team"]), market_text):
        return None
    if not _team_is_named(str(event["away_team"]), market_text):
        return None
    selected = _selected_outcome_name(market, event, str(kind))
    if selected is None:
        return None
    line = None
    if kind in ("spread", "alternative_spread", "total", "alternative_total", "player_prop"):
        line = _line_from_market(market, market_text)
        if line is None:
            return None
    player_name = None
    if kind == "player_prop":
        player_names = {str(row.get("player_name") or "") for row in rows
                        if row.get("event_id") == event.get("id") and row.get("market_key") in keys}
        player_names = {name for name in player_names if name and _team_is_named(name, market_text)}
        if len(player_names) != 1:
            return None
        player_name = next(iter(player_names))
    matched: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("event_id") != event.get("id") or row.get("market_key") not in keys:
            continue
        if row.get("line") != (abs(line) if kind in ("spread", "alternative_spread") else line):
            if not (kind == "moneyline" and row.get("line") is None):
                continue
        if normalize_name(str(row.get("outcome"))) != normalize_name(selected):
            continue
        if kind == "player_prop" and normalize_name(str(row.get("player_name") or "")) != normalize_name(player_name or ""):
            continue
        bookmaker = str(row.get("bookmaker") or "")
        if bookmaker:
            matched[bookmaker] = row
    if len(matched) < min_bookmakers:
        return None
    return {
        "sport_key": event.get("sport_key"),
        "event_id": event.get("id"),
        "commence_time": event.get("commence_time"),
        "home_team": event.get("home_team"),
        "away_team": event.get("away_team"),
        "market_key": keys[0],
        "line": line,
        "selection": selected,
        "player_name": player_name,
        "probability": median(float(x["devig_probability"]) for x in matched.values()),
        "decimal_odds": median(float(x["decimal_odds"]) for x in matched.values()),
        "bookmaker_count": len(matched),
        "bookmakers": sorted(matched),
        "source": "The Odds API median of per-book de-vig probabilities",
    }


def sport_key_for_market(market: dict[str, Any]) -> str | None:
    series = str(market.get("series_ticker") or market.get("ticker") or "").upper()
    return next((key for prefix, key in SPORT_SERIES.items() if series.startswith(prefix)), None)


def _market_text(market: dict[str, Any]) -> str:
    return " ".join(str(market.get(k) or "") for k in
                     ("ticker", "title", "subtitle", "yes_sub_title", "event_title", "event_ticker"))


async def update_market_references(
    conn,
    api_key: str,
    markets: list[dict[str, Any]],
    *,
    daily_credit_limit: int = 15,
    min_bookmakers: int = 2,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Refresh live market references within a persisted daily API-credit budget."""
    from kalshi_bot.execution import state

    own_client = client is None
    client = client or httpx.AsyncClient(timeout=25, trust_env=False)
    today = dt.datetime.now(dt.UTC).date().isoformat()
    now = dt.datetime.now(dt.UTC)
    row = conn.execute(
        "SELECT credits_used FROM bot_sports_api_usage WHERE usage_day=?", (today,)
    ).fetchone()
    credits_used = int(row["credits_used"]) if row else 0
    new_spend = 0

    def record_credit_spend(spent: int) -> None:
        nonlocal credits_used, new_spend
        spent = max(0, int(spent))
        credits_used += spent
        new_spend += spent
        conn.execute(
            "INSERT INTO bot_sports_api_usage(usage_day,credits_used,updated_at) VALUES(?,?,?) "
            "ON CONFLICT(usage_day) DO UPDATE SET credits_used=excluded.credits_used,updated_at=excluded.updated_at",
            (today, credits_used, now.isoformat()),
        )
        state.set_status(conn, "sports_odds_credits_used", str(credits_used))
        conn.commit()

    def recently_requested(status_key: str, interval_seconds: int = 900) -> bool:
        last_value = state.get_status(conn, status_key, "") or ""
        if not last_value:
            return False
        try:
            last_time = dt.datetime.fromisoformat(last_value.replace("Z", "+00:00"))
            return (now - last_time).total_seconds() < interval_seconds
        except (TypeError, ValueError):
            return False
    previous = state.get_status(conn, "sports_odds_last_refresh", "") or ""
    if previous:
        try:
            last = dt.datetime.fromisoformat(previous.replace("Z", "+00:00"))
            if (now - last).total_seconds() < 900:
                if own_client:
                    await client.aclose()
                return {"updated": False, "reason": "refresh interval", "credits_used": credits_used,
                        "sports": [], "requests": []}
        except ValueError:
            pass
    if credits_used >= daily_credit_limit:
        if own_client:
            await client.aclose()
        return {"updated": False, "reason": "daily credit budget reached", "credits_used": credits_used,
                "sports": [], "requests": []}

    active_sports: dict[str, int] = defaultdict(int)
    for market in markets:
        sport = sport_key_for_market(market)
        if sport:
            active_sports[sport] += 1
    sports = sorted(active_sports, key=lambda key: (-active_sports[key], key))
    if not sports:
        if own_client:
            await client.aclose()
        # A scan with no sports markets is not a provider refresh. Do not start
        # the 15-minute cooldown: a sports event may enter the next market scan.
        return {"updated": False, "reason": "no supported sports markets", "credits_used": credits_used,
                "sports": [], "requests": [], "sports_market_candidates": 0}

    # Rotate the starting league daily so the free tier does not starve the
    # same lower-volume sports forever.
    rotation = now.date().toordinal() % len(sports)
    sports = sports[rotation:] + sports[:rotation]
    event_rows: dict[str, dict[str, Any]] = {}
    odds_rows: list[dict[str, Any]] = []
    requests_made = []
    try:
        for sport in sports:
            sport_cache_key = f"sports_odds_last_sport:{sport}"
            if recently_requested(sport_cache_key):
                continue
            estimate = len(STANDARD_MARKETS)
            if credits_used + estimate > daily_credit_limit:
                continue
            response = await client.get(
                f"{ODDS_API_BASE}/sports/{sport}/odds",
                params={"apiKey": api_key, "regions": "us",
                        "markets": ",".join(STANDARD_MARKETS),
                        "oddsFormat": "decimal", "dateFormat": "iso"},
            )
            response.raise_for_status()
            try:
                spent = int(response.headers.get("x-requests-last", estimate))
            except (TypeError, ValueError):
                spent = estimate
            record_credit_spend(spent)
            # Persist the successful fetch before JSON processing so a later
            # malformed event or timeout cannot cause duplicate paid credits.
            state.set_status(conn, sport_cache_key, now.isoformat())
            conn.commit()
            events = response.json()
            if not isinstance(events, list):
                raise TypeError(f"sportsbook event payload for {sport} is not a list")
            for event in events:
                if not isinstance(event, dict):
                    continue
                event_rows[str(event.get("id"))] = event
                odds_rows.extend(flatten_event_odds(event))
            requests_made.append({"sport": sport, "credits": spent, "events": len(events)})

        # Pull alternate and player-prop lines only for exact currently-scanned
        # sports contracts. Non-featured markets cost quota per returned key.
        remaining_alt_budget = daily_credit_limit - credits_used
        extra_needed: dict[str, dict[str, Any]] = {}
        for market in markets:
            kind = market.get("_paper_market_type") or sports_market_kind(market)
            if kind not in ("alternative_spread", "alternative_total", "player_prop"):
                continue
            sport = sport_key_for_market(market)
            keys = {
                "alternative_spread": ["alternate_spreads"],
                "alternative_total": ["alternate_totals"],
                "player_prop": [_player_prop_key(market)] if _player_prop_key(market) else [],
            }.get(kind, [])
            if not keys or not sport:
                continue
            for event_id, event in event_rows.items():
                if event.get("sport_key") != sport:
                    continue
                text = _market_text(market)
                if (_team_is_named(str(event.get("home_team") or ""), text)
                    and _team_is_named(str(event.get("away_team") or ""), text)):
                    item = extra_needed.setdefault(event_id, {"sport": sport, "markets": set()})
                    item["markets"].update(keys)
        for event_id, item in extra_needed.items():
            sport, extra_keys = item["sport"], sorted(item["markets"])
            if len(extra_keys) > remaining_alt_budget:
                continue
            event_cache_key = f"sports_odds_last_event:{sport}:{event_id}:{','.join(extra_keys)}"
            if recently_requested(event_cache_key):
                continue
            response = await client.get(
                f"{ODDS_API_BASE}/sports/{sport}/events/{event_id}/odds",
                params={"apiKey": api_key, "regions": "us",
                        "markets": ",".join(extra_keys),
                        "oddsFormat": "decimal", "dateFormat": "iso"},
            )
            response.raise_for_status()
            try:
                spent = int(response.headers.get("x-requests-last", len(ALTERNATE_MARKETS)))
            except (TypeError, ValueError):
                spent = len(extra_keys)
            record_credit_spend(spent)
            remaining_alt_budget = daily_credit_limit - credits_used
            state.set_status(conn, event_cache_key, now.isoformat())
            conn.commit()
            event = response.json()
            if not isinstance(event, dict):
                raise TypeError(f"sportsbook event payload for {event_id} is not an object")
            event_rows[event_id] = event
            odds_rows.extend(flatten_event_odds(event))
            requests_made.append({"sport": sport, "event_id": event_id,
                                  "credits": spent, "extra_markets": extra_keys})

        observed_at = now.isoformat()
        references = []
        for market in markets:
            sport = sport_key_for_market(market)
            if not sport:
                continue
            matching_events = [ev for ev in event_rows.values()
                               if ev.get("sport_key") == sport
                               and _team_is_named(str(ev.get("home_team") or ""), _market_text(market))
                               and _team_is_named(str(ev.get("away_team") or ""), _market_text(market))]
            # If the exact team names identify multiple fixtures, do not guess.
            if len(matching_events) != 1:
                continue
            event = matching_events[0]
            reference = match_market_reference(
                market, event,
                [r for r in odds_rows if r.get("event_id") == event.get("id")],
                min_bookmakers=min_bookmakers,
            )
            if reference is None:
                continue
            ref = {**reference, "ticker": market["ticker"],
                   "event_ticker": market.get("event_ticker") or "",
                   "market_kind": market.get("_paper_market_type") or sports_market_kind(market),
                   "observed_at": observed_at}
            references.append(ref)
            conn.execute(
                "INSERT INTO bot_sports_reference_snapshots(observed_at,ticker,event_ticker,sport_key,market_key,line,yes_probability,yes_decimal_odds,no_decimal_odds,bookmaker_count,bookmakers,source,raw_json) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (observed_at, ref["ticker"], ref["event_ticker"], str(ref["sport_key"]),
                 ref["market_key"], ref.get("line"), ref["probability"], ref.get("decimal_odds"),
                 None, ref["bookmaker_count"], json.dumps(ref["bookmakers"]),
                 "The Odds API", json.dumps(ref, separators=(",", ":"))),
            )
        state.set_status(conn, "sports_odds_last_refresh", observed_at)
        state.set_status(conn, "sports_odds_credits_used", str(credits_used))
        state.set_status(conn, "sports_odds_matches", str(len(references)))
        conn.commit()
        return {"updated": True, "credits_used": credits_used,
                "daily_credit_limit": daily_credit_limit, "requests": requests_made,
                "sports": sports, "sports_market_candidates": sum(active_sports.values()),
                "matched_markets": len(references), "markets": references}
    finally:
        if own_client:
            await client.aclose()

