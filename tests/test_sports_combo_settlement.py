from __future__ import annotations

import json

import pytest

from kalshi_bot.execution import state
from kalshi_bot.strategies.sports_combo import settle_simulated_combos


class ReadOnlyMarketClient:
    async def get_market(self, ticker: str) -> dict:
        return {"ticker": ticker, "result": "yes" if ticker.endswith("A") else "no"}


@pytest.mark.asyncio
async def test_combo_results_persist_and_settle_from_read_only_market_results(tmp_path):
    conn = state.connect(tmp_path / "settlements.db")
    conn.execute(
        "INSERT INTO bot_sports_combo_runs(created_at,strategy,n_legs,stake,entry_price,calc_json,status,fees) "
        "VALUES('2026-12-02T00:00:00+00:00','test',2,10,.25,?,'simulated_pending',.10)",
        (json.dumps({"mode": "paper_analysis_only"}),),
    )
    combo_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    for i, ticker in enumerate(("LEG-A", "LEG-B")):
        conn.execute(
            "INSERT INTO bot_sports_combo_legs(combo_id,leg_index,ticker,event_ticker,sport_key,market_kind,selection,selection_role,probability,decimal_odds,bookmaker) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (combo_id, i, ticker, "EVENT", "americanfootball_nfl", "moneyline", "Team", "home", .5, 2.0, "consensus"),
        )
    conn.commit()

    result = await settle_simulated_combos(conn, ReadOnlyMarketClient())

    assert result == {"checked_markets": 2, "resolved_legs": 2}
    run = conn.execute("SELECT status,outcome,realized_pnl FROM bot_sports_combo_runs WHERE id=?", (combo_id,)).fetchone()
    assert run["status"] == "completed"
    assert run["outcome"] == "loss"
    assert run["realized_pnl"] == pytest.approx(-10.10)
    assert conn.execute("SELECT COUNT(*) FROM bot_sports_combo_legs WHERE won IS NOT NULL").fetchone()[0] == 2
    conn.close()

