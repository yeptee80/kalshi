from __future__ import annotations

import asyncio
import datetime as dt

from kalshi_bot.execution import state
from kalshi_bot.execution.competition import CompetitionArena, ENGINES
from kalshi_bot.execution.util import Book
from kalshi_bot.strategies.base import Context, MarketState, Signal, Strategy


class PositiveEdge(Strategy):
    name = "test_positive_edge"

    def generate_signals(self, market, ctx):
        if ctx.positions.get(market.ticker):
            return []
        return [Signal(market.ticker, "yes", 10, 0.75,
                       reason="test", strategy=self.name)]


def market(result=""):
    now = dt.datetime.now(dt.UTC)
    return MarketState(
        ticker="KXTEST-EVENT", ts=now, yes_bid=0.35, yes_ask=0.36, last=0.35,
        volume=100, meta={"event_ticker": "KXTEST-EVENT", "result": result,
                          "_paper_category": "Test", "_paper_duration_bucket": "under_1h",
                          "close_time": (now + dt.timedelta(minutes=30)).isoformat()},
    )


def test_four_accounts_are_isolated_and_master_holds_unvalidated_strategies(tmp_path):
    conn = state.connect(tmp_path / "competition.db")
    arena = CompetitionArena(conn)
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    report = arena.run([market()], {"KXTEST-EVENT": book}, Context(), [PositiveEdge()], {})

    assert set(report["leaderboard"]) == set(ENGINES)
    assert report["paper_only"] is True
    assert report["master_status"] == "research_hold_insufficient_validation"
    accounts = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}
    assert accounts["original_champion"] < 1000
    assert accounts["adaptive_intelligence"] == 1000
    assert accounts["technical_quant"] == 1000
    assert accounts["master_brain"] == 1000
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='master_brain'"
    ).fetchone()[0] == 0
    conn.close()


def test_each_competitor_reviews_yes_and_no_for_every_strategy_signal(tmp_path):
    conn = state.connect(tmp_path / "competition-two-sided.db")
    arena = CompetitionArena(conn)
    # Give each isolated engine the same signal so the test proves the arena's
    # side expansion applies uniformly, independent of strategy family.
    arena.strategy_sets = lambda champion: {engine: [PositiveEdge()] for engine in ENGINES}
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    arena.run([market()], {"KXTEST-EVENT": book}, Context(), [PositiveEdge()], {})

    for engine in ENGINES:
        sides = {row[0] for row in conn.execute(
            "SELECT DISTINCT side FROM bot_competition_decisions WHERE engine=?",
            (engine,),
        )}
        assert sides == {"yes", "no"}
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE ticker='KXTEST-EVENT' "
        "GROUP BY engine HAVING COUNT(*) > 1"
    ).fetchone() is None
    conn.close()


def test_competition_sizes_to_visible_liquidity_before_rejecting(tmp_path):
    conn = state.connect(tmp_path / "competition-partial-depth.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {engine: [PositiveEdge()] for engine in ENGINES}
    book = Book(bids=[(0.35, 2)], asks=[(0.36, 2)])
    report = arena.run([market()], {"KXTEST-EVENT": book}, Context(), [PositiveEdge()], {})

    trade = conn.execute(
        "SELECT contracts FROM bot_competition_trades WHERE engine='original_champion'"
    ).fetchone()
    assert tuple(trade) == (2.0,)
    assert report["leaderboard"]["original_champion"]["yes_opportunities_evaluated"] >= 1
    assert report["leaderboard"]["original_champion"]["no_opportunities_evaluated"] >= 1
    conn.close()


def test_adaptive_engine_uses_validated_model_when_specialist_feeds_are_empty(tmp_path, monkeypatch):
    conn = state.connect(tmp_path / "competition-adaptive-model.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {
        "original_champion": [], "adaptive_intelligence": [],
        "technical_quant": [], "master_brain": [],
    }
    monkeypatch.setattr("kalshi_bot.execution.competition.predict_yes", lambda model, features: 0.8)
    candidate = market()
    candidate.meta["_paper_intelligence"] = {"entry_allowed": True}
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])

    report = arena.run([candidate], {candidate.ticker: book}, Context(), [], {"validated": True})

    assert report["engines"]["adaptive_intelligence"]["signals"] == 2
    assert report["engines"]["adaptive_intelligence"]["entries"] == 1
    assert tuple(conn.execute(
        "SELECT strategy FROM bot_competition_trades WHERE engine='adaptive_intelligence'"
    ).fetchone()) == ("adaptive_model_edge",)
    conn.close()


def test_competition_settlement_changes_only_competition_ledger(tmp_path):
    conn = state.connect(tmp_path / "competition-settlement.db")
    arena = CompetitionArena(conn)
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    arena.run([market()], {"KXTEST-EVENT": book}, Context(), [PositiveEdge()], {})
    before = conn.execute("SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'").fetchone()[0]
    arena.run([market("yes")], {"KXTEST-EVENT": book}, Context(), [PositiveEdge()], {})
    after = conn.execute("SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'").fetchone()[0]

    assert after > before
    assert tuple(conn.execute("SELECT status,market_result FROM bot_competition_trades").fetchone()) == ("closed", "yes")
    assert conn.execute("SELECT COUNT(*) FROM bot_fills").fetchone()[0] == 0
    conn.close()


def test_master_validation_requires_distinct_events_and_positive_later_holdout(tmp_path):
    conn = state.connect(tmp_path / "master-validation.db")
    arena = CompetitionArena(conn)
    for index in range(20):
        conn.execute(
            "INSERT INTO bot_competition_trades"
            "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
            "strategy,category,duration_bucket,event_ticker,fair_value_yes,entry_market_yes,market_result,"
            "opened_at,closed_at,close_reason,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'closed')",
            ("technical_quant", f"T{index}", "yes", 1, 0.5, 0.01, 1, 0, 0.49,
             "candidate", "Test", "under_1h", f"E{index}", 0.9, 0.5, "yes",
             f"2026-12-{index + 1:02}T00:00:00+00:00",
             f"2026-12-{index + 1:02}T00:01:00+00:00", "official_settlement"),
        )
    conn.commit()
    assert "candidate" in arena._master_validated()

    # Twenty contracts tied to one event still represent only one independent outcome.
    conn.execute("UPDATE bot_competition_trades SET event_ticker='E0'")
    conn.commit()
    assert "candidate" not in arena._master_validated()
    conn.close()


def test_competition_probability_learning_uses_engine_specific_resolved_holdout(tmp_path):
    conn = state.connect(tmp_path / "competition-calibration.db")
    arena = CompetitionArena(conn)
    for index in range(40):
        actual = "yes" if index % 5 in (0, 1, 2) else "no"
        conn.execute(
            "INSERT INTO bot_competition_trades"
            "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
            "strategy,category,duration_bucket,event_ticker,fair_value_yes,market_result,opened_at,closed_at,status) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'closed')",
            ("adaptive_intelligence", f"CAL-{index}", "yes", 1, 0.5, 0.01, 1, 0,
             0.1, "sports_devig", "Sports", "1h_to_1d", f"GAME-{index}", 0.8, actual,
             f"2026-11-{(index % 28) + 1:02}T00:00:00+00:00",
             f"2026-12-{(index % 7) + 1:02}T00:00:00+00:00"),
        )
    conn.commit()

    calibrated, evidence = arena._calibrate_probability(
        "adaptive_intelligence", "sports_devig", "NEW-GAME", 0.8,
    )
    untouched, other_engine = arena._calibrate_probability(
        "technical_quant", "sports_devig", "NEW-GAME", 0.8,
    )
    held_out_event, same_event = arena._calibrate_probability(
        "adaptive_intelligence", "sports_devig", "GAME-0", 0.8,
    )

    assert evidence["active"] is True
    assert evidence["validation_samples"] == 12
    assert evidence["holdout_brier_gain"] > 0.005
    assert calibrated < 0.8
    assert untouched == 0.8 and other_engine["active"] is False
    assert held_out_event == 0.8 and same_event["active"] is True
    conn.close()


def test_competition_settlement_worker_uses_verified_market_result(tmp_path):
    conn = state.connect(tmp_path / "competition-settlement-worker.db")
    arena = CompetitionArena(conn)
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    arena.run([market()], {"KXTEST-EVENT": book}, Context(), [PositiveEdge()], {})
    conn.execute(
        "UPDATE bot_competition_trades SET close_time='2020-01-01T00:00:00+00:00' WHERE status='open'"
    )
    conn.commit()

    class Client:
        async def get_market(self, ticker):
            return {"ticker": ticker, "status": "finalized", "result": "yes"}

    result = asyncio.run(arena.settle_expired(Client()))
    assert result["settled"] == 1
    assert tuple(conn.execute(
        "SELECT status,market_result,close_reason FROM bot_competition_trades"
    ).fetchone()) == ("closed", "yes", "official_settlement")
    conn.close()
