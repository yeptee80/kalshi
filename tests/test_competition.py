from __future__ import annotations

import asyncio
import datetime as dt
import json
import pytest

from kalshi_bot.execution import state
from kalshi_bot.execution.competition import (
    CompetitionArena, ENGINES, ACTIVE_ENGINES, _adaptive_trail_giveback,
    _dynamic_stop_loss, _signal_invalidation, _risk_adjusted_contract_count,
    _original_risk_adjusted_contract_count, _review_sized_lot,
    _original_fresh_candle_model_blend, _original_strategy_has_profitable_holdout,
)
from kalshi_bot.execution.util import Book
from kalshi_bot.strategies.base import Context, MarketState, Signal, Strategy


class PositiveEdge(Strategy):
    name = "test_positive_edge"

    def generate_signals(self, market, ctx):
        if ctx.positions.get(market.ticker):
            return []
        return [Signal(market.ticker, "yes", 10, 0.75,
                       reason="test", strategy=self.name)]


class WeakEdge(Strategy):
    name = "test_weak_edge"

    def generate_signals(self, market, ctx):
        return [Signal(market.ticker, "yes", 1, 0.40,
                       reason="deliberately weak for unfiltered shadow", strategy=self.name)]


class ModerateEdge(Strategy):
    name = "test_moderate_edge"

    def generate_signals(self, market, ctx):
        return [Signal(market.ticker, "yes", 1, 0.408,
                       reason="small but positive conservative edge", strategy=self.name)]


class LargePaperEntry(Strategy):
    name = "test_large_paper_entry"

    def generate_signals(self, market, ctx):
        return [Signal(market.ticker, "yes", 1000, 0.80,
                       reason="sizing-limit test", strategy=self.name)]

class ValidatedTailSeller(Strategy):
    name = "tail_seller"
    single_sided_shadow_signal = True

    def generate_signals(self, market, ctx):
        return [Signal(market.ticker, "no", 25, 0.012,
                       reason="validated positive-net tail-seller test", strategy=self.name)]


def market(result=""):
    now = dt.datetime.now(dt.UTC)
    return MarketState(
        ticker="KXTEST-EVENT", ts=now, yes_bid=0.35, yes_ask=0.36, last=0.35,
        volume=100, meta={"event_ticker": "KXTEST-EVENT", "result": result,
                          "_paper_category": "Financials", "_paper_duration_bucket": "under_1h",
                          "close_time": (now + dt.timedelta(minutes=30)).isoformat()},
    )


def sports_market(result=""):
    candidate = market(result)
    candidate.ticker = "KXNBAGAME-TEST-EVENT"
    candidate.meta.update({"event_ticker": candidate.ticker, "series_ticker": "KXNBAGAME",
                           "_paper_category": "Sports"})
    return candidate


def test_original_blends_validated_model_only_on_fresh_mid_price_quotes():
    fresh = {"entry_allowed": True, "candle_age_seconds": 45.0}
    stale = {"entry_allowed": True, "candle_age_seconds": 181.0}

    # The validated model is a vote in either direction, never a probability uplift.
    assert _original_fresh_candle_model_blend(0.70, 0.80, fresh, 0.60) == pytest.approx(0.75)
    assert _original_fresh_candle_model_blend(0.70, 0.60, fresh, 0.60) == pytest.approx(0.65)
    # YES mid 40c means the complementary NO contract is 60c.
    assert _original_fresh_candle_model_blend(0.70, 0.80, fresh, 0.40) == pytest.approx(0.75)
    assert _original_fresh_candle_model_blend(0.70, 0.80, stale, 0.60) == pytest.approx(0.70)
    assert _original_fresh_candle_model_blend(0.70, 0.80, fresh, 0.81) == pytest.approx(0.70)
    assert _original_fresh_candle_model_blend(0.70, None, fresh, 0.60) == pytest.approx(0.70)


def test_four_accounts_are_isolated_and_master_holds_unvalidated_strategies(tmp_path):
    conn = state.connect(tmp_path / "competition.db")
    arena = CompetitionArena(conn)
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    report = arena.run([market()], {"KXTEST-EVENT": book}, Context(), [PositiveEdge()], {})
    candidate = market()
    arena.run([candidate], {candidate.ticker: book}, Context(), [PositiveEdge()], {})
    candidate.meta["result"] = "yes"
    report = arena.run([candidate], {candidate.ticker: book}, Context(), [PositiveEdge()], {})

    assert set(report["leaderboard"]) == set(ACTIVE_ENGINES)
    assert "adaptive_intelligence" not in report["leaderboard"]
    assert report["retired_engines"]["adaptive_intelligence"]["status"] == "settlement_only"
    assert report["paper_only"] is True
    assert report["master_status"] == "research_hold_insufficient_validation"
    accounts = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}
    assert accounts["original_champion"] > 1000
    assert accounts["adaptive_intelligence"] == 1000
    assert accounts["technical_quant"] == 1000
    assert accounts["master_brain"] == 1000
    assert accounts["champion_copy_a"] > 1000
    assert accounts["champion_copy_b"] > 1000
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='master_brain'"
    ).fetchone()[0] == 0
    trade_trace = conn.execute(
        "SELECT entry_reason,hold_decision_count,last_hold_reason,exit_reason_detail "
        "FROM bot_competition_trades WHERE engine='original_champion'"
    ).fetchone()
    assert trade_trace[0] == "test"
    assert trade_trace[1] >= 1
    assert "waiting_for_net_gain_threshold" in trade_trace[2]
    assert "official_settlement" in trade_trace[3]
    conn.close()


def test_champion_copies_have_independent_financial_ledgers_and_position_caps(tmp_path):
    conn = state.connect(tmp_path / "champion-copies.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {
        engine: [LargePaperEntry()] for engine in ENGINES
    }
    candidates = [market() for _ in range(12)]
    for index, candidate in enumerate(candidates):
        candidate.ticker = f"KXFIN-COPY-{index}"
        candidate.meta["event_ticker"] = candidate.ticker
    book = Book(bids=[(0.35, 1000)], asks=[(0.36, 1000)])

    report = arena.run(candidates, {item.ticker: book for item in candidates},
                       Context(), [LargePaperEntry()], {})

    for engine, expected_positions, max_position_cost in (
        ("champion_copy_a", 4, 25.0),
        ("champion_copy_b", 10, 10.0),
    ):
        rows = conn.execute(
            "SELECT ticker,contracts,entry_price,entry_fee FROM bot_competition_trades "
            "WHERE engine=? AND status='open'", (engine,),
        ).fetchall()
        assert len(rows) == expected_positions
        assert len({row[0] for row in rows}) == expected_positions
        assert all(row[1] * row[2] + row[3] <= max_position_cost + 1e-8 for row in rows)
        assert sum(row[1] * row[2] for row in rows) <= 100.0 + 1e-8
        assert report["leaderboard"][engine]["exposure_within_current_limit"] is True
        assert report["leaderboard"][engine]["risk_profile"]["max_open_positions"] == expected_positions

    copy_a_trades = conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='champion_copy_a'"
    ).fetchone()[0]
    copy_b_trades = conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='champion_copy_b'"
    ).fetchone()[0]
    assert copy_a_trades == 4 and copy_b_trades == 10
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='master_brain'"
    ).fetchone()[0] == 0
    conn.close()


def test_aggressive_champion_inherits_original_strategy_but_not_its_results(tmp_path):
    conn = state.connect(tmp_path / "aggressive-independent-ledger.db")
    arena = CompetitionArena(conn)
    conn.execute(
        "UPDATE bot_competition_accounts SET cash=900,realized_net=-100 "
        "WHERE engine='original_champion'"
    )
    conn.execute(
        "INSERT INTO bot_competition_trades"
        "(engine,ticker,side,contracts,entry_price,entry_fee,realized_net,strategy,"
        "fair_value_yes,opened_at,closed_at,status) "
        "VALUES('original_champion','ORIGINAL-HISTORY','yes',1,0.5,0,-1,'inherited',"
        "0.4,'2026-12-09T00:00:00Z','2026-12-09T00:01:00Z','closed')"
    )
    conn.commit()
    arena.strategy_sets = lambda champion: {
        "original_champion": [PositiveEdge()],
        "champion_copy_a": [], "champion_copy_b": [],
        "aggressive_champion": [PositiveEdge()],
        "adaptive_intelligence": [], "technical_quant": [], "master_brain": [],
    }
    candidate = market()
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    report = arena.run(
        [candidate], {candidate.ticker: book}, Context(), [PositiveEdge()], {},
        engine_names=("aggressive_champion",),
    )

    accounts = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}
    assert accounts["original_champion"] == 900
    assert accounts["aggressive_champion"] < 1000
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades "
        "WHERE engine='original_champion' AND status='closed'"
    ).fetchone()[0] == 1
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='aggressive_champion'"
    ).fetchone()[0] == 1
    assert report["leaderboard"]["aggressive_champion"]["closed_trades"] == 0
    assert report["leaderboard"]["aggressive_champion"]["risk_profile"][
        "daily_loss_limit_dollars"] == 100.0
    assert report["leaderboard"]["aggressive_champion"]["open_exposure_limit"] <= 100.0
    conn.close()


def test_aggressive_calibration_excludes_original_history_and_pnl(tmp_path):
    conn = state.connect(tmp_path / "aggressive-calibration-prior.db")
    arena = CompetitionArena(conn)
    for index in range(50):
        observed = dt.datetime(2026, 10, 1, tzinfo=dt.UTC) + dt.timedelta(days=index)
        conn.execute(
            "INSERT INTO bot_competition_trades"
            "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
            "strategy,event_ticker,fair_value_yes,market_result,opened_at,closed_at,status) "
            "VALUES('original_champion',?,'yes',1,0.5,0,1,0,0,'inherited_strategy',?,'0.3',"
            "'yes',?,?, 'closed')",
            (f"ORIGINAL-CAL-{index}", f"ORIGINAL-EVENT-{index}",
             observed.isoformat(), (observed + dt.timedelta(minutes=1)).isoformat()),
        )
    conn.commit()

    calibrated, audit = arena._calibrate_probability(
        "aggressive_champion", "inherited_strategy", "NEW-EVENT", 0.50,
    )
    assert audit["samples"] == 0
    assert audit["inherited_original_samples"] == 0
    assert audit["own_engine_samples"] == 0
    assert audit["active"] is False
    assert calibrated == 0.50
    assert arena.leaderboard({})["aggressive_champion"]["closed_trades"] == 0
    assert arena.leaderboard({})["original_champion"]["closed_trades"] == 50
    conn.close()


def test_aggressive_champion_respects_position_and_daily_loss_caps(tmp_path):
    conn = state.connect(tmp_path / "aggressive-risk-caps.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {
        engine: [LargePaperEntry()] if engine == "aggressive_champion" else []
        for engine in ENGINES
    }
    markets = []
    for index in range(20):
        candidate = market()
        candidate.ticker = f"KXFIN-AGGRESSIVE-{index}"
        candidate.meta["event_ticker"] = candidate.ticker
        markets.append(candidate)
    book = Book(bids=[(0.35, 1000)], asks=[(0.36, 1000)])
    arena.run(markets, {item.ticker: book for item in markets}, Context(),
              [LargePaperEntry()], {}, engine_names=("aggressive_champion",))
    positions = conn.execute(
        "SELECT COUNT(*),COALESCE(SUM(contracts*(entry_price)+entry_fee),0),"
        "MAX(contracts*entry_price+entry_fee) FROM bot_competition_trades "
        "WHERE engine='aggressive_champion' AND status='open'"
    ).fetchone()
    assert positions[0] <= 10
    assert positions[1] <= 100.0
    assert positions[2] <= 25.0

    # A $100 same-day loss blocks new entries without liquidating or rewriting
    # the already-recorded outcome history.
    daily_conn = state.connect(tmp_path / "aggressive-daily-stop.db")
    daily_arena = CompetitionArena(daily_conn)
    daily_arena.strategy_sets = lambda champion: {
        engine: [LargePaperEntry()] if engine == "aggressive_champion" else []
        for engine in ENGINES
    }
    daily_conn.execute(
        "UPDATE bot_competition_accounts SET cash=900,realized_net=-100,day_key=?,"
        "day_start_equity=1000 WHERE engine='aggressive_champion'",
        (dt.datetime.now(dt.UTC).date().isoformat(),),
    )
    daily_conn.execute(
        "INSERT INTO bot_competition_trades"
        "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
        "strategy,fair_value_yes,market_result,opened_at,closed_at,status) "
        "VALUES('aggressive_champion','AGGRESSIVE-PRIOR-LOSS','yes',1,0.5,0,0,0,-100,"
        "'prior_loss',0.1,'no','2026-12-10T00:00:00Z','2026-12-10T00:01:00Z','closed')"
    )
    daily_conn.commit()
    before = daily_conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='aggressive_champion'"
    ).fetchone()[0]
    blocked = market()
    blocked.ticker = "KXFIN-AGGRESSIVE-DAILY-STOP"
    blocked.meta["event_ticker"] = blocked.ticker
    daily_arena.run([blocked], {blocked.ticker: book}, Context(), [LargePaperEntry()], {},
                    engine_names=("aggressive_champion",))
    after = daily_conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='aggressive_champion'"
    ).fetchone()[0]
    assert after == before
    assert daily_conn.execute(
        "SELECT COUNT(*) FROM bot_competition_decisions WHERE engine='aggressive_champion' "
        "AND reason='competition_daily_loss_stop'"
    ).fetchone()[0] >= 1
    daily_conn.close()
    conn.close()


def test_experimental_sizing_only_scales_down_for_net_reward_risk_and_liquidity():
    assert _risk_adjusted_contract_count(100, 0.40, 0.08, 80) == 80
    assert _risk_adjusted_contract_count(100, 0.80, 0.08, 100) < 100
    assert _risk_adjusted_contract_count(100, 0.80, 0.04, 100) == 0
    assert _risk_adjusted_contract_count(100, 0.40, 0.20, 2) == 2


def test_original_sizing_never_increases_and_keeps_only_positive_one_contract_signal():
    assert _original_risk_adjusted_contract_count(1, 0.36, 0.005, 20) == 1
    assert _original_risk_adjusted_contract_count(1, 0.36, 0.0, 20) == 0
    assert _original_risk_adjusted_contract_count(25, 0.93, 0.05, 100) == 0
    assert _original_risk_adjusted_contract_count(25, 0.40, 0.06, 100) < 25

def test_original_sizer_falls_back_to_one_qualified_high_price_contract():
    from kalshi_bot.execution.decision_review import review_candidate

    book = Book(bids=[(0.08, 25)], asks=[(0.10, 25)])
    options = dict(
        side="no", strategy_yes_probability=0.012, model_yes_probability=0.02,
        book=book, minimum_net_edge=0.005,
        require_validated_model_for_expensive_contract=True,
        require_validated_model_for_high_confidence=True,
    )
    one_contract = review_candidate(**options, requested_contracts=1)
    assert one_contract["allowed"]
    assert 0 < one_contract["conservative_net_per_contract"] / one_contract["executable_entry_price"] < 0.10

    count, review = _review_sized_lot(
        "original_champion", 25, 25, 25, 25.0, options,
        allow_original_one_lot_fallback=True,
    )
    assert count == 1
    assert review["allowed"]

    # If the multi-contract size rounded to zero, reconsider exactly one lot
    # only when its own fee-aware review, available cash, and visible depth pass.
    count, review = _review_sized_lot(
        "original_champion", 25, 0, 25, 1.0, options,
        allow_original_one_lot_fallback=True,
    )
    assert count == 1
    assert review["allowed"]

    # The final budget recheck uses the same narrow fallback when it receives
    # a one-lot cap after the initial multi-contract scaler returned zero.
    count, _ = _review_sized_lot("original_champion", 25, 1, 25, 1.0, options)
    assert count == 0
    count, review = _review_sized_lot(
        "original_champion", 25, 1, 25, 1.0, options,
        allow_original_one_lot_fallback=True,
    )
    assert count == 1
    assert review["allowed"]

    count, _ = _review_sized_lot(
        "original_champion", 25, 0, 25, 0.50, options,
        allow_original_one_lot_fallback=True,
    )
    assert count == 0


def test_original_tail_seller_zero_size_reaches_final_one_contract_review(tmp_path, monkeypatch):
    import kalshi_bot.execution.competition as competition_module
    from kalshi_bot.execution.decision_review import review_candidate

    real_sizer = competition_module._review_sized_lot
    calls = 0

    def zero_initial_size(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 0, review_candidate(**args[5], requested_contracts=1)
        return real_sizer(*args, **kwargs)

    monkeypatch.setattr(competition_module, "_review_sized_lot", zero_initial_size)
    conn = state.connect(tmp_path / "original-tail-seller-zero-size.db")
    arena = CompetitionArena(conn, active_engines=("original_champion",))
    strategy = ValidatedTailSeller()
    arena.strategy_sets = lambda champion: {"original_champion": [strategy]}
    arena._calibrate_probability = lambda engine, name, event, probability: (
        probability, {
            "samples": 500, "validation_samples": 150,
            "frozen_holdout_brier": 0.06, "frozen_holdout_net": 2.4,
        },
    )

    candidate = market()
    ticker = candidate.ticker
    book = Book(bids=[(0.08, 25)], asks=[(0.10, 25)])
    report = arena.run([candidate], {ticker: book}, Context(), [strategy], {})

    row = conn.execute(
        "SELECT contracts,side,status,entry_price FROM bot_competition_trades "
        "WHERE engine='original_champion' AND ticker=?",
        (ticker,),
    ).fetchone()
    assert calls == 2
    assert report["engines"]["original_champion"]["entries"] == 1
    assert row is not None and row[0] == 1 and row[1] == "no" and row[2] == "open"
    assert row[3] == pytest.approx(0.92)
    assert conn.execute(
        "SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'"
    ).fetchone()[0] < 1000
    conn.close()


@pytest.mark.parametrize("engine", ["original_champion", "champion_copy_b", "technical_quant"])
@pytest.mark.parametrize("side", ["yes", "no"])
def test_actual_lot_fee_rounding_does_not_veto_qualified_order(engine, side):
    from kalshi_bot.execution.decision_review import review_candidate
    from kalshi_bot.backtest.fees import taker_fee

    book = (Book(bids=[(0.39, 100)], asks=[(0.40, 100)]) if side == "yes"
            else Book(bids=[(0.60, 100)], asks=[(0.61, 100)]))
    options = dict(side=side, strategy_yes_probability=0.481 if side == "yes" else 0.519,
                   model_yes_probability=None, book=book, minimum_net_edge=0.01)
    unit = review_candidate(**options, requested_contracts=1)
    assert unit["conservative_net_per_contract"] / 0.40 < 0.10
    count, review = _review_sized_lot(engine, 10, 10, 100, 10, options)
    assert count == 5
    assert review["allowed"]
    assert review["conservative_net_per_contract"] / review["executable_entry_price"] >= 0.10
    assert count * review["executable_entry_price"] + taker_fee(review["executable_entry_price"], count) <= 10

    # No more than the visible depth or available risk budget; a poor edge
    # must not be rescued by rounding, even if cash is plentiful.
    count, _ = _review_sized_lot(engine, 10, 2, 2, 0.80, options)
    assert count == 0
    options["strategy_yes_probability"] = 0.43 if side == "yes" else 0.57
    count, _ = _review_sized_lot(engine, 10, 10, 100, 10, options)
    assert count == 0


def test_copy_trailing_activates_on_twenty_cents_net_position_profit(tmp_path):
    conn = state.connect(tmp_path / "copy-position-trail.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {
        engine: [PositiveEdge()] for engine in ENGINES
    }
    candidate = market()
    initial = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    arena.run([candidate], {candidate.ticker: initial}, Context(), [PositiveEdge()], {})

    # A 20c net position gain arms the trailing floor for Original and copies.
    arena.monitor_quote(candidate.ticker, Book(bids=[(0.51, 100)], asks=[(0.52, 100)]))
    rows = {row[0]: tuple(row[1:]) for row in conn.execute(
        "SELECT engine,status,trail_activated FROM bot_competition_trades"
    )}
    assert rows["original_champion"] == ("open", 1)
    assert rows["champion_copy_a"] == ("open", 1)
    assert rows["champion_copy_b"] == ("open", 1)
    assert rows["technical_quant"] == ("open", 1)
    conn.close()


def test_early_loss_protection_closes_original_and_experimental_positions(tmp_path):
    conn = state.connect(tmp_path / "copy-loss-stop.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {
        engine: [PositiveEdge()] for engine in ENGINES
    }
    candidate = market()
    initial = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    arena.run([candidate], {candidate.ticker: initial}, Context(), [PositiveEdge()], {})

    arena.monitor_quote(candidate.ticker, Book(bids=[(0.20, 100)], asks=[(0.21, 100)]))
    rows = {row[0]: tuple(row[1:]) for row in conn.execute(
        "SELECT engine,status,close_reason FROM bot_competition_trades"
    )}
    assert rows["original_champion"] == ("closed", "original_dynamic_loss_protection")
    assert rows["champion_copy_a"] == ("closed", "experimental_dynamic_loss_protection")
    assert rows["champion_copy_b"] == ("closed", "experimental_dynamic_loss_protection")
    assert rows["technical_quant"] == ("closed", "experimental_dynamic_loss_protection")
    assert conn.execute(
        "SELECT realized_net FROM bot_competition_trades WHERE engine='champion_copy_a'"
    ).fetchone()[0] > -3.0
    conn.close()


def test_selective_competition_pass_changes_only_requested_engine(tmp_path):
    conn = state.connect(tmp_path / "selective-competition.db")
    arena = CompetitionArena(conn)
    candidate = market()
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])

    report = arena.run(
        [candidate], {candidate.ticker: book}, Context(), [PositiveEdge()], {},
        engine_names=("champion_copy_b",),
    )

    assert report["paper_only"] is True
    assert report["engines"]["champion_copy_b"]["entries"] == 1
    assert report["engines"]["original_champion"]["entries"] == 0
    assert report["engines"]["champion_copy_a"]["entries"] == 0
    opened = {row[0] for row in conn.execute(
        "SELECT engine FROM bot_competition_trades WHERE status='open'"
    )}
    assert opened == {"champion_copy_b"}
    cash = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}
    assert cash["original_champion"] == 1000
    assert cash["champion_copy_a"] == 1000
    assert cash["champion_copy_b"] < 1000
    conn.close()


def test_each_competitor_reviews_yes_and_no_for_every_strategy_signal(tmp_path):
    conn = state.connect(tmp_path / "competition-two-sided.db")
    arena = CompetitionArena(conn)
    # Give each isolated engine the same signal so the test proves the arena's
    # side expansion applies uniformly, independent of strategy family.
    arena.strategy_sets = lambda champion: {engine: [PositiveEdge()] for engine in ENGINES}
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    financial = market()
    sports = sports_market()
    arena.run([financial, sports], {financial.ticker: book, sports.ticker: book},
              Context(), [PositiveEdge()], {})

    for engine in ACTIVE_ENGINES:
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


def test_champion_accepts_smaller_positive_edge_without_widening_other_engines(tmp_path):
    conn = state.connect(tmp_path / "competition-champion-aggressive.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {engine: [ModerateEdge()] for engine in ENGINES}
    book = Book(bids=[(0.35, 20)], asks=[(0.36, 20)])
    arena.run([market()], {"KXTEST-EVENT": book}, Context(), [], {})

    trades = {row[0] for row in conn.execute(
        "SELECT engine FROM bot_competition_trades WHERE status='open'"
    )}
    assert trades == {"original_champion"}
    conn.close()


def test_experimental_engines_reject_explicitly_unreliable_market_data(tmp_path):
    conn = state.connect(tmp_path / "competition-unreliable-data.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {engine: [PositiveEdge()] for engine in ENGINES}
    candidate = market()
    candidate.meta["_paper_intelligence"] = {"entry_allowed": False}
    book = Book(bids=[(0.35, 20)], asks=[(0.36, 20)])

    report = arena.run([candidate], {candidate.ticker: book}, Context(), [], {})

    for engine in ("original_champion", "technical_quant"):
        assert conn.execute(
            "SELECT COUNT(*) FROM bot_competition_trades WHERE engine=?", (engine,)
        ).fetchone()[0] == 0
        assert any("unreliable market data" in item["reason"] for item in
                   report["leaderboard"][engine]["recurring_rejection_reasons"])
    conn.close()


def test_leaderboard_groups_rejections_by_strategy_and_reason(tmp_path):
    conn = state.connect(tmp_path / "competition-rejection-breakdown.db")
    arena = CompetitionArena(conn)
    decisions = [
        ("original_champion", "A", 1, "uncertainty margin leaves too little expected net edge", "cross_market_candles"),
        ("original_champion", "B", 0, "fees and slippage erase estimated edge", "cross_market_candles"),
        ("original_champion", "C", 1, "fees and slippage erase estimated edge", "sportsbook_consensus"),
    ]
    for idx, (engine, ticker, side, reason, strategy) in enumerate(decisions):
        conn.execute(
            "INSERT INTO bot_competition_decisions"
            "(engine,ticker,time_bucket,side,strategy,allowed,reason,created_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (engine, ticker, idx, "yes", strategy, 0, reason, "2026-12-07T00:00:00+00:00"),
        )
    conn.commit()

    leaderboard = arena.leaderboard({})
    breakdown = leaderboard["original_champion"]["rejection_reasons_by_strategy"]

    assert breakdown["cross_market_candles"] == [
        {"reason": "fees and slippage erase estimated edge", "count": 1},
        {"reason": "uncertainty margin leaves too little expected net edge", "count": 1},
    ]
    assert breakdown["sportsbook_consensus"] == [
        {"reason": "fees and slippage erase estimated edge", "count": 1},
    ]
    conn.close()


def test_same_shared_market_feed_and_both_entry_quotes_reach_every_engine(tmp_path):
    conn = state.connect(tmp_path / "competition-shared-feed.db")
    arena = CompetitionArena(conn)
    first = market()
    first.meta.update({"series_ticker": "KXBTC15M", "_paper_category": "Other"})
    second = MarketState(
        ticker="KXNBAGAME-SECOND", ts=first.ts, yes_bid=0.40, yes_ask=0.41, last=0.40,
        volume=20, meta={"series_ticker": "KXNBAGAME", "_paper_category": "Other",
                         "event_ticker": "KXNBAGAME-SECOND"},
    )
    books = {
        first.ticker: Book(bids=[(0.35, 20)], asks=[(0.36, 20)]),
        second.ticker: Book(bids=[(0.40, 20)], asks=[(0.41, 20)]),
    }
    report = arena.run([first, second], books, Context(), [], {})

    feed = report["shared_market_feed"]
    assert feed["unique_markets"] == 2
    assert feed["yes_entry_quotes"] == feed["no_entry_quotes"] == 2
    assert feed["both_sides_quoted"] == 2
    assert feed["categories"] == {"Crypto": 1, "Sports": 1}
    for engine in ACTIVE_ENGINES:
        assert report["leaderboard"][engine]["shared_market_feed"] == feed
    # The shared quote summary is aggregate-only and does not inflate durable rows.
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_decisions").fetchone()[0] == 0
    conn.close()


def test_open_exposure_report_tracks_dynamic_limit(tmp_path):
    conn = state.connect(tmp_path / "competition-exposure-audit.db")
    arena = CompetitionArena(conn)
    candidates = []
    books = {}
    now = dt.datetime.now(dt.UTC)
    for index in range(40):
        ticker = f"KXTEST-EXPOSURE-{index}"
        candidates.append(MarketState(
            ticker=ticker, ts=now, yes_bid=0.35, yes_ask=0.36, last=0.35,
            volume=100, meta={"event_ticker": ticker, "_paper_category": "Test"},
        ))
        books[ticker] = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    arena.strategy_sets = lambda champion: {engine: [PositiveEdge()] for engine in ENGINES}

    report = arena.run(candidates, books, Context(), [PositiveEdge()], {})
    account = report["leaderboard"]["original_champion"]
    assert account["open_exposure"] <= account["open_exposure_limit"]
    assert account["exposure_within_current_limit"] is True
    conn.close()


def test_unfiltered_experiment_tests_rejected_signals_without_touching_bot_cash(tmp_path):
    conn = state.connect(tmp_path / "competition-unfiltered-shadow.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {
        engine: [WeakEdge()] for engine in ENGINES
    }
    candidate = market()
    candidate.meta["title"] = "Weak-edge paper test contract"
    book = Book(bids=[(0.35, 10)], asks=[(0.36, 10)])

    before = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}
    first = arena.run([candidate], {candidate.ticker: book}, Context(), [WeakEdge()], {})
    after = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}
    assert before == after
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades"
    ).fetchone()[0] == 0
    assert first["engines"]["original_champion"]["unfiltered_shadow_executable"] == 2
    experiments = conn.execute(
        "SELECT engine,side,contract_name,entry_fill_price,entry_fee,entry_slippage,filtered_reason "
        "FROM bot_competition_experiments WHERE engine='original_champion'"
    ).fetchall()
    assert len(experiments) == 2
    assert {row[1] for row in experiments} == {"yes", "no"}
    assert all(row[2] == "Weak-edge paper test contract" for row in experiments)
    assert all(row[3] > 0 and row[4] > 0 and row[5] == 0.01 for row in experiments)
    assert all(any(token in row[6] for token in ("edge", "upside", "risk_size"))
               for row in experiments)
    conn.close()


def test_adaptive_is_financial_shadow_only_while_other_strategy_sets_stay_intact(tmp_path):
    sets = CompetitionArena.strategy_sets([PositiveEdge()])
    assert {item.name for item in sets["original_champion"]} >= {
        "test_positive_edge", "cross_market_candles", "perception_gap", "tail_seller",
    }
    assert {item.name for item in sets["technical_quant"]} >= {
        "cross_market_candles", "expiry_convergence", "long_horizon_carry", "theta_harvest",
    }
    assert {item.name for item in sets["aggressive_champion"]} == {
        item.name for item in sets["original_champion"]
    }
    assert all(a is not b for a, b in zip(
        sets["original_champion"], sets["aggressive_champion"], strict=True,
    ))
    assert sets["adaptive_intelligence"] == []
    experimental = CompetitionArena.experimental_strategy_sets(sets)
    assert "adaptive_intelligence" not in experimental
    assert set(experimental) == set(ACTIVE_ENGINES)


def test_all_engines_reject_new_sports_entries_but_keep_shared_feed(tmp_path):
    conn = state.connect(tmp_path / "specialist-scopes.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {engine: [PositiveEdge()] for engine in ENGINES}
    financial = market()
    financial.ticker = "KXSTOCK-TEST"
    financial.meta.update({"event_ticker": financial.ticker, "_paper_category": "Financials"})
    sports = MarketState(
        ticker="KXNBASTATAVG-PLAYER-PTS", ts=financial.ts, yes_bid=0.35, yes_ask=0.36,
        last=0.35, volume=100, meta={"event_ticker": "NBA-GAME-1", "series_ticker": "KXNBASTATAVG",
            "title": "Player 12.5+ points", "_paper_category": "Sports"},
    )
    books = {item.ticker: Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
             for item in (financial, sports)}

    report = arena.run([financial, sports], books, Context(), [PositiveEdge()], {})

    traded = {(row[0], row[1]) for row in conn.execute(
        "SELECT engine,ticker FROM bot_competition_trades WHERE status='open'"
    )}
    assert ("original_champion", financial.ticker) in traded
    assert ("technical_quant", financial.ticker) in traded
    assert ("adaptive_intelligence", sports.ticker) not in traded
    assert not any(ticker == sports.ticker for _, ticker in traded)
    assert ("original_champion", sports.ticker) not in traded
    assert ("technical_quant", sports.ticker) not in traded
    assert ("adaptive_intelligence", financial.ticker) not in traded
    assert report["shared_market_feed"]["unique_markets"] == 2
    assert report["engines"]["original_champion"]["out_of_scope_market_domains"]["sports"] == 1
    assert report["engines"]["technical_quant"]["out_of_scope_market_domains"]["sports"] == 1
    assert "adaptive_intelligence" not in report["engines"]
    assert report["engines"]["master_brain"]["out_of_scope_market_domains"]["sports"] == 1
    assert report["engines"]["master_brain"]["specialist_scope_markets"] == 1
    conn.close()


def test_sports_shutdown_still_officially_settles_existing_positions(tmp_path):
    conn = state.connect(tmp_path / "sports-settlement-after-shutdown.db")
    arena = CompetitionArena(conn)
    sport = sports_market(result="yes")
    book = Book(bids=[(0.40, 100)], asks=[(0.41, 100)])
    for engine in ENGINES:
        conn.execute(
            "INSERT INTO bot_competition_trades"
            "(engine,ticker,contract_name,side,contracts,entry_price,entry_fee,strategy,"
            "event_ticker,fair_value_yes,opened_at,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (engine, sport.ticker, "existing sports position", "yes", 2, 0.40, 0.02,
             "legacy_sports_strategy", sport.ticker, 0.7,
             "2026-12-09T00:00:00+00:00", "open"),
        )
        conn.execute(
            "UPDATE bot_competition_accounts SET cash=cash-0.82 WHERE engine=?", (engine,),
        )
    conn.commit()

    class SettledClient:
        async def get_market(self, ticker):
            return {"ticker": ticker, "status": "settled", "result": "yes"}

    asyncio.run(arena.settle_expired(SettledClient(), max_positions=len(ENGINES)))

    rows = conn.execute(
        "SELECT engine,status,market_result,close_reason,realized_net "
        "FROM bot_competition_trades ORDER BY engine"
    ).fetchall()
    assert len(rows) == len(ENGINES)
    assert all(row[1:4] == ("closed", "yes", "official_settlement") for row in rows)
    assert all(row[4] == pytest.approx(1.18) for row in rows)
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE status='open'"
    ).fetchone()[0] == 0
    conn.close()


def test_retired_adaptive_keeps_positions_until_official_settlement(tmp_path):
    conn = state.connect(tmp_path / "adaptive-retired-settlement-only.db")
    arena = CompetitionArena(conn)
    ticker = "KXADAPTIVE-RETIRED"
    conn.execute(
        "INSERT INTO bot_competition_trades"
        "(engine,ticker,side,contracts,entry_price,entry_fee,strategy,fair_value_yes,event_ticker,"
        "opened_at,close_time,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        ("adaptive_intelligence", ticker, "yes", 2, 0.40, 0.02,
         "legacy_adaptive_strategy", 0.65, ticker, "2026-12-10T00:00:00+00:00",
         "2027-01-01T00:00:00+00:00", "open"),
    )
    conn.execute(
        "UPDATE bot_competition_accounts SET cash=999.18,realized_net=-0.80,fees_paid=0.02 "
        "WHERE engine='adaptive_intelligence'"
    )
    conn.commit()
    before = tuple(conn.execute(
        "SELECT cash,realized_net,fees_paid FROM bot_competition_accounts "
        "WHERE engine='adaptive_intelligence'"
    ).fetchone())

    report = arena.run([market()], {"KXTEST-EVENT": Book(
        bids=[(0.35, 100)], asks=[(0.36, 100)],
    )}, Context(), [PositiveEdge()], {})

    assert ticker not in arena.open_tickers()
    assert conn.execute(
        "SELECT status FROM bot_competition_trades WHERE engine='adaptive_intelligence'"
    ).fetchone()[0] == "open"
    assert tuple(conn.execute(
        "SELECT cash,realized_net,fees_paid FROM bot_competition_accounts "
        "WHERE engine='adaptive_intelligence'"
    ).fetchone()) == before
    assert report["retired_engines"]["adaptive_intelligence"]["open_positions"] == 1
    assert report["retired_engines"]["adaptive_intelligence"]["archived_strategies"] == [
        "legacy_adaptive_strategy",
    ]
    assert "adaptive_intelligence" not in report["leaderboard"]
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_decisions WHERE engine='adaptive_intelligence'"
    ).fetchone()[0] == 0

    class OfficialClient:
        async def get_market(self, requested_ticker):
            assert requested_ticker == ticker
            return {"ticker": ticker, "status": "settled", "result": "yes"}

    conn.execute(
        "UPDATE bot_competition_trades SET close_time='2020-01-01T00:00:00+00:00' "
        "WHERE engine='adaptive_intelligence' AND ticker=?", (ticker,),
    )
    conn.commit()
    settled = asyncio.run(arena.settle_expired(OfficialClient()))
    assert settled["settled"] == 1
    assert tuple(conn.execute(
        "SELECT status,market_result,close_reason FROM bot_competition_trades "
        "WHERE engine='adaptive_intelligence'"
    ).fetchone()) == ("closed", "yes", "official_settlement")
    assert conn.execute(
        "SELECT cash FROM bot_competition_accounts WHERE engine='adaptive_intelligence'"
    ).fetchone()[0] == pytest.approx(before[0] + 2.0)
    conn.close()


def test_both_engines_run_isolated_candle_book_and_probability_experiments(tmp_path):
    conn = state.connect(tmp_path / "competition-independent-research.db")
    arena = CompetitionArena(conn)
    candidate = market()
    candidate.meta["_paper_intelligence"] = {
        "depth_imbalance": 0.6,
        "candle_bullish_score": 0.8,
        "candle_bearish_score": 0.1,
        "active_model_yes_probability": 0.85,
    }
    book = Book(bids=[(0.35, 20)], asks=[(0.36, 20)])
    before = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}
    report = arena.run([candidate], {candidate.ticker: book}, Context(), [], {})
    after = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}

    assert before == after
    assert report["engines"]["original_champion"]["unfiltered_shadow_executable"] >= 6
    assert report["engines"]["technical_quant"]["unfiltered_shadow_executable"] >= 6
    for engine in ("original_champion", "technical_quant"):
        strategies = {row[0] for row in conn.execute(
            "SELECT DISTINCT strategy FROM bot_competition_experiments WHERE engine=?", (engine,)
        )}
        assert {
            "experiment_order_book_imbalance",
            "experiment_candlestick_reversal",
            "experiment_probability_model",
        } <= strategies
        sides = {row[0] for row in conn.execute(
            "SELECT DISTINCT side FROM bot_competition_experiments WHERE engine=?", (engine,)
        )}
        assert sides == {"yes", "no"}
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_trades").fetchone()[0] == 0
    conn.close()


def test_shadow_exits_apply_fees_slippage_and_resolve_rejected_opportunities(tmp_path):
    conn = state.connect(tmp_path / "competition-shadow-exits.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {
        engine: [WeakEdge()] for engine in ENGINES
    }
    candidate = market()
    candidate.ts = candidate.ts.replace(minute=(candidate.ts.minute // 5) * 5,
                                       second=0, microsecond=0) + dt.timedelta(seconds=5)
    ticker = candidate.ticker
    arena.run([candidate], {
        ticker: Book(bids=[(0.35, 10)], asks=[(0.36, 10)]),
    },
              Context(), [WeakEdge()], {})

    candidate.ts += dt.timedelta(minutes=1)
    arena.run([candidate], {
        ticker: Book(bids=[(0.70, 10)], asks=[(0.71, 10)]),
    },
              Context(), [WeakEdge()], {})
    candidate.ts += dt.timedelta(minutes=1)
    arena.run([candidate], {
        ticker: Book(bids=[(0.61, 10)], asks=[(0.62, 10)]),
    },
              Context(), [WeakEdge()], {})
    candidate.ts += dt.timedelta(minutes=1)
    candidate.meta["result"] = "yes"
    report = arena.run([candidate], {
        ticker: Book(bids=[(0.61, 10)], asks=[(0.62, 10)]),
    },
                       Context(), [WeakEdge()], {})

    rows = conn.execute(
        "SELECT side,hold_net,entry_fee,entry_slippage,quick_exit_net,quick_exit_fill,"
        "quick_exit_fee,quick_exit_slippage,trailing_exit_net,trailing_exit_fill,"
        "loss_exit_net,loss_exit_fill,market_result,status FROM bot_competition_experiments "
        "WHERE engine='original_champion' ORDER BY side"
    ).fetchall()
    yes = next(row for row in rows if row[0] == "yes")
    no = next(row for row in rows if row[0] == "no")
    assert yes[1] is not None and yes[2] > 0 and yes[3] == 0.01
    assert yes[4] is not None and yes[6] > 0 and round(yes[7], 4) == 0.01
    assert yes[8] is not None and yes[9] < yes[5]
    assert no[10] is not None and no[11] is not None
    assert yes[12:] == ("yes", "settled")
    rejected = report["unfiltered_shadow"]["resolved_rejected_opportunities"][
        "original_champion"]["test_weak_edge"]
    assert rejected["resolved_rejected_signals"] == 2
    assert rejected["positive_net_after_costs"] == 1

    assert "test_weak_edge" not in report["unfiltered_shadow"][
        "adaptive_matched_exit_comparison"]
    assert report["unfiltered_shadow"]["adaptive_exit_activation"] == (
        "disabled; comparison is shadow-only")
    conn.close()


def test_dynamic_protection_uses_volatility_time_liquidity_and_signal_decay():
    calm = {"spot_candle_atr_pct": 0.02, "remaining_seconds": 7200,
            "spread": 0.02, "bid_depth_top5": 50, "ask_depth_top5": 50}
    volatile = {**calm, "spot_candle_atr_pct": 0.12}
    near_expiry_thin = {**volatile, "remaining_seconds": 300,
                        "spread": 0.12, "bid_depth_top5": 2, "ask_depth_top5": 2}
    calm_stop, _ = _dynamic_stop_loss(calm, 0.50)
    volatile_stop, _ = _dynamic_stop_loss(volatile, 0.50)
    near_stop, _ = _dynamic_stop_loss(near_expiry_thin, 0.50)
    assert 0.04 <= calm_stop < volatile_stop <= 0.20
    assert near_stop < volatile_stop

    entry = {"side": "yes", "entry_model_side_probability": 0.82}
    current = {"side": "yes", "entry_model_side_probability": 0.68,
               "candle_bearish_score": 0.8, "momentum_3": -0.03}
    assert _signal_invalidation(current, entry, -0.02) == "model_probability_fell_at_least_10_points"
    assert _signal_invalidation(
        {k: v for k, v in current.items() if k != "entry_model_side_probability"},
        {"side": "yes"}, -0.02,
    ) == "opposing_candlestick_and_momentum_with_nonpositive_net"
    wide_trail, _ = _adaptive_trail_giveback({"spot_candle_atr_pct": 0.12})
    tight_expiry_trail, _ = _adaptive_trail_giveback(
        {"spot_candle_atr_pct": 0.12, "remaining_seconds": 300},
    )
    assert 0.03 <= tight_expiry_trail < wide_trail <= 0.12


def test_all_bot_exit_variants_share_shadow_path_and_record_reasons(tmp_path):
    conn = state.connect(tmp_path / "competition-dynamic-exits.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {engine: [WeakEdge()] for engine in ENGINES}
    candidate = market()
    candidate.ts = candidate.ts.replace(minute=(candidate.ts.minute // 5) * 5,
                                       second=0, microsecond=0) + dt.timedelta(seconds=5)
    candidate.meta["_paper_intelligence"] = {
        "active_model_yes_probability": 0.82,
        "spot_candle_atr_pct": 0.08,
        "candle_atr_pct": 0.04,
        "candle_bullish_score": 0.1,
        "candle_bearish_score": 0.1,
        "momentum_3": 0.02,
        "depth_imbalance": 0.0,
    }
    ticker = candidate.ticker

    def run_cycle(book):
        arena.run([candidate], {ticker: book}, Context(), [], {})

    run_cycle(Book(bids=[(0.35, 20)], asks=[(0.36, 20)]))

    candidate.ts += dt.timedelta(minutes=1)
    run_cycle(Book(bids=[(0.90, 20)], asks=[(0.91, 20)]))
    candidate.ts += dt.timedelta(minutes=1)
    run_cycle(Book(bids=[(0.70, 20)], asks=[(0.71, 20)]))
    candidate.ts += dt.timedelta(minutes=1)
    changed_features = {
        "active_model_yes_probability": 0.60,
        "candle_bearish_score": 0.85,
        "momentum_3": -0.04,
    }
    candidate.meta["_paper_intelligence"].update(changed_features)
    run_cycle(Book(bids=[(0.10, 20)], asks=[(0.11, 20)]))
    # The one-observation-later entry comparison uses the next five-minute
    # executable observation of this exact contract and event.
    candidate.ts += dt.timedelta(minutes=5)
    run_cycle(Book(bids=[(0.55, 20)], asks=[(0.56, 20)]))
    candidate.ts += dt.timedelta(minutes=1)
    candidate.meta["result"] = "yes"
    report = arena.run([candidate], {
        ticker: Book(bids=[(0.55, 20)], asks=[(0.56, 20)]),
    }, Context(), [], {})

    for engine in ACTIVE_ENGINES:
        engine_ticker = ticker
        expected_category = "Other"
        rows = conn.execute(
            "SELECT side,entry_reason,entry_context_json,exit_variants_json,"
            "exit_observation_count,exit_hold_reasons_json,hold_net FROM bot_competition_experiments "
            "WHERE engine=? AND strategy='test_weak_edge' AND ticker=? AND status='settled'",
            (engine, engine_ticker),
        ).fetchall()
        yes = next(row for row in rows if row[0] == "yes")
        variants = __import__("json").loads(yes[3])
        assert {"fixed_10c", "fixed_20c", "dynamic_stop", "signal_invalidation",
                "adaptive_trailing"} <= variants.keys()
        assert yes[1] == "deliberately weak for unfiltered shadow"
        assert "spot_candle_atr_pct" in yes[2]
        assert yes[4] >= 3 and "exit_variant_triggered" in yes[5]
        assert variants["dynamic_stop"]["reason"].startswith("atr_volatility_time_liquidity_adjusted")
        assert variants["signal_invalidation"]["reason"] == "model_probability_fell_at_least_10_points"
        paired = report["unfiltered_shadow"]["paired_exit_comparison_by_engine"][engine][
            "test_weak_edge"][expected_category]
        assert paired["fixed_10c"]["same_opportunity_samples"] == 2
        assert paired["fixed_20c"]["same_opportunity_samples"] == 2
        assert paired["dynamic_stop"]["same_opportunity_samples"] == 2
        timing = report["unfiltered_shadow"]["entry_timing_comparison_by_engine"][engine][
            "test_weak_edge"][expected_category]
        assert timing["same_event_side_samples"] == 2

    assert report["master_status"] == "research_hold_insufficient_validation"
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='master_brain'"
    ).fetchone()[0] == 0
    conn.close()


def test_technical_river_memory_is_technical_only_and_walk_forward(tmp_path, monkeypatch):
    conn = state.connect(tmp_path / "technical-river-memory.db")
    arena = CompetitionArena(conn)
    for index in range(60):
        ticker = f"KXTECH-MEM-{index}"
        result = "yes" if index % 2 else "no"
        momentum = 1.0 if result == "yes" else -1.0
        conn.execute(
            "INSERT INTO markets(ticker,event_ticker,result) VALUES(?,?,?)",
            (ticker, f"TECH-MEM-EVENT-{index}", result),
        )
        conn.execute(
            "INSERT INTO bot_competition_experiments"
            "(engine,ticker,side,strategy,category,event_ticker,time_bucket,raw_fair_value_yes,"
            "learned_fair_value_yes,entry_quote,entry_fill_price,entry_fee,entry_slippage,"
            "visible_contracts,filtered_reason,market_result,status,created_at,resolved_at,"
            "entry_context_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("technical_quant", ticker, "yes", "experiment_probability_model", "Crypto",
             f"TECH-MEM-EVENT-{index}", index, 0.5, 0.5, 0.5, 0.51, 0.01, 0.01, 20,
             "fees and slippage erase estimated edge", result, "settled",
             f"2026-01-{(index % 28) + 1:02}T00:00:00+00:00",
             f"2026-01-{(index % 28) + 1:02}T00:01:00+00:00",
             __import__("json").dumps({"quote_mid": 0.5, "momentum_3": momentum,
                                       "momentum_10": momentum, "side": "yes"})),
        )
    # A settled row from another engine and a future-resolution Technical row
    # must not leak into the model's available training sample.
    for engine, ticker, resolved in (
        ("adaptive_intelligence", "KXOTHER-MEM", "2026-01-01T00:01:00+00:00"),
        ("technical_quant", "KXFUTURE-MEM", "2999-01-01T00:01:00+00:00"),
    ):
        conn.execute(
            "INSERT INTO bot_competition_experiments"
            "(engine,ticker,side,strategy,category,event_ticker,time_bucket,raw_fair_value_yes,"
            "learned_fair_value_yes,entry_quote,entry_fill_price,entry_fee,entry_slippage,"
            "visible_contracts,filtered_reason,market_result,status,created_at,resolved_at,"
            "entry_context_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (engine, ticker, "yes", "experiment_probability_model", "Crypto", ticker, 0,
             0.99, 0.99, 0.5, 0.51, 0.01, 0.01, 20, "eligible", "yes", "settled",
             "2026-01-01T00:00:00+00:00", resolved, '{"quote_mid":0.5}'),
        )
    conn.commit()

    candidate = market()
    candidate.meta["_paper_intelligence"] = {
        "active_model_yes_probability": 0.5, "momentum_3": 1.0, "momentum_10": 1.0,
    }
    # Control only this isolated shadow forecast so the test can assert the
    # executable quote/fee/depth gate and YES/NO side selection deterministically.
    monkeypatch.setattr(
        "kalshi_bot.execution.competition.TechnicalQuantMemory.predict_yes",
        lambda self, *args, **kwargs: 0.95,
    )
    report = arena.run([candidate], {"KXTEST-EVENT": Book(
        bids=[(0.35, 20)], asks=[(0.36, 20)],
    )}, Context(), [], {})
    memory = report["unfiltered_shadow"]["technical_quant_learning"]
    validation = memory["walk_forward_validation"]
    assert validation["independent_events"] == 60
    assert validation["train_events"] == 42
    assert validation["holdout_events"] == 18
    assert memory["actual_entry_path_changed"] is False
    assert memory["forward_shadow_predictions"] == "shadow_validated"
    river_rows = conn.execute(
        "SELECT side,entry_context_json FROM bot_competition_experiments "
        "WHERE engine='technical_quant' AND strategy='experiment_technical_quant_river_memory'"
    ).fetchall()
    assert len(river_rows) == 1
    assert river_rows[0][0] == "yes"
    river_context = __import__("json").loads(river_rows[0][1])
    assert river_context["river_eligible_sides"] == ["yes"]
    assert river_context["river_expected_net_per_contract"] >= 0.035
    assert river_context["river_execution_gate"]["entry_slippage"] == 0.01
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE strategy="
        "'experiment_technical_quant_river_memory'"
    ).fetchone()[0] == 0
    # All competitor accounts and live trade paths remain unaffected by this
    # shadow-only learner; the added model is not among other bots' variants.
    filtered = arena.strategy_sets([])
    experimental = arena.experimental_strategy_sets(filtered)
    assert "experiment_technical_quant_river_memory" in {
        strategy.name for strategy in experimental["technical_quant"]
    }
    for engine in ("original_champion", "master_brain"):
        assert "experiment_technical_quant_river_memory" not in {
            strategy.name for strategy in experimental[engine]
        }
    assert "adaptive_intelligence" not in experimental
    conn.close()


def test_technical_river_shadow_rejects_midpoint_edge_erased_by_execution_costs(
        tmp_path, monkeypatch):
    conn = state.connect(tmp_path / "technical-river-cost-gate.db")
    arena = CompetitionArena(conn)
    monkeypatch.setattr(
        "kalshi_bot.execution.competition.TechnicalQuantMemory.predict_yes",
        lambda self, *args, **kwargs: 0.94,
    )
    candidate = market()
    candidate.meta["_paper_intelligence"] = {"active_model_yes_probability": 0.94}
    # A 4.5¢ probability-vs-mid gap looks attractive, but at a 90¢ ask the
    # post-slippage, post-fee expected return is below the 3.5¢ minimum.
    arena.run([candidate], {candidate.ticker: Book(
        bids=[(0.89, 20)], asks=[(0.90, 20)],
    )}, Context(), [], {})
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_experiments WHERE engine='technical_quant' "
        "AND strategy='experiment_technical_quant_river_memory'"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='technical_quant'"
    ).fetchone()[0] == 0
    conn.close()


def test_technical_river_shadow_can_select_no_using_yes_probability(tmp_path, monkeypatch):
    conn = state.connect(tmp_path / "technical-river-no-side.db")
    arena = CompetitionArena(conn)
    monkeypatch.setattr(
        "kalshi_bot.execution.competition.TechnicalQuantMemory.predict_yes",
        lambda self, *args, **kwargs: 0.05,
    )
    candidate = market()
    candidate.meta["_paper_intelligence"] = {"active_model_yes_probability": 0.05}
    arena.run([candidate], {candidate.ticker: Book(
        bids=[(0.35, 20)], asks=[(0.36, 20)],
    )}, Context(), [], {})
    row = conn.execute(
        "SELECT side,raw_fair_value_yes,entry_context_json FROM bot_competition_experiments "
        "WHERE engine='technical_quant' AND strategy='experiment_technical_quant_river_memory'"
    ).fetchone()
    assert row is not None and row[0] == "no"
    assert row[1] == 0.05
    context = __import__("json").loads(row[2])
    assert context["river_eligible_sides"] == ["no"]
    assert context["river_expected_net_per_contract"] >= 0.035
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='technical_quant'"
    ).fetchone()[0] == 0
    conn.close()


def test_adaptive_stops_emitting_nba_sports_experiments(tmp_path):
    conn = state.connect(tmp_path / "champion-nba-shadow.db")
    arena = CompetitionArena(conn)
    before = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}
    now = dt.datetime.now(dt.UTC)
    yes = MarketState(
        ticker="KXNBASTATAVG-PLAYER-PTS", ts=now, yes_bid=0.19, yes_ask=0.20,
        last=0.19, volume=100, meta={"series_ticker": "KXNBASTATAVG",
            "event_ticker": "KXNBA-PLAYER-PTS", "title": "Player 8.5+ points",
            "_paper_category": "Sports", "_paper_intelligence": {
                "entry_allowed": True, "active_model_yes_probability": 0.60}},
    )
    no = MarketState(
        ticker="KXNBASTATAVG-PLAYER-REB", ts=now, yes_bid=0.20, yes_ask=0.21,
        last=0.20, volume=100, meta={"series_ticker": "KXNBASTATAVG",
            "event_ticker": "KXNBA-PLAYER-REB", "title": "Player 11.5+ rebounds",
            "_paper_category": "Sports", "_paper_intelligence": {
                "entry_allowed": True, "active_model_yes_probability": 0.05}},
    )
    bad = MarketState(
        ticker="KXNBASTATAVG-PLAYER-AST", ts=now, yes_bid=0.10, yes_ask=0.11,
        last=0.10, volume=100, meta={"series_ticker": "KXNBASTATAVG",
            "event_ticker": "KXNBA-PLAYER-AST", "title": "Player 2.5+ assists",
            "_paper_category": "Sports", "_paper_intelligence": {
                "entry_allowed": False, "active_model_yes_probability": 0.70}},
    )
    books = {item.ticker: Book(bids=[(item.yes_bid, 20)], asks=[(item.yes_ask, 20)])
             for item in (yes, no, bad)}
    report = arena.run([yes, no, bad], books, Context(), [], {})
    rows = conn.execute(
        "SELECT ticker,side,strategy,entry_reason,entry_context_json FROM bot_competition_experiments "
        "WHERE engine='adaptive_intelligence' AND strategy LIKE 'experiment_adaptive_nba_%'"
    ).fetchall()
    assert rows == []
    after = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}
    assert before == after
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='original_champion'"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_experiments WHERE engine='original_champion'"
    ).fetchone()[0] == 0
    assert "adaptive_intelligence" not in report["engines"]
    assert report["engines"]["original_champion"]["out_of_scope_market_domains"]["sports"] == 3
    conn.close()


def test_sports_combo_research_is_disabled_without_touching_existing_records(tmp_path):
    conn = state.connect(tmp_path / "champion-listed-combo-shadow.db")
    arena = CompetitionArena(conn)
    now = dt.datetime.now(dt.UTC)
    legs, states, books = [], [], {}
    for index in range(55):
        ticker = f"KXNBASTATAVG-PLAYER-PTS-{index}"
        item = MarketState(
            ticker=ticker, ts=now, yes_bid=0.30, yes_ask=0.31, last=0.30, volume=100,
            meta={"series_ticker": "KXNBASTATAVG", "event_ticker": f"NBA-EVENT-{index}",
                  "title": "Player 12.5+ points", "_paper_category": "Sports",
                  "_paper_intelligence": {"entry_allowed": True,
                                           "active_model_yes_probability": 0.65}},
        )
        states.append(item)
        books[ticker] = Book(bids=[(0.30, 20)], asks=[(0.31, 20)])
        legs.append({"market_ticker": ticker, "side": "yes"})
    combo = MarketState(
        ticker="KXNBACOMBO-55", ts=now, yes_bid=0.10, yes_ask=0.11, last=0.10,
        volume=100, meta={"series_ticker": "KXNBACOMBO", "event_ticker": "NBA-ALL",
                          "title": "NBA points multi-game combo", "_paper_category": "Sports",
                          "_paper_intelligence": {"entry_allowed": True}},
    )
    states.append(combo)
    books[combo.ticker] = Book(bids=[(0.10, 20)], asks=[(0.11, 20)])
    conn.execute(
        "INSERT INTO bot_kalshi_combo_markets(ticker,selected_legs_json,yes_bid,yes_ask,updated_at) "
        "VALUES(?,?,?,?,?)", (combo.ticker, json.dumps(legs), 0.10, 0.11, now.isoformat()),
    )
    before = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}

    report = arena.run(states, books, Context(), [], {})

    row = conn.execute(
        "SELECT side,entry_context_json FROM bot_competition_experiments "
        "WHERE engine='adaptive_intelligence' AND strategy='experiment_adaptive_sports_listed_combo'"
    ).fetchone()
    assert row is None
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE status='open'"
    ).fetchone()[0] == 0
    after = {row[0]: row[1] for row in conn.execute(
        "SELECT engine,cash FROM bot_competition_accounts"
    )}
    assert before == after
    assert report["master_status"] == "research_hold_insufficient_validation"
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='master_brain'"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_experiments WHERE engine='original_champion'"
    ).fetchone()[0] == 0
    conn.close()


def test_leaderboard_exposes_adaptive_loss_and_event_exposure_diagnostics(tmp_path):
    conn = state.connect(tmp_path / "adaptive-loss-diagnostics.db")
    arena = CompetitionArena(conn)
    conn.execute(
        "INSERT INTO bot_competition_trades"
        "(engine,ticker,contract_name,side,contracts,entry_price,entry_fee,exit_price,exit_fee,"
        "realized_net,strategy,category,event_ticker,fair_value_yes,opened_at,closed_at,close_reason,status) "
        "VALUES('adaptive_intelligence','KXBTC-LOSS','BTC down','no',2,0.60,0.04,0.10,0.03,"
        "-1.17,'adaptive_model_edge','Crypto','BTC-EVENT',0.40,'2026-12-08T00:00:00+00:00',"
        "'2026-12-08T01:30:00+00:00','official_settlement','closed')"
    )
    conn.execute(
        "INSERT INTO bot_competition_trades"
        "(engine,ticker,contract_name,side,contracts,entry_price,entry_fee,strategy,category,"
        "event_ticker,fair_value_yes,opened_at,status) VALUES('adaptive_intelligence','KXBTC-OPEN','BTC up',"
        "'yes',3,0.50,0.03,'adaptive_model_edge','Crypto','BTC-EVENT-2',0.60,"
        "'2026-12-09T00:00:00+00:00','open')"
    )
    conn.commit()

    assert "adaptive_intelligence" not in arena.leaderboard({})
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='adaptive_intelligence'"
    ).fetchone()[0] == 2
    conn.close()


def test_rejected_opportunities_calibrate_only_their_own_engine(tmp_path):
    conn = state.connect(tmp_path / "competition-rejected-learning.db")
    arena = CompetitionArena(conn)
    for index in range(40):
        ticker = f"KXREJECT-{index}"
        result = "yes" if index % 5 < 3 else "no"
        conn.execute(
            "INSERT INTO markets(ticker,event_ticker,result) VALUES(?,?,?)",
            (ticker, f"EVENT-{index}", result),
        )
        conn.execute(
            "INSERT INTO bot_competition_decisions"
            "(engine,ticker,time_bucket,side,strategy,allowed,reason,expected_net_per_contract,"
            "fair_value_yes,entry_market_yes,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            ("technical_quant", ticker, index, "yes", "rejected_model", 0,
             "fees and slippage erase estimated edge", 0.01, 0.80, 0.50,
             f"2026-11-{(index % 28) + 1:02}T00:00:00+00:00"),
        )
    conn.commit()

    learned, evidence = arena._calibrate_probability(
        "technical_quant", "rejected_model", "NEW-EVENT", 0.80,
    )
    other_engine, other_evidence = arena._calibrate_probability(
        "adaptive_intelligence", "rejected_model", "NEW-EVENT", 0.80,
    )
    assert evidence["active"] is True
    assert evidence["rejected_opportunity_samples"] == 40
    assert learned < 0.80
    assert other_engine == 0.80
    assert other_evidence["samples"] == 0
    conn.close()


def test_four_consecutive_strategy_losses_pause_only_that_strategy(tmp_path):
    conn = state.connect(tmp_path / "competition-loss-streak.db")
    arena = CompetitionArena(conn)
    for index in range(4):
        conn.execute(
            "INSERT INTO bot_competition_trades"
            "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
            "strategy,category,duration_bucket,event_ticker,fair_value_yes,opened_at,closed_at,status) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("technical_quant", f"LOSS-{index}", "yes", 1, 0.50, 0.01, 0.40, 0.01,
             -0.12, "expiry_convergence", "Test", "under_1h", f"LOSS-EVENT-{index}", 0.60,
             f"2026-12-0{index+1}T00:00:00+00:00", f"2026-12-0{index+1}T00:01:00+00:00", "closed"),
        )
    conn.commit()

    class ExpirySignal(PositiveEdge):
        name = "expiry_convergence"

    arena.strategy_sets = lambda champion: {
        "original_champion": [], "adaptive_intelligence": [],
        "technical_quant": [ExpirySignal(), PositiveEdge()],
        "master_brain": [],
    }
    candidate = market()
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    report = arena.run([candidate], {candidate.ticker: book}, Context(), [], {})

    paused = report["engines"]["technical_quant"]["paused_after_loss_streak"]
    assert paused["expiry_convergence"]["consecutive_losses"] == 4
    assert paused["expiry_convergence"]["shadow_holdout"]["positive_holdout"] is False
    expiry_trades = conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='technical_quant' "
        "AND strategy='expiry_convergence'"
    ).fetchone()[0]
    assert expiry_trades == 4
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='technical_quant' "
        "AND strategy='test_positive_edge'"
    ).fetchone()[0] == 1
    # Master keeps its independent 20-event promotion gate.
    assert report["master_status"] == "research_hold_insufficient_validation"
    conn.close()


def test_shadow_strategy_holdout_uses_distinct_resolved_events(tmp_path):
    conn = state.connect(tmp_path / "competition-shadow-holdout.db")
    arena = CompetitionArena(conn)
    for index in range(20):
        ticker = f"KXSHADOW-{index}"
        conn.execute(
            "INSERT INTO markets(ticker,event_ticker,result) VALUES(?,?,?)",
            (ticker, f"SHADOW-EVENT-{index}", "yes"),
        )
        conn.execute(
            "INSERT INTO bot_shadow_trades"
            "(strategy,ticker,side,fair_value,entry_price,signal_bucket,created_at,"
            "market_result,hold_pnl,status) VALUES(?,?,?,?,?,?,?,?,?,?)",
            ("expiry_convergence", ticker, "yes", 0.8, 0.6, index,
             f"2026-11-{index+1:02}T00:00:00+00:00", "yes", 0.05, "settled"),
        )
    # Repeated observations from one event must not satisfy the evidence floor.
    for index in range(3):
        ticker = f"KXSHADOW-CORRELATED-{index}"
        conn.execute(
            "INSERT INTO markets(ticker,event_ticker,result) VALUES(?,?,?)",
            (ticker, "SHADOW-EVENT-0", "yes"),
        )
        conn.execute(
            "INSERT INTO bot_shadow_trades"
            "(strategy,ticker,side,fair_value,entry_price,signal_bucket,created_at,"
            "market_result,hold_pnl,status) VALUES(?,?,?,?,?,?,?,?,?,?)",
            ("expiry_convergence", ticker, "yes", 0.8, 0.6, index + 100,
             f"2026-12-{index+1:02}T00:00:00+00:00", "yes", 0.05, "settled"),
        )
    conn.commit()

    validation = arena._shadow_strategy_holdout("expiry_convergence")
    assert validation["distinct_events"] == 20
    assert validation["holdout_events"] == 6
    assert validation["positive_holdout"] is True
    conn.close()


def test_competition_trailing_activation_and_reversal_are_reported(tmp_path):
    conn = state.connect(tmp_path / "competition-trailing-audit.db")
    arena = CompetitionArena(conn)
    candidate = market()
    initial = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    arena.run([candidate], {candidate.ticker: initial}, Context(), [PositiveEdge()], {})

    # A fee-aware net peak above $0.20 arms trailing protection. A later giveback
    # closes the simulated position, while a $0.20 gain itself does not force exit.
    assert arena.monitor_quote(candidate.ticker,
                               Book(bids=[(0.60, 100)], asks=[(0.61, 100)])) == 0
    row = conn.execute(
        "SELECT status,trail_activated FROM bot_competition_trades WHERE engine='original_champion'"
    ).fetchone()
    assert tuple(row) == ("open", 1)
    # The shared quote closes the independent Original, both copies, and the
    # new Aggressive Champion position without mixing their result ledgers.
    assert arena.monitor_quote(candidate.ticker,
                               Book(bids=[(0.53, 100)], asks=[(0.54, 100)])) == 4
    report = arena.leaderboard({})["original_champion"]
    assert report["trailing_positions_activated"] == 1
    assert report["trailing_exits_completed"] == 1
    assert report["returns_by_exit_type"]["trailing_exit"]["closed_trades"] == 1
    assert report["returns_by_exit_type"]["trailing_exit"]["net_pnl_after_fees"] > 0
    conn.close()


def test_adaptive_financial_model_stays_shadow_only_until_validated(tmp_path, monkeypatch):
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

    assert "adaptive_intelligence" not in report["engines"]
    assert "adaptive_intelligence" not in report["leaderboard"]
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_decisions WHERE engine='adaptive_intelligence'"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_experiments WHERE engine='adaptive_intelligence'"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine='adaptive_intelligence'"
    ).fetchone()[0] == 0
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
    audit = arena._master_validation_audit()["strategies"]["candidate"]
    assert audit["eligible"] is True
    assert audit["training_events"] == 14
    assert audit["holdout_events"] == 6
    assert audit["failed_gates"] == []

    # Twenty contracts tied to one event still represent only one independent outcome.
    conn.execute("UPDATE bot_competition_trades SET event_ticker='E0'")
    conn.commit()
    assert "candidate" not in arena._master_validated()
    audit = arena._master_validation_audit()["strategies"]["candidate"]
    assert audit["eligible"] is False
    assert "fewer_than_20_distinct_official_events" in audit["failed_gates"]
    conn.close()


def test_master_audits_six_competitors_but_deduplicates_shared_events(tmp_path):
    conn = state.connect(tmp_path / "master-six-bot-dedup.db")
    arena = CompetitionArena(conn)
    engines = (
        "original_champion", "champion_copy_a", "champion_copy_b",
        "technical_quant", "aggressive_champion",
    )
    for index in range(20):
        common = (
            f"SHARED-{index}", "yes", 1, 0.5, 0.01, 1, 0, 0.49,
            "all_six_candidate", "Test", "under_1h", f"SHARED-EVENT-{index}",
            0.9, 0.5, "yes", f"2026-11-{(index % 28) + 1:02}T00:00:00+00:00",
            f"2026-12-{index + 1:02}T00:01:00+00:00", "official_settlement",
        )
        for engine in engines:
            conn.execute(
                "INSERT INTO bot_competition_trades"
                "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
                "strategy,category,duration_bucket,event_ticker,fair_value_yes,entry_market_yes,market_result,"
                "opened_at,closed_at,close_reason,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'closed')",
                (engine, *common),
            )
    conn.commit()

    audit = arena._master_validation_audit()
    assert audit["source_engines"] == list(engines)
    candidate = audit["strategies"]["all_six_candidate"]
    assert candidate["distinct_events"] == 20
    assert candidate["resolved_trade_rows_before_event_dedup"] == 100
    assert candidate["correlated_rows_excluded"] == 80
    assert candidate["training_events"] == 14
    assert candidate["holdout_events"] == 6
    # The source-family report still evaluates each competitor separately;
    # consensus consumes a strategy family only once.
    source = arena._master_source_validation_audit()
    assert source["source_engines"] == list(engines)
    assert set(source["engine_resolved_event_rows"]) == set(engines)
    assert source["cross_engine_correlated_event_duplicates"] == 80
    conn.close()


def test_master_source_gate_audit_explains_holdout_and_never_counts_copies_as_same_engine(tmp_path):
    conn = state.connect(tmp_path / "master-source-gate.db")
    arena = CompetitionArena(conn)
    for index in range(20):
        conn.execute(
            "INSERT INTO bot_competition_trades"
            "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
            "strategy,category,duration_bucket,event_ticker,fair_value_yes,entry_market_yes,market_result,"
            "opened_at,closed_at,close_reason,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'closed')",
            ("technical_quant", f"SRC-{index}", "yes", 1, 0.5, 0.01, 1, 0, 0.49,
             "source_candidate", "Test", "under_1h", f"SRC-EVENT-{index}", 0.9, 0.5, "yes",
             f"2026-11-{(index % 28) + 1:02}T00:00:00+00:00",
             f"2026-12-{index + 1:02}T00:01:00+00:00", "official_settlement"),
        )
    conn.commit()
    audit = arena._master_source_validation_audit()
    candidate = audit["source_families"]["technical_quant:source_candidate"]
    assert candidate["distinct_events"] == 20
    assert candidate["training_events"] == 14
    assert candidate["holdout_events"] == 6
    assert candidate["eligible"] is True
    assert arena._master_source_weights()["source_candidate"]["technical_quant"]["events"] == 20

    # Losses across the later holdout fail its net gate; the source
    # audit names the reason while the existing thresholds remain unchanged.
    conn.execute(
        "UPDATE bot_competition_trades SET realized_net=-1 "
        "WHERE ticker IN ('SRC-14','SRC-15','SRC-16','SRC-17','SRC-18','SRC-19')"
    )
    conn.commit()
    audit = arena._master_source_validation_audit()
    candidate = audit["source_families"]["technical_quant:source_candidate"]
    assert candidate["eligible"] is False
    assert "holdout_net_after_fees_not_positive" in candidate["failed_gates"]
    assert "source_candidate" not in arena._master_source_weights()
    conn.close()


def test_master_validation_audit_handles_insufficient_empty_holdout(tmp_path):
    conn = state.connect(tmp_path / "master-small-sample.db")
    arena = CompetitionArena(conn)
    conn.execute(
        "INSERT INTO bot_competition_trades"
        "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
        "strategy,category,duration_bucket,event_ticker,fair_value_yes,entry_market_yes,market_result,"
        "opened_at,closed_at,close_reason,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'closed')",
        ("technical_quant", "SMALL-1", "yes", 1, 0.5, 0.01, 1, 0, 0.49,
         "small_sample", "Test", "under_1h", "SMALL-EVENT-1", 0.9, 0.5, "yes",
         "2026-12-01T00:00:00+00:00", "2026-12-01T00:01:00+00:00",
         "official_settlement"),
    )
    conn.commit()
    report = arena._master_validation_audit()["strategies"]["small_sample"]
    assert report["eligible"] is False
    assert report["holdout_events"] == 0
    assert "fewer_than_5_chronological_holdout_events" in report["failed_gates"]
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
    assert evidence["candidate_status"] == "validated_for_unseen_events"
    assert evidence["validation_samples"] == 12
    assert evidence["holdout_brier_gain"] > 0.005
    assert evidence["frozen_holdout_brier"] > evidence["updated_holdout_brier"]
    assert evidence["applied_to_current_event"] is True
    assert calibrated < 0.8
    assert untouched == 0.8 and other_engine["active"] is False
    assert held_out_event == 0.8 and same_event["active"] is True
    assert same_event["candidate_status"] == "validated_but_blocked_same_event"
    assert same_event["applied_to_current_event"] is False
    conn.close()


def test_shadow_probability_audit_reports_frozen_updated_and_rejected_models(tmp_path):
    conn = state.connect(tmp_path / "shadow-learning-audit.db")
    arena = CompetitionArena(conn)
    for index in range(50):
        event = f"SHADOW-CAL-EVENT-{index}"
        result = "yes" if index % 5 in (0, 1, 2) else "no"
        conn.execute(
            "INSERT INTO bot_competition_experiments"
            "(engine,ticker,side,strategy,event_ticker,time_bucket,status,raw_fair_value_yes,"
            "learned_fair_value_yes,market_result,hold_net,created_at,resolved_at) "
            "VALUES(?,?,?,?,?,?,'settled',?,?,?,?,?,?)",
            ("adaptive_intelligence", f"SHADOW-CAL-{index}", "yes", "shadow_cal", event,
             index, 0.8, 0.8, result, 0.1,
             (dt.datetime(2026, 1, 1, tzinfo=dt.UTC) + dt.timedelta(days=index)).isoformat(),
             (dt.datetime(2026, 1, 2, tzinfo=dt.UTC) + dt.timedelta(days=index)).isoformat()),
        )
    conn.commit()
    probability, audit = arena._experiment_probability(
        "adaptive_intelligence", "shadow_cal", "NEW-EVENT", 0.8,
    )
    assert audit["samples"] == 50
    assert audit["candidate_status"] == "validated_for_unseen_events"
    assert audit["frozen_holdout_brier"] > audit["updated_holdout_brier"]
    assert probability < 0.8
    conn.close()


def test_calibration_reports_same_quote_fee_aware_review_crossings(tmp_path):
    conn = state.connect(tmp_path / "learning-decision-crossings.db")
    arena = CompetitionArena(conn)
    for index in range(40):
        observed = (dt.datetime(2026, 9, 1, tzinfo=dt.UTC)
                    + dt.timedelta(days=index))
        conn.execute(
            "INSERT INTO bot_competition_trades"
            "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
            "strategy,event_ticker,fair_value_yes,market_result,opened_at,closed_at,status) "
            "VALUES('champion_copy_a',?,'yes',1,0.5,0,1,0,0,'test_weak_edge',?,'0.4',"
            "?,?,?,'closed')",
            (f"CROSS-{index}", f"CROSS-EVENT-{index}",
             "yes" if index % 5 < 3 else "no", observed.isoformat(),
             (observed + dt.timedelta(minutes=1)).isoformat()),
        )
    conn.commit()
    arena._candidates(
        "champion_copy_a", market(), Book(bids=[(0.35, 20)], asks=[(0.36, 20)]),
        [WeakEdge()], Context(), None, set(),
    )
    effect = arena._learning_decision_effects["champion_copy_a"]["test_weak_edge"]
    assert effect["probability_updates"] > 0
    assert effect["fee_aware_entry_review_crossings"] > 0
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
    assert result["settled"] == 4
    assert tuple(conn.execute(
        "SELECT status,market_result,close_reason FROM bot_competition_trades"
    ).fetchone()) == ("closed", "yes", "official_settlement")
    conn.close()


def test_competition_scalar_settlement_uses_official_value_and_preserves_ledgers(tmp_path):
    conn = state.connect(tmp_path / "competition-scalar-settlement.db")
    arena = CompetitionArena(conn)
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 100)])
    arena.run([market()], {"KXTEST-EVENT": book}, Context(), [PositiveEdge()], {})
    before_cash = conn.execute(
        "SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'"
    ).fetchone()[0]

    settled = arena._settle_ticker("KXTEST-EVENT", "scalar", 0.70)

    assert settled == 4
    row = conn.execute(
        "SELECT status,market_result,exit_price,realized_net FROM bot_competition_trades "
        "WHERE engine='original_champion'"
    ).fetchone()
    assert tuple(row[:3]) == ("closed", "scalar", 0.70)
    expected_cash = before_cash + 0.70 * conn.execute(
        "SELECT contracts FROM bot_competition_trades WHERE engine='original_champion'"
    ).fetchone()[0]
    assert conn.execute(
        "SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'"
    ).fetchone()[0] == expected_cash
    conn.close()


def test_probability_learning_deduplicates_completed_outcomes_once_per_event(tmp_path):
    conn = state.connect(tmp_path / "adaptive-learning-dedup.db")
    arena = CompetitionArena(conn)
    for index, ticker in enumerate(("LEARN-A", "LEARN-B")):
        conn.execute(
            "INSERT INTO bot_competition_trades"
            "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
            "strategy,event_ticker,fair_value_yes,market_result,opened_at,closed_at,status) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'closed')",
            ("adaptive_intelligence", ticker, "yes", 1, 0.4, 0.01, 1, 0, 0.59,
             "sports_devig", "SAME-EVENT", 0.8, "yes",
             f"2026-12-0{index + 1}T00:00:00+00:00",
             f"2026-12-0{index + 1}T00:01:00+00:00"),
        )
    conn.commit()

    _, evidence = arena._calibrate_probability(
        "adaptive_intelligence", "sports_devig", "NEW-EVENT", 0.8,
    )
    coverage = arena._resolved_learning_coverage("adaptive_intelligence")

    assert evidence["samples"] == 1
    assert evidence["completed_trade_samples"] == 1
    assert coverage["eligible_binary_trade_rows"] == 2
    assert coverage["unique_strategy_event_labels"] == 1
    assert coverage["duplicate_trade_labels_collapsed"] == 1
    conn.close()


def test_adaptive_sustained_loss_quarantine_is_isolated(tmp_path, monkeypatch):
    conn = state.connect(tmp_path / "adaptive-quarantine.db")
    arena = CompetitionArena(conn)
    arena.strategy_sets = lambda champion: {
        "original_champion": [], "adaptive_intelligence": [],
        "technical_quant": [], "master_brain": [],
    }
    monkeypatch.setattr("kalshi_bot.execution.competition.predict_yes", lambda model, features: 0.8)
    for i in range(20):
        conn.execute(
            "INSERT INTO bot_competition_trades "
            "(engine,ticker,side,contracts,entry_price,entry_fee,realized_net,"
            "strategy,event_ticker,fair_value_yes,opened_at,closed_at,status) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,'closed')",
            ("adaptive_intelligence", f"LOSS-{i}", "yes", 1, 0.4, 0.01, -0.2,
             "adaptive_model_edge", f"EVENT-{i}", 0.8,
             f"2026-11-{i+1:02d}T00:00:00+00:00",
             f"2026-11-{i+1:02d}T00:01:00+00:00"),
        )
    conn.commit()
    assert arena._adaptive_loss_quarantine()["adaptive_model_edge"]["events"] == 20
    candidate = market()
    candidate.meta["_paper_intelligence"] = {"entry_allowed": True}
    report = arena.run([candidate], {candidate.ticker: Book(bids=[(0.35, 100)], asks=[(0.36, 100)])},
                       Context(), [], {"validated": True})
    assert "adaptive_intelligence" not in report["engines"]
    assert "adaptive_intelligence" not in report["leaderboard"]
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_decisions WHERE engine='adaptive_intelligence'"
    ).fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_trades").fetchone()[0] == 20
    conn.close()


def test_adaptive_backfill_official_labels_without_changing_money(tmp_path):
    conn = state.connect(tmp_path / "adaptive-label-backfill.db")
    arena = CompetitionArena(conn)
    for engine in ("adaptive_intelligence", "original_champion"):
        conn.execute(
            "INSERT INTO bot_competition_trades "
            "(engine,ticker,side,contracts,entry_price,entry_fee,realized_net,"
            "strategy,event_ticker,fair_value_yes,opened_at,closed_at,status) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,'closed')",
            (engine, "KXRESULT", "yes", 1, 0.4, 0.01, -0.2,
             "sports_devig", "EVENT", 0.8, "2026-11-01T00:00:00+00:00",
             "2026-11-01T00:01:00+00:00"),
        )
    conn.execute("INSERT INTO markets(ticker,event_ticker,result) VALUES(?,?,?)",
                 ("KXRESULT", "EVENT", "yes"))
    conn.commit()
    accounts = [tuple(r) for r in conn.execute("SELECT * FROM bot_competition_accounts")]
    assert arena._adaptive_backfill_learning_labels() == 1
    assert arena._adaptive_backfill_learning_labels() == 0
    assert tuple(conn.execute(
        "SELECT market_result,realized_net FROM bot_competition_trades WHERE engine='adaptive_intelligence'"
    ).fetchone()) == ("yes", -0.2)
    assert conn.execute("SELECT market_result FROM bot_competition_trades WHERE engine='original_champion'").fetchone()[0] is None
    assert accounts == [tuple(r) for r in conn.execute("SELECT * FROM bot_competition_accounts")]
    assert arena._resolved_learning_coverage("adaptive_intelligence")["unique_strategy_event_labels"] == 1
    conn.close()


def test_adaptive_official_recovery_is_paced_cached_idempotent_and_ledger_neutral(tmp_path):
    conn = state.connect(tmp_path / "adaptive-official-recovery.db")
    arena = CompetitionArena(conn)
    for engine, ticker in (("adaptive_intelligence", "KXRECOVER-YES"),
                           ("adaptive_intelligence", "KXRECOVER-PENDING"),
                           ("original_champion", "KXRECOVER-OTHER")):
        conn.execute(
            "INSERT INTO bot_competition_trades "
            "(engine,ticker,side,contracts,entry_price,entry_fee,realized_net,strategy,"
            "event_ticker,fair_value_yes,opened_at,closed_at,status) "
            "VALUES(?,?, 'yes',2,.4,.02,-.25,'adaptive_model_edge','EVT',.8,?,?, 'closed')",
            (engine, ticker, "2026-11-01T00:00:00+00:00", "2026-11-01T00:01:00+00:00"),
        )
    conn.commit()
    before_accounts = [tuple(r) for r in conn.execute(
        "SELECT * FROM bot_competition_accounts ORDER BY engine")]

    class PublicClient:
        def __init__(self):
            self.calls = []

        async def get_market(self, ticker):
            self.calls.append(ticker)
            if ticker == "KXRECOVER-YES":
                return {"ticker": ticker, "status": "settled", "result": "yes"}
            return {"ticker": ticker, "status": "open", "result": ""}

    client = PublicClient()
    first = asyncio.run(arena.recover_adaptive_official_outcomes(client, max_markets=5))
    assert first["attempted"] == 2
    assert first["cached"] == 1
    assert first["labeled"] == 1
    assert first["deferred"] == 1
    assert first["remaining_positions"] == 1
    assert first["remaining_tickers"] == 1
    assert client.calls == ["KXRECOVER-PENDING", "KXRECOVER-YES"]
    assert conn.execute(
        "SELECT market_result FROM bot_competition_trades WHERE ticker='KXRECOVER-YES'"
    ).fetchone()[0] == "yes"
    assert conn.execute(
        "SELECT market_result FROM bot_competition_trades WHERE ticker='KXRECOVER-PENDING'"
    ).fetchone()[0] is None
    assert conn.execute(
        "SELECT next_retry_at,last_error FROM bot_adaptive_official_outcomes "
        "WHERE ticker='KXRECOVER-PENDING'"
    ).fetchone()[1] == "official outcome not finalized"
    assert conn.execute(
        "SELECT market_result FROM bot_competition_trades WHERE ticker='KXRECOVER-OTHER'"
    ).fetchone()[0] is None
    assert before_accounts == [tuple(r) for r in conn.execute(
        "SELECT * FROM bot_competition_accounts ORDER BY engine")]

    second = asyncio.run(arena.recover_adaptive_official_outcomes(client, max_markets=5))
    assert second["attempted"] == 0
    assert second["labeled"] == 0
    assert client.calls == ["KXRECOVER-PENDING", "KXRECOVER-YES"]
    assert arena._resolved_learning_coverage("adaptive_intelligence")[
        "unique_strategy_event_labels"] == 1
    conn.close()


def test_adaptive_exit_audit_uses_official_scalar_settlement_value(tmp_path):
    conn = state.connect(tmp_path / "adaptive-scalar-exit-audit.db")
    arena = CompetitionArena(conn)
    conn.execute(
        "INSERT INTO bot_competition_trades "
        "(engine,ticker,side,contracts,entry_price,entry_fee,exit_fee,realized_net,strategy,"
        "event_ticker,fair_value_yes,market_result,opened_at,closed_at,close_reason,status) "
        "VALUES('adaptive_intelligence','KXSCALAR-AUDIT','yes',4,.4,.03,.02,-.40,"
        "'adaptive_model_edge','SCALAR-EVENT',.35,'scalar','2026-11-01','2026-11-02',"
        "'experimental_dynamic_loss_protection','closed')"
    )
    conn.execute(
        "INSERT INTO bot_adaptive_official_outcomes "
        "(ticker,result,settlement_value,market_status,fetched_at) "
        "VALUES('KXSCALAR-AUDIT','scalar',.7,'settled','2026-11-03')"
    )
    conn.commit()
    audit = arena._adaptive_exit_vs_official_hold()
    group = audit["by_exit_reason"]["experimental_dynamic_loss_protection"]
    assert audit["officially_labeled_positions"] == 1
    assert group["hold_to_settlement_net_labeled_positions"] == pytest.approx(1.17)
    assert group["hold_minus_actual_labeled_positions"] == pytest.approx(1.57)
    conn.close()


def test_adaptive_calibration_uses_chronological_event_holdout_and_market_baseline(tmp_path):
    conn = state.connect(tmp_path / "adaptive-calibration-holdout.db")
    arena = CompetitionArena(conn)
    for i in range(60):
        # The model is deliberately overconfident and the market baseline is
        # less wrong. Repeated contracts in an event must count once.
        ticker = f"CAL-{i:03d}"
        result = "yes" if i % 2 == 0 else "no"
        conn.execute(
            "INSERT INTO bot_competition_trades "
            "(engine,ticker,side,contracts,entry_price,entry_fee,realized_net,strategy,"
            "event_ticker,fair_value_yes,entry_market_yes,market_result,opened_at,closed_at,status) "
            "VALUES('adaptive_intelligence',?,'yes',1,.5,.01,0,'adaptive_model_edge',?,'0.99','.5',?,?,?,'closed')",
            (ticker, f"EVENT-{i:03d}", result,
             f"2026-11-{(i % 28) + 1:02d}T00:00:00+00:00",
             f"2026-12-{(i % 28) + 1:02d}T00:00:00+00:00"),
        )
    conn.commit()
    audit = arena._adaptive_calibration_holdout()
    assert audit["events"] == 60
    assert audit["training_events"] == 42
    assert audit["holdout_events"] == 18
    assert audit["activation"] == "shadow_only_insufficient_holdout"
    assert audit["beats_market_baseline"] is False
    conn.close()


def test_adaptive_sports_data_audit_is_read_only_and_reports_freshness(tmp_path):
    conn = state.connect(tmp_path / "adaptive-sports-freshness.db")
    arena = CompetitionArena(conn)
    now = dt.datetime.now(dt.UTC)
    conn.execute(
        "INSERT INTO bot_sports_reference_snapshots "
        "(observed_at,ticker,event_ticker,sport_key,market_key,line,yes_probability,"
        "yes_decimal_odds,no_decimal_odds,bookmaker_count,bookmakers,source,raw_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ((now - dt.timedelta(minutes=5)).isoformat(), "KXSPORT-1", "EVT", "basketball_nba",
         "totals", 210.5, .55, 1.9, 2.1, 3, '["book-a","book-b","book-c"]',
         "The Odds API", "{}"),
    )
    conn.commit()
    before = conn.total_changes
    audit = arena._adaptive_sports_data_audit()
    assert audit["stored_snapshots"] == 1
    assert audit["fresh_valid_under_15m"] == 1
    assert audit["stale_valid_over_15m"] == 0
    assert audit["market_keys"] == {"totals": 1}
    assert audit["paid_or_extra_requests_made_by_audit"] == 0
    assert conn.total_changes == before
    conn.close()


def test_adaptive_exit_audit_compares_same_fill_with_official_hold_and_keeps_unknowns(tmp_path):
    conn = state.connect(tmp_path / "adaptive-exit-counterfactual.db")
    arena = CompetitionArena(conn)
    trades = (
        ("EXIT-WOULD-RECOVER", "yes", 0.40, 0.01, -0.20, "yes"),
        ("EXIT-REMAINS-LOSS", "no", 0.30, 0.01, -0.35, "yes"),
        ("EXIT-UNLABELED", "yes", 0.50, 0.01, -0.12, None),
    )
    for index, (ticker, side, entry, fee, actual, result) in enumerate(trades):
        conn.execute(
            "INSERT INTO bot_competition_trades "
            "(engine,ticker,side,contracts,entry_price,entry_fee,exit_fee,realized_net,"
            "strategy,event_ticker,fair_value_yes,market_result,opened_at,closed_at,close_reason,status) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'closed')",
            ("adaptive_intelligence", ticker, side, 1, entry, fee, 0.02, actual,
             "adaptive_model_edge", f"EVENT-{index}", 0.7, result,
             f"2026-11-{index + 1:02d}T00:00:00+00:00",
             f"2026-11-{index + 1:02d}T00:01:00+00:00",
             "experimental_dynamic_loss_protection"),
        )
    conn.commit()

    audit = arena._adaptive_exit_vs_official_hold()
    dynamic = audit["by_exit_reason"]["experimental_dynamic_loss_protection"]

    assert audit["closed_positions"] == 3
    assert audit["officially_labeled_positions"] == 2
    assert audit["unlabeled_positions_not_guessed"] == 1
    assert dynamic["unique_strategy_events"] == 2
    assert dynamic["actual_net_all_positions"] == -0.67
    assert dynamic["hold_to_settlement_net_labeled_positions"] == 0.28
    assert dynamic["hold_minus_actual_labeled_positions"] == 0.83
    assert dynamic["hold_would_be_positive_positions"] == 1
    assert dynamic["actual_positive_labeled_positions"] == 0
    conn.close()


def test_competition_entry_books_the_depth_weighted_fill(tmp_path):
    conn = state.connect(tmp_path / "weighted-entry.db")
    arena = CompetitionArena(conn)
    candidate = market()
    books = {candidate.ticker: Book(bids=[(0.35, 100)], asks=[(0.36, 1), (0.37, 20)])}

    arena.run([candidate], books, Context(), [PositiveEdge()], {},
              engine_names=("original_champion",), include_audits=False)

    contracts, price, fee = conn.execute(
        "SELECT contracts,entry_price,entry_fee FROM bot_competition_trades"
    ).fetchone()
    assert contracts == 10
    assert price == pytest.approx((0.36 + 9 * 0.37) / 10)
    assert conn.execute(
        "SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'"
    ).fetchone()[0] == pytest.approx(1000 - contracts * price - fee)
    conn.close()


def test_position_monitor_uses_full_exit_depth_and_touches_only_quoted_position(tmp_path):
    conn = state.connect(tmp_path / "weighted-exit.db")
    arena = CompetitionArena(conn)
    deadline = (dt.datetime.now(dt.UTC) + dt.timedelta(minutes=20)).isoformat()
    for ticker in ("QUOTED", "OTHER"):
        conn.execute(
            "INSERT INTO bot_competition_trades "
            "(engine,ticker,side,contracts,entry_price,entry_fee,strategy,fair_value_yes,"
            "close_time,opened_at,status) VALUES"
            "('original_champion',?,'yes',10,0.8,0.12,'test',0.9,?,?,'open')",
            (ticker, deadline, dt.datetime.now(dt.UTC).isoformat()),
        )

    assert arena.monitor_quote("QUOTED", Book(bids=[(0.70, 1), (0.30, 9)])) == 1
    closed = conn.execute(
        "SELECT exit_price,close_reason FROM bot_competition_trades WHERE ticker='QUOTED'"
    ).fetchone()
    assert closed[0] == pytest.approx(0.33)
    assert closed[1] == "original_dynamic_loss_protection"
    untouched = conn.execute(
        "SELECT status,hold_decision_count FROM bot_competition_trades WHERE ticker='OTHER'"
    ).fetchone()
    assert tuple(untouched) == ("open", 0)
    conn.close()


def test_cost_control_shadow_pages_preserve_history_and_official_settlement(tmp_path):
    conn = state.connect(tmp_path / "resource-test.db")
    arena = CompetitionArena(conn)
    insert = (
        "INSERT INTO bot_competition_experiments "
        "(engine,ticker,side,strategy,time_bucket,raw_fair_value_yes,"
        "learned_fair_value_yes,entry_fill_price,market_result,created_at) "
        "VALUES('original_champion',?,'yes','resource_test',?,0.6,0.6,0.4,?,?)"
    )
    now = market().ts.isoformat()
    # More than one keyset page; all official outcomes must survive.
    conn.executemany(insert, [("OFFICIAL", i, "yes", now) for i in range(300)])
    conn.execute(insert, ("NOT-SCANNED", 301, "", now))
    candidate = market()
    conn.execute(insert, (candidate.ticker, 302, "", now))
    conn.commit()
    assert arena._update_experiments([candidate], {}, ("original_champion",)) == 302
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_experiments "
        "WHERE status='settled' AND ticker='OFFICIAL'"
    ).fetchone()[0] == 300
    assert conn.execute(
        "SELECT exit_observation_count FROM bot_competition_experiments "
        "WHERE ticker='NOT-SCANNED'"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT exit_observation_count FROM bot_competition_experiments "
        "WHERE ticker=?", (candidate.ticker,)
    ).fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_experiments").fetchone()[0] == 302
    conn.close()


def test_historical_report_cache_does_not_stale_current_technical_memory(tmp_path, monkeypatch):
    from kalshi_bot.execution import competition
    conn = state.connect(tmp_path / "report-cache.db")
    arena = CompetitionArena(conn, experiment_report_interval=300)
    clock = [100.0]
    calls = []
    monkeypatch.setattr(competition.time, "monotonic", lambda: clock[0])
    def report():
        calls.append(clock[0])
        return {"historical": len(calls)}
    monkeypatch.setattr(arena, "_experiment_report", report)
    assert arena._scheduled_experiment_report({"current": 1})["historical"] == 1
    clock[0] += 60
    reused = arena._scheduled_experiment_report({"current": 2})
    assert reused["historical"] == 1
    assert reused["technical_quant_learning"] == {"current": 2}
    assert reused["historical_report_age_seconds"] == 60
    clock[0] += 240
    assert arena._scheduled_experiment_report()["historical"] == 2
    assert len(calls) == 2
    conn.close()


def test_retire_nonperforming_bots_without_deleting_history(tmp_path):
    from kalshi_bot.execution.competition import PRODUCTION_ACTIVE_ENGINES

    conn = state.connect(tmp_path / "reduced-roster.db")
    arena = CompetitionArena(conn, active_engines=PRODUCTION_ACTIVE_ENGINES)
    assert PRODUCTION_ACTIVE_ENGINES == ("original_champion",)
    retired = ("master_brain", "aggressive_champion", "champion_copy_a", "champion_copy_b", "technical_quant")
    for name in retired:
        ticker = f"KXRETIRED-{name}"
        conn.execute(
            "INSERT INTO bot_competition_trades"
            "(engine,ticker,side,contracts,entry_price,entry_fee,strategy,fair_value_yes,event_ticker,"
            "opened_at,close_time,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (name, ticker, "yes", 2, 0.40, 0.02, "old_strategy", 0.65, ticker,
             "2026-12-10T00:00:00+00:00", "2020-01-01T00:00:00+00:00", "open"),
        )
        conn.execute(
            "UPDATE bot_competition_accounts SET cash=999.18,fees_paid=0.02 WHERE engine=?",
            (name,),
        )
        conn.execute(
            "INSERT INTO bot_competition_experiments"
            "(engine,ticker,side,strategy,time_bucket,raw_fair_value_yes,learned_fair_value_yes,"
            "entry_fill_price,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (name, ticker, "yes", "old_strategy", 1, 0.6, 0.6, 0.4, "2026-12-10"),
        )
    conn.commit()
    before = list(conn.execute(
        "SELECT engine,cash,realized_net,fees_paid FROM bot_competition_accounts "
        "WHERE engine IN (?,?,?,?,?) ORDER BY engine", retired
    ))
    candidate = market()
    result = arena.run([candidate], {candidate.ticker: Book(
        bids=[(0.35, 100)], asks=[(0.36, 100)],
    )}, Context(), [PositiveEdge()], {})
    assert set(result["leaderboard"]) == set(PRODUCTION_ACTIVE_ENGINES)
    assert set(result["engines"]) == set(PRODUCTION_ACTIVE_ENGINES)
    assert set(result["retired_engines"]) == {*retired, "adaptive_intelligence"}
    assert result["master_status"] == "retired_settlement_only"
    assert list(conn.execute(
        "SELECT engine,cash,realized_net,fees_paid FROM bot_competition_accounts "
        "WHERE engine IN (?,?,?,?,?) ORDER BY engine", retired
    )) == before
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_decisions WHERE engine IN (?,?,?,?,?)", retired
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_experiments WHERE engine IN (?,?,?,?,?)", retired
    ).fetchone()[0] == len(retired)
    assert all(not ticker.startswith("KXRETIRED") for ticker in arena.open_tickers())

    # Explicit attempts to scan a retired engine cannot bypass the entry gate.
    arena.run([candidate], {candidate.ticker: Book(
        bids=[(0.35, 100)], asks=[(0.36, 100)],
    )}, Context(), [PositiveEdge()], {}, engine_names=retired, include_audits=False)
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_experiments WHERE engine IN (?,?,?,?,?)", retired
    ).fetchone()[0] == len(retired)

    class OfficialClient:
        async def get_market(self, requested_ticker):
            return {"ticker": requested_ticker, "status": "settled", "result": "yes"}

    settled = asyncio.run(arena.settle_expired(OfficialClient()))
    assert settled["settled"] >= len(retired)
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_trades WHERE engine IN (?,?,?,?,?) "
        "AND status='closed' AND close_reason='official_settlement'", retired
    ).fetchone()[0] == len(retired)
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_competition_accounts"
    ).fetchone()[0] == 7
    conn.close()


def test_shadow_calibration_reuses_only_settled_history_within_one_run(tmp_path):
    conn = state.connect(tmp_path / "shadow-history-cache.db")
    arena = CompetitionArena(conn)
    for i in range(50):
        conn.execute(
            "INSERT INTO bot_competition_experiments "
            "(engine,ticker,side,strategy,event_ticker,time_bucket,status,raw_fair_value_yes,"
            "learned_fair_value_yes,market_result,created_at) "
            "VALUES('original_champion',?,'yes','cache_test',?,?,'settled',0.8,0.8,?,?)",
            (f"T{i}", f"E{i}", i, "yes" if i % 5 < 3 else "no",
             (dt.datetime(2026, 1, 1, tzinfo=dt.UTC) + dt.timedelta(days=i)).isoformat()),
        )
    conn.commit()
    queries = []
    conn.set_trace_callback(queries.append)
    cache = {}
    unseen = arena._experiment_probability("original_champion", "cache_test", "NEW", 0.8,
                                           history_cache=cache)
    same_event = arena._experiment_probability("original_champion", "cache_test", "E0", 0.8,
                                               history_cache=cache)
    assert sum("WITH deduplicated AS" in query for query in queries) == 1
    conn.set_trace_callback(None)
    assert unseen == arena._experiment_probability("original_champion", "cache_test", "NEW", 0.8)
    assert same_event == arena._experiment_probability("original_champion", "cache_test", "E0", 0.8)
    assert same_event[0] == 0.8
    assert same_event[1]["candidate_status"] == "validated_but_blocked_same_event"
    # Each new run reads the latest settled data, not a stale fitted model.
    conn.execute("DELETE FROM bot_competition_experiments WHERE engine='original_champion'")
    assert arena._experiment_probability(
        "original_champion", "cache_test", "NEW", 0.8, history_cache={}
    )[1]["samples"] == 0
    conn.close()


def test_pending_ticker_index_retains_raw_only_official_outcomes(tmp_path):
    from kalshi_bot.data.store import encode_market_payload
    conn = state.connect(tmp_path / "raw-official-outcomes.db")
    arena = CompetitionArena(conn)
    sql = (
        "INSERT INTO bot_competition_experiments "
        "(engine,ticker,side,strategy,time_bucket,raw_fair_value_yes,learned_fair_value_yes,"
        "entry_fill_price,created_at) VALUES('original_champion',?,'yes','index_test',?,0.6,0.6,0.4,?)"
    )
    now = market().ts.isoformat()
    conn.executemany(sql, [("UNOBSERVED", i, now) for i in range(600)])
    conn.execute(sql, ("RAW-ONLY", 999, now))
    conn.execute("INSERT INTO markets(ticker,raw) VALUES(?,?)",
                 ("RAW-ONLY", encode_market_payload({"ticker": "RAW-ONLY", "result": "no"})))
    conn.commit()
    queries = []
    conn.set_trace_callback(queries.append)
    assert arena._update_experiments([], {}, ("original_champion",)) == 601
    conn.set_trace_callback(None)
    payload_reads = [query for query in queries if "SELECT id,engine,ticker,side" in query]
    assert payload_reads and all("RAW-ONLY" in query for query in payload_reads)
    assert conn.execute("SELECT status FROM bot_competition_experiments WHERE ticker='RAW-ONLY'").fetchone()[0] == "settled"
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_experiments WHERE ticker='UNOBSERVED' AND status='pending'").fetchone()[0] == 600
    conn.close()


def test_early_spot_momentum_uses_completed_contiguous_consensus_bars():
    from kalshi_bot.execution.intelligence import early_spot_momentum
    rows = [{"end_ts": 60 * i, "close": 100 + i, "consensus": True}
            for i in range(1, 7)]
    result = early_spot_momentum(rows, 360)
    assert abs(result["spot_momentum_1m"] - (105 / 104 - 1)) < 1e-9
    assert abs(result["spot_momentum_2m"] - (105 / 103 - 1)) < 1e-9
    assert abs(result["spot_momentum_4m"] - (105 / 101 - 1)) < 1e-9
    assert early_spot_momentum(rows, 600) == {}
    rows[3]["consensus"] = False
    assert early_spot_momentum(rows, 360) == {}


def test_unified_calibration_merges_verified_sources_without_duplicate_events(tmp_path):
    conn = state.connect(tmp_path / "unified-sources.db")
    arena = CompetitionArena(conn)
    for i, engine in enumerate(("original_champion", "champion_copy_a",
                                "champion_copy_b", "technical_quant")):
        ticker = f"UNIFIED-{i}"
        conn.execute("INSERT INTO markets(ticker,event_ticker,result) VALUES(?,?,?)",
                     (ticker, ticker, "yes"))
        conn.execute(
            "INSERT INTO bot_competition_experiments"
            "(engine,ticker,side,strategy,category,event_ticker,time_bucket,raw_fair_value_yes,"
            "learned_fair_value_yes,entry_quote,entry_fill_price,entry_fee,entry_slippage,"
            "visible_contracts,filtered_reason,market_result,status,created_at,resolved_at,"
            "entry_context_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (engine,ticker,"yes","unified","Crypto",ticker,i,.6,.6,.5,.51,.01,.01,20,
             "eligible","yes","settled","2026-01-02T00:00:00+00:00",
             "2026-01-03T00:00:00+00:00" if i != 3 else "2999-01-03T00:00:00+00:00","{}"))
        if i in (1, 3):
            conn.execute(
                "INSERT INTO bot_competition_decisions"
                "(engine,ticker,time_bucket,side,strategy,allowed,reason,expected_net_per_contract,"
                "fair_value_yes,entry_market_yes,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (engine,ticker,i,"yes","unified",0,"fees",0,.6,.5,"2026-01-01T00:00:00+00:00"))
        if i == 2:
            conn.execute(
                "INSERT INTO bot_competition_trades"
                "(engine,ticker,side,contracts,entry_price,entry_fee,realized_net,strategy,category,"
                "duration_bucket,event_ticker,fair_value_yes,opened_at,closed_at,status,market_result)"
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (engine,ticker,"yes",1,.5,.01,-.1,"unified","Crypto","under_1h",ticker,.6,
                 "2026-01-01T00:00:00+00:00","2026-01-02T00:00:00+00:00","closed","yes"))
    conn.commit()
    p, evidence = arena._unified_shadow_calibration("unified","NEW",.6)
    assert p == .6
    assert evidence["samples"] == 3
    assert evidence["completed_trade_samples"] == 1
    assert evidence["rejected_opportunity_samples"] == 1
    assert evidence["verified_shadow_samples"] == 1
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_experiments").fetchone()[0] == 4
    conn.close()

def test_original_profitable_chronological_strategy_holdout_can_replace_drifted_model_gate():
    holdout = {
        "samples": 500, "validation_samples": 150,
        "frozen_holdout_brier": 0.065211, "frozen_holdout_net": 2.40,
    }
    assert _original_strategy_has_profitable_holdout(holdout) is True
    assert _original_strategy_has_profitable_holdout({**holdout, "frozen_holdout_net": 0.0}) is False
    assert _original_strategy_has_profitable_holdout({**holdout, "validation_samples": 12}) is False

    from kalshi_bot.execution.decision_review import review_candidate

    review = review_candidate(
        side="no", strategy_yes_probability=0.012, model_yes_probability=None,
        book=Book(bids=[(0.052, 10)], asks=[(0.060, 10)]),
        requested_contracts=1, slippage_buffer=0.01, minimum_net_edge=0.005,
    )
    assert review["expected_net_per_contract"] > 0
    assert review["conservative_net_per_contract"] > 0.005
    assert review["allowed"] is True


def test_original_recent_loss_audit_is_read_only_and_uses_known_outcomes(tmp_path):
    conn = state.connect(tmp_path / "original-loss-audit.db")
    arena = CompetitionArena(conn)
    for i, (side, result, reason) in enumerate([
        ("yes", "no", "official_settlement"),
        ("no", None, "original_dynamic_loss_protection"),
        ("yes", None, "original_dynamic_loss_protection"),
    ]):
        ticker = f"KXAUDIT-{i}"
        conn.execute(
            "INSERT INTO bot_competition_trades "
            "(engine,ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,"
            "strategy,fair_value_yes,market_result,opened_at,closed_at,close_reason,status,entry_context_json) "
            "VALUES('original_champion',?,?,1,.8,.02,.7,.01,-.13,'tail_seller',.7,?,?,?,?,'closed',?)",
            (ticker,side,result,"2026-11-01T00:00:00+00:00",
             f"2026-11-01T00:0{i+1}:00+00:00",reason,'{"candle_bearish_score":0.8}'),
        )
    conn.execute("INSERT INTO markets(ticker,event_ticker,result) VALUES(?,?,?)",
                 ("KXAUDIT-1","KXAUDIT","no"))
    conn.commit()
    before = conn.total_changes
    audit = arena._recent_original_loss_audit()
    assert [r["ticker"] for r in audit] == ["KXAUDIT-2","KXAUDIT-1","KXAUDIT-0"]
    assert audit[0]["hold_to_settlement_net"] is None
    assert audit[0]["outcome_status"] == "unverified"
    assert audit[1]["hold_to_settlement_net"] == pytest.approx(.18)
    assert audit[1]["predicted_side_probability"] == pytest.approx(.3)
    assert audit[2]["hold_to_settlement_net"] == pytest.approx(-.82)
    assert audit[1]["entry_context"]["candle_bearish_score"] == .8
    arena._loss_diagnostics("original_champion")
    assert conn.total_changes == before
    conn.close()


def test_original_one_lot_immediate_stop_brent_regression(tmp_path, monkeypatch):
    from kalshi_bot.execution import competition as module
    candidate = market()
    candidate.meta["close_time"] = (candidate.ts + dt.timedelta(hours=18)).isoformat()
    candidate.meta["_paper_intelligence"] = {"realized_volatility": .0025, "entry_allowed": True}
    book = Book(bids=[(.08, 25)], asks=[(.10, 25)])
    assert module._original_entry_already_at_stop(candidate, book, "no", .012, .92, 1)
    assert not module._original_entry_already_at_stop(
        candidate, Book(bids=[(.08,25)], asks=[(.08,25)]), "no", .012, .92, 1)
    assert not module._original_entry_already_at_stop(
        candidate, Book(bids=[(.08,25)], asks=[]), "no", .012, .92, 1)
    real_sizer = module._review_sized_lot
    calls = 0
    def zero_initial_size(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 0, module.review_candidate(**args[5], requested_contracts=1)
        return real_sizer(*args, **kwargs)
    monkeypatch.setattr(module, "_review_sized_lot", zero_initial_size)
    conn = state.connect(tmp_path / "original-brent-stop.db")
    arena = CompetitionArena(conn, active_engines=("original_champion",))
    strategy = ValidatedTailSeller()
    arena.strategy_sets = lambda champion: {"original_champion": [strategy]}
    arena._calibrate_probability = lambda engine,name,event,probability: (
        probability, {"samples":500,"validation_samples":150,
                      "frozen_holdout_brier":.06,"frozen_holdout_net":2.4})
    report = arena.run([candidate], {candidate.ticker:book}, Context(), [strategy], {})
    assert report["engines"]["original_champion"]["entries"] == 0
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_trades").fetchone()[0] == 0
    assert conn.execute("SELECT reason FROM bot_competition_decisions WHERE engine='original_champion'").fetchone()[0] == "original_entry_already_at_dynamic_stop"
    assert conn.execute("SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'").fetchone()[0] == 1000
    conn.close()


def test_original_loss_recovery_requires_fresh_own_chronological_events(tmp_path):
    conn = state.connect(tmp_path / "original-fresh-recovery.db")
    arena = CompetitionArena(conn)
    strategy = "cross_market_candles"
    for i in range(4):
        conn.execute(
            "INSERT INTO bot_competition_trades "
            "(engine,ticker,side,contracts,entry_price,entry_fee,realized_net,strategy,"
            "fair_value_yes,opened_at,closed_at,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            ("original_champion",f"KXLOSS-{i}","yes",1,.05,.01,-.06,strategy,.08,
             "2026-11-20T00:00:00+00:00","2026-11-20T01:00:00+00:00","closed"),
        )
    def observation(index, engine, observed, resolved, event=None, net=.1):
        conn.execute(
            "INSERT INTO bot_competition_experiments "
            "(engine,ticker,side,strategy,event_ticker,time_bucket,raw_fair_value_yes,"
            "learned_fair_value_yes,entry_fill_price,visible_contracts,hold_net,"
            "market_result,status,created_at,resolved_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (engine,f"KXREPLAY-{engine}-{index}","yes",strategy,event or f"E{index}",index,
             .8,.8,.6,10,net,"yes","settled",observed,resolved),
        )
    before = dt.datetime(2026,11,19,tzinfo=dt.UTC)
    after = dt.datetime(2026,11,21,tzinfo=dt.UTC)
    for i in range(20):
        observed = before + dt.timedelta(minutes=5*i)
        observation(i,"original_champion",observed.isoformat(),
                    (observed+dt.timedelta(minutes=1)).isoformat())
        observed = after + dt.timedelta(minutes=5*i)
        observation(i,"champion_copy_a",observed.isoformat(),
                    (observed+dt.timedelta(minutes=1)).isoformat())
    assert not arena._original_loss_recovery_holdout(strategy)["positive_holdout"]
    class CandleSignal(PositiveEdge):
        name = strategy
    arena.strategy_sets = lambda champion: {"original_champion": [CandleSignal()]}
    arena._shadow_strategy_holdout = lambda name: {"positive_holdout": True}
    report = arena.run([], {}, Context(), [], {}, engine_names=("original_champion",),
                       include_audits=False)
    paused = report["engines"]["original_champion"]["paused_after_loss_streak"]
    assert paused[strategy]["consecutive_losses"] == 4
    assert not paused[strategy]["shadow_holdout"]["positive_holdout"]
    # Same-event repeats from before the loss cannot be fresh evidence.
    observation(100,"original_champion",after.isoformat(),
                (after+dt.timedelta(minutes=1)).isoformat(),event="E0")
    assert arena._original_loss_recovery_holdout(strategy)["distinct_events"] == 0
    # Fresh independent events; every training label is known before holdout.
    for i in range(20):
        observed = after + dt.timedelta(minutes=5*i)
        observation(200+i,"original_champion",observed.isoformat(),
                    (observed+dt.timedelta(minutes=1)).isoformat())
    report = arena._original_loss_recovery_holdout(strategy)
    assert report["positive_holdout"] is True
    assert report["train_events"] == 14 and report["holdout_events"] == 6
    # Later-resolving training labels cannot leak into the holdout.
    conn.execute("UPDATE bot_competition_experiments SET resolved_at=? "
                 "WHERE engine='original_champion' AND time_bucket>=200 AND time_bucket<214",
                 ((after+dt.timedelta(days=1)).isoformat(),))
    report = arena._original_loss_recovery_holdout(strategy)
    assert report["train_events"] == 0
    assert not report["positive_holdout"]
    conn.close()


def test_original_recovery_selects_side_before_outcome_and_never_replaces_pending(tmp_path):
    conn = state.connect(tmp_path / "original-recovery-sides.db")
    arena = CompetitionArena(conn)
    engine = "original_champion"
    strategy = "cross_market_candles"
    conn.execute(
        "INSERT INTO bot_competition_trades "
        "(engine,ticker,side,contracts,entry_price,entry_fee,realized_net,strategy,"
        "fair_value_yes,opened_at,closed_at,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (engine,"KXLOSS","yes",1,.5,.01,-.51,strategy,.6,
         "2026-11-20T00:00:00+00:00","2026-11-20T01:00:00+00:00","closed"),
    )
    start = dt.datetime(2026,11,21,tzinfo=dt.UTC)

    def observe(i, side, observed, *, price, fair, outcome="no", pending=False):
        net = None if pending else float(side == outcome) - price - .01
        conn.execute(
            "INSERT INTO bot_competition_experiments "
            "(engine,ticker,side,strategy,event_ticker,time_bucket,raw_fair_value_yes,"
            "learned_fair_value_yes,entry_fill_price,entry_fee,visible_contracts,hold_net,"
            "market_result,status,created_at,resolved_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (engine,f"KXPAIR-{i}",side,strategy,f"PAIR-{i}",
             int(observed.timestamp())//300,fair,fair,price,.01,10,net,
             None if pending else outcome,"pending" if pending else "settled",
             observed.isoformat(),None if pending else (observed+dt.timedelta(minutes=1)).isoformat()),
        )

    # Candidate insertion order is YES then NO; the entry-time directional
    # estimate favors NO. No settlement label participates in side selection.
    for i in range(20):
        observed = start + dt.timedelta(minutes=10*i)
        observe(i,"yes",observed,price=.65,fair=.2)
        observe(i,"no",observed,price=.4,fair=.2)
    report = arena._original_loss_recovery_holdout(strategy)
    assert report["distinct_events"] == 20
    assert report["positive_holdout"]
    assert report["train_net"] == 8.12
    assert report["holdout_net"] == 3.48

    # Make the six chronologically held-out predictions wrong. Selecting
    # the eventual winner retrospectively would hide the failure.
    conn.execute(
        "UPDATE bot_competition_experiments SET market_result='yes',"
        "hold_net=CASE WHEN side='yes' THEN .34 ELSE -.41 END "
        "WHERE engine=? AND event_ticker IN (?,?,?,?,?,?)",
        (engine, *(f"PAIR-{i}" for i in range(14,20))),
    )
    report = arena._original_loss_recovery_holdout(strategy)
    assert report["holdout_net"] == -2.52
    assert not report["positive_holdout"]

    # A later successful settled record cannot displace a first pending
    # eligible observation from the same event.
    observed = start + dt.timedelta(days=1)
    observe(21,"no",observed,price=.4,fair=.2,pending=True)
    observe(21,"no",observed+dt.timedelta(minutes=10),price=.3,fair=.2)
    assert arena._original_loss_recovery_holdout(strategy)["distinct_events"] == 20
    conn.close()


def test_checkpoint_tail_seller_is_only_in_original_shadow_set():
    active = CompetitionArena.strategy_sets([])
    assert all(
        strategy.name != "tail_seller_checkpoint_shadow"
        for strategies in active.values()
        for strategy in strategies
    )

    shadow = CompetitionArena.experimental_strategy_sets(active)
    assert any(
        strategy.name == "tail_seller_checkpoint_shadow"
        for strategy in shadow["original_champion"]
    )
    assert all(
        strategy.name != "tail_seller_checkpoint_shadow"
        for engine, strategies in shadow.items() if engine != "original_champion"
        for strategy in strategies
    )


def test_original_checkpoint_tail_replay_pairs_chronological_events_after_costs(tmp_path):
    import datetime as dt

    conn = state.connect(tmp_path / "checkpoint-tail-replay.db")
    arena = CompetitionArena(conn)
    now = dt.datetime.now(dt.UTC)
    start = now - dt.timedelta(days=60)

    def record(strategy, index, observed, net, visible=25, side="no"):
        ticker = f"KXTAIL-{index}"
        event = f"TAIL-EVENT-{index}"
        resolved = observed + dt.timedelta(hours=1)
        conn.execute(
            "INSERT INTO bot_competition_experiments "
            "(engine,ticker,side,strategy,time_bucket,raw_fair_value_yes,"
            "learned_fair_value_yes,entry_quote,entry_fill_price,entry_fee,"
            "entry_slippage,visible_contracts,event_ticker,hold_net,market_result,"
            "status,created_at,resolved_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("original_champion",ticker,side,strategy,
             int(observed.timestamp())//300,.012,.012,.93,.94,.01,.01,visible,
             event,net,"no","settled",observed.isoformat(),resolved.isoformat()),
        )

    for i in range(20):
        observed = start + dt.timedelta(days=i)
        record("tail_seller_checkpoint_shadow", i, observed, 0.10, visible=3 if i == 19 else 25)
        record("tail_seller", i, observed, 0.12, visible=3 if i == 19 else 25)
    record("tail_seller_checkpoint_shadow", 100, start + dt.timedelta(days=30), 0.1)
    record("tail_seller", 101, start + dt.timedelta(days=31), 0.1)
    # Same bucket, but a different observation more than the strict five-second
    # quote-match window must not count as the identical opportunity.
    late_pair = start + dt.timedelta(days=32)
    record("tail_seller_checkpoint_shadow", 150, late_pair, 0.1)
    record("tail_seller", 150, late_pair + dt.timedelta(seconds=10), 0.1)

    future = now + dt.timedelta(days=1)
    record("tail_seller_checkpoint_shadow", 200, future, 0.5)
    record("tail_seller", 200, future, 0.5)
    # Earlier executable observations from this event are unresolved, so
    # later settled rows must not replace them in the validation sample.
    for strategy in ("tail_seller_checkpoint_shadow", "tail_seller"):
        record(strategy, 300, start - dt.timedelta(days=2), 0.1)
        conn.execute(
            "UPDATE bot_competition_experiments SET status='pending',hold_net=NULL,"
            "resolved_at=NULL,market_result='' WHERE strategy=? AND ticker='KXTAIL-300'",
            (strategy,),
        )
        record(strategy, 301, start - dt.timedelta(days=1), 0.1)
        conn.execute(
            "UPDATE bot_competition_experiments SET event_ticker='TAIL-EVENT-300' "
            "WHERE strategy=? AND ticker='KXTAIL-301'", (strategy,),
        )
    # Alternate-side learning is not an actual Tail Seller entry.
    for strategy in ("tail_seller_checkpoint_shadow", "tail_seller"):
        record(strategy, 400, start + dt.timedelta(days=35), 0.5, side="yes")
    conn.commit()

    report = arena._original_tail_seller_shadow_replay()
    assert report["checkpoint_only_opportunities"] == 1
    assert report["current_only_opportunities"] == 1
    assert report["paired_distinct_events"] == 20
    assert report["unresolved_or_invalid_first_pairs"] == 1
    assert report["train_events"] == 14
    assert report["holdout_events"] == 6
    assert report["checkpoint_holdout_net_after_costs_and_extra_cent"] == 0.54
    assert report["current_holdout_net_after_costs_and_extra_cent"] == 0.66
    assert report["positive_independent_holdout"] is True
    assert report["promotion"].startswith("none")
    sizes = report["position_size_validation"]
    assert sizes["checkpoint_25_contracts"]["holdout"]["contracts"] == 128
    assert sizes["checkpoint_with_10_dollar_cap"]["holdout"]["contracts"] == 53
    assert sizes["current_with_10_dollar_cap"]["holdout"]["contracts"] == 53
    assert sizes["checkpoint_25_contracts"]["positive_independent_validation"] is True
    assert sizes["checkpoint_with_10_dollar_cap"]["positive_independent_validation"] is True
    independent = report["independent_entry_validation"]
    assert independent["checkpoint_with_10_dollar_cap"]["first_executable_events"] == 23
    assert independent["current_with_10_dollar_cap"]["first_executable_events"] == 23
    assert independent["union_distinct_events"] == 24
    exits = report["exit_policy_validation"]
    assert exits["dynamic_stop"]["positive_independent_improvement"] is False
    conn.close()


def test_original_global_position_cap_applies_to_other_strategies_at_weighted_fill(tmp_path):
    conn = state.connect(tmp_path / "original-global-cap.db")
    arena = CompetitionArena(conn)
    candidate = market()
    book = Book(bids=[(0.35, 100)], asks=[(0.36, 1), (0.37, 100)])
    arena.run([candidate], {candidate.ticker: book}, Context(), [LargePaperEntry()], {},
              engine_names=("original_champion",), include_audits=False)
    contracts, price, fee = conn.execute(
        "SELECT contracts,entry_price,entry_fee FROM bot_competition_trades "
        "WHERE engine='original_champion' AND strategy='test_large_paper_entry'"
    ).fetchone()
    assert contracts > 10  # not just a one-contract fallback
    assert contracts * price + fee <= 10.0
    assert conn.execute(
        "SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'"
    ).fetchone()[0] == pytest.approx(1000 - contracts * price - fee)
    conn.close()


def test_original_official_settlement_does_not_require_a_book(tmp_path):
    conn = state.connect(tmp_path / "official-no-book.db")
    arena = CompetitionArena(conn, active_engines=("original_champion",))
    candidate = market()
    book = Book(bids=[(.35,100)], asks=[(.36,100)])
    arena.run([candidate], {candidate.ticker:book}, Context(), [PositiveEdge()], None,
              engine_names=("original_champion",), include_audits=False)
    trade = conn.execute("SELECT contracts,entry_price,entry_fee FROM bot_competition_trades").fetchone()
    assert trade is not None
    candidate.meta["result"] = "yes"
    candidate.meta["status"] = "settled"
    report = arena.run([candidate], {}, Context(), [PositiveEdge()], None,
                       engine_names=("original_champion",), include_audits=False)
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_trades WHERE status='closed'").fetchone()[0] == 1
    status, net, exit_fee = conn.execute("SELECT status,realized_net,exit_fee FROM bot_competition_trades").fetchone()
    assert status == "closed"
    assert net == pytest.approx(trade[0]*(1-trade[1])-trade[2])
    assert exit_fee == 0
    assert conn.execute("SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'").fetchone()[0] == pytest.approx(1000+net)
    conn.close()


def test_original_does_not_reenter_on_the_same_cycle_as_a_defensive_close(tmp_path):
    conn = state.connect(tmp_path / "no-reentry.db")
    arena = CompetitionArena(conn, active_engines=("original_champion",))
    candidate = market()
    first = Book(bids=[(.35,100)], asks=[(.36,100)])
    arena.run([candidate], {candidate.ticker:first}, Context(), [PositiveEdge()], None,
              engine_names=("original_champion",), include_audits=False)
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_trades").fetchone()[0] == 1
    candidate.yes_bid, candidate.yes_ask = .20, .21
    candidate.last = .20
    candidate.ts += dt.timedelta(minutes=5)
    adverse = Book(bids=[(.20,100)], asks=[(.21,100)])
    report = arena.run([candidate], {candidate.ticker:adverse}, Context(), [PositiveEdge()], None,
                       engine_names=("original_champion",), include_audits=False)
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_trades WHERE status='closed'").fetchone()[0] == 1
    assert report["engines"]["original_champion"]["entries"] == 0
    assert report["engines"]["original_champion"]["reason_counts"]["original_position_closed_this_cycle"] >= 1
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_trades").fetchone()[0] == 1
    conn.close()


def test_original_calibration_cannot_activate_a_less_bad_but_negative_holdout(tmp_path):
    conn = state.connect(tmp_path / "negative-adaptive-holdout.db")
    arena = CompetitionArena(conn)
    base = dt.datetime.now(dt.UTC)-dt.timedelta(days=60)
    for i in range(40):
        observed = base+dt.timedelta(days=i)
        price = .75 if 28 <= i < 34 else .55
        conn.execute(
            "INSERT INTO bot_competition_experiments "
            "(engine,ticker,side,strategy,event_ticker,time_bucket,raw_fair_value_yes,"
            "learned_fair_value_yes,entry_fill_price,entry_fee,visible_contracts,hold_net,"
            "market_result,status,created_at,resolved_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("original_champion",f"TEST-{i}","yes","test_calibration",f"EVENT-{i}",i,.8,.8,price,.01,10,
             -price-.01,"no","settled",observed.isoformat(),(observed+dt.timedelta(hours=1)).isoformat()))
    conn.commit()
    p, status = arena._unified_shadow_calibration("test_calibration","NEW",.8)
    assert status["holdout_brier_gain"] > .005
    assert status["updated_holdout_net"] > status["frozen_holdout_net"]
    assert status["updated_holdout_net"] < 0
    assert not status["active"]
    assert p == .8
    conn.close()


def test_original_non_tail_weighted_entry_already_at_stop_is_rejected(tmp_path):
    conn = state.connect(tmp_path / "weighted-immediate-stop.db")
    arena = CompetitionArena(conn, active_engines=("original_champion",))
    candidate = market()
    book = Book(bids=[(.35,100)], asks=[(.36,1),(.40,20)])
    arena.run([candidate], {candidate.ticker:book}, Context(), [PositiveEdge()], None,
              engine_names=("original_champion",), include_audits=False)
    assert conn.execute("SELECT COUNT(*) FROM bot_competition_trades").fetchone()[0] == 0
    assert conn.execute("SELECT reason FROM bot_competition_decisions WHERE strategy='test_positive_edge' AND side='yes'").fetchone()[0] == "original_entry_already_at_dynamic_stop"
    assert conn.execute("SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'").fetchone()[0] == 1000
    conn.close()


def test_recovery_and_pooled_learning_deduplicate_correlated_crypto_windows(tmp_path):
    conn = state.connect(tmp_path / "dedup-crypto-window.db")
    arena = CompetitionArena(conn)
    strategy = "cross_market_candles"
    start = dt.datetime.now(dt.UTC) - dt.timedelta(days=3)
    conn.execute(
        "INSERT INTO bot_competition_trades (engine,ticker,side,contracts,entry_price,entry_fee,"
        "realized_net,strategy,fair_value_yes,opened_at,closed_at,status) VALUES "
        "('original_champion','LOSS','yes',1,.5,.01,-.51,?,.6,?,?,'closed')",
        (strategy,(start-dt.timedelta(hours=2)).isoformat(),(start-dt.timedelta(hours=1)).isoformat()))
    for i in range(20):
        now = start+dt.timedelta(minutes=15*i)
        window = f"26DEC{now.strftime('%d%H%M')}"
        for series in ("KXBTC15M","KXETH15M","KXZEC15M"):
            event = f"{series}-{window}"
            conn.execute(
                "INSERT INTO bot_competition_experiments "
                "(engine,ticker,side,strategy,event_ticker,time_bucket,raw_fair_value_yes,"
                "learned_fair_value_yes,entry_fill_price,entry_fee,visible_contracts,hold_net,"
                "market_result,status,created_at,resolved_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("original_champion",f"{event}-00","yes",strategy,event,i,.8,.8,.5,.01,10,.49,
                 "yes","settled",now.isoformat(),(now+dt.timedelta(minutes=1)).isoformat()))
    conn.commit()
    assert arena._original_loss_recovery_holdout(strategy)["distinct_events"] == 20
    assert arena._unified_shadow_calibration(strategy,"NEW",.8)[1]["samples"] == 20
    conn.close()
