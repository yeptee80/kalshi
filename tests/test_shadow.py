from __future__ import annotations

import datetime as dt

import pytest

from kalshi_bot.execution import state
from kalshi_bot.execution.shadow import (
    observe_shadow_quotes,
    record_shadow_signal,
    settle_shadow_trades,
    shadow_performance,
    shadow_research_report,
)
from kalshi_bot.execution.settle import settle_open_positions
from kalshi_bot.strategies.base import Signal


def test_shadow_records_are_paper_only_fee_aware_and_restart_persistent(tmp_path):
    path = tmp_path / "shadow.db"
    conn = state.connect(path)
    signal = Signal("MKT-S", "yes", 10, 0.8, strategy="shadow-test")
    now = dt.datetime.now(dt.UTC)
    assert record_shadow_signal(conn, signal, 0.50, observed_at=now, skip_reason="risk cap")
    assert not record_shadow_signal(conn, signal, 0.50, observed_at=now, skip_reason="duplicate")
    observe_shadow_quotes(conn, "MKT-S", 0.64, 0.66)
    row = conn.execute("SELECT * FROM bot_shadow_trades").fetchone()
    assert row["quick_exit_pnl"] is not None
    observe_shadow_quotes(conn, "MKT-S", 0.85, 0.87)
    observe_shadow_quotes(conn, "MKT-S", 0.76, 0.78)
    row = conn.execute("SELECT * FROM bot_shadow_trades").fetchone()
    assert row["trailing_exit_pnl"] is not None
    assert row["best_exit_pnl"] > row["trailing_exit_pnl"]
    assert settle_shadow_trades(conn, "MKT-S", "yes") == 1
    settled = conn.execute("SELECT hold_pnl,status FROM bot_shadow_trades").fetchone()
    assert settled["status"] == "settled"
    assert settled["hold_pnl"] > 0
    assert shadow_performance(conn)[0]["settled"] == 1
    conn.close()

    reopened = state.connect(path)
    assert reopened.execute("SELECT COUNT(*) FROM bot_shadow_trades WHERE status='settled'").fetchone()[0] == 1
    reopened.close()


def test_shadow_learning_waits_for_distinct_market_sample_floor(tmp_path):
    conn = state.connect(tmp_path / "learning.db")
    for i in range(5):
        state.record_trade_outcome(conn, "guarded", f"ACTUAL-{i}", "no", -1)
    early = state.strategy_learning(conn, "guarded")
    assert early["risk_multiplier"] == 1.0
    assert early["samples"] == 5

    for i in range(29):
        stamp = dt.datetime.now(dt.UTC) + dt.timedelta(minutes=i)
        signal = Signal(f"MISSED-{i}", "yes", 1, 0.8, strategy="guarded")
        record_shadow_signal(conn, signal, 0.9, observed_at=stamp, skip_reason="total exposure cap")
        settle_shadow_trades(conn, signal.ticker, "no")
    # Counterfactuals are compared, but executed decisions are adjusted only
    # after an independent walk-forward validation set of real outcomes.
    for i in range(29):
        state.record_trade_outcome(conn, "guarded", f"ACTUAL-MORE-{i}", "no", -1)
    learned = state.strategy_learning(conn, "guarded")
    assert learned["samples"] == 34
    assert learned["training_samples"] >= 20
    assert learned["validation_samples"] >= 10
    assert learned["shadow_market_samples"] == 29
    assert learned["validation_passed"] is True
    assert learned["risk_multiplier"] == 0.5
    conn.close()


def test_scalar_shadow_result_is_fee_aware_and_settled_once(tmp_path):
    conn = state.connect(tmp_path / "scalar-shadow.db")
    stamp = dt.datetime.now(dt.UTC)
    yes = Signal("SCALAR-YES", "yes", 1, 0.8, strategy="scalar-test")
    no = Signal("SCALAR-NO", "no", 1, 0.2, strategy="scalar-test")
    record_shadow_signal(conn, yes, 0.40, observed_at=stamp, skip_reason="validation")
    record_shadow_signal(conn, no, 0.40, observed_at=stamp, skip_reason="validation")

    assert settle_shadow_trades(conn, "SCALAR-YES", "scalar", settlement_value=0.70) == 1
    assert settle_shadow_trades(conn, "SCALAR-YES", "scalar", settlement_value=0.70) == 0
    assert settle_shadow_trades(conn, "SCALAR-NO", "scalar", settlement_value=0.70) == 1
    yes_pnl = conn.execute(
        "SELECT hold_pnl FROM bot_shadow_trades WHERE ticker='SCALAR-YES'"
    ).fetchone()[0]
    no_pnl = conn.execute(
        "SELECT hold_pnl FROM bot_shadow_trades WHERE ticker='SCALAR-NO'"
    ).fetchone()[0]
    assert yes_pnl == pytest.approx(0.30 - conn.execute(
        "SELECT entry_fee FROM bot_shadow_trades WHERE ticker='SCALAR-YES'"
    ).fetchone()[0])
    assert no_pnl == pytest.approx(-0.10 - conn.execute(
        "SELECT entry_fee FROM bot_shadow_trades WHERE ticker='SCALAR-NO'"
    ).fetchone()[0])
    conn.close()


def test_shadow_research_deduplicates_repeated_contracts_by_event(tmp_path):
    conn = state.connect(tmp_path / "shadow-dedup.db")
    conn.execute("INSERT INTO markets(ticker,event_ticker,status,result) VALUES('A','EVENT-1','settled','no')")
    conn.execute("INSERT INTO markets(ticker,event_ticker,status,result) VALUES('B','EVENT-1','settled','no')")
    conn.execute("INSERT INTO markets(ticker,event_ticker,status,result) VALUES('C','EVENT-2','settled','yes')")
    for ticker, strategy, side in (("A", "strategy_a", "yes"),
                                   ("B", "strategy_b", "yes"),
                                   ("C", "strategy_a", "no")):
        signal = Signal(ticker, side, 1, 0.60, strategy=strategy)
        record_shadow_signal(conn, signal, 0.40, observed_at=dt.datetime.now(dt.UTC))
        settle_shadow_trades(conn, ticker, "no" if ticker in {"A", "B"} else "yes")

    report = shadow_research_report(conn)

    assert report["raw_observations"] == 3
    assert report["deduplicated_events"] == 2
    assert report["raw_hold_net"] < 0
    assert report["deduplicated_hold_net"] > report["raw_hold_net"]
    assert {row["strategy"] for row in report["strategies"]} == {"strategy_a", "strategy_b"}
    conn.close()


def test_shadow_exit_cost_stress_and_expiry_grid_are_reported(tmp_path):
    conn = state.connect(tmp_path / "shadow-costs.db")
    closed = dt.datetime.now(dt.UTC).replace(microsecond=0)
    opened = closed - dt.timedelta(minutes=30)
    conn.execute(
        "INSERT INTO markets(ticker,event_ticker,status,result) VALUES(?,?,?,?)",
        ("KXEXPIRY", "EXPIRY-EVENT", "settled", "yes"),
    )
    signal = Signal("KXEXPIRY", "yes", 1, 0.98, strategy="expiry_convergence")
    record_shadow_signal(conn, signal, 0.94, observed_at=opened)
    settle_shadow_trades(conn, "KXEXPIRY", "yes", market_close_time=closed.isoformat())
    conn.execute(
        "INSERT INTO bot_market_scan_state(ticker,category,first_seen_at,last_discovered_at,updated_at) "
        "VALUES('KXEXPIRY','Crypto',0,0,0)"
    )
    conn.execute("UPDATE bot_shadow_trades SET quick_exit_pnl=0.03,trailing_exit_pnl=0.06")
    conn.commit()

    report = shadow_research_report(conn)
    expiry = report["expiry_convergence_backtest"]["grid"][0]
    exits = report["strategies"][0]["exit_methods"]

    assert expiry["events"] == 1
    assert expiry["net_after_entry_fees_and_1c_entry_slippage"] == pytest.approx(
        expiry["net_after_entry_fees"] - 0.01
    )
    assert exits["quick_exit"]["net_after_fees_and_1c_exit_slippage"] == pytest.approx(0.02)
    assert exits["trailing_exit"]["net_after_fees_and_1c_exit_slippage"] == pytest.approx(0.05)
    assert report["market_specific_shadow"][0]["category"] == "Crypto"
    conn.close()


def test_shadow_market_category_is_inferred_after_scan_cache_eviction(tmp_path):
    conn = state.connect(tmp_path / "shadow-category-inference.db")
    signal = Signal("KXNCAAMBGAME-TEST", "yes", 1, 0.7, strategy="sport-shadow")
    record_shadow_signal(conn, signal, 0.5, observed_at=dt.datetime.now(dt.UTC))
    settle_shadow_trades(conn, signal.ticker, "yes")

    report = shadow_research_report(conn)

    assert report["market_specific_shadow"][0]["category"] == "Sports"
    conn.close()


@pytest.mark.asyncio
async def test_shadow_only_market_is_resolved_without_a_real_position(tmp_path):
    conn = state.connect(tmp_path / "shadow-settle.db")
    signal = Signal("SHADOW-ONLY", "yes", 1, 0.7, strategy="shadow-only")
    record_shadow_signal(conn, signal, 0.5, observed_at=dt.datetime.now(dt.UTC))

    class SettledClient:
        async def get_market(self, ticker):
            return {"ticker": ticker, "status": "settled", "result": "yes"}

    assert await settle_open_positions(SettledClient(), conn, "paper") == []
    row = conn.execute("SELECT status,hold_pnl FROM bot_shadow_trades").fetchone()
    assert row["status"] == "settled"
    assert row["hold_pnl"] > 0
    conn.close()



def test_candlestick_backtest_stratifies_sides_bands_rejections_and_paired_exits(tmp_path):
    conn = state.connect(tmp_path / "candle-shadow-backtest.db")
    base = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)
    patterns = [
        ("yes", 0.20, "breakout_up", "10_to_30c", 100),
        ("no", 0.40, "breakout_down", "30_to_50c", 100),
        ("yes", 0.60, "uptrend_continuation", "50_to_70c", 1),
        ("no", 0.75, "downtrend_continuation", "70_to_80c", 1),
        ("yes", 0.85, "breakout_up", "80_to_90c", 1),
        ("no", 0.925, "downtrend_continuation", "90_to_95c", 1),
    ]

    for side, price, pattern, expected_band, count in patterns:
        side_direction = 1 if side == "yes" else -1
        for i in range(count):
            ticker = f"KXCANDLE-{expected_band}-{side}-{i}"
            opened = base + dt.timedelta(days=len(expected_band), minutes=i)
            outcome = "yes" if side == "yes" else "no"
            conn.execute(
                "INSERT INTO markets(ticker,event_ticker,status,result) VALUES(?,?,?,?)",
                (ticker, f"EVENT-{ticker}", "settled", outcome),
            )
            signal = Signal(
                ticker, side, 1, 0.80 if side == "yes" else 0.20,
                strategy="experiment_candlestick_reversal",
            )
            context = {
                "candlestick_context": {
                    "market": {"by_timeframe": {"1": {"patterns": [pattern]}}},
                    "underlying": {},
                },
                "momentum_3": side_direction * 0.02,
                "momentum_10": side_direction * 0.03,
            }
            assert record_shadow_signal(
                conn, signal, price, observed_at=opened, acted=False,
                skip_reason="risk review rejected", market_context=context,
            )
            assert settle_shadow_trades(
                conn, ticker, outcome,
                market_close_time=(opened + dt.timedelta(minutes=5)).isoformat(),
            ) == 1
            if count > 1:
                conn.execute(
                    "UPDATE bot_shadow_trades SET quick_exit_pnl=?,trailing_exit_pnl=? "
                    "WHERE ticker=?",
                    (0.10 if i % 2 == 0 else None,
                     0.14 if i % 4 == 0 else None, ticker),
                )
    conn.commit()

    report = shadow_research_report(conn)
    candle_bt = report["candlestick_pattern_backtest"]
    yes_group = next(
        item for item in candle_bt["groups"]
        if item["pattern"] == "breakout_up"
        and item["side"] == "yes"
        and item["entry_price_band"] == "10_to_30c"
    )
    no_group = next(
        item for item in candle_bt["groups"]
        if item["pattern"] == "breakout_down"
        and item["side"] == "no"
        and item["entry_price_band"] == "30_to_50c"
    )

    assert set(candle_bt["price_band_summary"]) >= {
        "10_to_30c", "30_to_50c", "50_to_70c",
        "70_to_80c", "80_to_90c", "90_to_95c",
    }
    assert yes_group["decision_status"] == "rejected"
    assert yes_group["rejected_opportunities"] == 100
    assert yes_group["rejection_reasons"] == {"risk review rejected": 100}
    assert yes_group["events"] == 100
    assert yes_group["validation_events"] == 30
    assert yes_group["momentum_alignment"] == "aligned"
    assert yes_group["official_validation_outcomes"] == {"yes": 30}
    assert yes_group["validation_exit_policies_identical_opportunities"][
        "hold_to_settlement"
    ]["samples"] == 30
    assert yes_group["validation_exit_policies_identical_opportunities"][
        "quick_exit"
    ]["samples"] == 30
    assert yes_group["validation_exit_policies_identical_opportunities"][
        "quick_exit"
    ]["triggered_exits"] == 15
    assert yes_group["validation_exit_policies_identical_opportunities"][
        "trailing_exit"
    ]["triggered_exits"] == 7
    assert yes_group["training_selected_exit_policy"] == "hold_to_settlement"
    assert yes_group["chronological_holdout_profitable_after_cost_stress"] is True
    assert no_group["side"] == "no"
    assert no_group["momentum_alignment"] == "aligned"
    assert no_group["entry_price_band"] == "30_to_50c"
    conn.close()
