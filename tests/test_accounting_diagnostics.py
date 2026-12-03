from __future__ import annotations

from kalshi_bot.execution import state
from kalshi_bot.execution.paper import PaperExecutor


class NoNetworkClient:
    pass


def test_accounting_diagnostics_explain_open_position_mark_loss(tmp_path):
    conn = state.connect(tmp_path / "accounting.db")
    executor = PaperExecutor(NoNetworkClient(), conn, starting_cash=1000.0)
    fill = executor._fill("KXTEST", "yes", 10, 0.50, "test", taker=True)

    # Zero new actions are needed for equity to move when an existing position
    # is marked lower. Cash remains fixed; only its current liquidation value moves.
    equity = executor.snapshot_equity({"KXTEST": 0.30})
    report = __import__("json").loads(state.get_status(conn, "paper_accounting_diagnostics"))

    assert round(report["cash"], 4) == round(1000.0 - 5.0 - fill.fee, 4)
    assert report["open_position_count"] == 1
    assert report["open_cost_basis"] == 5.0
    assert report["open_marked_value"] == 3.0
    assert report["unrealized_gross_pnl"] == -2.0
    assert round(report["fees_recorded_in_fills"], 4) == round(fill.fee, 4)
    assert report["cash_reconciliation_difference"] == 0.0
    assert round(equity, 4) == round(998.0 - fill.fee, 4)
    conn.close()


def test_short_yes_position_uses_yes_ask_equivalent_to_mark_no_bid(tmp_path):
    conn = state.connect(tmp_path / "no-mark.db")
    executor = PaperExecutor(NoNetworkClient(), conn, starting_cash=1000.0)
    fill = executor._fill("KXNO", "no", 10, 0.20, "test", taker=True)

    equity = executor.snapshot_equity({"KXNO": 0.25})
    report = __import__("json").loads(state.get_status(conn, "paper_accounting_diagnostics"))
    assert report["open_cost_basis"] == 8.0
    assert report["open_marked_value"] == 7.5
    assert report["unrealized_gross_pnl"] == -0.5
    assert round(equity, 4) == round(1000.0 - 8.0 - fill.fee + 7.5, 4)
    conn.close()


def test_shadow_learning_records_are_separate_from_cash(tmp_path):
    conn = state.connect(tmp_path / "shadow-accounting.db")
    executor = PaperExecutor(NoNetworkClient(), conn, starting_cash=1000.0)
    conn.execute(
        "INSERT INTO bot_shadow_trades(strategy,ticker,side,fair_value,entry_price,entry_fee,"
        "signal_bucket,created_at,acted,skip_reason,hold_pnl,status,settled_at) "
        "VALUES('shadow','KXSHADOW','yes',0.7,0.5,0,1,'2026-12-03T00:00:00+00:00',0,'missed',1.25,'settled','2026-12-03T00:15:00+00:00')"
    )
    executor.snapshot_equity({})
    report = __import__("json").loads(state.get_status(conn, "paper_accounting_diagnostics"))
    assert report["equity"] == 1000.0
    assert report["shadow"]["hold_pnl"] == 1.25
    assert report["shadow"]["cash_impact"] == 0.0
    conn.close()


def test_realized_wins_losses_and_fees_are_reported_separately(tmp_path):
    conn = state.connect(tmp_path / "realized.db")
    executor = PaperExecutor(NoNetworkClient(), conn, starting_cash=1000.0)
    state.record_trade_outcome(conn, "s", "WIN", "yes", 2.0, fees=0.2)
    state.record_trade_outcome(conn, "s", "LOSS", "no", -1.1, fees=0.1)
    executor.snapshot_equity({})
    import json
    report = json.loads(state.get_status(conn, "paper_accounting_diagnostics"))
    assert report["realized_trade_gains"] == 2.0
    assert report["realized_trade_losses"] == -1.1
    assert report["realized_trade_wins_count"] == 1
    assert report["realized_trade_losses_count"] == 1
    assert report["shadow"]["cash_impact"] == 0.0
    conn.close()


def test_cash_gap_diagnostics_preserve_and_date_historical_difference(tmp_path):
    conn = state.connect(tmp_path / "historical-gap.db")
    state.set_status(conn, "paper_cash_baseline", "1000.00000000")
    state.record_equity(conn, "paper", cash=954.0, exposure=0.0, equity=954.0)

    report = state.paper_accounting_diagnostics(conn, cash=954.0, marks={})

    assert report["cash_reconciliation_difference"] == -46.0
    assert report["cash_reconciliation_history"]["first_snapshot_with_gap"]["difference"] == -46.0
    assert report["cash_reconciliation_history"]["classification"] == "historical and currently stable"
    # Diagnostics are observational: no adjustment is posted to the ledger.
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_cash_ledger").fetchone()["n"] == 0
    conn.close()


def test_failed_fill_persistence_does_not_move_runtime_cash(tmp_path):
    conn = state.connect(tmp_path / "failed-fill.db")
    executor = PaperExecutor(NoNetworkClient(), conn, starting_cash=1000.0)
    conn.execute(
        "CREATE TRIGGER reject_fill BEFORE INSERT ON bot_fills "
        "BEGIN SELECT RAISE(ABORT,'injected failure'); END"
    )
    cash_before = executor.cash

    import pytest
    with pytest.raises(Exception, match="injected failure"):
        executor._fill("KXFAIL", "yes", 10, 0.5, "test", taker=True)

    assert executor.cash == cash_before
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_cash_ledger").fetchone()["n"] == 0
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_positions").fetchone()["n"] == 0
    conn.close()
