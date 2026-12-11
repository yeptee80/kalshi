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


def test_fill_ledger_is_independently_reconciled_and_closes_entry_gate(tmp_path):
    from kalshi_bot.execution.engine import _refresh_accounting_gate

    conn = state.connect(tmp_path / "ledger-fill-gap.db")
    executor = PaperExecutor(NoNetworkClient(), conn, starting_cash=1000.0)
    executor._fill("KXLEDGER", "yes", 10, 0.50, "test", taker=True)
    conn.execute("DELETE FROM bot_cash_ledger WHERE ticker='KXLEDGER'")
    conn.commit()
    # Reconstruct runtime cash from the ledger to isolate the ledger-vs-fill
    # audit (cash-vs-ledger alone would otherwise be the only alarm).
    cash = state.recover_paper_cash(conn, 1000.0)
    report = _refresh_accounting_gate(conn, cash)
    assert report["cash_flow_reconciliation"]["ok"] is False
    assert state.get_status(conn, "paper_accounting_halt") == "on"
    assert "paper_fill" in state.get_status(conn, "paper_accounting_halt_reason")
    conn.close()



def test_nontrailing_exit_reasons_reconcile_as_cash_inflows(tmp_path):
    from kalshi_bot.execution.engine import _refresh_accounting_gate

    conn = state.connect(tmp_path / "exit-reasons.db")
    executor = PaperExecutor(NoNetworkClient(), conn, starting_cash=1000.0)
    executor._fill("KXEXIT", "yes", 10, 0.40, "test", taker=True)
    exit_fee = 0.03
    state.record_paper_fill_and_cash(
        conn, ticker="KXEXIT", strategy="test_loss_protection_exit", side="no",
        contracts=10, price=0.70, fee=exit_fee, order_id="loss-protection-close",
        cash_delta=10 * 0.70 - exit_fee, signed_yes_contracts=-10, yes_price=0.70,
    )
    cash = state.recover_paper_cash(conn, 1000.0)

    report = _refresh_accounting_gate(conn, cash)

    assert report["cash_flow_reconciliation"]["ok"] is True
    assert report["cash_flow_reconciliation"]["mismatches"] == []
    assert state.get_status(conn, "paper_accounting_halt") == "off"
    conn.close()

def test_atomic_partial_exit_tracks_remaining_entry_fees_and_learning(tmp_path):
    conn = state.connect(tmp_path / "fee-basis.db")
    executor = PaperExecutor(NoNetworkClient(), conn, starting_cash=1000.0)
    entry = executor._fill("KXFEE", "yes", 10, 0.40, "test", taker=True)
    # Close half at a better YES price. The close and outcome are atomic;
    # remaining position carries half the original entry-fee basis.
    exit_fee = 0.02
    state.record_paper_fill_and_cash(
        conn, ticker="KXFEE", strategy="test_trailing_exit", side="no",
        contracts=5, price=0.30, fee=exit_fee, order_id="close-half",
        cash_delta=5 * 0.70 - exit_fee, signed_yes_contracts=-5,
        yes_price=0.70,
    )
    pos = state.get_positions(conn, "paper")["KXFEE"]
    assert pos["contracts"] == 5
    assert round(pos["entry_fee_remaining"], 6) == round(entry.fee / 2, 6)
    outcome = conn.execute("SELECT realized_pnl,fees,details_json FROM bot_trade_outcomes").fetchone()
    details = __import__("json").loads(outcome["details_json"])
    expected_net = (0.70 - 0.40) * 5 - entry.fee / 2 - exit_fee
    assert round(outcome["realized_pnl"], 6) == round(expected_net, 6)
    assert round(float(details["exit_fees_allocated"]), 6) == exit_fee
    assert details["loss_analysis"] == "profitable_close"
    conn.close()


def test_legacy_open_position_fee_basis_backfills_only_from_unclosed_fills(tmp_path):
    path = tmp_path / "legacy-fee-basis.db"
    conn = state.connect(path)
    conn.execute(
        "INSERT INTO bot_positions(ticker,mode,contracts,avg_price,strategy,updated_at) "
        "VALUES('KXLEGACY','paper',10,0.4,'legacy','2026-12-01T00:00:00Z')"
    )
    conn.execute(
        "INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) "
        "VALUES('2026-12-01T00:00:00Z','paper','legacy','KXLEGACY','yes',10,0.4,0.07,'legacy-entry')"
    )
    conn.commit()
    conn.close()

    reopened = state.connect(path)
    position = state.get_positions(reopened, "paper")["KXLEGACY"]
    assert position["entry_fee_remaining"] == 0.07
    reopened.close()
