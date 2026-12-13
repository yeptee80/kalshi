
"""Execution layer tests. No network: KalshiClient is faked throughout."""

from __future__ import annotations

import pytest

from kalshi_bot.api.client import DEMO_BASE, PROD_BASE, KalshiClient
from kalshi_bot.backtest.fees import maker_fee, taker_fee
from kalshi_bot.config import Settings
from kalshi_bot.data.collector import sports_market_kind
from kalshi_bot.execution import state
from kalshi_bot.execution.engine import (
    DEFAULT_STRATEGIES, ExecutionEngine, _original_market_priority, _original_quote_skip_reason,
)
from kalshi_bot.execution.live import LiveExecutor
from kalshi_bot.execution.paper import PaperExecutor
from kalshi_bot.execution.risk import RiskManager
from kalshi_bot.execution.util import Book, parse_orderbook
from kalshi_bot.strategies.base import Signal
from kalshi_bot.strategies import STRATEGIES


class FakeClient:
    """Stands in for KalshiClient; never touches the network."""

    def __init__(self, base_url: str = DEMO_BASE, orderbooks: dict | None = None):
        self.base_url = base_url
        self.orderbooks = orderbooks or {}
        self.orders: list[dict] = []

    async def get_orderbook(self, ticker: str, depth: int = 20) -> dict:
        return self.orderbooks[ticker]

    async def create_order(self, ticker, side, count, price, **kw) -> dict:
        self.orders.append(
            {"ticker": ticker, "side": side, "count": count, "price": price, **kw}
        )
        return {"order": {"order_id": f"ord-{len(self.orders)}"}}


def make_settings(**over) -> Settings:
    base = dict(
        trading_mode="paper",
        live_trading_ack="no",
        max_position_per_market=24.0,
        max_daily_loss=100.0,
        max_total_exposure=80.0,
    )
    base.update(over)
    return Settings(_env_file=None, **base)


@pytest.fixture
def conn(tmp_path):
    c = state.connect(tmp_path / "test.db")
    yield c
    c.close()


def sig_yes(ticker="MKT-A", contracts=25.0, fair=0.97, limit=None) -> Signal:
    return Signal(
        ticker=ticker, side="yes", contracts=contracts,
        fair_value=fair, limit_price=limit, strategy="test",
    )


def sig_no(ticker="MKT-A", contracts=25.0, fair=0.03, limit=None) -> Signal:
    return Signal(
        ticker=ticker, side="no", contracts=contracts,
        fair_value=fair, limit_price=limit, strategy="test",
    )


# -- orderbook parsing -------------------------------------------------------


def test_parse_orderbook_fp_format():
    raw = {"orderbook_fp": {
        "yes_dollars": [["0.0500", "40.00"], ["0.0400", "10.00"]],
        "no_dollars": [["0.9400", "183.00"], ["0.9500", "120.00"]],
    }}
    book = parse_orderbook(raw)
    assert book.best_bid == 0.05
    assert book.best_ask == pytest.approx(0.05)
    assert book.asks[0] == (pytest.approx(0.05), 120.0)


def test_parse_orderbook_legacy_cents():
    raw = {"orderbook": {"yes": [[93, 10]], "no": [[5, 20]]}}
    book = parse_orderbook(raw)
    assert book.best_bid == pytest.approx(0.93)
    assert book.best_ask == pytest.approx(0.95)


# -- percentage-based risk ---------------------------------------------------


def test_initial_risk_limits(conn):
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    available, trade_cap, total_cap = rm._limits()
    assert available == pytest.approx(800.0)
    assert trade_cap == pytest.approx(24.0)
    assert total_cap == pytest.approx(80.0)


def test_strategy_learning_is_cached_for_one_scan_and_refreshed_next_scan(conn, monkeypatch):
    calls = []
    monkeypatch.setattr(state, "strategy_learning", lambda _conn, strategy: (
        calls.append(strategy) or {"risk_multiplier": 1.0}
    ))
    risk = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    risk.begin_cycle()
    assert risk.learning("test") == risk.learning("test")
    assert calls == ["test"]
    risk.begin_cycle()
    risk.learning("test")
    assert calls == ["test", "test"]


def test_correlated_underlying_exposure_is_capped_inside_global_limit(conn):
    risk = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    state.apply_fill_to_position(conn, "paper", "KXBTC15M-EXISTING", 70.0, 0.50, "seed")

    decision = risk.check(sig_yes(ticker="KXBTC15M-NEXT", contracts=100.0, fair=0.99), price=0.50)

    assert decision.allowed
    # Existing exposure is $35; half of the $80 aggregate cap leaves $5 for BTC.
    assert decision.contracts == 10.0


def test_per_market_cap_blocks(conn):
    rm = RiskManager(make_settings(), conn, "paper")
    state.apply_fill_to_position(conn, "paper", "MKT-A", 30, 0.80, "test")
    assert state.market_exposure(conn, "paper", "MKT-A") == pytest.approx(24.0)
    d = rm.check(sig_yes("MKT-A"), price=0.94)
    assert not d.allowed
    assert d.contracts == 0


def test_per_market_cap_sizes_down(conn):
    rm = RiskManager(make_settings(), conn, "paper")
    state.apply_fill_to_position(conn, "paper", "MKT-A", 20, 0.80, "test")
    d = rm.check(sig_yes("MKT-A", contracts=100), price=0.94)
    assert d.allowed
    assert 1 <= d.contracts <= 8


def test_total_exposure_cap_blocks(conn):
    rm = RiskManager(make_settings(), conn, "paper")
    state.apply_fill_to_position(conn, "paper", "MKT-B", 100, 0.80, "test")
    assert state.total_exposure(conn, "paper") == pytest.approx(80.0)
    d = rm.check(sig_yes("MKT-A", contracts=10), price=0.94)
    assert not d.allowed


def test_risk_limits_scale_up(conn):
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    state.record_equity(conn, "paper", 1500.0, 0.0, 1500.0)
    available, trade_cap, total_cap = rm._limits()
    assert available == pytest.approx(1200.0)
    assert trade_cap == pytest.approx(36.0)
    assert total_cap == pytest.approx(120.0)


def test_risk_limits_scale_down(conn):
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    state.record_equity(conn, "paper", 700.0, 0.0, 700.0)
    available, trade_cap, total_cap = rm._limits()
    assert available == pytest.approx(560.0)
    assert trade_cap == pytest.approx(16.80)
    assert total_cap == pytest.approx(56.0)


def test_risk_rejects_nonpaper_mode(conn):
    rm = RiskManager(make_settings(), conn, "live")
    d = rm.check(sig_yes(), price=0.94)
    assert not d.allowed
    assert "paper" in d.reason


def test_engine_builds_parallel_nonexecuting_shadow_strategies(conn):
    client = FakeClient()
    executor = PaperExecutor(client, conn, starting_cash=1000.0)
    selected = STRATEGIES["sports_devig"]()
    engine = ExecutionEngine(
        make_settings(), "paper", [selected], ["AUTO"], client, executor,
        conn=conn, interval=60.0, bankroll=1000.0,
    )
    shadow_names = {strategy.name for strategy in engine.shadow_strategies}
    assert "sports_devig" not in shadow_names
    assert "cross_market_candles" in shadow_names
    assert "expiry_convergence" in shadow_names
    assert len(shadow_names) == len(STRATEGIES) - 1
    assert "expiry_convergence" not in DEFAULT_STRATEGIES


# -- kill switch and daily loss ---------------------------------------------


def test_kill_switch_halts(conn):
    rm = RiskManager(make_settings(), conn, "paper")
    assert rm.check(sig_yes(), price=0.94).allowed
    state.set_status(conn, "kill_switch", "on")
    d = rm.check(sig_yes(), price=0.94)
    assert not d.allowed
    assert "kill_switch" in d.reason


def test_halt_sets_status(conn):
    rm = RiskManager(make_settings(), conn, "paper")
    rm.halt("manual stop")
    assert state.get_status(conn, "kill_switch") == "on"
    assert state.get_status(conn, "halt_reason") == "manual stop"
    assert rm.kill_switch_on()


def test_daily_loss_halt_triggers(conn):
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    state.set_status(conn, "daily_pnl", "-101.00")
    d = rm.check(sig_yes(), price=0.94)
    assert not d.allowed
    assert state.get_status(conn, "kill_switch") == "on"
    assert "daily loss" in (state.get_status(conn, "halt_reason") or "")
    assert state.get_status(conn, "kill_switch_trigger_type") == "daily_loss"
    assert float(state.get_status(conn, "kill_switch_trigger_daily_pnl")) == pytest.approx(-101.0)
    assert float(state.get_status(conn, "kill_switch_trigger_threshold")) == pytest.approx(-100.0)
    assert not rm.check(sig_yes(), price=0.94).allowed


def test_daily_loss_allows_under_limit(conn):
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    state.set_status(conn, "daily_pnl", "-99.00")
    assert rm.check(sig_yes(), price=0.94).allowed


def test_daily_loss_uses_day_start_equity(conn):
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    state.record_equity(conn, "paper", 1500.0, 0.0, 1500.0)
    state.set_status(conn, "daily_pnl", "-120.00")
    assert not rm.daily_loss_breached()
    state.set_status(conn, "daily_pnl", "-151.00")
    assert rm.daily_loss_breached()


def test_manual_kill_switch_remains_on_when_displayed_loss_is_below_limit(conn):
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    rm.halt("manual via UI")
    state.record_equity(conn, "paper", 938.16, 0.0, 939.09)
    state.set_status(conn, "daily_pnl", "-60.91")

    decision = rm.check(sig_yes(), price=0.94)

    assert not decision.allowed
    assert state.get_status(conn, "kill_switch") == "on"
    assert state.get_status(conn, "halt_reason") == "manual via UI"
    assert state.get_status(conn, "kill_switch_trigger_type") == "risk_or_manual"


def test_legitimate_daily_loss_halt_remains_latched_after_its_utc_day(conn):
    import datetime as dt
    from kalshi_bot.execution.util import today_utc

    yesterday = (dt.date.fromisoformat(today_utc()) - dt.timedelta(days=1)).isoformat()
    state.set_status(conn, "kill_switch", "on")
    state.set_status(conn, "halt_reason", "daily loss limit breached")
    state.set_status(conn, "daily_loss_halt_day", yesterday)
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)

    rm.refresh_expired_daily_halt()

    assert state.get_status(conn, "kill_switch") == "on"
    assert state.get_status(conn, "halt_reason") == "daily loss limit breached"


def test_attributed_daily_halt_with_114_error_clears_only_after_trigger_snapshot_proves_false(conn):
    from kalshi_bot.execution.util import today_utc

    day = today_utc()
    state.set_status(conn, "paper_cash_baseline", "1000.00000000")
    conn.executemany(
        "INSERT INTO bot_equity(ts,mode,cash,exposure,equity) VALUES(?,?,?,?,?)",
        [
            (f"{day}T00:00:00+00:00", "paper", 1000.0, 0.0, 1000.0),
            # The runtime snapshot is $114 too low. Verified fill/settlement
            # history shows the actual day loss was only $5.94.
            (f"{day}T03:47:30+00:00", "paper", 880.06, 0.0, 880.06),
            (f"{day}T04:00:00+00:00", "paper", 994.06, 0.0, 994.06),
        ],
    )
    conn.execute(
        "INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (f"{day}T03:40:00+00:00", "paper", "verified", "KX-LOSS", "yes", 10, 0.594, 0.0, "loss-fill"),
    )
    conn.execute(
        "INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
        (f"{day}T03:40:00+00:00", "paper", "KX-LOSS", "paper_fill", -5.94),
    )
    conn.execute(
        "INSERT INTO bot_settlements(ts,mode,strategy,ticker,contracts,result,payout,cost_basis,realized_pnl) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (f"{day}T03:45:00+00:00", "paper", "verified", "KX-LOSS", 10, "no", 0.0, 5.94, -5.94),
    )
    conn.execute(
        "INSERT INTO bot_trade_outcomes(ts,mode,strategy,ticker,outcome,realized_pnl,fees) "
        "VALUES(?,?,?,?,?,?,?)",
        (f"{day}T03:45:00+00:00", "paper", "verified", "KX-LOSS", "no", -5.94, 0.0),
    )
    conn.commit()
    state.set_status(conn, "kill_switch", "on")
    state.set_status(conn, "halt_reason", "daily loss limit breached")
    state.set_status(conn, "daily_loss_halt_day", day)
    state.set_status(conn, "kill_switch_triggered_at", f"{day}T03:47:44+00:00")
    state.set_status(conn, "kill_switch_trigger_type", "daily_loss")
    state.set_status(conn, "kill_switch_trigger_equity", "880.06")
    state.set_status(conn, "kill_switch_trigger_daily_pnl", "-119.94")
    state.set_status(conn, "kill_switch_trigger_threshold", "-88.006")
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    accounting = state.paper_accounting_diagnostics(conn, 994.06, {})

    assert accounting["cash_flow_reconciliation"]["ok"] is True
    assert rm.clear_proven_stale_accounting_halt(994.06, -5.94, accounting)
    assert state.get_status(conn, "kill_switch") == "off"
    assert state.get_status(conn, "halt_reason") == ""
    assert state.get_status(conn, "kill_switch_original_halt_reason") == "daily loss limit breached"
    assert '"proven": true' in state.get_status(conn, "kill_switch_recovery_check")
    evidence = __import__("json").loads(state.get_status(conn, "kill_switch_recovery_check"))
    assert evidence["trigger_snapshot"]["cash_correction"] == pytest.approx(114.0)
    assert evidence["trigger_snapshot_age_seconds"] == 14.0
    state.set_status(conn, "daily_pnl", "-5.94")
    assert rm.check(sig_yes(), price=0.94).allowed
    state.set_status(conn, "daily_pnl", "-100.00")
    assert not rm.check(sig_yes(), price=0.94).allowed
    assert state.get_status(conn, "kill_switch") == "on"
    assert state.get_status(conn, "kill_switch_trigger_type") == "daily_loss"


def test_genuine_historical_daily_breach_stays_latched_after_recovery(conn):
    from kalshi_bot.execution.util import today_utc

    day = today_utc()
    state.set_status(conn, "paper_cash_baseline", "1000.00000000")
    conn.executemany(
        "INSERT INTO bot_equity(ts,mode,cash,exposure,equity) VALUES(?,?,?,?,?)",
        [
            (f"{day}T00:00:00+00:00", "paper", 1000.0, 0.0, 1000.0),
            (f"{day}T00:01:00+00:00", "paper", 890.0, 0.0, 890.0),
        ],
    )
    conn.executemany(
        "INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
        [
            (f"{day}T00:01:00+00:00", "paper", "KX-LOSS", "paper_fill", -110.0),
            (f"{day}T00:02:00+00:00", "paper", "KX-RECOVERY", "settlement", 110.0),
        ],
    )
    conn.execute(
        "INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (f"{day}T00:01:00+00:00", "paper", "verified", "KX-LOSS", "yes", 200, 0.55, 0.0, "genuine-fill"),
    )
    conn.execute(
        "INSERT INTO bot_settlements(ts,mode,strategy,ticker,contracts,result,payout,cost_basis,realized_pnl) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (f"{day}T00:02:00+00:00", "paper", "verified", "KX-LOSS", 200, "yes", 110.0, 110.0, 0.0),
    )
    conn.execute(
        "INSERT INTO bot_equity(ts,mode,cash,exposure,equity) VALUES(?,?,?,?,?)",
        (f"{day}T00:03:00+00:00", "paper", 1000.0, 0.0, 1000.0),
    )
    conn.commit()
    state.set_status(conn, "kill_switch", "on")
    state.set_status(conn, "halt_reason", "daily loss limit breached")
    state.set_status(conn, "daily_loss_halt_day", day)
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    accounting = state.paper_accounting_diagnostics(conn, 1000.0, {})

    assert not rm.clear_proven_stale_accounting_halt(1000.0, 0.0, accounting)
    assert state.get_status(conn, "kill_switch") == "on"


# -- risk sizing -------------------------------------------------------------


def test_quarter_kelly_sizing(conn):
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    n = rm.size(sig_yes(contracts=100), price=0.94)
    assert n == 25
    assert rm.size(sig_yes(contracts=10), price=0.94) == 10
    assert rm.size(sig_yes(fair=0.90), price=0.94) == 0


def test_sizing_no_side_uses_no_price(conn):
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    n = rm.size(sig_no(contracts=100, fair=0.03), price=0.06)
    assert n == 25


def test_recent_losses_reduce_strategy_size_without_exceeding_caps(conn):
    rm = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    signal = sig_yes(contracts=100, fair=0.945)
    full_size = rm.size(signal, price=0.94)
    for i in range(34):
        state.record_trade_outcome(conn, "test", f"MKT-{i}", "closed", -1)
    learning = state.strategy_learning(conn, "test")
    assert learning["samples"] == 34
    assert learning["validation_samples"] >= 10
    assert learning["risk_multiplier"] == 0.5
    assert rm.size(signal, price=0.94) == full_size // 2


def test_paper_cash_recovers_after_executor_restart(conn):
    ex = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    fill = ex._fill("MKT-A", "yes", 10, 0.50, "test", taker=True)
    assert fill is not None
    recovered = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    assert recovered.cash == pytest.approx(ex.cash)
    assert state.get_positions(conn, "paper")["MKT-A"]["contracts"] == 10


def test_accounting_halt_blocks_new_entries_without_disabling_kill_switch(conn):
    risk = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    state.set_status(conn, "paper_accounting_halt", "on")
    state.set_status(conn, "paper_accounting_halt_reason", "settlement payout missing from ledger")
    decision = risk.check(sig_yes(contracts=10, fair=0.90), price=0.50)
    assert decision.allowed is False
    assert "accounting reconciliation halt" in decision.reason
    assert state.get_status(conn, "kill_switch", "off") == "off"


def test_resting_fill_and_remaining_quantity_commit_together(conn):
    from kalshi_bot.execution import state

    executor = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    order_id = "paper-rest-crash-safe"
    state.save_resting_order(conn, {
        "order_id": order_id, "ticker": "MKT-REST", "side": "yes",
        "contracts": 10, "limit_price": 0.50, "strategy": "test",
    })
    executor._fill(
        "MKT-REST", "yes", 6, 0.50, "test", taker=False,
        order_id=order_id, resting_remaining_contracts=4,
    )
    pending = conn.execute(
        "SELECT contracts FROM bot_resting_orders WHERE order_id=?", (order_id,),
    ).fetchone()
    assert pending["contracts"] == 4
    cash_after_fill = executor.cash
    with pytest.raises(ValueError, match="already recorded"):
        executor._fill(
            "MKT-REST", "yes", 6, 0.50, "test", taker=False,
            order_id=order_id, resting_remaining_contracts=4,
        )
    assert executor.cash == cash_after_fill
    assert conn.execute("SELECT COUNT(*) FROM bot_fills WHERE order_id=?", (order_id,)).fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM bot_cash_ledger WHERE ticker='MKT-REST'").fetchone()[0] == 1


def test_adaptive_validation_changes_entry_acceptance_not_only_size(conn):
    risk = RiskManager(make_settings(), conn, "paper", bankroll=1000.0)
    signal = sig_yes("LEARNED-ENTRY", contracts=20, fair=0.53)
    normal = risk.check(signal, price=0.50)
    assert normal.allowed  # positive but small EV after the taker fee
    for i in range(34):
        state.record_trade_outcome(conn, "test", f"ENTRY-LOSS-{i}", "no", -1.0)
    learned = state.strategy_learning(conn, "test")
    assert learned["risk_multiplier"] < 1.0
    assert learned["entry_minimum_fee_multiple"] == 1.0
    filtered = risk.check(signal, price=0.50)
    assert not filtered.allowed
    assert "adaptive entry filter" in filtered.reason


def test_twenty_cent_profit_activates_trailing_without_immediate_sale(conn):
    executor = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    executor._fill("MKT-TRAIL", "yes", 10, 0.50, "patient", taker=True)
    quotes = {"MKT-TRAIL": Book(bids=[(0.75, 10)], asks=[(0.77, 10)])}

    assert executor.take_quick_profits(quotes) == []
    assert "MKT-TRAIL" in state.get_positions(conn, "paper")
    assert state.load_profit_peaks(conn)["MKT-TRAIL"] >= 0.20

    # Keep holding at a new high and through a 8-cent pullback under a
    # validated patient-trailing policy; close only after a larger giveback.
    for i in range(34):
        conn.execute(
            "INSERT INTO bot_shadow_trades(strategy,ticker,side,fair_value,entry_price,entry_fee,"
            "signal_bucket,created_at,acted,skip_reason,quick_exit_pnl,trailing_exit_pnl,hold_pnl,status,settled_at) "
            "VALUES('patient',?, 'yes',0.8,0.5,0,?, '2026-12-01T00:00:00Z',0,'shadow',0.05,0.10,0.20,'settled','2026-12-02T00:00:00Z')",
            (f"PATIENT-{i}", i),
        )
    conn.commit()
    assert state.exit_policy_learning(conn, "patient")["policy"] == "patient_trailing"
    quotes["MKT-TRAIL"] = Book(bids=[(0.86, 10)], asks=[(0.88, 10)])
    assert executor.take_quick_profits(quotes) == []
    quotes["MKT-TRAIL"] = Book(bids=[(0.78, 10)], asks=[(0.80, 10)])
    assert executor.take_quick_profits(quotes) == []
    assert "MKT-TRAIL" in state.get_positions(conn, "paper")
    quotes["MKT-TRAIL"] = Book(bids=[(0.72, 10)], asks=[(0.74, 10)])
    closed = executor.take_quick_profits(quotes)
    assert len(closed) == 1
    assert closed[0]["exit_learning_policy"] == "patient_trailing"
    assert state.get_positions(conn, "paper") == {}


def test_armed_trailing_exit_closes_after_gap_below_break_even(conn, caplog):
    """A 20c peak arms protection; a fast reversal may exit below entry."""
    caplog.set_level("INFO", logger="kalshi_bot.paper")
    executor = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    executor._fill("MKT-GAP", "yes", 10, 0.50, "gap_test", taker=True)

    assert executor.take_quick_profits({"MKT-GAP": Book(bids=[(0.75, 10)], asks=[(0.77, 10)])}) == []
    assert "MKT-GAP" in state.get_positions(conn, "paper")
    assert executor.take_quick_profits({"MKT-GAP": Book(bids=[(0.95, 10)], asks=[(0.97, 10)])}) == []
    closed = executor.take_quick_profits({"MKT-GAP": Book(bids=[(0.40, 10)], asks=[(0.42, 10)])})

    assert len(closed) == 1
    assert state.get_positions(conn, "paper") == {}
    assert any("PAPER SELL contract=MKT-GAP" in record.message and "fees=" in record.message
               and "net_pnl_after_fees=-" in record.message for record in caplog.records)


def test_individual_loss_protection_closes_without_waiting_for_account_halt(conn):
    executor = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    executor._fill("MKT-STOP", "yes", 10, 0.50, "stop_test", taker=True)

    closed = executor.take_quick_profits({"MKT-STOP": Book(bids=[(0.30, 10)], asks=[(0.32, 10)])})

    assert len(closed) == 1
    assert closed[0]["exit_reason_code"] == "loss_protection_exit"
    assert state.get_positions(conn, "paper") == {}
    outcome = conn.execute("SELECT outcome,realized_pnl FROM bot_trade_outcomes WHERE ticker='MKT-STOP'").fetchone()
    assert outcome["outcome"] == "loss_protection_exit"
    assert outcome["realized_pnl"] < 0


def test_weakening_momentum_can_take_small_fee_aware_profit_before_trail_activation(conn):
    executor = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    executor._fill("MKT-SMALL-PROFIT", "yes", 10, 0.50, "momentum_test", taker=True)

    closed = []
    for bid in (0.65, 0.64, 0.63, 0.62):
        closed = executor.take_quick_profits({
            "MKT-SMALL-PROFIT": Book(bids=[(bid, 10)], asks=[(bid + 0.02, 10)])
        })
    assert len(closed) == 1
    assert closed[0]["exit_reason_code"] == "adaptive_profit_exit"
    assert closed[0]["estimated_net_profit"] > 0
    assert state.get_positions(conn, "paper") == {}


async def test_resting_orders_and_reserved_exposure_recover(conn):
    ex = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    book = Book(bids=[(0.88, 10.0)], asks=[(0.93, 10.0)])
    res = await ex.execute(sig_yes(contracts=10, limit=0.90), 10, book)
    assert res is not None and res.resting
    recovered = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    assert len(recovered.resting) == 1
    assert state.total_exposure(conn, "paper") == pytest.approx(9.0)


@pytest.mark.asyncio
async def test_multiple_simultaneous_paper_trades_stay_inside_percentage_limits(conn):
    settings = make_settings()
    risk = RiskManager(settings, conn, "paper", bankroll=1000.0)
    executor = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    book = Book(bids=[(0.49, 100.0)], asks=[(0.50, 100.0)])
    filled = []
    for ticker in ("SIM-A", "SIM-B", "SIM-C", "SIM-D", "SIM-E"):
        signal = sig_yes(ticker=ticker, contracts=100, fair=0.80)
        decision = risk.check(signal, price=0.50)
        if not decision.allowed:
            continue
        fill = await executor.execute(signal, decision.contracts, book)
        if fill:
            filled.append(fill)

    assert len(filled) == 4
    assert len(state.get_positions(conn, "paper")) == 4
    assert state.total_exposure(conn, "paper") <= 80.0 + 1e-9
    assert all(state.market_exposure(conn, "paper", fill.ticker) <= 24.0 + 1e-9 for fill in filled)
    assert executor.cash >= 200.0
    assert not risk.check(sig_yes("SIM-F", contracts=100, fair=0.80), price=0.50).allowed


def test_live_quote_candles_persist_and_aggregate(conn):
    market = {"ticker": "MKT-A", "event_ticker": "EVENT-A", "series_ticker": "SER-A"}
    state.record_live_candle(conn, market, 120, 0.40, 0.44)
    state.record_live_candle(conn, market, 150, 0.42, 0.46)
    rows = state.recent_live_candles(conn, 120)["MKT-A"]
    assert len(rows) == 1
    assert rows[0]["open"] == pytest.approx(0.42)
    assert rows[0]["close"] == pytest.approx(0.44)
    assert rows[0]["high"] == pytest.approx(0.44)
    assert rows[0]["low"] == pytest.approx(0.42)
    assert rows[0]["event_ticker"] == "EVENT-A"


def test_existing_collector_candles_feed_live_analysis(conn):
    conn.executemany(
        "INSERT INTO candles VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        [("MKT-OLD", 1, stamp + 60, 0.40, 0.45, 0.38, 0.44, 0.42,
          0.43, 0.45, 10, 5) for stamp in (120, 180, 240)],
    )
    state.record_live_candle(conn, {"ticker": "MKT-OLD"}, 300, 0.46, 0.48)
    rows = state.recent_live_candles(conn, 120)["MKT-OLD"]
    assert len(rows) == 4
    assert all(row["period_minutes"] == 1 for row in rows)
    assert rows[-1]["close"] == pytest.approx(0.47)


@pytest.mark.parametrize(
    ("series", "title", "expected"),
    [
        ("KXNFLGAME", "Kansas City spread", "spread"),
        ("KXNBAGAME", "Alternative spread: Boston -3.5", "alternative_spread"),
        ("KXMLBGAME", "Total runs over/under 8.5", "total"),
        ("KXNBAGAME", "Game winner moneyline", "moneyline"),
    ],
)
def test_sports_contract_types_are_classified(series, title, expected):
    market = {"ticker": f"{series}-EVENT-1", "series_ticker": series, "title": title}
    assert sports_market_kind(market, {"ticker": series}) == expected


# -- paper executor ----------------------------------------------------------


async def test_paper_fill_math_yes(conn):
    client = FakeClient()
    ex = PaperExecutor(client, conn, starting_cash=1000.0)
    book = Book(bids=[(0.90, 50.0)], asks=[(0.94, 100.0)])
    fill = await ex.execute(sig_yes(contracts=10), 10, book)
    assert fill is not None and not fill.resting
    assert fill.price == 0.94
    expected_fee = taker_fee(0.94, 10)
    assert fill.fee == pytest.approx(expected_fee)
    assert ex.cash == pytest.approx(1000.0 - 10 * 0.94 - expected_fee)
    pos = state.get_positions(conn, "paper")["MKT-A"]
    assert pos["contracts"] == 10
    assert pos["avg_price"] == pytest.approx(0.94)
    fills = conn.execute("SELECT * FROM bot_fills WHERE mode='paper'").fetchall()
    assert len(fills) == 1
    assert fills[0]["side"] == "yes"
    assert fills[0]["price"] == pytest.approx(0.94)


async def test_paper_fill_no_side(conn):
    ex = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    book = Book(bids=[(0.06, 40.0)], asks=[(0.08, 10.0)])
    fill = await ex.execute(sig_no(contracts=20), 20, book)
    assert fill.price == pytest.approx(0.94)
    expected_fee = taker_fee(0.94, 20)
    assert ex.cash == pytest.approx(1000.0 - 20 * 0.94 - expected_fee)
    pos = state.get_positions(conn, "paper")["MKT-A"]
    assert pos["contracts"] == -20
    assert pos["avg_price"] == pytest.approx(0.06)


async def test_paper_fill_capped_by_book_size(conn):
    ex = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    book = Book(bids=[], asks=[(0.50, 7.0)])
    fill = await ex.execute(sig_yes(contracts=25, fair=0.60), 25, book)
    assert fill.contracts == 7


async def test_paper_resting_then_maker_fill(conn):
    ex = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    book = Book(bids=[(0.88, 10.0)], asks=[(0.93, 10.0)])
    res = await ex.execute(sig_yes(contracts=10, limit=0.90), 10, book)
    assert res.resting
    assert ex.cash == 1000.0
    assert not state.get_positions(conn, "paper")

    assert ex.check_resting({"MKT-A": book}) == []
    crossed = Book(bids=[(0.85, 10.0)], asks=[(0.89, 20.0)])
    fills = ex.check_resting({"MKT-A": crossed})
    assert len(fills) == 1
    f = fills[0]
    assert f.yes_price == 0.90
    assert f.fee == pytest.approx(maker_fee(0.90, 10))
    assert ex.cash == pytest.approx(1000.0 - 10 * 0.90 - f.fee)
    assert ex.resting == []


async def test_paper_marketable_limit_fills_immediately(conn):
    ex = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    book = Book(bids=[], asks=[(0.93, 10.0)])
    fill = await ex.execute(sig_yes(contracts=5, limit=0.95), 5, book)
    assert not fill.resting
    assert fill.price == 0.93


def test_paper_equity_snapshot(conn):
    ex = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    state.apply_fill_to_position(conn, "paper", "MKT-A", 10, 0.90, "test")
    ex.cash = 1000.0 - 9.0
    equity = ex.snapshot_equity({"MKT-A": 0.95})
    assert equity == pytest.approx(991.0 + 10 * 0.95)
    row = state.latest_equity(conn, "paper")
    assert row["exposure"] == pytest.approx(9.0)
    assert row["equity"] == pytest.approx(equity)


# -- hard paper-only execution gate ----------------------------------------


@pytest.mark.parametrize("mode", ["demo", "live"])
def test_exchange_executor_is_disabled(conn, mode):
    with pytest.raises(RuntimeError, match="paper-only"):
        LiveExecutor(FakeClient(), conn, make_settings(), mode=mode)


async def test_api_client_refuses_order_submission():
    client = KalshiClient()
    try:
        with pytest.raises(RuntimeError, match="disabled"):
            await client.create_order("MKT-A", "bid", 1, 0.50)
    finally:
        await client.aclose()


def test_api_client_refuses_credentials():
    with pytest.raises(RuntimeError, match="credentials"):
        KalshiClient(api_key_id="key", private_key_path="/tmp/key.pem")


# -- state schema contract ---------------------------------------------------


def test_state_schema_contract(conn):
    cols = {
        "bot_fills": [
            "id", "ts", "mode", "strategy", "ticker",
            "side", "contracts", "price", "fee", "order_id",
        ],
        "bot_positions": [
            "ticker", "mode", "contracts", "avg_price",
                "strategy", "updated_at", "entry_fee_remaining",
        ],
        "bot_signals": [
            "id", "ts", "strategy", "ticker", "side",
            "contracts", "fair_value", "market_price",
            "reason", "acted",
        ],
        "bot_equity": [
            "ts", "mode", "cash", "exposure", "equity",
        ],
        "bot_status": ["key", "value"],
    }
    for table, expected in cols.items():
        actual = [
            r["name"]
            for r in conn.execute(f"PRAGMA table_info({table})")
        ]
        assert actual == expected, f"{table}: {actual}"


def test_high_price_entries_require_validated_fee_aware_expected_value():
    from kalshi_bot.execution.engine import review_high_price_entry

    unavailable = review_high_price_entry("yes", 0.92, 0.98, None)
    assert unavailable["allowed"] is False
    assert unavailable["reason"] == "validated independent probability unavailable"

    good = review_high_price_entry("yes", 0.85, 0.98, 0.98)
    assert good["allowed"] is True
    assert good["expected_net_per_contract"] > 0.01
    assert good["maximum_upside_after_fee"] < 0.16
    assert good["downside_risk_with_fee"] > 0.80

    tiny_upside = review_high_price_entry("yes", 0.88, 0.9533, 0.9533)
    assert tiny_upside["allowed"] is False
    assert tiny_upside["expected_return_on_risk"] < 0.10

    poor_value = review_high_price_entry("yes", 0.99, 0.995, 0.995)
    assert poor_value["allowed"] is False
    assert poor_value["expected_net_per_contract"] <= 0.01

    conflict = review_high_price_entry("no", 0.90, 0.80, 0.98)
    assert conflict["allowed"] is False
    assert conflict["reason"] == "strategy estimate conflicts with validated independent model"


def test_close_time_aliases_drive_paper_hold_and_strategy_expiry(conn):
    import datetime as dt
    from kalshi_bot.strategies.base import MarketState

    future = (dt.datetime.now(dt.UTC) + dt.timedelta(minutes=30)).isoformat()
    conn.execute(
        "INSERT INTO markets(ticker,status,expiration_time) VALUES(?,?,?)",
        ("KX-EXPIRY-ALIAS", "open", future),
    )
    conn.commit()
    executor = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    seconds = executor._seconds_to_close("KX-EXPIRY-ALIAS")
    assert seconds is not None and 29 * 60 < seconds <= 30 * 60

    state_view = MarketState(
        ticker="KX-EXPIRY-ALIAS", ts=dt.datetime.now(dt.UTC),
        yes_bid=0.4, yes_ask=0.5, last=0.45,
        meta={"expected_expiration_time": future},
    )
    hours = state_view.hours_to_close()
    assert hours is not None and 0.49 < hours < 0.51


def test_position_log_context_falls_back_to_cached_series_category(conn):
    from kalshi_bot.data.collector import upsert_market

    ticker = "KXWTI-26DEC0714-T82.49"
    conn.execute(
        "INSERT OR REPLACE INTO series(ticker,category,title) VALUES(?,?,?)",
        ("KXWTI", "Commodities", "Crude Oil"),
    )
    upsert_market(conn, {"ticker": ticker, "title": "WTI threshold", "status": "active"}, "KXWTI")
    executor = PaperExecutor(FakeClient(), conn, starting_cash=1000.0)
    assert executor._market_log_context(ticker) == ("Commodities", "WTI threshold")


def test_validated_model_blocks_negative_net_entry_below_high_price_threshold():
    from kalshi_bot.execution.engine import review_validated_model_entry

    # The live BTC signal had an 83-cent YES ask and a 78.43% model estimate.
    rejected = review_validated_model_entry("yes", 0.83, 0.7843)
    assert not rejected["allowed"]
    assert rejected["expected_net_per_contract"] < 0


def test_validated_model_entry_clears_fee_and_slippage_buffer_for_both_sides():
    from kalshi_bot.execution.engine import review_validated_model_entry

    yes = review_validated_model_entry("yes", 0.50, 0.56)
    no = review_validated_model_entry("no", 0.50, 0.56)
    assert yes["allowed"]
    assert no["allowed"]


def test_exit_thresholds_adapt_to_remaining_upside_volatility_and_expiration():
    from kalshi_bot.execution.paper import adaptive_exit_thresholds

    expensive = adaptive_exit_thresholds(0.93, None, [], learned_activation=0.20, learned_giveback=0.05)
    ordinary = adaptive_exit_thresholds(0.50, None, [], learned_activation=0.20, learned_giveback=0.05)
    assert expensive["activation_net_per_contract"] == pytest.approx(0.20)
    assert expensive["remaining_upside_after_fees"] < ordinary["remaining_upside_after_fees"]
    assert ordinary["activation_net_per_contract"] == pytest.approx(0.20)

    volatile = adaptive_exit_thresholds(0.50, None, [0.05, 0.12, 0.04, 0.13],
                                       learned_activation=0.20, learned_giveback=0.05)
    near_expiry = adaptive_exit_thresholds(0.50, 30, [0.05, 0.12, 0.04, 0.13],
                                           learned_activation=0.20, learned_giveback=0.05)
    assert volatile["giveback_net_per_contract"] > 0.05
    assert near_expiry["activation_net_per_contract"] == pytest.approx(0.20)
    assert near_expiry["giveback_net_per_contract"] <= 0.02


def test_reversal_and_limited_upside_do_not_lower_trailing_activation():
    from kalshi_bot.execution.paper import adaptive_exit_thresholds

    reversal = adaptive_exit_thresholds(
        0.83, None, [], learned_activation=0.20, learned_giveback=0.05,
        reversal_pressure=0.9,
    )
    assert reversal["remaining_upside_after_fees"] < 0.20
    assert reversal["activation_net_per_contract"] == pytest.approx(0.20)
    assert reversal["giveback_net_per_contract"] < 0.05


def test_original_coverage_quote_quality_skips_unusable_books_before_analysis():
    assert _original_quote_skip_reason(Book()) == "empty_orderbook"
    assert _original_quote_skip_reason(Book(bids=[(0.40, 3)], asks=[])) == "incomplete_two_sided_orderbook"
    assert _original_quote_skip_reason(Book(bids=[(0.40, 3)], asks=[(0.42, 4)])) is None


def test_original_coverage_prioritizes_crypto_15_minute_then_other_finance():
    assert _original_market_priority({
        "ticker": "KXBTC15M-TEST", "_paper_category": "Crypto",
        "_paper_market_type": "15_minute",
    }) == 0
    assert _original_market_priority({
        "ticker": "KXSPX-TEST", "_paper_category": "Financials",
        "_paper_market_type": "15_minute",
    }) == 1
    assert _original_market_priority({
        "ticker": "KXWTI-TEST", "_paper_category": "Commodities",
        "_paper_market_type": "general",
    }) == 2
