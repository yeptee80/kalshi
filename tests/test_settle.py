import asyncio
import datetime as dt
import json

import pytest

from kalshi_bot.data.collector import upsert_market
from kalshi_bot.execution import settle, state
from kalshi_bot.execution.shadow import record_shadow_signal
from kalshi_bot.strategies.base import Signal


class FakeClient:
    """get_market returns canned market dicts keyed by ticker."""
    def __init__(self, results: dict):
        self.results = results  # ticker -> {"status":..., "result":...}
        self.calls = []

    async def get_market(self, ticker: str) -> dict:
        self.calls.append(ticker)
        return self.results[ticker]


def _conn(tmp_path):
    return state.connect(tmp_path / "t.db")


def _seed_no_position(conn, ticker="KXHIGHCHI-26JUL07-T81"):
    # long 25 NO @ NO-price 0.97  ->  contracts=-25, avg(YES)=0.03
    state.apply_fill_to_position(conn, "paper", ticker, -25.0, 0.03, "tail_seller")


def test_market_cache_upsert_skips_identical_payload_writes(tmp_path):
    conn = _conn(tmp_path)
    market = {
        "ticker": "KXCACHE-SAME", "status": "open", "result": None,
        "title": "Cached market", "last_price_dollars": "0.50",
        "volume_fp": "100", "open_interest_fp": "10",
    }
    upsert_market(conn, market, "KXCACHE")
    conn.commit()
    before = conn.total_changes
    upsert_market(conn, market, "KXCACHE")
    conn.commit()
    assert conn.total_changes == before
    changed = {**market, "last_price_dollars": "0.51"}
    upsert_market(conn, changed, "KXCACHE")
    conn.commit()
    assert conn.total_changes > before
    conn.close()


def test_no_result_wins_no_position(tmp_path):
    conn = _conn(tmp_path)
    _seed_no_position(conn)
    client = FakeClient({"KXHIGHCHI-26JUL07-T81": {"status": "settled", "result": "no"}})
    recs = asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    assert len(recs) == 1
    r = recs[0]
    assert r.result == "no"
    assert r.payout == 25.0
    assert round(r.cost_basis, 4) == 24.25
    assert round(r.realized_pnl, 4) == 0.75
    assert state.get_positions(conn, "paper") == {}
    assert conn.execute("SELECT COUNT(*) c FROM bot_settlements").fetchone()["c"] == 1


def test_yes_result_loses_no_position(tmp_path):
    conn = _conn(tmp_path)
    _seed_no_position(conn)
    client = FakeClient({"KXHIGHCHI-26JUL07-T81": {"status": "settled", "result": "yes"}})
    recs = asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    assert recs[0].payout == 0.0
    assert round(recs[0].realized_pnl, 4) == -24.25
    assert state.get_positions(conn, "paper") == {}


def test_yes_result_wins_yes_position(tmp_path):
    conn = _conn(tmp_path)
    state.apply_fill_to_position(conn, "paper", "KXFOO", 10.0, 0.40, "s")  # long 10 YES @0.40
    client = FakeClient({"KXFOO": {"status": "settled", "result": "yes"}})
    recs = asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    assert recs[0].payout == 10.0
    assert round(recs[0].cost_basis, 4) == 4.0
    assert round(recs[0].realized_pnl, 4) == 6.0


def test_no_result_loses_yes_position(tmp_path):
    conn = _conn(tmp_path)
    state.apply_fill_to_position(conn, "paper", "KXFOO", 10.0, 0.40, "s")
    client = FakeClient({"KXFOO": {"status": "settled", "result": "no"}})
    recs = asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    assert recs[0].payout == 0.0
    assert round(recs[0].realized_pnl, 4) == -4.0


def test_void_refunds_cost_basis(tmp_path):
    conn = _conn(tmp_path)
    _seed_no_position(conn)
    client = FakeClient({"KXHIGHCHI-26JUL07-T81": {"status": "settled", "result": "void"}})
    recs = asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    assert round(recs[0].payout, 4) == 24.25
    assert round(recs[0].realized_pnl, 4) == 0.0
    assert state.get_positions(conn, "paper") == {}


def test_official_scalar_settlement_uses_published_value_for_both_sides(tmp_path):
    conn = _conn(tmp_path)
    state.apply_fill_to_position(conn, "paper", "KXSCALAR-YES", 10.0, 0.40, "s")
    state.apply_fill_to_position(conn, "paper", "KXSCALAR-NO", -10.0, 0.60, "s")
    client = FakeClient({
        "KXSCALAR-YES": {"ticker": "KXSCALAR-YES", "status": "finalized",
                         "result": "scalar", "settlement_value_dollars": "0.70"},
        "KXSCALAR-NO": {"ticker": "KXSCALAR-NO", "status": "determined",
                        "result": "scalar", "settlement_value_dollars": "0.70"},
    })

    records = asyncio.run(settle.settle_open_positions(client, conn, "paper"))

    by_ticker = {record.ticker: record for record in records}
    assert by_ticker["KXSCALAR-YES"].payout == pytest.approx(7.0)
    assert by_ticker["KXSCALAR-YES"].realized_pnl == pytest.approx(3.0)
    assert by_ticker["KXSCALAR-NO"].payout == pytest.approx(3.0)
    assert by_ticker["KXSCALAR-NO"].realized_pnl == pytest.approx(-1.0)
    assert state.get_positions(conn, "paper") == {}
    assert conn.execute(
        "SELECT COUNT(*) FROM bot_trade_outcomes WHERE outcome='scalar'"
    ).fetchone()[0] == 2
    assert conn.execute(
        "SELECT SUM(amount) FROM bot_cash_ledger WHERE kind='settlement'"
    ).fetchone()[0] == pytest.approx(10.0)
    assert asyncio.run(settle.settle_open_positions(client, conn, "paper")) == []
    assert conn.execute("SELECT COUNT(*) FROM bot_settlements").fetchone()[0] == 2


def test_cached_official_scalar_value_can_settle_without_relookup(tmp_path):
    conn = _conn(tmp_path)
    ticker = "KXSCALAR-CACHED"
    state.apply_fill_to_position(conn, "paper", ticker, -5.0, 0.20, "s")
    upsert_market(conn, {
        "ticker": ticker, "status": "determined", "result": "scalar",
        "settlement_value_dollars": "0.70",
    }, "KXSCALAR")

    class UnavailableClient:
        async def get_market(self, _ticker):
            raise AssertionError("cached official scalar value should be used")

    records = asyncio.run(settle.settle_open_positions(UnavailableClient(), conn, "paper"))
    assert records[0].payout == pytest.approx(1.5)
    assert state.get_positions(conn, "paper") == {}


def test_scalar_without_official_value_does_not_settle_or_change_cash(tmp_path):
    conn = _conn(tmp_path)
    state.apply_fill_to_position(conn, "paper", "KXSCALAR-MISSING", 10.0, 0.40, "s")
    client = FakeClient({
        "KXSCALAR-MISSING": {"ticker": "KXSCALAR-MISSING", "status": "determined",
                             "result": "scalar"},
    })

    assert asyncio.run(settle.settle_open_positions(client, conn, "paper")) == []
    assert "KXSCALAR-MISSING" in state.get_positions(conn, "paper")
    assert conn.execute("SELECT COUNT(*) FROM bot_settlements").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM bot_trade_outcomes").fetchone()[0] == 0


def test_undetermined_left_open(tmp_path):
    conn = _conn(tmp_path)
    _seed_no_position(conn)
    client = FakeClient({"KXHIGHCHI-26JUL07-T81": {
        "ticker": "KXHIGHCHI-26JUL07-T81", "status": "active", "result": "",
        "expected_expiration_time": "2099-01-02T00:00:00Z",
        "title": "Chicago high temperature", "series_ticker": "KXHIGHCHI",
    }})
    recs = asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    assert recs == []
    assert "KXHIGHCHI-26JUL07-T81" in state.get_positions(conn, "paper")
    assert conn.execute("SELECT COUNT(*) c FROM bot_settlements").fetchone()["c"] == 0
    cached = conn.execute(
        "SELECT close_time,raw FROM markets WHERE ticker='KXHIGHCHI-26JUL07-T81'",
    ).fetchone()
    from kalshi_bot.data.store import decode_market_payload
    assert cached["close_time"] == "2099-01-02T00:00:00Z"
    assert decode_market_payload(cached["raw"])["title"] == "Chicago high temperature"


def test_idempotent_second_run(tmp_path):
    conn = _conn(tmp_path)
    _seed_no_position(conn)
    client = FakeClient({"KXHIGHCHI-26JUL07-T81": {"status": "settled", "result": "no"}})
    asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    recs2 = asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    assert recs2 == []
    assert conn.execute("SELECT COUNT(*) c FROM bot_settlements").fetchone()["c"] == 1


def test_apply_to_equity_reconciles_cash(tmp_path):
    conn = _conn(tmp_path)
    # prior snapshot: cash 900, one open unrelated position worth ~cost
    state.apply_fill_to_position(conn, "paper", "KXOTHER", -10.0, 0.05, "s")  # NO basis
    state.record_equity(conn, "paper", cash=900.0, exposure=9.5, equity=909.5)
    # a settlement worth +25 payout
    recs = [settle.SettlementRecord("KXX", "s", -25.0, "no", 25.0, 24.25, 0.75)]
    equity = settle.apply_to_equity(conn, "paper", recs)
    # new cash = 900 + 25 = 925; remaining KXOTHER marks at 10*(1-0.05)=9.5
    assert round(equity, 4) == round(925.0 + 9.5, 4)
    last = state.latest_equity(conn, "paper")
    assert round(last["cash"], 4) == 925.0


def test_cached_decisive_result_settles_without_live_lookup(tmp_path):
    conn = _conn(tmp_path)
    ticker = "KXFOO-CACHED"
    state.apply_fill_to_position(conn, "paper", ticker, -10.0, 0.2, "s")
    upsert_market(conn, {
        "ticker": ticker, "status": "settled", "result": "no",
        "title": "Cached result", "close_time": "2026-12-01T00:00:00Z",
    }, "KXFOO")

    class UnavailableClient:
        async def get_market(self, _ticker):
            raise AssertionError("persisted decisive result should be used")

    records = asyncio.run(settle.settle_open_positions(UnavailableClient(), conn, "paper"))
    assert len(records) == 1
    assert records[0].result == "no"
    assert records[0].payout == 10.0
    assert state.get_positions(conn, "paper") == {}
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_settlements").fetchone()["n"] == 1


@pytest.mark.parametrize("status", ["determined", "resolved", "closed"])
def test_official_terminal_status_aliases_settle_once(tmp_path, status):
    conn = _conn(tmp_path)
    ticker = "KXZEC15M-26DEC061015-15"
    state.apply_fill_to_position(conn, "paper", ticker, -0.51, 0.14, "paper")
    client = FakeClient({ticker: {"status": status, "result": "no"}})

    records = asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    repeated = asyncio.run(settle.settle_open_positions(client, conn, "paper"))

    assert len(records) == 1
    assert records[0].result == "no"
    assert records[0].payout == pytest.approx(0.51)
    assert records[0].realized_pnl == pytest.approx(0.0714)
    assert repeated == []
    assert state.get_positions(conn, "paper") == {}
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_settlements").fetchone()["n"] == 1


def test_open_account_position_is_not_starved_by_shadow_queue(tmp_path):
    conn = _conn(tmp_path)
    ticker = "KXZEC15M-26DEC061015-15"
    state.apply_fill_to_position(conn, "paper", ticker, -0.51, 0.14, "paper")
    for index in range(15):
        signal = Signal(f"SHADOW-{index:02}", "yes", 1, 0.60, strategy="shadow")
        record_shadow_signal(conn, signal, 0.50,
                             observed_at=dt.datetime.now(dt.UTC), skip_reason="validation")

    client = FakeClient({ticker: {"ticker": ticker, "status": "determined", "result": "no"}})
    records = asyncio.run(settle.settle_open_positions(
        client, conn, "paper", max_positions=1,
    ))

    assert client.calls == [ticker]
    assert len(records) == 1
    assert state.get_positions(conn, "paper") == {}


def test_lookup_exception_preserves_open_position_for_retry(tmp_path):
    conn = _conn(tmp_path)
    ticker = "KXFOO-RETRY"
    state.apply_fill_to_position(conn, "paper", ticker, 10.0, 0.4, "s")

    class MissingGetter:
        pass

    records = asyncio.run(settle.settle_open_positions(MissingGetter(), conn, "paper"))
    assert records == []
    assert ticker in state.get_positions(conn, "paper")
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_settlements").fetchone()["n"] == 0


def test_malformed_settlement_response_does_not_delete_position(tmp_path):
    conn = _conn(tmp_path)
    ticker = "KXFOO-MALFORMED"
    state.apply_fill_to_position(conn, "paper", ticker, 10.0, 0.4, "s")

    class MalformedClient:
        async def get_market(self, _ticker):
            return ["not", "a", "market"]

    records = asyncio.run(settle.settle_open_positions(MalformedClient(), conn, "paper"))
    assert records == []
    assert ticker in state.get_positions(conn, "paper")


def test_settlement_writes_are_atomic_when_learning_write_fails(tmp_path):
    conn = _conn(tmp_path)
    ticker = "KXFOO-ATOMIC"
    state.apply_fill_to_position(conn, "paper", ticker, 10.0, 0.4, "s")
    conn.execute(
        "CREATE TRIGGER reject_outcome BEFORE INSERT ON bot_trade_outcomes "
        "BEGIN SELECT RAISE(ABORT,'injected learning write failure'); END"
    )
    client = FakeClient({ticker: {"status": "settled", "result": "yes"}})

    records = asyncio.run(settle.settle_open_positions(client, conn, "paper"))

    assert records == []
    assert ticker in state.get_positions(conn, "paper")
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_settlements").fetchone()["n"] == 0
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_cash_ledger WHERE kind='settlement'").fetchone()["n"] == 0
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_trade_outcomes").fetchone()["n"] == 0
    progress = json.loads(state.get_status(conn, "paper_settlement_progress", "{}"))
    assert progress[ticker]["status"] == "retry_wait"
    conn.close()


def test_observation_sidecar_errors_do_not_block_position_settlement(tmp_path, monkeypatch):
    conn = _conn(tmp_path)
    ticker = "KXFOO-SIDECAR"
    state.apply_fill_to_position(conn, "paper", ticker, 10.0, 0.4, "s")
    monkeypatch.setattr(
        settle, "settle_shadow_trades",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("shadow storage unavailable")),
    )
    monkeypatch.setattr(
        settle, "validate_resolved_market",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("validation unavailable")),
    )

    records = asyncio.run(settle.settle_open_positions(
        FakeClient({ticker: {"status": "settled", "result": "yes"}}), conn, "paper",
    ))

    assert len(records) == 1
    assert ticker not in state.get_positions(conn, "paper")
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_cash_ledger WHERE kind='settlement'").fetchone()["n"] == 1
    conn.close()


def test_multiple_settlements_recover_exact_cash_and_remain_idempotent(tmp_path):
    from kalshi_bot.execution.engine import _refresh_accounting_gate
    from kalshi_bot.execution.paper import PaperExecutor

    conn = _conn(tmp_path)
    executor = PaperExecutor(FakeClient({}), conn, starting_cash=1000.0)
    executor._fill("KX-WIN", "yes", 10, 0.40, "strategy", taker=True)
    executor._fill("KX-LOSS", "yes", 10, 0.40, "strategy", taker=True)
    client = FakeClient({
        "KX-WIN": {"status": "settled", "result": "yes"},
        "KX-LOSS": {"status": "settled", "result": "no"},
    })

    first = asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    assert len(first) == 2
    # Mirror engine recovery semantics: durable cash is rebuilt from the
    # committed ledger, not by replaying an in-memory payout list.
    executor.cash = state.recover_paper_cash(conn, 1000.0)
    cash_after_first = executor.cash
    assert cash_after_first == pytest.approx(
        1000.0 + sum(float(row["amount"]) for row in conn.execute("SELECT amount FROM bot_cash_ledger"))
    )
    assert state.get_positions(conn, "paper") == {}
    assert _refresh_accounting_gate(conn, executor.cash)["cash_flow_reconciliation"]["ok"] is True

    second = asyncio.run(settle.settle_open_positions(client, conn, "paper"))
    assert second == []
    assert state.recover_paper_cash(conn, 1000.0) == pytest.approx(cash_after_first)
    assert conn.execute("SELECT COUNT(*) FROM bot_settlements").fetchone()[0] == 2
    conn.close()


def test_later_settlement_failure_does_not_drop_prior_cash_payouts(tmp_path):
    conn = _conn(tmp_path)
    for ticker in ("KX-A-OK", "KX-B-FAIL"):
        state.apply_fill_to_position(conn, "paper", ticker, 10.0, 0.4, "s")
    conn.execute(
        "CREATE TRIGGER reject_second_settlement BEFORE INSERT ON bot_settlements "
        "WHEN NEW.ticker='KX-B-FAIL' BEGIN SELECT RAISE(ABORT,'second settlement failure'); END"
    )
    client = FakeClient({
        "KX-A-OK": {"status": "settled", "result": "yes"},
        "KX-B-FAIL": {"status": "settled", "result": "yes"},
    })

    records = asyncio.run(settle.settle_open_positions(client, conn, "paper"))

    assert [(r.ticker, r.payout) for r in records] == [("KX-A-OK", 10.0)]
    assert "KX-A-OK" not in state.get_positions(conn, "paper")
    assert "KX-B-FAIL" in state.get_positions(conn, "paper")
    assert conn.execute("SELECT SUM(amount) AS n FROM bot_cash_ledger WHERE kind='settlement'").fetchone()["n"] == 10.0
    assert conn.execute("SELECT COUNT(*) AS n FROM bot_settlements").fetchone()["n"] == 1
    conn.close()


def test_expired_settlement_timeout_isolated_and_retry_progress_persists(tmp_path):
    import time

    conn = _conn(tmp_path)
    slow, fast = "KXZECASH15M-OLD-SLOW", "KXBTC15M-OLD-FAST"
    for ticker in (slow, fast):
        state.apply_fill_to_position(conn, "paper", ticker, 10.0, 0.40, "test")
        upsert_market(conn, {
            "ticker": ticker, "status": "open", "result": "",
            "title": ticker, "close_time": "2026-12-01T00:00:00Z",
        }, ticker.split("-")[0])

    class OneSlowMarket:
        async def get_market(self, ticker):
            if ticker == slow:
                await asyncio.sleep(0.2)
                return {"ticker": ticker, "status": "settled", "result": "yes"}
            return {"ticker": ticker, "status": "finalized", "result": "yes"}

    records = asyncio.run(settle.settle_open_positions(
        OneSlowMarket(), conn, "paper", per_market_timeout=0.02,
        max_concurrent=2, max_positions=5,
    ))
    assert [row.ticker for row in records] == [fast]
    assert slow in state.get_positions(conn, "paper")
    progress = json.loads(state.get_status(conn, "paper_settlement_progress", "{}"))
    assert progress[slow]["status"] == "retry_wait"
    assert progress[slow]["attempts"] == 1
    metrics = json.loads(state.get_status(conn, "settlement_worker_metrics", "{}"))
    assert metrics["timeouts"] == 1
    assert metrics["settled"] == 1

    conn.close()
    conn = state.connect(tmp_path / "t.db")
    # Persisted backoff prevents a tight retry loop after a process restart.
    skipped = asyncio.run(settle.settle_open_positions(OneSlowMarket(), conn, "paper",
                                                        per_market_timeout=0.02))
    assert skipped == []
    assert slow in state.get_positions(conn, "paper")
    assert conn.execute("SELECT COUNT(*) FROM bot_settlements").fetchone()[0] == 1

    progress = json.loads(state.get_status(conn, "paper_settlement_progress", "{}"))
    progress[slow]["next_retry_at"] = time.time() - 1
    state.set_status(conn, "paper_settlement_progress", json.dumps(progress))

    class Recovered:
        async def get_market(self, ticker):
            return {"ticker": ticker, "status": "settled", "result": "no"}

    final = asyncio.run(settle.settle_open_positions(Recovered(), conn, "paper"))
    assert [row.ticker for row in final] == [slow]
    assert state.get_positions(conn, "paper") == {}
    assert conn.execute("SELECT COUNT(*) FROM bot_settlements").fetchone()[0] == 2
    assert state.paper_accounting_diagnostics(
        conn, state.recover_paper_cash(conn, 1000), {},
    )["cash_flow_reconciliation"]["ok"] is True
    conn.close()


def test_settlement_refuses_nonterminal_or_mismatched_market_response(tmp_path):
    conn = _conn(tmp_path)
    ticker = "KX-UNCONFIRMED"
    state.apply_fill_to_position(conn, "paper", ticker, 10, 0.4, "s")

    class Unconfirmed:
        async def get_market(self, requested):
            return {"ticker": requested, "status": "active", "result": "yes"}

    assert asyncio.run(settle.settle_open_positions(Unconfirmed(), conn, "paper")) == []
    assert ticker in state.get_positions(conn, "paper")
    assert conn.execute("SELECT COUNT(*) FROM bot_cash_ledger WHERE kind='settlement'").fetchone()[0] == 0
    conn.close()
