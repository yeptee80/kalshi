from kalshi_bot.execution import state


def _conn(tmp_path):
    return state.connect(tmp_path / "t.db")


def test_record_settlement_roundtrip(tmp_path):
    conn = _conn(tmp_path)
    rid = state.record_settlement(
        conn, "paper", "tail_seller", "KXHIGHCHI-26JUL07-T81",
        contracts=-25.0, result="no", payout=25.0,
        cost_basis=24.25, realized_pnl=0.75,
    )
    assert rid > 0
    row = conn.execute(
        "SELECT * FROM bot_settlements WHERE id=?", (rid,)
    ).fetchone()
    assert row["mode"] == "paper"
    assert row["strategy"] == "tail_seller"
    assert row["result"] == "no"
    assert row["payout"] == 25.0
    assert row["cost_basis"] == 24.25
    assert round(row["realized_pnl"], 4) == 0.75


def test_learning_outcomes_survive_database_restart(tmp_path):
    path = tmp_path / "learning.db"
    conn = state.connect(path)
    for i, pnl in enumerate((1.0, -1.0, -1.0, -1.0, -1.0)):
        state.record_trade_outcome(conn, "sports_devig", f"T-{i}", "win" if pnl > 0 else "loss", pnl)
    before = state.strategy_learning(conn, "sports_devig")
    conn.close()

    reopened = state.connect(path)
    after = state.strategy_learning(reopened, "sports_devig")
    assert after == before
    assert after["samples"] == 5
    assert after["risk_multiplier"] == 0.5
    reopened.close()
