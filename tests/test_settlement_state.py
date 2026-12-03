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
    for i in range(34):
        state.record_trade_outcome(conn, "sports_devig", f"T-{i}", "loss", -1.0)
    before = state.strategy_learning(conn, "sports_devig")
    conn.close()

    reopened = state.connect(path)
    after = state.strategy_learning(reopened, "sports_devig")
    assert after == before
    assert after["samples"] == 34
    assert after["risk_multiplier"] == 0.5
    reopened.close()


def test_position_open_time_survives_adds_and_partial_closes(tmp_path):
    conn = _conn(tmp_path)
    conn.execute(
        "INSERT INTO bot_positions(ticker,mode,contracts,avg_price,strategy,updated_at) VALUES(?,?,?,?,?,?)",
        ("T-OPEN", "paper", 7, 0.42, "test", "2026-12-02T12:03:00Z"),
    )
    conn.executemany(
        "INSERT INTO bot_fills(ts,mode,strategy,ticker,side,contracts,price,fee,order_id) VALUES(?,?,?,?,?,?,?,?,?)",
        [
            ("2026-12-02T12:00:00Z", "paper", "test", "T-OPEN", "yes", 10, .40, .01, "a"),
            ("2026-12-02T12:01:00Z", "paper", "test", "T-OPEN", "yes", 2, .50, .01, "b"),
            ("2026-12-02T12:03:00Z", "paper", "test", "T-OPEN", "no", 5, .45, .01, "c"),
        ],
    )
    conn.commit()
    assert state.position_opened_at(conn, "T-OPEN") == "2026-12-02T12:00:00Z"
    conn.close()
