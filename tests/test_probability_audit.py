import datetime as dt
import sqlite3

from kalshi_bot.execution.probability_audit import analyze_original_probability_history


def database(path):
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE bot_competition_trades (
        id INTEGER PRIMARY KEY, engine TEXT, ticker TEXT, event_ticker TEXT,
        strategy TEXT, side TEXT, contracts REAL, entry_price REAL,
        entry_fee REAL, exit_fee REAL, realized_net REAL, fair_value_yes REAL,
        opened_at TEXT, closed_at TEXT, close_reason TEXT, entry_context_json TEXT,
        status TEXT, market_result TEXT)""")
    conn.execute("""CREATE TABLE bot_competition_decisions (
        engine TEXT, allowed INTEGER, reason TEXT)""")
    conn.execute("""CREATE TABLE bot_competition_experiments (
        id INTEGER PRIMARY KEY, engine TEXT, strategy TEXT, status TEXT,
        hold_net REAL, quick_exit_net REAL, trailing_exit_net REAL,
        resolved_at TEXT)""")
    return conn


def test_audit_is_read_only_bounded_and_uses_chronological_paired_holdout(tmp_path):
    conn = database(tmp_path / "audit.sqlite")
    base = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    for i in range(60):
        opened = base + dt.timedelta(days=i, minutes=1)
        closed = opened + dt.timedelta(minutes=1)
        side = "yes" if i % 2 == 0 else "no"
        result = side if i % 4 == 0 else ("no" if side == "yes" else "yes")
        fair = 0.72 if side == "yes" else 0.28
        conn.execute(
            "INSERT INTO bot_competition_trades VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (i + 1, "original_champion", f"T{i}", f"E{i}", "cross_market_candles",
             side, 2, .25, .01, .01, .20 if result == side else -.52, fair,
             opened.isoformat(), closed.isoformat(), "official_settlement",
             '{"momentum_3":0.01,"candlestick_pattern":"uptrend_continuation"}',
             "closed", result),
        )
    conn.execute("INSERT INTO bot_competition_decisions VALUES('original_champion',0,'fee gate')")
    before = conn.total_changes

    report = analyze_original_probability_history(conn, limit=100)

    assert conn.total_changes == before
    assert report["distinct_strategy_events"] == 60
    assert report["training_events"] == 42
    assert report["holdout_events"] == 18
    assert report["probability_comparison"]["paired_holdout_events"] == 18
    assert report["promotion"] == "not_promoted"
    assert report["candle_context"]["pattern:uptrend_continuation"] == 18
    assert report["rejection_reasons"] == [{"reason": "fee gate", "count": 1}]
    conn.close()


def test_insufficient_history_never_promotes(tmp_path):
    conn = database(tmp_path / "small.sqlite")
    report = analyze_original_probability_history(conn)
    assert report["status"] == "insufficient_chronological_samples"
    assert report["promotion"] == "not_promoted"
    assert conn.total_changes == 0
    conn.close()

def test_expanded_audit_uses_settled_experiments_from_all_engines_without_leakage(tmp_path):
    conn = database(tmp_path / "expanded.sqlite")
    conn.execute("DROP TABLE bot_competition_experiments")
    conn.execute("""CREATE TABLE bot_competition_experiments (
        id INTEGER PRIMARY KEY, engine TEXT, ticker TEXT, event_ticker TEXT,
        strategy TEXT, side TEXT, raw_fair_value_yes REAL, learned_fair_value_yes REAL,
        entry_fill_price REAL, entry_fee REAL, entry_slippage REAL, market_result TEXT,
        hold_net REAL, quick_exit_net REAL, trailing_exit_net REAL, loss_exit_net REAL,
        created_at TEXT, resolved_at TEXT, entry_context_json TEXT,
        status TEXT, filtered_reason TEXT)""")
    base = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    row_id = 1
    for i in range(100):
        opened = base + dt.timedelta(days=i)
        side = "yes" if i % 2 == 0 else "no"
        result = side if i % 4 != 0 else ("no" if side == "yes" else "yes")
        raw_yes = 0.65
        learned_yes = 0.60
        price = 0.25
        hold = (1.0 - price - 0.01 - 0.01) if result == side else (-price - 0.01 - 0.01)
        context = '{"candle_bullish_score":0.8,"momentum_3":0.02}'
        # Same event is observed by Original and a retired engine. It must
        # remain in one chronological fold and count once in model training.
        for engine in ("original_champion", "adaptive_intelligence"):
            conn.execute(
                "INSERT INTO bot_competition_experiments VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (row_id, engine, f"T{i}", f"E{i}", "cross_market_candles", side,
                 raw_yes, learned_yes, price, 0.01, 0.01, result, hold,
                 hold - 0.20, hold - 0.10, hold - 0.15,
                 opened.isoformat(), (opened + dt.timedelta(hours=1)).isoformat(),
                 context, "settled", "eligible"),
            )
            row_id += 1
    future_resolution = (base + dt.timedelta(days=99)).isoformat()
    conn.execute("UPDATE bot_competition_experiments SET resolved_at=? WHERE ticker='T0'",
                 (future_resolution,))
    before = conn.total_changes

    report = analyze_original_probability_history(conn, limit=2500)

    paired = report["cross_engine_probability_validation"]
    assert conn.total_changes == before
    assert paired["eligible_shadow_rows"] == 200
    assert paired["distinct_events"] == 100
    assert paired["training_events"] == 70
    assert paired["holdout_events"] == 30
    assert paired["holdout_event_min"] > paired["training_event_max"]
    assert paired["training_events_with_resolved_labels"] == 69
    assert paired["paired_holdout_events"] == 30
    assert paired["paired_holdout_rows"] == 60
    assert paired["paired_unique_opportunities"] == 30
    assert paired["current_learned_strategy_brier"] is not None
    assert paired["price_band_candidate_brier"] is not None
    assert report["exit_policy_comparison"]["distinct_events"] == 100
    assert report["exit_policy_comparison"]["holdout_events"] == 30
    assert report["exit_policy_comparison"]["eligible_settled_shadow_rows"] == 100
    assert all(row["wins"] <= row["opportunities"] for row in report["entry_bands"])
    assert paired["promotion"] in ("not_promoted", "eligible_for_separate_review")
    conn.close()



def test_equal_timestamp_events_never_straddle_chronological_folds():
    from kalshi_bot.execution.probability_audit import _chronological_split

    values = [(i, 1.0 if i < 6 else (2.0 if i < 9 else 3.0)) for i in range(10)]
    split = _chronological_split(values, lambda item: item[1])

    assert split == 6
    assert values[split - 1][1] < values[split][1]
    # If the nominal cut lands inside a timestamp group, move it to that
    # group's beginning rather than allowing time ties across folds.
    tied = [(i, 1.0 if i < 4 else (2.0 if i < 8 else 3.0)) for i in range(10)]
    tied_split = _chronological_split(tied, lambda item: item[1])
    assert tied_split == 4
    assert tied[tied_split - 1][1] < tied[tied_split][1]
