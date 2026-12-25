from __future__ import annotations

import json
import asyncio
import math

from kalshi_bot.execution import state
from kalshi_bot.execution.intelligence import (
    FEATURE_NAMES, extract_market_features, market_supports_learning_observation,
    market_feature_report, model_is_live_eligible, predict_yes, record_feature_sample,
    resolve_feature_sample, train_candidate,
    training_samples_from_database,
)
from kalshi_bot.execution.util import parse_orderbook


def test_book_features_detect_quality_pressure_and_trend():
    book = parse_orderbook({"orderbook_fp": {
        "yes_dollars": [["0.48", "8"], ["0.47", "5"]],
        "no_dollars": [["0.50", "2"], ["0.49", "1"]],
    }})
    candles = [{"end_ts": 900 + i * 60, "close": 0.40 + i * 0.01} for i in range(5)]
    features = extract_market_features(
        book, candles, observed_at=1200, spot=65000, remaining_minutes=60,
    )
    assert features["time_to_close_log_minutes"] == math.log1p(60)
    assert features["quality"] == "reliable"
    assert features["entry_allowed"] is True
    assert features["depth_imbalance"] > 0
    assert features["momentum_3"] > 0
    assert features["realized_volatility"] is not None
    assert features["spot_price"] == 65000


def test_single_sided_book_allows_only_its_executable_entry_side():
    yes_only = parse_orderbook({"orderbook_fp": {
        "yes_dollars": [], "no_dollars": [["0.40", "10"]],
    }})
    yes_features = extract_market_features(yes_only, [], observed_at=1200)
    assert yes_features["entry_allowed"] is True
    assert yes_features["observation_allowed"] is False
    assert yes_features["entry_quote_sides"] == ("yes",)
    assert yes_features["quality"] == "reliable"

    no_only = parse_orderbook({"orderbook_fp": {
        "yes_dollars": [["0.40", "10"]], "no_dollars": [],
    }})
    no_features = extract_market_features(no_only, [], observed_at=1200)
    assert no_features["entry_allowed"] is True
    assert no_features["observation_allowed"] is False
    assert no_features["entry_quote_sides"] == ("no",)

    empty = parse_orderbook({"orderbook_fp": {"yes_dollars": [], "no_dollars": []}})
    assert extract_market_features(empty, [], observed_at=1200)["entry_allowed"] is False


def test_crossed_two_sided_book_still_blocks_entries():
    crossed = parse_orderbook({"orderbook_fp": {
        "yes_dollars": [["0.65", "10"]], "no_dollars": [["0.50", "10"]],
    }})
    result = extract_market_features(crossed, [], observed_at=1200)
    assert result["entry_allowed"] is False
    assert "crossed_book" in result["rejection_reasons"]


def test_candlestick_learning_uses_explicit_directions_and_excludes_neutral_hits(tmp_path):
    conn = state.connect(tmp_path / "pattern-report.db")
    def resolved(ticker, pattern, result):
        record_feature_sample(conn, ticker, {
            "observation_allowed": True, "observed_at": 1_800_000_000,
            "candlestick_context": {"market": {"by_timeframe": {
                "1": {"patterns": [pattern]},
            }}},
        }, "2026-12-01T00:00:00+00:00")
        assert resolve_feature_sample(conn, ticker, result)

    resolved("DOWN-CONT", "downtrend_continuation", "no")
    resolved("FALSE-UP", "false_breakout_up", "no")
    resolved("DOJI", "doji", "yes")
    report = market_feature_report(conn)["candlestick_learning"]
    assert report["1m:downtrend_continuation"]["directional_hit_rate"] == 1.0
    assert report["1m:false_breakout_up"]["directional_hit_rate"] == 1.0
    doji = report["1m:doji"]
    assert doji["samples"] == 1
    assert doji["directional_samples"] == 0
    assert doji["directional_hit_rate"] is None
    conn.close()


def test_feature_samples_persist_and_get_labeled_once(tmp_path):
    conn = state.connect(tmp_path / "features.db")
    features = {"entry_allowed": True, "observed_at": 1234.0, "mid": 0.7,
                "spread": 0.01, "depth_imbalance": 0.3, "microprice_delta": 0.01,
                "momentum_3": 0.02, "momentum_10": 0.04,
                "realized_volatility": 0.01, "reversal": 0.0}
    record_feature_sample(conn, "KXBTC15M-SAMPLE", features, "2026-12-01T00:00:00+00:00")
    # Equal-quality duplicate scans do not replace the original point-in-time sample.
    features["mid"] = 0.2
    record_feature_sample(conn, "KXBTC15M-SAMPLE", features, "2026-12-01T00:01:00+00:00")
    row = conn.execute("SELECT features_json FROM bot_market_feature_samples").fetchone()
    assert json.loads(row[0])["mid"] == 0.7
    # A later observation can improve candle coverage while the label is
    # unresolved; this remains one unique ticker sample.
    features["candlestick_context"] = {
        "market": {"timeframes_minutes": [1, 5], "by_timeframe": {}},
        "underlying": {"timeframes_minutes": [1, 5, 15], "by_timeframe": {}},
    }
    record_feature_sample(conn, "KXBTC15M-SAMPLE", features, "2026-12-01T00:02:00+00:00")
    row = conn.execute("SELECT observed_at,features_json FROM bot_market_feature_samples").fetchone()
    assert row["observed_at"] == "2026-12-01T00:02:00+00:00"
    assert json.loads(row["features_json"])["mid"] == 0.2
    assert resolve_feature_sample(conn, "KXBTC15M-SAMPLE", "yes") is True
    assert resolve_feature_sample(conn, "KXBTC15M-SAMPLE", "no") is False
    # Resolved historical samples are immutable even if a later scan has more bars.
    features["mid"] = 0.9
    record_feature_sample(conn, "KXBTC15M-SAMPLE", features, "2026-12-01T00:03:00+00:00")
    assert conn.execute("SELECT result FROM bot_market_feature_samples").fetchone()[0] == "yes"
    assert json.loads(conn.execute("SELECT features_json FROM bot_market_feature_samples").fetchone()[0])["mid"] == 0.2
    conn.close()


def test_kalshi_active_market_status_is_learnable(tmp_path):
    conn = state.connect(tmp_path / "active-feature.db")
    market = {"ticker": "KXACTIVE-SAMPLE", "status": "active"}
    assert market_supports_learning_observation(market)
    assert market_supports_learning_observation({"status": "OPEN"})
    assert not market_supports_learning_observation({"status": "unopened"})
    features = {"observation_allowed": True, "observed_at": 1234.0, "mid": 0.54,
                "candlestick_context": {"market": {"timeframes_minutes": [1],
                                                     "by_timeframe": {"1": {"patterns": ["doji"]}}}}}
    if market_supports_learning_observation(market):
        record_feature_sample(conn, market["ticker"], features, "2026-12-06T00:00:00+00:00")
    row = conn.execute("SELECT ticker,features_json,result FROM bot_market_feature_samples").fetchone()
    assert row is not None and row["ticker"] == market["ticker"] and row["result"] is None
    assert json.loads(row["features_json"])["__context"]["market"]["by_timeframe"]["1"]["patterns"] == ["doji"]
    conn.close()


def test_fresh_wide_spread_quote_is_learned_without_becoming_tradable(tmp_path):
    conn = state.connect(tmp_path / "wide-observation.db")
    book = parse_orderbook({"orderbook_fp": {
        "yes_dollars": [["0.35", "20"]],
        "no_dollars": [["0.35", "20"]],
    }})
    features = extract_market_features(book, [], observed_at=1200)
    assert features["observation_allowed"] is True
    assert features["entry_allowed"] is False
    record_feature_sample(conn, "KXWIDE-1", features, "2026-12-01T00:00:00+00:00")
    row = conn.execute("SELECT features_json,result FROM bot_market_feature_samples").fetchone()
    assert row is not None and row["result"] is None
    assert round(json.loads(row["features_json"])["spread"], 2) == 0.30
    assert resolve_feature_sample(conn, "KXWIDE-1", "yes") is True
    conn.close()


def test_verified_legacy_settlements_seed_training_without_changing_ledger(tmp_path):
    conn = state.connect(tmp_path / "legacy-training.db")
    conn.execute(
        "INSERT INTO bot_settlements(ts,mode,strategy,ticker,contracts,result,payout,cost_basis,realized_pnl) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        ("2026-11-01T00:00:00+00:00", "paper", "legacy", "KXLEGACY-YES", 10, "yes", 10, 4, 6),
    )
    conn.execute(
        "INSERT INTO bot_settlements(ts,mode,strategy,ticker,contracts,result,payout,cost_basis,realized_pnl) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        ("2026-11-02T00:00:00+00:00", "paper", "legacy", "KXLEGACY-NO", -10, "no", 10, 3, 7),
    )
    conn.commit()
    before = conn.execute("SELECT COUNT(*) FROM bot_settlements").fetchone()[0]
    samples = training_samples_from_database(conn)
    assert len(samples) == 2
    by_ticker = {ticker: json.loads(raw) for ticker, _, raw in samples}
    assert by_ticker["KXLEGACY-YES"]["mid"] == 0.4
    assert by_ticker["KXLEGACY-YES"]["__result"] == "yes"
    assert by_ticker["KXLEGACY-NO"]["mid"] == 0.7
    assert by_ticker["KXLEGACY-NO"]["__result"] == "no"
    assert conn.execute("SELECT COUNT(*) FROM bot_settlements").fetchone()[0] == before
    conn.close()


def test_historical_signal_learning_requires_official_result_and_preclose_signal(tmp_path):
    from kalshi_bot.data.collector import upsert_market

    conn = state.connect(tmp_path / "signal-learning.db")
    markets = [
        ("KXHIST-VALID", "settled", "yes", "2026-12-02T12:00:00+00:00"),
        ("KXHIST-POSTCLOSE", "settled", "no", "2026-12-02T12:00:00+00:00"),
        ("KXHIST-NORESULT", "open", None, "2026-12-12T12:00:00+00:00"),
    ]
    for ticker, status, result, close_time in markets:
        upsert_market(conn, {"ticker": ticker, "status": status, "result": result,
                             "close_time": close_time}, "KXHIST")
    state.record_signal(conn, "test", "KXHIST-VALID", "yes", 1, 0.73, 0.7, "test", False,
                        "2026-12-02T11:00:00+00:00")
    state.record_signal(conn, "test", "KXHIST-POSTCLOSE", "yes", 1, 0.91, 0.9, "test", False,
                        "2026-12-02T13:00:00+00:00")
    state.record_signal(conn, "test", "KXHIST-NORESULT", "yes", 1, 0.66, 0.6, "test", False,
                        "2026-12-01T11:00:00+00:00")
    samples = training_samples_from_database(conn)
    assert len(samples) == 1
    assert samples[0][0] == "KXHIST-VALID"
    features = json.loads(samples[0][2])
    assert features["strategy_probability"] == 0.73
    assert features["__result"] == "yes"
    assert len(training_samples_from_database(conn)) == 1
    conn.close()


def test_verified_shadow_outcomes_seed_unique_preclose_training_samples(tmp_path):
    import datetime as dt
    from kalshi_bot.data.collector import upsert_market
    from kalshi_bot.execution.shadow import record_shadow_signal, settle_shadow_trades
    from kalshi_bot.strategies.base import Signal

    conn = state.connect(tmp_path / "shadow-training.db")
    upsert_market(conn, {"ticker": "KXSHADOW-YES", "status": "settled", "result": "yes",
                         "close_time": "2026-12-02T12:00:00+00:00"}, "KXSHADOW")
    before_close = dt.datetime.fromisoformat("2026-12-02T11:00:00+00:00")
    after_close = dt.datetime.fromisoformat("2026-12-02T12:30:00+00:00")
    first = Signal("KXSHADOW-YES", "yes", 1, 0.73, strategy="shadow-a")
    duplicate = Signal("KXSHADOW-YES", "yes", 1, 0.91, strategy="shadow-b")
    assert record_shadow_signal(conn, first, 0.70, observed_at=before_close)
    assert record_shadow_signal(conn, duplicate, 0.90, observed_at=after_close)
    assert settle_shadow_trades(conn, "KXSHADOW-YES", "yes") == 2
    conn.execute("UPDATE bot_shadow_trades SET settled_at=? WHERE ticker=?",
                 ("2026-12-02T13:00:00+00:00", "KXSHADOW-YES"))
    conn.commit()

    samples = training_samples_from_database(conn)
    assert len(samples) == 1
    ticker, _, raw = samples[0]
    features = json.loads(raw)
    assert ticker == "KXSHADOW-YES"
    assert features["mid"] == 0.70
    assert features["strategy_probability"] == 0.73
    assert features["__result"] == "yes"
    assert len(training_samples_from_database(conn)) == 1
    conn.close()


def test_shadow_training_rejects_result_mismatch_and_missing_entry_price(tmp_path):
    import datetime as dt
    from kalshi_bot.data.collector import upsert_market
    from kalshi_bot.execution.shadow import record_shadow_signal, settle_shadow_trades
    from kalshi_bot.strategies.base import Signal

    conn = state.connect(tmp_path / "shadow-training-filter.db")
    for ticker, result in (("KXSHADOW-MISMATCH", "yes"), ("KXSHADOW-NOPRICE", "yes")):
        upsert_market(conn, {"ticker": ticker, "status": "settled", "result": "no",
                             "close_time": "2026-12-02T12:00:00+00:00"}, "KXSHADOW")
        signal = Signal(ticker, "yes", 1, 0.73, strategy="shadow-filter")
        record_shadow_signal(conn, signal, 0.70 if ticker.endswith("MISMATCH") else None,
                             observed_at=dt.datetime.fromisoformat("2026-12-02T11:00:00+00:00"))
        settle_shadow_trades(conn, ticker, result)
        conn.execute("UPDATE bot_shadow_trades SET settled_at=? WHERE ticker=?",
                     ("2026-12-02T13:00:00+00:00", ticker))
    conn.commit()
    assert training_samples_from_database(conn) == []
    conn.close()


def test_older_validated_models_remain_predictable_after_feature_addition():
    old_names = FEATURE_NAMES[:-1]
    model = {"validated": True, "feature_names": list(old_names),
             "means": [0.0] * len(old_names), "scales": [1.0] * len(old_names),
             "weights": [0.0] * len(old_names), "bias": 1.0}
    assert predict_yes(model, {"mid": 0.5, "strategy_probability": 0.99}) > 0.5


def test_model_activates_only_after_chronological_validation_and_predicts():
    samples = []
    for i in range(120):
        mid = 0.15 + (i % 40) / 50
        features = {
            "mid": mid, "spread": 0.02, "depth_imbalance": (mid - 0.5),
            "microprice_delta": 0.0, "momentum_3": mid - 0.5,
            "momentum_10": mid - 0.5, "realized_volatility": 0.01,
            "reversal": 0.0, "time_to_close_log_minutes": math.log1p(15),
            "candle_bullish_score": 1.0 if mid >= 0.5 else 0.0,
            "candle_bearish_score": 0.0 if mid >= 0.5 else 1.0,
            "candle_ma_trend_strength": mid - 0.5,
            "candle_volume_ratio": 1.0 + abs(mid - 0.5),
            "__result": "yes" if mid >= 0.5 else "no",
        }
        samples.append((f"KX-{i}", f"2026-12-{1 + i // 24:02d}T{i % 24:02d}:00:00+00:00", json.dumps(features)))
    result = train_candidate(samples)
    assert result["status"] == "activated"
    model = result["candidate"]
    assert model["validation_count"] >= 20
    assert model["validation_brier"] < model["baseline_brier"]
    assert {
        "candle_bullish_score", "candle_bearish_score", "candle_ma_trend_strength",
        "candle_volume_ratio", "time_to_close_log_minutes",
    }.issubset(set(model["feature_names"]))
    assert predict_yes(model, {key: value for key, value in json.loads(samples[-1][2]).items() if key != "__result"}) > 0.5
    replay = train_candidate(samples, model)
    assert replay["status"] == "insufficient_fresh_validation"
    assert replay["active_model_preserved"] is True
    stale_model = {
        "validated": True,
        "means": [0.0] * len(FEATURE_NAMES),
        "scales": [1.0] * len(FEATURE_NAMES),
        "weights": [0.0] * len(FEATURE_NAMES),
        "bias": 0.0,
    }
    stale_validation = train_candidate(samples, stale_model)
    assert stale_validation["active_model_live_eligible"] is False
    assert stale_validation["active_model_fresh_market_brier"] < (
        stale_validation["candidate"]["active_model_fresh_validation_brier"]
    )
    drift = []
    for i in range(30):
        mid = 0.2 + (i % 10) * 0.06
        features = {"mid": mid, "spread": 0.02, "depth_imbalance": mid - 0.5,
                    "microprice_delta": 0.0, "momentum_3": mid - 0.5,
                    "momentum_10": mid - 0.5, "realized_volatility": 0.01,
                    "reversal": 0.0, "volume_log": 1.0, "liquidity_log": 2.0,
                    "spot_threshold_distance_pct": 0.0,
                    "__result": "no" if mid >= 0.5 else "yes"}
        drift.append((f"KX-DRIFT-{i}", f"2027-01-{1 + i // 24:02d}T{i % 24:02d}:00:00+00:00", json.dumps(features)))
    rejected = train_candidate(samples + drift, model)
    assert rejected["status"] == "rejected"
    assert rejected["active_model_preserved"] is True


def test_unvalidated_candidate_preserves_existing_model():
    active = {"validated": True, "validation_brier": 0.1}
    result = train_candidate([], active)
    assert result["status"] == "insufficient_data"
    assert result["active_model_preserved"] is True


def test_validated_model_changes_paper_entry_probability(monkeypatch, tmp_path):
    from kalshi_bot.config import Settings
    from kalshi_bot.execution.engine import ExecutionEngine
    from kalshi_bot.execution.paper import PaperExecutor
    from kalshi_bot.strategies.base import Signal, Strategy

    class Client:
        base_url = "paper"
        request_stats = {"requests": 0, "rate_limited": 0, "retries": 0}

        async def get_orderbook(self, ticker, depth=20):
            return {"orderbook_fp": {
                "yes_dollars": [["0.49", "20"]],
                "no_dollars": [["0.49", "20"]],
            }}

    class ModelStrategy(Strategy):
        name = "model_entry_test"

        def generate_signals(self, market_state, ctx):
            return [Signal(market_state.ticker, "yes", 2, 0.80, reason="test edge", strategy=self.name)]

    async def run_cycle():
        conn = state.connect(tmp_path / "model-entry.db")
        client = Client()
        executor = PaperExecutor(client, conn, starting_cash=1000)
        model = {"validated": True, "means": [0.0] * len(FEATURE_NAMES),
                 "scales": [1.0] * len(FEATURE_NAMES), "weights": [0.0] * len(FEATURE_NAMES),
                 "bias": 2.0, "sample_count": 120, "validation_brier": 0.18}
        state.set_status(conn, "adaptive_market_model", json.dumps(model))
        engine = ExecutionEngine(Settings(_env_file=None, trading_mode="paper"), "paper",
                                 [ModelStrategy()], ["AUTO"], client, executor, conn=conn)
        engine.discovery.market_cache["KXMODEL-OPEN"] = {
            "ticker": "KXMODEL-OPEN", "series_ticker": "KXMODEL", "status": "open",
            "close_time": "2099-01-01T00:15:00Z", "_paper_market_type": "15_minute",
        }

        async def no_settle(*args):
            return []

        async def no_sources(*args):
            return {"updated": False, "sources": []}

        async def no_combos(*args):
            return {"resolved_legs": 0}

        monkeypatch.setattr("kalshi_bot.execution.engine.settle.settle_open_positions", no_settle)
        monkeypatch.setattr("kalshi_bot.execution.engine.refresh_public_market_sources", no_sources)
        monkeypatch.setattr("kalshi_bot.execution.engine.settle_simulated_combos", no_combos)
        monkeypatch.setattr(engine, "_refresh_listed_combo_markets", no_combos)
        await engine.cycle()
        row = conn.execute("SELECT fair_value,acted,reason FROM bot_signals ORDER BY id DESC LIMIT 1").fetchone()
        assert row is not None and row["acted"] == 1
        assert row["fair_value"] > 0.80
        assert "validated_model_yes=" in row["reason"]
        conn.close()

    asyncio.run(run_cycle())

def test_verified_shadow_learning_survives_market_cache_eviction_without_leakage(tmp_path):
    import datetime as dt
    from kalshi_bot.execution.shadow import record_shadow_signal, settle_shadow_trades
    from kalshi_bot.strategies.base import Signal

    conn = state.connect(tmp_path / "shadow-cache-eviction.db")
    # An unresolved point-in-time observation must not consume this ticker's
    # one training label before a verified settlement becomes available.
    record_feature_sample(
        conn, "KXCACHE-EVICTED",
        {"observation_allowed": True, "observed_at": 1796215200.0, "mid": 0.42},
        "2026-12-02T10:00:00+00:00",
    )
    close_time = "2026-12-02T12:00:00+00:00"
    before_close = dt.datetime.fromisoformat("2026-12-02T11:00:00+00:00")
    after_close = dt.datetime.fromisoformat("2026-12-02T12:30:00+00:00")

    # This ticker deliberately has no markets-cache row: the durable catalog
    # is capped, while the in-memory discovery feed continues to rotate.
    for strategy, observed_at, price in (
        ("valid-preclose", before_close, 0.70),
        ("rejected-postclose", after_close, 0.90),
    ):
        signal = Signal("KXCACHE-EVICTED", "yes", 1, 0.73, strategy=strategy)
        record_shadow_signal(conn, signal, price, observed_at=observed_at)
    assert conn.execute("SELECT COUNT(*) FROM markets WHERE ticker='KXCACHE-EVICTED'").fetchone()[0] == 0
    assert settle_shadow_trades(
        conn, "KXCACHE-EVICTED", "yes", market_close_time=close_time
    ) == 2

    missing_close = Signal("KXMISSING-CLOSE", "no", 1, 0.62, strategy="no-official-close")
    record_shadow_signal(conn, missing_close, 0.40, observed_at=before_close)
    assert settle_shadow_trades(conn, "KXMISSING-CLOSE", "no") == 1

    samples = training_samples_from_database(conn)
    assert [ticker for ticker, _, _ in samples] == ["KXCACHE-EVICTED"]
    features = json.loads(samples[0][2])
    assert features["mid"] == 0.70
    assert features["strategy_probability"] == 0.73
    assert features["__result"] == "yes"
    assert samples[0][1] == close_time
    conn.close()



def test_models_use_event_grouped_holdout_and_keep_river_in_shadow():
    samples = []
    for event_index in range(120):
        event_ticker = f"KXEVENT-{event_index:03d}"
        timestamp = f"2026-{1 + event_index // 28:02d}-{1 + (event_index % 28):02d}T12:00:00+00:00"
        for market_offset in range(2):
            probability = 0.20 + ((event_index + market_offset) % 7) * 0.10
            features = {
                "mid": 0.5, "strategy_probability": probability,
                "spread": 0.02, "depth_imbalance": probability - 0.5,
                "__event_ticker": event_ticker,
                "__result": "yes" if probability >= 0.5 else "no",
            }
            samples.append((f"{event_ticker}-{market_offset}", timestamp,
                            json.dumps(features)))
    result = train_candidate(samples)
    assert result["split"]["event_group_overlap"] == 0
    assert result["split"]["training_event_groups"] > 0
    assert result["split"]["validation_event_groups"] > 0
    assert result["river_shadow"]["adopted"] is False
    assert result["river_shadow"]["status"] in {"shadow_only", "shadow_pass"}
    assert result["river_shadow"]["validation_count"] == result["fresh_validation_count"]
    assert result["challengers"]



def test_verified_feature_sample_backfills_time_to_close_without_future_leakage(tmp_path):
    from kalshi_bot.data.collector import upsert_market

    conn = state.connect(tmp_path / "feature-time-to-close.db")
    ticker = "KXTIMEFEATURE"
    upsert_market(conn, {
        "ticker": ticker, "status": "settled", "result": "yes",
        "close_time": "2026-12-02T12:00:00+00:00",
    }, "KXTIME")
    record_feature_sample(
        conn, ticker,
        {"observation_allowed": True, "observed_at": 0.0, "mid": 0.62},
        "2026-12-02T11:00:00+00:00",
    )
    assert resolve_feature_sample(conn, ticker, "yes", "2026-12-02T12:00:00+00:00")
    samples = training_samples_from_database(conn)
    features = json.loads(next(raw for sample_ticker, _, raw in samples if sample_ticker == ticker))
    assert features["time_to_close_log_minutes"] == math.log1p(60)
    conn.close()

def test_drifted_model_is_preserved_but_not_used_for_live_predictions():
    model = {
        "validated": True, "live_eligible": False,
        "means": [0.0] * len(FEATURE_NAMES),
        "scales": [1.0] * len(FEATURE_NAMES),
        "weights": [0.0] * len(FEATURE_NAMES),
        "bias": 2.0,
    }
    assert predict_yes(model, {"mid": 0.75}) is None
    assert math.isclose(
        predict_yes(model, {"mid": 0.75}, allow_ineligible=True),
        1 / (1 + math.exp(-2)), rel_tol=1e-12,
    )

def test_persisted_legacy_drift_report_disables_stale_model_immediately():
    active = {"validated": True}
    report = {
        "status": "rejected",
        "candidate": {
            "active_model_fresh_validation_brier": 0.13627115100923445,
            "market_implied_brier": 0.0880089933799342,
        },
    }
    assert model_is_live_eligible(active, report) is False
    assert model_is_live_eligible(active, {"status": "insufficient_data"}) is True
