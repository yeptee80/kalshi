from kalshi_bot.execution import state
from kalshi_bot.execution.audit import trade_outcome_audit
import pytest


def test_trade_audit_reports_fees_losses_price_buckets_and_market_brier(tmp_path):
    conn = state.connect(tmp_path / "audit.db")
    state.record_trade_outcome(conn, "strategy-a", "A", "no", -0.20, fees=0.04,
                               details={"entry_contract_price": 0.90,
                                        "loss_analysis": "position_direction_lost_at_settlement",
                                        "settlement_result": "no",
                                        "predicted_yes_probability": 0.80,
                                        "entry_market_price": 0.85})
    state.record_trade_outcome(conn, "strategy-a", "B", "yes", 0.10, fees=0.02,
                               details={"entry_contract_price": 0.50,
                                        "settlement_result": "yes",
                                        "predicted_yes_probability": 0.70,
                                        "entry_market_price": 0.55})

    report = trade_outcome_audit(conn)

    assert report["trades"] == 2
    assert report["wins"] == 1 and report["losses"] == 1
    assert report["fees"] == 0.06
    assert report["net_after_fees"] == -0.10
    assert report["max_drawdown"] == 0.20
    assert report["loss_reasons"]["position_direction_lost_at_settlement"] == 1
    assert report["entry_price_buckets"]["85c_or_more"]["trades"] == 1
    assert report["settlement_forecast_brier"] == pytest.approx(0.365)
    assert report["market_implied_brier"] == pytest.approx(0.4625)
    conn.close()
