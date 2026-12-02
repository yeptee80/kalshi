from __future__ import annotations

import pytest

from kalshi_bot.strategies.sports_combo import compare_combo_sizes, evaluate_combo


def legs(n=2):
    return [
        {"ticker": f"MKT-{i}", "probability": 0.5,
         "decimal_odds": 2.0, "bookmaker": "book-a"}
        for i in range(n)
    ]


def test_independence_baseline_and_explicitly_unavailable_kalshi_quote():
    result = evaluate_combo(legs(), stake=10)
    assert result["independence_baseline_probability"] == pytest.approx(0.25)
    assert result["potential_payout"] is None
    assert result["fees"] is None
    assert result["expected_value"] is None
    assert result["sportsbook_reference_payout"] is None
    assert "same-book parlay quote" in result["sportsbook_reference_label"]


def test_kalshi_quote_input_drives_payout_fee_and_ev():
    result = evaluate_combo(legs(), stake=10, entry_price=0.20)
    assert result["contracts"] == pytest.approx(50)
    assert result["potential_payout"] == pytest.approx(50)
    assert result["fees"] == pytest.approx(0.56)
    assert result["expected_value"] == pytest.approx(1.94)
    assert result["ev_is_independence_baseline"] is True


def test_combo_enforces_risk_limits():
    with pytest.raises(ValueError, match="limit"):
        evaluate_combo(legs(), stake=25, equity=1000)


def test_combo_leg_cap_requires_evidence_for_more_than_25():
    with pytest.raises(ValueError, match="Kalshi supports"):
        evaluate_combo(legs(26), stake=10)
    assert evaluate_combo(legs(26), stake=10, kalshi_combo_supported=True)["legs"] == 26


def test_invalid_or_missing_probability_is_not_filled_in():
    picks = legs()
    picks[0]["probability"] = None
    with pytest.raises((TypeError, ValueError)):
        evaluate_combo(picks, stake=10)


def test_combo_comparison_labels_monte_carlo_as_independence_model():
    result = compare_combo_sizes(legs(4), sizes=[2, 4], stake=10)
    assert [row["legs"] for row in result] == [2, 4]
    assert result[0]["independence_baseline_probability"] == pytest.approx(0.25)
    assert result[1]["independence_baseline_probability"] == pytest.approx(0.0625)
    assert result[0]["simulation_samples"] == 25_000
    assert "independent" in result[0]["simulation_model"]


