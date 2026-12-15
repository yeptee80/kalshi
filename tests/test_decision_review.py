from kalshi_bot.execution.decision_review import review_candidate
from kalshi_bot.execution.util import Book
import pytest


def test_quantitative_review_uses_executable_vwap_fee_and_uncertainty():
    book = Book(bids=[(0.48, 4), (0.47, 6)], asks=[(0.52, 5), (0.54, 5)])
    review = review_candidate(
        side="yes", strategy_yes_probability=0.61, model_yes_probability=0.59,
        book=book, requested_contracts=10,
    )

    assert review["executable_entry_price"] == 0.53
    assert review["filled_visible_contracts"] == 10
    assert review["market_implied_yes_mid"] == 0.50
    assert review["fee_per_contract"] > 0
    assert review["expected_net_per_contract"] > review["conservative_net_per_contract"]
    assert review["uncertainty_margin"] == pytest.approx(0.02)
    assert review["allowed"] is True
    assert "uncertainty margin leaves too little expected net edge" not in review["failure_modes"]


def test_quantitative_review_refuses_thin_book_and_reports_why():
    book = Book(bids=[(0.49, 1)], asks=[(0.50, 1)])
    review = review_candidate(
        side="no", strategy_yes_probability=0.20, model_yes_probability=0.22,
        book=book, requested_contracts=10,
    )
    assert review["allowed"] is False
    assert review["filled_visible_contracts"] == 1
    assert "visible depth cannot fill requested size" in review["failure_modes"]


def test_experimental_expensive_contract_requires_independent_validated_probability():
    book = Book(bids=[(0.92, 10)], asks=[(0.93, 10)])
    blocked = review_candidate(
        side="yes", strategy_yes_probability=0.99, model_yes_probability=None,
        book=book, requested_contracts=1,
        require_validated_model_for_expensive_contract=True,
    )
    benchmark = review_candidate(
        side="yes", strategy_yes_probability=0.99, model_yes_probability=None,
        book=book, requested_contracts=1,
    )
    validated = review_candidate(
        side="yes", strategy_yes_probability=0.99, model_yes_probability=0.99,
        book=book, requested_contracts=1,
        require_validated_model_for_expensive_contract=True,
    )

    assert blocked["allowed"] is False
    assert blocked["expensive_contract_requires_validated_model"] is True
    assert "expensive contract requires an independent validated probability" in blocked["failure_modes"]
    assert benchmark["expensive_contract_requires_validated_model"] is False
    assert validated["expensive_contract_requires_validated_model"] is False


def test_original_extreme_probability_requires_independent_validation():
    book = Book(bids=[(0.92, 50)], asks=[(0.93, 50)])
    review = review_candidate(
        side="yes", strategy_yes_probability=0.988, model_yes_probability=None,
        book=book, requested_contracts=25,
        require_validated_model_for_expensive_contract=True,
        require_validated_model_for_high_confidence=True,
    )
    assert review["allowed"] is False
    assert review["expensive_contract_requires_validated_model"] is True
    assert review["extreme_probability_requires_validated_model"] is True


def test_extreme_probability_cannot_size_experimental_trade_without_model_validation():
    book = Book(bids=[(0.39, 100)], asks=[(0.40, 100)])
    review = review_candidate(
        side="yes", strategy_yes_probability=0.988, model_yes_probability=None,
        book=book, requested_contracts=1,
        require_validated_model_for_high_confidence=True,
    )
    assert review["allowed"] is False
    assert review["extreme_probability_requires_validated_model"] is True
    assert "extreme strategy probability requires an independent validated probability" in review["failure_modes"]


def test_review_expected_profit_counts_entry_fee_and_slippage_once():
    from kalshi_bot.backtest.fees import taker_fee

    book = Book(bids=[(0.59, 20)], asks=[(0.60, 20)])
    review = review_candidate(
        side="yes", strategy_yes_probability=0.90, model_yes_probability=0.90,
        book=book, requested_contracts=1, slippage_buffer=0.01,
        minimum_net_edge=0.005,
    )
    expected = 0.90 - 0.60 - taker_fee(0.60, 1) - 0.01
    assert review["expected_net_per_contract"] == expected
    assert review["fee_per_contract"] == taker_fee(0.60, 1)
    assert review["remaining_upside_after_fees"] == 1 - 0.60 - taker_fee(0.60, 1) - taker_fee(0.99, 1)



def test_review_allows_yes_entry_from_ask_only_book_after_costs():
    from kalshi_bot.backtest.fees import taker_fee

    book = Book(bids=[], asks=[(0.60, 5)])
    review = review_candidate(
        side="yes", strategy_yes_probability=0.90, model_yes_probability=0.90,
        book=book, requested_contracts=1, slippage_buffer=0.01,
        minimum_net_edge=0.01,
    )
    fee = taker_fee(0.60, 1)
    assert review["allowed"] is True
    assert review["single_sided_executable_quote"] is True
    assert review["market_implied_yes_mid"] is None
    assert review["executable_entry_price"] == 0.60
    assert review["expected_net_per_contract"] == pytest.approx(0.90 - 0.60 - fee - 0.01)
    assert review["conservative_net_per_contract"] == pytest.approx(
        review["expected_net_per_contract"] - 0.01
    )
    assert "wide two-sided quote" not in review["failure_modes"]


def test_review_allows_no_entry_from_bid_only_book_after_costs():
    from kalshi_bot.backtest.fees import taker_fee

    book = Book(bids=[(0.40, 5)], asks=[])
    review = review_candidate(
        side="no", strategy_yes_probability=0.10, model_yes_probability=0.10,
        book=book, requested_contracts=1, slippage_buffer=0.01,
        minimum_net_edge=0.01,
    )
    fee = taker_fee(0.60, 1)
    assert review["allowed"] is True
    assert review["single_sided_executable_quote"] is True
    assert review["executable_entry_price"] == 0.60
    assert review["expected_net_per_contract"] == pytest.approx(0.90 - 0.60 - fee - 0.01)
    assert review["conservative_net_per_contract"] == pytest.approx(
        review["expected_net_per_contract"] - 0.01
    )


def test_original_fast_scan_skips_only_books_without_any_executable_entry_side():
    from kalshi_bot.execution.engine import _original_quote_skip_reason

    assert _original_quote_skip_reason(Book(bids=[], asks=[(0.60, 3)])) is None
    assert _original_quote_skip_reason(Book(bids=[(0.40, 3)], asks=[])) is None
    assert _original_quote_skip_reason(Book()) == "empty_orderbook"

def test_model_disagreement_is_not_haircut_twice_and_negative_net_stays_blocked():
    book = Book(bids=[(0.0308, 20)], asks=[(0.0392, 20)])
    review = review_candidate(
        side="no", strategy_yes_probability=0.012,
        model_yes_probability=0.11715384539568405,
        book=book, requested_contracts=1, slippage_buffer=0.01,
        minimum_net_edge=0.005,
    )

    # For the NO contract the model is the lower forecast. The spread/floor
    # remain, but the same 10.5-point forecast disagreement is not charged again.
    assert review["model_disagreement"] == pytest.approx(0.1051538454)
    assert review["uncertainty_margin"] == pytest.approx(0.0121)
    assert review["expected_net_per_contract"] < 0
    assert review["conservative_net_per_contract"] < 0
    assert review["allowed"] is False
    assert "strategy estimate conflicts with validated model" in review["failure_modes"]
    assert "fees and slippage erase estimated edge" in review["failure_modes"]

