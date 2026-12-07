from kalshi_bot.execution.decision_review import review_candidate
from kalshi_bot.execution.util import Book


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
    assert review["allowed"] is False
    assert "uncertainty margin leaves too little expected net edge" in review["failure_modes"]


def test_quantitative_review_refuses_thin_book_and_reports_why():
    book = Book(bids=[(0.49, 1)], asks=[(0.50, 1)])
    review = review_candidate(
        side="no", strategy_yes_probability=0.20, model_yes_probability=0.22,
        book=book, requested_contracts=10,
    )
    assert review["allowed"] is False
    assert review["filled_visible_contracts"] == 1
    assert "visible depth cannot fill requested size" in review["failure_modes"]
