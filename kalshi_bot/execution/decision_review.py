"""Independent, fee and liquidity aware review of paper entry candidates."""

from __future__ import annotations

from kalshi_bot.backtest.fees import taker_fee
from kalshi_bot.execution.util import Book


def _visible_fill(levels: list[tuple[float, float]], contracts: float, *,
                  complement: bool = False) -> float | None:
    remaining = contracts
    notional = 0.0
    for price, depth in levels:
        quantity = min(remaining, max(0.0, depth))
        notional += quantity * (1.0 - price if complement else price)
        remaining -= quantity
        if remaining <= 1e-9:
            return notional / contracts
    return None


def review_candidate(*, side: str, strategy_yes_probability: float,
                     model_yes_probability: float | None, book: Book,
                     requested_contracts: float, slippage_buffer: float = 0.01,
                     minimum_net_edge: float = 0.01,
                     require_validated_model_for_expensive_contract: bool = False,
                     require_validated_model_for_high_confidence: bool = False) -> dict:
    """Estimate conservative net value using the actual executable book side.

    The strategy and validated model are scored separately. When both exist,
    the lower side probability is used for the entry decision; the disagreement
    is recorded as a failure risk. No market price is treated as certain truth.
    """
    strategy_yes_probability = min(1.0, max(0.0, float(strategy_yes_probability)))
    side_probability = (strategy_yes_probability if side == "yes"
                        else 1.0 - strategy_yes_probability)
    model_side_probability = None
    if model_yes_probability is not None:
        model_yes_probability = min(1.0, max(0.0, float(model_yes_probability)))
        model_side_probability = (model_yes_probability if side == "yes"
                                  else 1.0 - model_yes_probability)
    disagreement = (abs(side_probability - model_side_probability)
                    if model_side_probability is not None else 0.0)

    levels = book.asks if side == "yes" else book.bids
    remaining = max(0.0, float(requested_contracts))
    filled = 0.0
    notional = 0.0
    for yes_price, size in levels:
        quantity = min(remaining, max(0.0, float(size)))
        if quantity <= 0:
            continue
        contract_price = float(yes_price) if side == "yes" else 1.0 - float(yes_price)
        notional += contract_price * quantity
        filled += quantity
        remaining -= quantity
        if remaining <= 1e-9:
            break

    executable_price = notional / filled if filled > 0 else None
    best_bid, best_ask = book.best_bid, book.best_ask
    market_mid = ((best_bid + best_ask) / 2.0
                  if best_bid is not None and best_ask is not None else None)
    spread = (best_ask - best_bid
              if best_bid is not None and best_ask is not None else None)
    fee = taker_fee(executable_price, filled) / filled if executable_price is not None and filled else None

    # The lower forecast already accounts for strategy/model disagreement.
    # Applying a second disagreement haircut would charge the same uncertainty
    # twice. Retain the conservative floor and quote-width allowance; report
    # disagreement separately for audit and rejection analysis.
    uncertainty = 0.01 + (max(0.0, spread or 0.0) * 0.25)
    probability = min(side_probability, model_side_probability) if model_side_probability is not None else side_probability
    raw_net = (probability - executable_price - fee - float(slippage_buffer)
               if executable_price is not None and fee is not None else None)
    conservative_net = raw_net - uncertainty if raw_net is not None else None
    remaining_upside = (1.0 - executable_price - fee - taker_fee(0.99, 1.0)
                        if executable_price is not None and fee is not None else None)

    failure_modes = []
    if filled + 1e-9 < float(requested_contracts):
        failure_modes.append("visible depth cannot fill requested size")
    if spread is not None and spread > 0.08:
        failure_modes.append("wide two-sided quote")
    if disagreement > 0.08:
        failure_modes.append("strategy estimate conflicts with validated model")
    if raw_net is None or raw_net <= 0:
        failure_modes.append("fees and slippage erase estimated edge")
    elif conservative_net is not None and conservative_net < minimum_net_edge:
        failure_modes.append("uncertainty margin leaves too little expected net edge")
    if remaining_upside is not None and remaining_upside < minimum_net_edge:
        failure_modes.append("limited payout cannot cover entry and exit fees")
    expensive_without_model = bool(
        require_validated_model_for_expensive_contract
        and executable_price is not None and executable_price >= 0.85
        and model_side_probability is None
    )
    if expensive_without_model:
        failure_modes.append("expensive contract requires an independent validated probability")
    extreme_without_model = bool(
        require_validated_model_for_high_confidence
        and side_probability >= 0.95 and model_side_probability is None
    )
    if extreme_without_model:
        failure_modes.append("extreme strategy probability requires an independent validated probability")

    allowed = bool(
        filled + 1e-9 >= float(requested_contracts)
        and executable_price is not None and fee is not None
        and conservative_net is not None and conservative_net >= minimum_net_edge
        and (spread is None or 0.0 <= spread <= 0.20)
        and remaining_upside is not None and remaining_upside >= minimum_net_edge
        and not expensive_without_model
        and not extreme_without_model
    )
    return {
        "allowed": allowed,
        "strategy_side_probability": side_probability,
        "validated_model_side_probability": model_side_probability,
        "conservative_side_probability": probability,
        "market_implied_yes_mid": market_mid,
        "single_sided_executable_quote": bool(spread is None and executable_price is not None),
        "executable_entry_price": executable_price,
        "filled_visible_contracts": filled,
        "requested_contracts": float(requested_contracts),
        "fee_per_contract": fee,
        "slippage_buffer_per_contract": float(slippage_buffer),
        "model_disagreement": disagreement,
        "uncertainty_margin": uncertainty,
        "expected_net_per_contract": raw_net,
        "conservative_net_per_contract": conservative_net,
        "remaining_upside_after_fees": remaining_upside,
        "expensive_contract_requires_validated_model": expensive_without_model,
        "extreme_probability_requires_validated_model": extreme_without_model,
        "failure_modes": failure_modes,
    }
