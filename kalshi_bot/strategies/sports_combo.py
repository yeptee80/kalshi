"""Paper-only sports combo analysis.

Probabilities come only from matched reference snapshots supplied by callers.
The product model is explicitly an independence baseline. A correlation-aware
estimate is emitted only when pair history meets the configured sample floor.
No Kalshi combo RFQ is requested and no combo order is placed.
"""

from __future__ import annotations

import datetime as dt
import math
from statistics import NormalDist
from typing import Any

import numpy as np

from kalshi_bot.backtest.fees import taker_fee


def _joint_from_correlations(
    legs: list[dict[str, Any]],
    probabilities: list[float],
    correlations: dict[tuple[int, int], dict[str, float]],
    *,
    samples: int = 50_000,
    seed: int = 20261202,
    min_pair_samples: int = 30,
) -> dict[str, Any] | None:
    n = len(probabilities)
    matrix = np.eye(n, dtype=float)
    enough = True
    used = []
    for i in range(n):
        for j in range(i + 1, n):
            if legs[i].get("event_ticker") != legs[j].get("event_ticker"):
                # Different game events are treated as independent; this is a
                # stated model assumption, not an observed correlation.
                continue
            if probabilities[i] in (0.0, 1.0) or probabilities[j] in (0.0, 1.0):
                continue
            row = correlations.get((i, j)) or correlations.get((j, i))
            if row is None or int(row.get("samples", 0)) < min_pair_samples:
                enough = False
                continue
            rho = float(row["correlation"])
            if not math.isfinite(rho):
                enough = False
                continue
            matrix[i, j] = matrix[j, i] = min(0.95, max(-0.95, rho))
            used.append({"i": i, "j": j, "correlation": rho, "samples": int(row["samples"])})
    if not enough:
        return None
    # Pairwise sample correlations may not form a positive-semidefinite matrix.
    values, vectors = np.linalg.eigh(matrix)
    matrix = vectors @ np.diag(np.maximum(values, 1e-6)) @ vectors.T
    scale = np.sqrt(np.diag(matrix))
    matrix = matrix / np.outer(scale, scale)
    try:
        chol = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return None
    normal = np.random.default_rng(seed).standard_normal((samples, n)) @ chol.T
    cutoffs = np.array([NormalDist().inv_cdf(min(1 - 1e-9, max(1e-9, p))) for p in probabilities])
    all_win = np.all(normal <= cutoffs, axis=1)
    probability = float(np.mean(all_win))
    error = math.sqrt(max(probability * (1 - probability), 0.0) / samples)
    return {
        "probability": probability,
        "ci95": [max(0.0, probability - 1.96 * error), min(1.0, probability + 1.96 * error)],
        "method": "empirical pair-correlation Gaussian-copula simulation",
        "simulation_samples": samples,
        "pair_data": used,
        "positive_semidefinite_adjustment": True,
    }


def evaluate_combo(
    legs: list[dict[str, Any]],
    *,
    stake: float,
    entry_price: float | None = None,
    equity: float = 1000.0,
    open_exposure: float = 0.0,
    correlations: dict[tuple[int, int], dict[str, float]] | None = None,
    min_pair_samples: int = 30,
    kalshi_combo_supported: bool = False,
    learning_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Calculate a reviewable estimate; every marginal must be sourced upstream."""
    if len(legs) < 2:
        raise ValueError("A combo needs at least 2 legs")
    if len(legs) > 25 and not kalshi_combo_supported:
        raise ValueError("More than 25 legs requires evidence Kalshi supports that exact combo")
    if len(legs) > 100:
        raise ValueError("The local simulator is capped at 100 legs")
    if not math.isfinite(stake) or stake <= 0:
        raise ValueError("Stake must be a positive number")
    probabilities = []
    for leg in legs:
        probability = float(leg["probability"])
        if not math.isfinite(probability) or not 0.0 < probability < 1.0:
            raise ValueError("Each leg needs a sourced probability strictly between 0 and 1")
        probabilities.append(probability)
    available = max(0.0, equity * 0.80)
    learning_multiplier = min(1.0, max(0.5, float(learning_multiplier)))
    per_trade_limit = available * 0.03 * learning_multiplier
    total_limit = max(0.0, available * 0.10 - open_exposure)
    if stake > min(per_trade_limit, total_limit) + 1e-9:
        raise ValueError("Stake exceeds the configured 3% per-trade or 10% total-exposure paper limit")

    independent = math.prod(probabilities)
    has_same_game_pair = any(
        legs[i].get("event_ticker") == legs[j].get("event_ticker")
        for i in range(len(legs)) for j in range(i + 1, len(legs))
    )
    correlated = _joint_from_correlations(
        legs, probabilities, correlations or {}, min_pair_samples=min_pair_samples
    ) if correlations is not None and has_same_game_pair else None
    result: dict[str, Any] = {
        "mode": "paper_analysis_only",
        "legs": len(legs),
        "stake": stake,
        "independence_baseline_probability": independent,
        "correlation_adjusted_estimate": correlated,
        "correlation_status": "empirical history available" if correlated else "unavailable; insufficient matched pair history",
        "marginal_probability_source": "matched sportsbook references required",
        "max_single_trade_stake": per_trade_limit,
        "learning_multiplier": learning_multiplier,
        "max_total_open_exposure": available * 0.10,
        "entry_price": entry_price,
        "potential_payout": None,
        "fees": None,
        "expected_value": None,
        "sportsbook_reference_payout": None,
        "sportsbook_reference_label": "unavailable; a same-book parlay quote is not stored",
    }
    # Use an actual quoted/user-entered Kalshi combo price only. No quote means
    # payout, fees and EV remain unavailable rather than being fabricated.
    if entry_price is not None:
        if not math.isfinite(entry_price) or not 0.0 < entry_price < 1.0:
            raise ValueError("Kalshi combo entry_price must be between 0 and 1")
        contracts = math.floor(stake / entry_price)
        if contracts < 1:
            raise ValueError("Stake is too small to buy one whole Kalshi combo contract at this quote")
        actual_cost = contracts * entry_price
        payout = contracts  # Kalshi combo maximum settlement is $1 per contract.
        fees = taker_fee(entry_price, contracts, multiplier=1.0)
        p = correlated["probability"] if correlated else independent
        result.update({
            "contracts": contracts,
            "actual_entry_cost": actual_cost,
            "unused_stake_budget": stake - actual_cost,
            "potential_payout": payout,
            "fees": fees,
            "expected_value": p * payout - actual_cost - fees,
            "ev_probability_basis": "correlation-adjusted" if correlated else "independence baseline",
            "ev_is_independence_baseline": correlated is None,
        })
    return result


def historical_pair_correlations(conn, legs: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, float]]:
    """Read past completed paper-combo outcomes for same-game leg classes."""
    out: dict[tuple[int, int], dict[str, float]] = {}
    for i in range(len(legs)):
        for j in range(i + 1, len(legs)):
            a, b = legs[i], legs[j]
            if a.get("event_ticker") != b.get("event_ticker"):
                continue
            params = (
                a.get("sport_key"), a.get("market_kind"), a.get("selection_role"),
                b.get("sport_key"), b.get("market_kind"), b.get("selection_role"),
                b.get("sport_key"), b.get("market_kind"), b.get("selection_role"),
                a.get("sport_key"), a.get("market_kind"), a.get("selection_role"),
            )
            rows = conn.execute(
                "SELECT x.won AS ax,y.won AS by FROM bot_sports_combo_legs x "
                "JOIN bot_sports_combo_legs y ON y.combo_id=x.combo_id AND y.leg_index>x.leg_index "
                "JOIN bot_sports_combo_runs r ON r.id=x.combo_id "
                "WHERE r.status='completed' AND x.won IS NOT NULL AND y.won IS NOT NULL "
                "AND x.event_ticker=y.event_ticker AND ((x.sport_key=? AND x.market_kind=? AND x.selection_role=? "
                "AND y.sport_key=? AND y.market_kind=? AND y.selection_role=?) OR "
                "(x.sport_key=? AND x.market_kind=? AND x.selection_role=? "
                "AND y.sport_key=? AND y.market_kind=? AND y.selection_role=?))",
                params,
            ).fetchall()
            n = len(rows)
            if n < 2:
                continue
            pa = sum(int(r["ax"]) for r in rows) / n
            pb = sum(int(r["by"]) for r in rows) / n
            p11 = sum(int(r["ax"]) * int(r["by"]) for r in rows) / n
            denominator = math.sqrt(pa * (1 - pa) * pb * (1 - pb))
            rho = (p11 - pa * pb) / denominator if denominator else 0.0
            out[(i, j)] = {"samples": n, "correlation": min(1.0, max(-1.0, rho))}
    return out


def combo_learning(conn, strategy: str = "sports_combo", lookback: int = 50) -> dict[str, Any]:
    """Conservative shrink-only learning with a 10 completed-run minimum."""
    rows = conn.execute(
        "SELECT realized_pnl FROM bot_sports_combo_runs WHERE strategy=? AND status='completed' "
        "ORDER BY id DESC LIMIT ?", (strategy, int(lookback)),
    ).fetchall()
    pnls = [float(row["realized_pnl"] or 0) for row in rows]
    n = len(pnls)
    if n < 10:
        return {"samples": n, "risk_multiplier": 1.0, "win_rate": None,
                "method": "no adjustment before 10 completed paper outcomes"}
    win_rate = sum(pnl > 0 for pnl in pnls) / n
    multiplier = 0.5 if sum(pnls) < 0 else (0.75 if win_rate < 0.45 else 1.0)
    return {"samples": n, "risk_multiplier": multiplier, "win_rate": win_rate,
            "method": "last 50 outcomes; risk can only be reduced"}


def compare_combo_sizes(
    leg_pool: list[dict[str, Any]],
    sizes: list[int] | None = None,
    *,
    stake: float,
) -> list[dict[str, Any]]:
    """Deterministically compare prefixes of a user-ranked, fully sourced leg pool."""
    sizes = sizes or [2, 3, 4, 6, 8, 10, 15, 20, 25]
    out = []
    for n in sizes:
        if n < 2 or n > len(leg_pool):
            continue
        selected = leg_pool[:n]
        try:
            item = evaluate_combo(selected, stake=stake, equity=1e12)
        except (KeyError, TypeError, ValueError):
            continue
        rng = np.random.default_rng(20261202 + n)
        trials = 25_000
        simulated_wins = np.ones(trials, dtype=bool)
        for leg in selected:
            simulated_wins &= rng.random(trials) < float(leg["probability"])
        simulated_probability = float(simulated_wins.mean())
        error = math.sqrt(max(simulated_probability * (1 - simulated_probability), 0) / trials)
        out.append({
            "legs": n,
            "independence_baseline_probability": item["independence_baseline_probability"],
            "simulated_probability": simulated_probability,
            "simulation_samples": trials,
            "simulation_ci95": [max(0.0, simulated_probability - 1.96 * error),
                                min(1.0, simulated_probability + 1.96 * error)],
            "simulation_model": "independent Bernoulli draws from sourced marginal probabilities",
            "source_tickers": [leg.get("ticker") for leg in selected],
        })
    return out


async def settle_simulated_combos(conn, client, *, limit: int = 50, refresh_seconds: int = 300) -> dict[str, int]:
    """Observe public market results and resolve paper combo records only.

    This uses read-only market GETs. A settled VOID leg voids the combo record;
    it is not silently counted as either a win or a loss.
    """
    from kalshi_bot.execution import state
    from kalshi_bot.execution.util import now_iso

    tickers = [row[0] for row in conn.execute(
        "SELECT DISTINCT l.ticker FROM bot_sports_combo_legs l "
        "JOIN bot_sports_combo_runs r ON r.id=l.combo_id "
        "WHERE r.status='simulated_pending' AND l.won IS NULL ORDER BY l.ticker LIMIT ?",
        (max(1, min(int(limit), 250)),),
    )]
    checked = resolved = 0
    now = dt.datetime.now(dt.UTC)
    for ticker in tickers:
        key = f"combo_leg_checked:{ticker}"
        previous = state.get_status(conn, key, "") or ""
        if previous:
            try:
                if (now - dt.datetime.fromisoformat(previous.replace("Z", "+00:00"))).total_seconds() < refresh_seconds:
                    continue
            except ValueError:
                pass
        try:
            market = await client.get_market(ticker)
        except Exception:
            continue
        checked += 1
        result = str(market.get("result") or "").lower()
        if result in ("yes", "no", "void"):
            conn.execute(
                "UPDATE bot_sports_combo_legs SET settled_result=?,won=? WHERE ticker=? AND won IS NULL",
                (result, None if result == "void" else int(result == "yes"), ticker),
            )
            resolved += 1
        state.set_status(conn, key, now.isoformat())

    pending = conn.execute(
        "SELECT id,stake,entry_price,fees FROM bot_sports_combo_runs WHERE status='simulated_pending'"
    ).fetchall()
    for run in pending:
        legs = conn.execute(
            "SELECT won,settled_result FROM bot_sports_combo_legs WHERE combo_id=? ORDER BY leg_index",
            (run["id"],),
        ).fetchall()
        if not legs or any(leg["won"] is None and leg["settled_result"] != "void" for leg in legs):
            continue
        if any(leg["settled_result"] == "void" for leg in legs):
            conn.execute("UPDATE bot_sports_combo_runs SET status='void',outcome='void' WHERE id=?", (run["id"],))
            continue
        won = all(int(leg["won"]) == 1 for leg in legs)
        contracts = math.floor(float(run["stake"]) / float(run["entry_price"]))
        cost = contracts * float(run["entry_price"])
        pnl = (contracts - cost - float(run["fees"])) if won else (-cost - float(run["fees"]))
        conn.execute(
            "UPDATE bot_sports_combo_runs SET status='completed',outcome=?,realized_pnl=? WHERE id=?",
            ("win" if won else "loss", pnl, run["id"]),
        )
    conn.commit()
    return {"checked_markets": checked, "resolved_legs": resolved}


