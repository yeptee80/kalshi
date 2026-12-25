"""Settlement: book realized P&L when a position's market resolves.

Positions freeze at cost basis because the engine only polls OPEN markets;
once a market settles it drops out of the poll list and never gets a final
mark. This module drives settlement off OPEN POSITIONS instead: it fetches
each position's market result and, when decisive, writes a bot_settlements
row and closes the position.

Position convention (see state.py): bot_positions.contracts is signed
yes-contracts (+long YES / -long NO); avg_price is the YES-terms basis.

Payout for a settled binary market (qty signed, avg in YES terms):
    cost_basis = qty*avg           if qty > 0   (long YES)
               = -qty*(1 - avg)    if qty < 0   (long NO)
    payout = max(qty, 0)           if result == "yes"
           = max(-qty, 0)          if result == "no"
           = cost_basis            if result == "void"  (refund)
    realized_pnl = payout - cost_basis   (gross of entry fees)

This function is cash-agnostic: cash lives in the durable paper cash ledger.
The independent engine settlement worker refreshes runtime cash from that
ledger after committed settlements; the standalone CLI applies returned
payouts through the same paper equity ledger.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import logging
import sqlite3
import time
from dataclasses import dataclass

from kalshi_bot.api.client import PROD_BASE, KalshiClient
from kalshi_bot.data.store import decode_market_payload
from kalshi_bot.execution import state
from kalshi_bot.execution.external_validation import validate_resolved_market
from kalshi_bot.execution.intelligence import resolve_feature_sample
from kalshi_bot.execution.shadow import pending_shadow_tickers, settle_shadow_trades
from kalshi_bot.execution.util import market_close_time
from kalshi_bot.strategies.cross_market_candles import DIRECTIONAL_CRYPTO_15M_SERIES

log = logging.getLogger("kalshi_bot.settle")

DECISIVE = {"yes", "no", "void"}
SCALAR_RESULT = "scalar"
# Kalshi's public market API reports the official final state as
# ``determined`` for many contracts (including the ZEC contract held by the
# paper account). Only decisive outcomes are accepted below, so recognizing
# these terminal aliases cannot settle an unresolved/void-unknown market.
TERMINAL_STATUSES = {"settled", "finalized", "determined", "resolved", "closed"}
SETTLEMENT_PROGRESS_KEY = "paper_settlement_progress"
# Allow a public market-result lookup to clear the shared rate limiter and
# complete its bounded HTTP retry window. Lookups are still concurrent and a
# timed-out ticker receives durable retry state, so unresolved markets cannot
# block scanning or paper execution.
SETTLEMENT_MARKET_TIMEOUT_SECONDS = 12.0
SETTLEMENT_MAX_CONCURRENT_LOOKUPS = 4
SETTLEMENT_MAX_MARKETS_PER_PASS = 12
SETTLEMENT_RETRY_BASE_SECONDS = 15.0
SETTLEMENT_RETRY_MAX_SECONDS = 900.0


def _parse_market_time(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.UTC)
        return parsed.timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def _load_settlement_progress(conn: sqlite3.Connection) -> dict[str, dict]:
    try:
        value = state.get_status(conn, SETTLEMENT_PROGRESS_KEY, "{}") or "{}"
        payload = json.loads(value)
        return {str(key): row for key, row in payload.items()
                if isinstance(row, dict)} if isinstance(payload, dict) else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def _save_settlement_progress(conn: sqlite3.Connection, progress: dict[str, dict]) -> None:
    # This status stores only unresolved retry state. Settled history remains in
    # bot_settlements and is never removed or rewritten here.
    state.set_status(conn, SETTLEMENT_PROGRESS_KEY, json.dumps(progress, sort_keys=True))


def _record_settlement_retry(
    conn: sqlite3.Connection, progress: dict[str, dict], ticker: str,
    *, reason: str, retry_after: float | None = None,
) -> None:
    previous = progress.get(ticker, {})
    attempts = min(32, int(previous.get("attempts", 0)) + 1)
    delay = retry_after if retry_after is not None else min(
        SETTLEMENT_RETRY_MAX_SECONDS,
        SETTLEMENT_RETRY_BASE_SECONDS * (2 ** min(6, attempts - 1)),
    )
    progress[ticker] = {
        "status": "retry_wait", "attempts": attempts,
        "last_attempt_at": dt.datetime.now(dt.UTC).isoformat(),
        "next_retry_at": time.time() + max(1.0, delay),
        "last_reason": str(reason)[:180],
    }
    _save_settlement_progress(conn, progress)


def _refresh_position_market_metadata(conn: sqlite3.Connection, ticker: str, market: dict) -> bool:
    """Persist fresh official metadata even while the venue result is pending."""
    try:
        from kalshi_bot.data.collector import upsert_market
        from kalshi_bot.execution.util import market_close_time

        row = conn.execute(
            "SELECT raw,series_ticker,status,result,close_time,expiration_time "
            "FROM markets WHERE ticker=?", (ticker,),
        ).fetchone()
        try:
            payload = decode_market_payload(row["raw"]) if row and row["raw"] else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = {}
        payload = dict(payload) if isinstance(payload, dict) else {}
        payload.update({key: value for key, value in market.items() if value is not None})
        payload["ticker"] = ticker
        stored_category_missing = not (
            payload.get("_paper_category") or payload.get("category")
        )
        series_ticker = str(
            payload.get("series_ticker") or (row["series_ticker"] if row else "")
            or ticker.split("-", 1)[0]
        )
        if not (payload.get("_paper_category") or payload.get("category")):
            category = conn.execute(
                "SELECT category FROM series WHERE ticker=?", (series_ticker,),
            ).fetchone()
            if category and category[0]:
                payload["_paper_category"] = str(category[0])
        incoming_close = market_close_time(market)
        incoming_expiration = market.get("expiration_time") or market.get("latest_expiration_time")
        metadata_changed = (
            row is None
            or str(row["status"] or "") != str(market.get("status") or "")
            or str(row["result"] or "") != str(market.get("result") or "")
            or (market.get("settlement_value_dollars") is not None
                and payload.get("settlement_value_dollars") != market.get("settlement_value_dollars"))
            or (incoming_close and str(row["close_time"] or "") != str(incoming_close))
            or (incoming_expiration and str(row["expiration_time"] or "") != str(incoming_expiration))
            or (stored_category_missing and bool(payload.get("_paper_category") or payload.get("category")))
        )
        if not metadata_changed:
            return False
        upsert_market(conn, payload, series_ticker)
        conn.commit()
        return True
    except Exception as exc:
        log.warning("settle: could not refresh official metadata for %s (%s)",
                    ticker, type(exc).__name__)
        return False


def _market_priority(conn: sqlite3.Connection, ticker: str, now_ts: float) -> tuple[int, float, str]:
    row = conn.execute(
        "SELECT status,result,close_time,expiration_time,raw FROM markets WHERE ticker=?", (ticker,),
    ).fetchone()
    status, result, close_time = "", "", None
    if row:
        status = str(row["status"] or "").lower()
        result = str(row["result"] or "").lower()
        close_time = row["close_time"] or row["expiration_time"]
        try:
            payload = decode_market_payload(row["raw"])
            if isinstance(payload, dict):
                close_time = close_time or market_close_time(payload)
                status = str(payload.get("status") or status).lower()
                result = str(payload.get("result") or result).lower()
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    close_ts = _parse_market_time(close_time)
    if status in TERMINAL_STATUSES and (
        result in DECISIVE or (result == SCALAR_RESULT and _scalar_settlement_value(row["raw"] if row else None) is not None)
    ):
        bucket = 0
    elif close_ts is not None and close_ts <= now_ts:
        bucket = 1
    elif close_ts is None:
        bucket = 2
    else:
        bucket = 3
    return bucket, close_ts if close_ts is not None else float("inf"), ticker


def _cached_decisive_market(conn: sqlite3.Connection, ticker: str) -> dict | None:
    """Use a settlement already persisted by a previous public market scan."""
    row = conn.execute(
        "SELECT status,result,raw FROM markets WHERE ticker=?", (ticker,),
    ).fetchone()
    if row is None:
        return None
    try:
        market = decode_market_payload(row["raw"])
    except (TypeError, ValueError, json.JSONDecodeError):
        market = {}
    if not isinstance(market, dict):
        market = {}
    result = str(row["result"] or market.get("result") or "").lower()
    status = str(row["status"] or market.get("status") or "").lower()
    if result not in DECISIVE and not (
        result == SCALAR_RESULT and _scalar_settlement_value(market) is not None
    ):
        return None
    if status not in TERMINAL_STATUSES:
        return None
    market.update({"ticker": ticker, "status": row["status"], "result": result})
    return market


@dataclass
class SettlementRecord:
    ticker: str
    strategy: str
    contracts: float   # signed yes-contracts settled
    result: str        # 'yes' | 'no' | 'void' | 'scalar'
    payout: float
    cost_basis: float
    realized_pnl: float


def _scalar_settlement_value(market) -> float | None:
    """Accept only Kalshi's official dollar settlement value, in [0, 1]."""
    if isinstance(market, (str, bytes)):
        try:
            market = decode_market_payload(market)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
    if not isinstance(market, dict) or market.get("settlement_value_dollars") is None:
        return None
    try:
        value = float(market["settlement_value_dollars"])
    except (TypeError, ValueError, OverflowError):
        return None
    return value if 0.0 <= value <= 1.0 else None


def _payout(qty: float, avg: float, result: str,
            settlement_value: float | None = None) -> tuple[float, float, float]:
    """Return (cost_basis, payout, realized_pnl) for a decisive result."""
    cost_basis = qty * avg if qty > 0 else -qty * (1.0 - avg)
    if result == "yes":
        payout = max(qty, 0.0)
    elif result == "no":
        payout = max(-qty, 0.0)
    elif result == SCALAR_RESULT:
        if settlement_value is None or not 0.0 <= settlement_value <= 1.0:
            raise ValueError("official scalar settlement value is missing or invalid")
        payout = max(qty, 0.0) * settlement_value + max(-qty, 0.0) * (1.0 - settlement_value)
    else:  # void -> refund
        payout = cost_basis
    return cost_basis, payout, payout - cost_basis


def _log_settlement_hold(conn: sqlite3.Connection, position: dict, ticker: str, reason: str) -> None:
    qty = float(position.get("contracts") or 0.0)
    side = "yes" if qty > 0 else "no"
    yes_basis = float(position.get("avg_price") or 0.0)
    entry = yes_basis if side == "yes" else 1.0 - yes_basis
    fees = float(position.get("entry_fee_remaining") or 0.0)
    market = conn.execute("SELECT title,raw FROM markets WHERE ticker=?", (ticker,)).fetchone()
    try:
        market_payload = decode_market_payload(market["raw"]) if market else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        market_payload = {}
    category = str(market_payload.get("_paper_category") or market_payload.get("category") or "unknown")
    name = str((market["title"] if market else None) or market_payload.get("title") or ticker)[:120]
    try:
        opened_at = state.position_opened_at(conn, ticker) or str(position.get("updated_at") or "")
        opened = dt.datetime.fromisoformat(opened_at.replace("Z", "+00:00"))
        if opened.tzinfo is None:
            opened = opened.replace(tzinfo=dt.UTC)
        held = max(0.0, (dt.datetime.now(dt.UTC) - opened).total_seconds())
        held_text = f"{held:.1f}"
    except (TypeError, ValueError):
        held_text = "unavailable"
    log.info(
        "PAPER HOLD contract=%s category=%s name=%r side=%s contracts=%.2f entry_price=%.4f "
        "current_price=unavailable exit_price=n/a fees=%.4f held_seconds=%s "
        "net_pnl_after_fees=unavailable reason=%s",
        ticker, category, name, side, abs(qty), entry, fees, held_text, reason,
    )


def _original_learning_queue(conn: sqlite3.Connection, now_ts: float,
                             limit: int = 64) -> list[str]:
    """Bounded expired Original-only research lane; no extra API budget."""
    # Match the very same direct crypto families sampled by the fast scanner.
    # A hard-coded four-asset subset stranded newer feature-only observations.
    supported = sorted(DIRECTIONAL_CRYPTO_15M_SERIES)
    slots = ",".join("?" for _ in supported)
    return [str(row[0]) for row in conn.execute(
        "WITH candidates AS (SELECT DISTINCT ticker FROM bot_competition_experiments "
        "INDEXED BY idx_competition_experiments_pending_ticker "
        "WHERE engine='original_champion' AND status='pending' AND entry_fill_price IS NOT NULL "
        "UNION SELECT ticker FROM bot_market_feature_samples WHERE result IS NULL "
        f"AND upper(substr(ticker,1,instr(ticker,'-')-1)) IN ({slots})) "
        "SELECT m.ticker FROM candidates c JOIN markets m ON m.ticker=c.ticker WHERE "
        "(julianday(COALESCE(m.close_time,m.expiration_time))<=julianday(?,'unixepoch') "
        "OR lower(COALESCE(m.status,'')) IN ('closed','settled','finalized','determined','resolved')) "
        "ORDER BY CASE WHEN upper(COALESCE(NULLIF(m.series_ticker,''),"
        f"substr(m.ticker,1,instr(m.ticker,'-')-1))) IN ({slots}) THEN 0 ELSE 1 END, "
        "julianday(COALESCE(m.close_time,m.expiration_time)) DESC,m.ticker LIMIT ?",
        (*supported, now_ts, *supported, limit),
    )]


def _settle_competition_observations(conn: sqlite3.Connection, ticker: str,
                                    result: str, scalar_value: float | None) -> int:
    """Label hypothetical observations from the same verified terminal response.

    Does not modify balances, positions or trade history. Preserve previously
    resolved observations, and use the arena's existing payout convention.
    """
    if result not in DECISIVE and not (result == SCALAR_RESULT and scalar_value is not None):
        return 0
    yes_payout = (1.0 if result == "yes" else 0.0 if result == "no" else
                  0.5 if result == "void" else scalar_value)
    cur = conn.execute(
        "UPDATE bot_competition_experiments SET market_result=?,"
        "hold_exit_price=CASE WHEN side='yes' THEN ? ELSE 1-? END,"
        "hold_net=(CASE WHEN side='yes' THEN ? ELSE 1-? END)-entry_fill_price-entry_fee,"
        "status='settled',resolved_at=? WHERE ticker=? AND status='pending' "
        "AND entry_fill_price IS NOT NULL AND side IN ('yes','no')",
        (result, yes_payout, yes_payout, yes_payout, yes_payout, state.now_iso(), ticker),
    )
    conn.commit()
    return max(0, cur.rowcount)


async def settle_open_positions(
    client, conn: sqlite3.Connection, mode: str, *,
    max_positions: int = SETTLEMENT_MAX_MARKETS_PER_PASS,
    per_market_timeout: float = SETTLEMENT_MARKET_TIMEOUT_SECONDS,
    max_concurrent: int = SETTLEMENT_MAX_CONCURRENT_LOOKUPS,
) -> list[SettlementRecord]:
    """Process one bounded settlement batch for expired or resolved positions.

    The default batch prioritizes expired positions. Each missing result is
    fetched with a per-market timeout, so timeouts are isolated from other
    settlements. For each official terminal result, settlement and cash-ledger
    writes commit atomically; non-decisive, timed-out, or failed markets remain
    open with durable retry state.
    """
    if mode != "paper":
        raise RuntimeError("REFUSED: settlement is paper-only")
    records: list[SettlementRecord] = []
    positions = state.get_positions(conn, mode)
    shadow_tickers = set(pending_shadow_tickers(conn))
    progress = _load_settlement_progress(conn)
    now_ts = time.time()
    learning_tickers = _original_learning_queue(conn, now_ts)
    # Keep retry state for the bounded lane as well as existing positions/shadows.
    active_tickers = set(positions) | shadow_tickers | set(learning_tickers)
    progress = {ticker: row for ticker, row in progress.items() if ticker in active_tickers}
    # Settlements release actual paper collateral and must not be starved by
    # the much larger shadow-observation queue. Prioritize open-account
    # positions, then preserve the terminal/expired/active ordering within
    # each group. Shadow validation still rotates through subsequent passes.
    tickers = sorted(
        active_tickers,
        key=lambda ticker: (ticker not in positions,
                            *_market_priority(conn, ticker, now_ts)),
    )
    due_tickers = []
    deferred = 0
    for ticker in tickers:
        retry_at = float(progress.get(ticker, {}).get("next_retry_at", 0.0) or 0.0)
        if retry_at > now_ts:
            deferred += 1
            continue
        priority, _, _ = _market_priority(conn, ticker, now_ts)
        cached = _cached_decisive_market(conn, ticker)
        if priority == 3 and cached is None:
            deferred += 1
            continue
        due_tickers.append(ticker)
    budget = max(1, int(max_positions))
    funded = [t for t in due_tickers if t in positions][:budget]
    remaining = budget - len(funded)
    due_set = set(due_tickers)
    # Reserve at most a third of the existing lookup budget for recent
    # recovery labels. Actual open positions always go first; ordinary
    # shadow settlement gets the remainder and unused reserve.
    lane = [t for t in learning_tickers if t in due_set and t not in positions]
    reserved = lane[:min(remaining, max(1, budget // 3))]
    picked = set(funded) | set(reserved)
    due_tickers = funded + reserved + [
        t for t in due_tickers if t not in picked
    ][:remaining - len(reserved)]

    get_market = getattr(client, "get_market", None)
    fetch_tickers = [ticker for ticker in due_tickers
                     if _cached_decisive_market(conn, ticker) is None and callable(get_market)]
    semaphore = asyncio.Semaphore(max(1, int(max_concurrent)))

    async def fetch_one(ticker: str) -> tuple[str, dict | None, str | None]:
        async with semaphore:
            try:
                market = await asyncio.wait_for(get_market(ticker), timeout=max(0.1, float(per_market_timeout)))
                return ticker, market, None
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                return ticker, None, "TimeoutError"
            except Exception as exc:
                return ticker, None, type(exc).__name__

    fetched = {}
    if fetch_tickers:
        fetched = {ticker: (market, error) for ticker, market, error in
                   await asyncio.gather(*(fetch_one(ticker) for ticker in fetch_tickers))}
    pass_stats = {"positions_seen": len(positions), "shadow_markets_seen": len(shadow_tickers),
                  "original_learning_markets_seen": len(learning_tickers),
                  "original_learning_selected": len(reserved),
                  "competition_observations_resolved": 0,
                  "attempted": len(due_tickers), "deferred_backoff": deferred,
                  "lookups": len(fetch_tickers), "timeouts": 0, "settled": 0,
                  "trapped_cost_basis": round(state.total_exposure(conn, mode), 4)}
    for ticker in due_tickers:
        pos = positions.get(ticker)
        market = _cached_decisive_market(conn, ticker)
        if market is None:
            if not callable(get_market):
                log.error(
                    "settle: public get_market unavailable for %s (client_type=%s); position remains open",
                    ticker, type(client).__name__,
                )
                if pos is not None:
                    _log_settlement_hold(conn, pos, ticker, "public market result endpoint unavailable; position remains open")
                _record_settlement_retry(conn, progress, ticker, reason="public result endpoint unavailable")
                continue
            market, fetch_error = fetched.get(ticker, (None, "market lookup not attempted"))
            if fetch_error:
                if fetch_error == "TimeoutError":
                    pass_stats["timeouts"] += 1
                detail = "per-market deadline exceeded" if fetch_error == "TimeoutError" else "redacted"
                log.warning(
                    "settle: market lookup failed for %s (error=%s http_status=%s detail=%s); position remains open",
                    ticker, fetch_error, None, detail,
                )
                if pos is not None:
                    _log_settlement_hold(conn, pos, ticker, f"market result lookup failed; keep position open; error={fetch_error}")
                _record_settlement_retry(conn, progress, ticker, reason=fetch_error)
                continue
        if not isinstance(market, dict):
            log.warning(
                "settle: invalid market response for %s (type=%s); position remains open",
                ticker, type(market).__name__,
            )
            if pos is not None:
                _log_settlement_hold(conn, pos, ticker, "market result response invalid; position remains open")
            _record_settlement_retry(conn, progress, ticker, reason="invalid result response")
            continue
        response_ticker = str(market.get("ticker") or "")
        if response_ticker and response_ticker != ticker:
            log.error("settle: response ticker mismatch requested=%s received=%s; refusing payout", ticker, response_ticker)
            _record_settlement_retry(conn, progress, ticker, reason="response ticker mismatch")
            continue
        _refresh_position_market_metadata(conn, ticker, market)
        result = str(market.get("result") or "").lower()
        status = str(market.get("status") or "").lower()
        scalar_value = _scalar_settlement_value(market) if result == SCALAR_RESULT else None
        decisive = result in DECISIVE or (result == SCALAR_RESULT and scalar_value is not None)
        if not decisive or status not in TERMINAL_STATUSES:
            reason = ("official scalar settlement value missing or invalid" if result == SCALAR_RESULT
                      else "official settlement result pending")
            log.info("settle: %s not decisive (status=%s result=%r); skip",
                     ticker, market.get("status"), result)
            if pos is not None:
                _log_settlement_hold(conn, pos, ticker, "market expiration observed but public result is not decisive; keep position open")
            _record_settlement_retry(
                conn, progress, ticker,
                reason=f"{reason}; status={status or 'unknown'}",
                retry_after=60.0,
            )
            continue
        if result in DECISIVE:
            try:
                resolve_feature_sample(conn, ticker, result)
            except Exception:
                log.exception("settle: market-feature label update failed for %s", ticker)
        # Observation/learning sidecars must never prevent a real paper
        # position from being settled if their own persistence has a problem.
        try:
            settled_shadow = settle_shadow_trades(
                conn, ticker, result,
                market_close_time=market.get("close_time") or market.get("expiration_time"),
                settlement_value=scalar_value,
            )
        except Exception:
            settled_shadow = 0
            log.exception("settle: shadow observation update failed for %s", ticker)
        try:
            validations = validate_resolved_market(conn, market, result)
        except Exception:
            validations = 0
            log.exception("settle: external signal validation failed for %s", ticker)
        try:
            settled_experiments = _settle_competition_observations(conn, ticker, result, scalar_value)
        except Exception:
            settled_experiments = 0
            log.exception("settle: competition observation update failed for %s", ticker)
        pass_stats["competition_observations_resolved"] += settled_experiments
        if settled_shadow or validations or settled_experiments:
            log.info("paper observation resolution: %s shadow=%d competition=%d external_validations=%d",
                     ticker, settled_shadow, settled_experiments, validations)
        if pos is None:
            progress.pop(ticker, None)
            continue
        qty, avg, strategy = pos["contracts"], pos["avg_price"], pos["strategy"]
        cost_basis, payout, pnl = _payout(qty, avg, result, scalar_value)
        # Entry fees track the surviving position quantity and decline
        # proportionally on partial closes; previously closed quantity's fees
        # must not be charged a second time at settlement.
        fees = float(pos.get("entry_fee_remaining", 0.0) or 0.0)
        signal_row = conn.execute(
            "SELECT fair_value,market_price,reason,ts FROM bot_signals "
            "WHERE ticker=? AND strategy=? ORDER BY id DESC LIMIT 1",
            (ticker, strategy),
        ).fetchone()
        entry_side = "yes" if float(qty) > 0 else "no"
        winning_side = "yes" if result == "yes" else "no" if result == "no" else "void"
        loss_reason = "not_a_loss"
        if pnl - fees < -0.005:
            if pnl >= -0.005 and fees > 0:
                loss_reason = "fees_eroded_gross_profit"
            elif result == SCALAR_RESULT:
                loss_reason = "scalar_settlement_loss; directional_probability_not_binary"
            elif winning_side in ("yes", "no") and entry_side != winning_side:
                loss_reason = "position_direction_lost_at_settlement"
            else:
                loss_reason = "settlement_loss; probability_calibration_review_required"
        decision_details = {
            "entry_yes_price_basis": float(avg),
            "entry_contract_price": float(avg) if float(qty) > 0 else 1.0 - float(avg),
            "position_side": entry_side,
            "entry_side": entry_side,
            "settlement_result": result,
            "exit_binary_value": 1.0 if result == "yes" else 0.0 if result == "no" else None,
            "official_settlement_value_dollars": scalar_value,
            "predicted_yes_probability": float(signal_row["fair_value"]) if signal_row and signal_row["fair_value"] is not None else None,
            "entry_market_price": float(signal_row["market_price"]) if signal_row and signal_row["market_price"] is not None else None,
            "decision_reason": str(signal_row["reason"] or "") if signal_row else "unavailable: no linked signal snapshot",
            "signal_timestamp": str(signal_row["ts"] or "") if signal_row else None,
            "gross_realized_pnl": float(pnl),
            "fees": fees,
            "net_realized_pnl_after_fees": float(pnl - fees),
            "loss_analysis": loss_reason,
            "entry_fee_basis_source": "position fee basis" if fees > 0 else "legacy position fee basis unavailable or zero",
            "market_conditions": {
                key: market.get(key) for key in ("title", "subtitle", "category", "close_time", "status")
                if market.get(key) is not None
            },
            "learning_source": "resolved paper trade; no shadow cash impact",
        }

        # These rows are one accounting event. The old sequence committed the
        # settlement, cash ledger, outcome, and position deletion separately;
        # a process exit between commits could credit cash while leaving the
        # position open (and credit it again on the next cycle). Keep all four
        # writes atomic and re-check the position after acquiring the lock.
        try:
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute(
                "SELECT contracts,avg_price,strategy,updated_at,entry_fee_remaining FROM bot_positions "
                "WHERE ticker=? AND mode=?", (ticker, mode),
            ).fetchone()
            if current is None:
                conn.rollback()
                continue
            current_qty = float(current["contracts"])
            current_avg = float(current["avg_price"])
            if (abs(current_qty - float(qty)) > 1e-9
                    or abs(current_avg - float(avg)) > 1e-9
                    or str(current["updated_at"] or "") != str(pos.get("updated_at") or "")):
                # The position changed after the initial read. Recalculate on
                # the next cycle rather than settling a stale quantity.
                conn.rollback()
                continue
            timestamp = state.now_iso()
            decision_details["position_opened_at"] = (
                state.position_opened_at(conn, ticker, mode) or str(current["updated_at"] or "")
            )
            decision_details["exit_timestamp"] = timestamp
            conn.execute(
                "INSERT INTO bot_settlements(ts,mode,strategy,ticker,contracts,result,payout,cost_basis,realized_pnl) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (timestamp, mode, strategy, ticker, qty, result, payout, cost_basis, pnl),
            )
            conn.execute(
                "INSERT INTO bot_cash_ledger(ts,mode,ticker,kind,amount) VALUES(?,?,?,?,?)",
                (timestamp, mode, ticker, "settlement", float(payout)),
            )
            conn.execute(
                "INSERT INTO bot_trade_outcomes(ts,mode,strategy,ticker,outcome,realized_pnl,fees,details_json) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (timestamp, mode, strategy, ticker, result, float(pnl - fees), fees,
                 json.dumps(decision_details, sort_keys=True)),
            )
            conn.execute(
                "DELETE FROM bot_positions WHERE ticker=? AND mode=?", (ticker, mode),
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            # A failure on one market must not discard already committed
            # records from earlier tickers: the engine uses the returned
            # payout list to update its in-memory cash. Keep this position open
            # and retry it next cycle while returning prior successful settles.
            log.exception(
                "settle: atomic accounting write failed for %s (error=%s); position remains open for retry",
                ticker, type(exc).__name__,
            )
            _record_settlement_retry(
                conn, progress, ticker, reason=f"atomic accounting write failed: {type(exc).__name__}",
            )
            continue
        records.append(SettlementRecord(ticker, strategy, qty, result,
                                        payout, cost_basis, pnl))
        progress.pop(ticker, None)
        _save_settlement_progress(conn, progress)
        pass_stats["settled"] += 1
        entry_price = float(avg) if qty > 0 else 1.0 - float(avg)
        if result == "void":
            current_contract_value = entry_price
        elif result == "yes":
            current_contract_value = 1.0 if qty > 0 else 0.0
        else:
            current_contract_value = 0.0 if qty > 0 else 1.0
        market_row = conn.execute("SELECT title,raw FROM markets WHERE ticker=?", (ticker,)).fetchone()
        try:
            market_payload = decode_market_payload(market_row["raw"]) if market_row else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            market_payload = {}
        category = str(market_payload.get("_paper_category") or market_payload.get("category") or "unknown")
        name = str((market_row["title"] if market_row else None) or market_payload.get("title") or ticker)[:120]
        try:
            opened_at = state.position_opened_at(conn, ticker, mode) or str(pos.get("updated_at") or "")
            opened = dt.datetime.fromisoformat(opened_at.replace("Z", "+00:00"))
            if opened.tzinfo is None:
                opened = opened.replace(tzinfo=dt.UTC)
            held_text = f"{max(0.0, (dt.datetime.now(dt.UTC) - opened).total_seconds()):.1f}"
        except (TypeError, ValueError):
            held_text = "unavailable"
        net_pnl = pnl - fees
        log.info(
            "PAPER SETTLEMENT decision=closed_at_expiration contract=%s category=%s name=%r side=%s contracts=%.2f "
            "entry_price=%.4f current_price=%.4f exit_price=%.4f fees=%.4f held_seconds=%s "
            "net_pnl_after_fees=%+.4f result=%s reason=public market resolution committed",
            ticker, category, name, entry_side, abs(float(qty)), entry_price, current_contract_value,
            current_contract_value, fees, held_text, net_pnl, result,
        )
        log.info("PAPER %s contract=%s category=%s net_pnl_after_fees=%+.4f reason=market settlement",
                 "PROFIT" if net_pnl > 0 else "LOSS" if net_pnl < 0 else "FLAT", ticker, category, net_pnl)
    pass_stats["trapped_cost_basis"] = round(state.total_exposure(conn, mode), 4)
    expired_pending = 0
    expired_cost_basis = 0.0
    for ticker, position in state.get_positions(conn, mode).items():
        priority, close_ts, _ = _market_priority(conn, ticker, time.time())
        if priority in (0, 1) and close_ts != float("inf"):
            expired_pending += 1
            qty, avg = float(position["contracts"]), float(position["avg_price"])
            expired_cost_basis += qty * avg if qty > 0 else -qty * (1.0 - avg)
    pass_stats["expired_positions_pending"] = expired_pending
    pass_stats["expired_cost_basis_pending"] = round(expired_cost_basis, 4)
    pass_stats["progress_pending"] = len(progress)
    pass_stats["finished_at"] = dt.datetime.now(dt.UTC).isoformat()
    state.set_status(conn, "settlement_worker_metrics", json.dumps(pass_stats, sort_keys=True))
    _save_settlement_progress(conn, progress)
    return records


def apply_to_equity(
    conn: sqlite3.Connection, mode: str, records: list[SettlementRecord],
) -> float:
    """Apply settlement payouts to cash and write a fresh equity snapshot.

    Used by the standalone CLI (no live executor). Reads the last snapshot's
    cash, adds sum(payout), marks remaining open positions at cost basis
    (their avg), and records a new bot_equity row. Returns the new equity.
    """
    last = state.latest_equity(conn, mode)
    cash = (last["cash"] if last else 1000.0) + sum(r.payout for r in records)
    value = 0.0
    for p in state.get_positions(conn, mode).values():
        qty, avg = p["contracts"], p["avg_price"]
        value += qty * avg if qty >= 0 else -qty * (1.0 - avg)
    exposure = state.total_exposure(conn, mode)
    equity = cash + value
    state.record_equity(conn, mode, cash, exposure, equity)
    return equity


async def _run(mode: str) -> None:
    conn = state.connect()
    client = KalshiClient(base_url=PROD_BASE)  # public data only, no creds
    try:
        records = await settle_open_positions(client, conn, mode)
    finally:
        await client.aclose()
    if not records:
        print(f"No positions settled ({mode}).")
        conn.close()
        return
    equity = apply_to_equity(conn, mode, records)
    print(f"{'ticker':<28} {'result':>6} {'payout':>9} {'pnl':>9}")
    for r in sorted(records, key=lambda r: r.realized_pnl):
        print(f"{r.ticker:<28} {r.result:>6} {r.payout:>9.2f} {r.realized_pnl:>+9.2f}")
    tot_pnl = sum(r.realized_pnl for r in records)
    tot_pay = sum(r.payout for r in records)
    print(f"{'—' * 28} {'':>6} {'—' * 9} {'—' * 9}")
    print(f"{'TOTAL ' + str(len(records)) + ' settled':<28} {'':>6} "
          f"{tot_pay:>9.2f} {tot_pnl:>+9.2f}")
    print(f"new equity ({mode}): {equity:.2f}")
    conn.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(description="Settle resolved positions")
    ap.add_argument("--mode", default="paper", choices=["paper"])
    args = ap.parse_args()
    asyncio.run(_run(args.mode))


if __name__ == "__main__":
    main()
