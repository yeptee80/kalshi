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

This function is cash-agnostic: cash lives in the PaperExecutor / equity
ledger, and the CALLER applies sum(payout). See engine.cycle (step 0) and
main() below.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import logging
import sqlite3
from dataclasses import dataclass

from kalshi_bot.api.client import PROD_BASE, KalshiClient
from kalshi_bot.execution import state
from kalshi_bot.execution.external_validation import validate_resolved_market
from kalshi_bot.execution.intelligence import resolve_feature_sample
from kalshi_bot.execution.shadow import pending_shadow_tickers, settle_shadow_trades

log = logging.getLogger("kalshi_bot.settle")

DECISIVE = {"yes", "no", "void"}


def _cached_decisive_market(conn: sqlite3.Connection, ticker: str) -> dict | None:
    """Use a settlement already persisted by a previous public market scan."""
    row = conn.execute(
        "SELECT status,result,raw FROM markets WHERE ticker=?", (ticker,),
    ).fetchone()
    if row is None:
        return None
    try:
        market = json.loads(row["raw"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        market = {}
    if not isinstance(market, dict):
        market = {}
    result = str(row["result"] or market.get("result") or "").lower()
    if result not in DECISIVE:
        return None
    market.update({"ticker": ticker, "status": row["status"], "result": result})
    return market


@dataclass
class SettlementRecord:
    ticker: str
    strategy: str
    contracts: float   # signed yes-contracts settled
    result: str        # 'yes' | 'no' | 'void'
    payout: float
    cost_basis: float
    realized_pnl: float


def _payout(qty: float, avg: float, result: str) -> tuple[float, float, float]:
    """Return (cost_basis, payout, realized_pnl) for a decisive result."""
    cost_basis = qty * avg if qty > 0 else -qty * (1.0 - avg)
    if result == "yes":
        payout = max(qty, 0.0)
    elif result == "no":
        payout = max(-qty, 0.0)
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
        market_payload = json.loads(market["raw"] or "{}") if market else {}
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


async def settle_open_positions(
    client, conn: sqlite3.Connection, mode: str,
) -> list[SettlementRecord]:
    """Settle every open position in `mode` whose market has resolved.

    Cash-agnostic. For each decisive market: writes a bot_settlements row and
    deletes the position (one committed transaction per position), then returns
    the records booked. Non-decisive or fetch-failed positions are left open.
    """
    if mode != "paper":
        raise RuntimeError("REFUSED: settlement is paper-only")
    records: list[SettlementRecord] = []
    positions = state.get_positions(conn, mode)
    shadow_tickers = set(pending_shadow_tickers(conn))
    tickers = sorted(set(positions) | shadow_tickers)
    for ticker in tickers:
        pos = positions.get(ticker)
        market = _cached_decisive_market(conn, ticker)
        if market is None:
            get_market = getattr(client, "get_market", None)
            if not callable(get_market):
                log.error(
                    "settle: public get_market unavailable for %s (client_type=%s); position remains open",
                    ticker, type(client).__name__,
                )
                if pos is not None:
                    _log_settlement_hold(conn, pos, ticker, "public market result endpoint unavailable; position remains open")
                continue
            try:
                market = await get_market(ticker)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # A resolved/archived market may no longer be available from
                # the live endpoint. Keep the position intact for a later
                # retry, and make the provider failure distinguishable.
                detail = str(exc)[:160] if isinstance(exc, AttributeError) else "redacted"
                log.warning(
                    "settle: market lookup failed for %s (error=%s http_status=%s detail=%s); position remains open",
                    ticker, type(exc).__name__, getattr(exc, "status", None), detail,
                )
                if pos is not None:
                    _log_settlement_hold(conn, pos, ticker, f"market result lookup failed; keep position open; error={type(exc).__name__}")
                continue
        if not isinstance(market, dict):
            log.warning(
                "settle: invalid market response for %s (type=%s); position remains open",
                ticker, type(market).__name__,
            )
            if pos is not None:
                _log_settlement_hold(conn, pos, ticker, "market result response invalid; position remains open")
            continue
        result = str(market.get("result") or "").lower()
        if result not in DECISIVE:
            log.info("settle: %s not decisive (status=%s result=%r); skip",
                     ticker, market.get("status"), result)
            if pos is not None:
                _log_settlement_hold(conn, pos, ticker, "market expiration observed but public result is not decisive; keep position open")
            continue
        try:
            resolve_feature_sample(conn, ticker, result)
        except Exception:
            log.exception("settle: market-feature label update failed for %s", ticker)
        # Observation/learning sidecars must never prevent a real paper
        # position from being settled if their own persistence has a problem.
        try:
            settled_shadow = settle_shadow_trades(conn, ticker, result)
        except Exception:
            settled_shadow = 0
            log.exception("settle: shadow observation update failed for %s", ticker)
        try:
            validations = validate_resolved_market(conn, market, result)
        except Exception:
            validations = 0
            log.exception("settle: external signal validation failed for %s", ticker)
        if settled_shadow or validations:
            log.info("paper observation resolution: %s shadow=%d external_validations=%d",
                     ticker, settled_shadow, validations)
        if pos is None:
            continue
        qty, avg, strategy = pos["contracts"], pos["avg_price"], pos["strategy"]
        cost_basis, payout, pnl = _payout(qty, avg, result)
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
            elif winning_side in ("yes", "no") and entry_side != winning_side:
                loss_reason = "position_direction_lost_at_settlement"
            else:
                loss_reason = "settlement_loss; probability_calibration_review_required"
        decision_details = {
            "entry_yes_price_basis": float(avg),
            "entry_side": entry_side,
            "settlement_result": result,
            "exit_binary_value": 1.0 if result == "yes" else 0.0 if result == "no" else None,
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
            if abs(current_qty - float(qty)) > 1e-9 or abs(current_avg - float(avg)) > 1e-9:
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
            continue
        records.append(SettlementRecord(ticker, strategy, qty, result,
                                        payout, cost_basis, pnl))
        entry_price = float(avg) if qty > 0 else 1.0 - float(avg)
        if result == "void":
            current_contract_value = entry_price
        elif result == "yes":
            current_contract_value = 1.0 if qty > 0 else 0.0
        else:
            current_contract_value = 0.0 if qty > 0 else 1.0
        market_row = conn.execute("SELECT title,raw FROM markets WHERE ticker=?", (ticker,)).fetchone()
        try:
            market_payload = json.loads(market_row["raw"] or "{}") if market_row else {}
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
