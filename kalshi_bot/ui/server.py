"""FastAPI server for the Kalshi bot dashboard.

Run:  python -m kalshi_bot.ui.server --port 8420

Reads the shared SQLite store (markets/candles plus the execution engine's
bot_* state tables). Every bot_* table may not exist yet — the execution
engine creates them — so all reads degrade to empty results.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kalshi_bot.config import DB_PATH, PROJECT_ROOT, get_settings
from kalshi_bot.execution import state as execution_state
from kalshi_bot.execution.external_validation import validation_summary
from kalshi_bot.execution.shadow import shadow_performance, shadow_research_report
from kalshi_bot.execution.audit import trade_outcome_audit
STATIC_DIR = Path(__file__).resolve().parent / "static"
BACKTEST_DIR = PROJECT_ROOT / "data" / "backtests"

BOT_STATUS_SCHEMA = "CREATE TABLE IF NOT EXISTS bot_status (key TEXT PRIMARY KEY, value TEXT)"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _query(db_path: Path, sql: str, params: tuple = ()) -> list[dict]:
    """Run a read query; a missing table yields [] instead of an error."""
    conn = _connect(db_path)
    try:
        return [dict(r) for r in conn.execute(sql, params)]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


class KillSwitchBody(BaseModel):
    on: bool


class SportsComboLegInput(BaseModel):
    ticker: str
    side: str


class SportsComboRequest(BaseModel):
    legs: list[SportsComboLegInput] = Field(min_length=2, max_length=100)
    stake: float = Field(gt=0)
    entry_price: float | None = Field(default=None, gt=0, lt=1)
    strategy: str = "sports_combo"


def create_app(db_path: Path | None = None) -> FastAPI:
    db = db_path or DB_PATH
    app = FastAPI(title="Kalshi Bot Dashboard")

    @app.get("/api/status")
    def api_status() -> dict:
        rows = _query(db, "SELECT key, value FROM bot_status")
        status = {r["key"]: r["value"] for r in rows}
        return {
            "status": status,
            "trading_mode": "paper",
            "risk_limits": {
                "starting_balance": 1000.0,
                "protected_reserve_rate": 0.20,
                "per_trade_rate": 0.03,
                "total_open_rate": 0.10,
                "daily_loss_rate": 0.10,
            },
            "server_time": dt.datetime.now(dt.UTC).isoformat(),
        }

    @app.get("/api/positions")
    def api_positions(mode: str | None = None) -> dict:
        where, params = "", ()
        if mode:
            where, params = "WHERE p.mode = ?", (mode,)
        rows = _query(
            db,
            f"""SELECT p.ticker, p.mode, p.contracts, p.avg_price, p.strategy,
                       p.updated_at, m.last_price, m.title, m.close_time
                FROM bot_positions p LEFT JOIN markets m ON m.ticker = p.ticker
                {where} ORDER BY p.updated_at DESC""",
            params,
        )
        for r in rows:
            last, avg, n = r.get("last_price"), r.get("avg_price"), r.get("contracts") or 0
            r["unrealized_pnl"] = (
                round(n * (last - avg), 4) if last is not None and avg is not None else None
            )
        return {"positions": rows}

    @app.get("/api/upcoming-markets")
    def api_upcoming_markets(limit: int = 100) -> dict:
        now = dt.datetime.now(dt.UTC).isoformat()
        rows = _query(
            db,
            "SELECT ticker,event_ticker,series_ticker,title,open_time,close_time,status,first_seen_at,last_seen_at "
            "FROM bot_upcoming_markets WHERE opened_at IS NULL AND "
            "(status IN ('unopened','initialized','pending') OR open_time>=?) "
            "ORDER BY open_time LIMIT ?",
            (now, max(1, min(limit, 500))),
        )
        return {"watchlist": rows, "count": len(rows), "paper_only": True}

    @app.get("/api/shadow-performance")
    def api_shadow_performance() -> dict:
        conn = _connect(db)
        try:
            try:
                strategies = shadow_performance(conn)
                validation = validation_summary(conn)
                research = shadow_research_report(conn)
                executed_audit = trade_outcome_audit(conn)
            except sqlite3.OperationalError:
                strategies, validation, research, executed_audit = [], [], {}, {}
            return {"strategies": strategies, "external_validation": validation,
                    "deduplicated_research": research,
                    "executed_trade_audit": executed_audit, "paper_only": True}
        finally:
            conn.close()

    @app.get("/api/fills")
    def api_fills(mode: str | None = None, limit: int = 50) -> dict:
        where, params = "", ()
        if mode:
            where, params = "WHERE mode = ?", (mode,)
        rows = _query(
            db,
            f"""SELECT id, ts, mode, strategy, ticker, side, contracts, price, fee, order_id
                FROM bot_fills {where} ORDER BY ts DESC LIMIT ?""",
            (*params, max(1, min(limit, 500))),
        )
        return {"fills": rows}

    @app.get("/api/signals")
    def api_signals(limit: int = 50) -> dict:
        rows = _query(
            db,
            """SELECT id, ts, strategy, ticker, side, contracts, fair_value,
                      market_price, reason, acted
               FROM bot_signals ORDER BY ts DESC LIMIT ?""",
            (max(1, min(limit, 500)),),
        )
        return {"signals": rows}

    @app.get("/api/equity")
    def api_equity(mode: str | None = None) -> dict:
        where, params = "", ()
        if mode:
            where, params = "WHERE mode = ?", (mode,)
        rows = _query(
            db,
            f"""SELECT ts, mode, cash, exposure, equity
                FROM bot_equity {where} ORDER BY ts ASC""",
            params,
        )
        return {"equity": rows}

    @app.get("/api/performance")
    def api_performance() -> dict:
        outcomes = _query(
            db,
            "SELECT strategy,outcome,realized_pnl,fees,ts,ticker "
            "FROM bot_trade_outcomes WHERE mode='paper' ORDER BY id",
        )
        by_strategy: dict[str, dict] = {}
        for row in outcomes:
            item = by_strategy.setdefault(row["strategy"], {
                "trades": 0, "wins": 0, "losses": 0, "net_pnl": 0.0, "fees": 0.0,
            })
            item["trades"] += 1
            item["wins"] += int(row["realized_pnl"] > 0)
            item["losses"] += int(row["realized_pnl"] < 0)
            item["net_pnl"] += float(row["realized_pnl"] or 0)
            item["fees"] += float(row["fees"] or 0)
        trades = len(outcomes)
        net_pnl = sum(float(row["realized_pnl"] or 0) for row in outcomes)
        fees = _query(db, "SELECT COALESCE(SUM(fee),0) AS fees FROM bot_fills WHERE mode='paper'")
        latest = _query(db, "SELECT ts,cash,exposure,equity FROM bot_equity WHERE mode='paper' ORDER BY ts DESC,rowid DESC LIMIT 1")
        counts = _query(db, "SELECT value FROM bot_status WHERE key='market_counts'")
        combo_runs = _query(
            db,
            "SELECT n_legs,strategy,COUNT(*) AS runs,SUM(CASE WHEN outcome='win' THEN 1 ELSE 0 END) AS wins," 
            "SUM(CASE WHEN outcome='loss' THEN 1 ELSE 0 END) AS losses,"
            "SUM(COALESCE(realized_pnl,0)) AS net_pnl,SUM(fees) AS fees "
            "FROM bot_sports_combo_runs WHERE status='completed' GROUP BY n_legs,strategy ORDER BY n_legs,strategy",
        )
        combo_history = _query(
            db,
            "SELECT id,created_at,strategy,n_legs,stake,entry_price,status,outcome,realized_pnl,fees,calc_json "
            "FROM bot_sports_combo_runs ORDER BY id DESC LIMIT 100",
        )
        return {
            "mode": "paper",
            "completed_trades": trades,
            "wins": sum(int(row["realized_pnl"] > 0) for row in outcomes),
            "losses": sum(int(row["realized_pnl"] < 0) for row in outcomes),
            "win_rate": (sum(int(row["realized_pnl"] > 0) for row in outcomes) / trades) if trades else None,
            "net_realized_pnl": net_pnl,
            "recorded_fees": float(fees[0]["fees"] or 0) if fees else 0.0,
            "latest_equity": latest[0] if latest else None,
            "strategy_breakdown": by_strategy,
            "markets_scanned": json.loads(counts[0]["value"]) if counts else {},
            "trade_history": outcomes[-100:],
            "sports_combo_performance": combo_runs,
            "sports_combo_history": combo_history,
        }

    @app.get("/api/diagnostics")
    def api_diagnostics() -> dict:
        """Expose compact scanner, learning, daily, and accounting reports."""
        keys = (
            "paper_cycle_diagnostics", "incremental_market_discovery",
            "market_discovery_report", "paper_daily_report_latest",
            "adaptive_market_model", "adaptive_market_model_training",
            "paper_accounting_diagnostics", "paper_position_monitor",
            "settlement_worker_metrics", "paper_settlement_progress",
            "settlement_step_status", "settlement_step_error",
        )
        rows = _query(db, "SELECT key,value FROM bot_status WHERE key IN (%s)" % ",".join("?" for _ in keys), keys)
        result = {}
        for row in rows:
            try:
                result[row["key"]] = json.loads(row["value"] or "null")
            except (TypeError, ValueError):
                result[row["key"]] = row["value"]
        return {"paper_only": True, "diagnostics": result}

    @app.get("/api/sports/references")
    def api_sports_references(limit: int = 100) -> dict:
        rows = _query(
            db,
            "SELECT s.* FROM bot_sports_reference_snapshots s "
            "JOIN (SELECT ticker,MAX(id) AS id FROM bot_sports_reference_snapshots GROUP BY ticker) latest "
            "ON latest.id=s.id ORDER BY s.observed_at DESC LIMIT ?",
            (max(1, min(limit, 500)),),
        )
        for row in rows:
            row["bookmakers"] = json.loads(row["bookmakers"] or "[]")
            row["reference"] = json.loads(row["raw_json"] or "{}")
            try:
                age = (dt.datetime.now(dt.UTC) - dt.datetime.fromisoformat(row["observed_at"].replace("Z", "+00:00"))).total_seconds()
            except (TypeError, ValueError):
                age = None
            row["age_seconds"] = max(0, int(age)) if age is not None else None
            row["is_stale"] = age is None or age > 900
            del row["raw_json"]
        usage = _query(db, "SELECT usage_day,credits_used FROM bot_sports_api_usage ORDER BY usage_day DESC LIMIT 1")
        return {"references": rows, "latest_api_usage": usage[0] if usage else None}

    @app.get("/api/data-sources")
    def api_data_sources() -> dict:
        """Report persisted connection checks separately from configured keys."""
        health = _query(db, "SELECT source,checked_at,status,detail FROM bot_external_source_health ORDER BY source")
        checked = {row["source"]: row for row in health}
        public_sources = ["coinbase:BTC", "coinbase:ETH", "kraken:BTC", "kraken:ETH",
                          "binance_us:BTC", "binance_us:ETH", "polymarket", "the_odds_api"]
        settings = get_settings()
        configured = {
            "the_odds_api": bool(settings.odds_api_key),
            "sportsdataio": bool(settings.sportsdataio_api_key),
        }
        return {
            "public_read_only_feeds": ["coinbase", "kraken", "binance_us", "polymarket"],
            "connection_checks": [checked.get(source, {
                "source": source, "checked_at": None, "status": "not_checked",
                "detail": "No live connection result has been recorded yet",
            }) for source in public_sources],
            "configured_credentials": configured,
            "sports_availability": {
                "status": "not_connected",
                "required_for_injuries_lineups_and_player_availability": "authorized sports data feed and supported API key",
                "note": "No injury, lineup, minutes restriction, fatigue, or player availability claims are used without a real authorized feed.",
            },
        }

    @app.get("/api/sports/combos/listed")
    def api_sports_combos_listed(limit: int = 100) -> dict:
        rows = _query(
            db,
            "SELECT ticker,selected_legs_json,yes_bid,yes_ask,updated_at "
            "FROM bot_kalshi_combo_markets ORDER BY updated_at DESC LIMIT ?",
            (max(1, min(limit, 500)),),
        )
        for row in rows:
            row["selected_legs"] = json.loads(row.pop("selected_legs_json"))
        return {"listed_combo_markets": rows}

    @app.get("/api/sports/combos/performance")
    def api_sports_combo_performance() -> dict:
        breakdown = _query(
            db,
            "SELECT n_legs,strategy,COUNT(*) AS runs,"
            "SUM(CASE WHEN outcome='win' THEN 1 ELSE 0 END) AS wins,"
            "SUM(CASE WHEN outcome='loss' THEN 1 ELSE 0 END) AS losses,"
            "SUM(COALESCE(realized_pnl,0)) AS net_pnl,SUM(fees) AS fees "
            "FROM bot_sports_combo_runs WHERE status='completed' GROUP BY n_legs,strategy ORDER BY n_legs,strategy",
        )
        return {"performance_by_legs_and_strategy": breakdown}

    @app.post("/api/sports/combos/simulate")
    def api_sports_combo_simulate(body: SportsComboRequest) -> dict:
        del body
        raise HTTPException(status_code=410, detail="New sports combo simulations are disabled")

    @app.post("/api/sports/combos/compare")
    def api_sports_combo_compare(body: SportsComboRequest) -> dict:
        del body
        raise HTTPException(status_code=410, detail="Sports combo strategy analysis is disabled")

    @app.get("/api/markets")
    def api_markets(series: str | None = None, status: str | None = None) -> dict:
        clauses, params = [], []
        if series:
            clauses.append("series_ticker = ?")
            params.append(series)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = _query(
            db,
            f"""SELECT ticker, series_ticker, title, subtitle, status, result,
                       last_price, volume, open_interest, close_time
                FROM markets {where}
                ORDER BY series_ticker, close_time, ticker LIMIT 1000""",
            tuple(params),
        )
        return {"markets": rows}

    @app.get("/api/backtests")
    def api_backtests() -> dict:
        results = []
        if BACKTEST_DIR.is_dir():
            for f in sorted(BACKTEST_DIR.glob("*.json")):
                try:
                    payload = json.loads(f.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                results.append({"name": f.stem, "result": payload})
        return {"backtests": results}

    @app.post("/api/kill_switch")
    def api_kill_switch(body: KillSwitchBody) -> dict:
        value = "on" if body.on else "off"
        halt_reason = "manual via UI" if body.on else ""
        conn = _connect(db)
        try:
            conn.execute(BOT_STATUS_SCHEMA)
            conn.execute(
                "INSERT INTO bot_status (key, value) VALUES ('kill_switch', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (value,),
            )
            conn.execute(
                "INSERT INTO bot_status (key, value) VALUES ('halt_reason', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (halt_reason,),
            )
            if body.on:
                trigger_values = {
                    "kill_switch_triggered_at": dt.datetime.now(dt.UTC).isoformat(),
                    "kill_switch_trigger_type": "manual",
                }
                conn.executemany(
                    "INSERT INTO bot_status(key,value) VALUES(?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    list(trigger_values.items()),
                )
            conn.commit()
        except sqlite3.OperationalError as exc:
            raise HTTPException(status_code=500, detail=f"failed to write kill switch: {exc}")
        finally:
            conn.close()
        return {"kill_switch": value, "halt_reason": halt_reason}

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


app = create_app()


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Kalshi bot dashboard server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8420)
    args = ap.parse_args()
    uvicorn.run("kalshi_bot.ui.server:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
