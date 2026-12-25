"""Original-only regression tests; no exchange calls or funded ledger changes."""
import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kalshi_bot.data.collector import upsert_market
from kalshi_bot.execution import state, settle
from kalshi_bot.execution.competition import CompetitionArena, ORIGINAL_POSITION_CAP_DOLLARS
from kalshi_bot.execution.engine import _original_diverse_candidates
from kalshi_bot.execution.util import Book
from kalshi_bot.strategies.base import Context, MarketState


class OriginalRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.conn = state.connect(Path(self.tmp.name) / "paper.db")
        self.arena = CompetitionArena(self.conn, active_engines=("original_champion",))
        self.now = dt.datetime.now(dt.UTC)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def _market(self, ticker, *, expired=True):
        series = ticker.split("-", 1)[0]
        data = {"ticker": ticker, "series_ticker": series, "event_ticker": ticker,
                "status": "active", "title": "Financial test", "_paper_category": "Crypto",
                "_paper_market_type": "15_minute",
                "close_time": (self.now + dt.timedelta(minutes=-5 if expired else 10)).isoformat()}
        upsert_market(self.conn, data, series)
        self.conn.commit()
        return data

    def _experiment(self, ticker, side="yes", strategy="cross_market_candles"):
        self.conn.execute(
            "INSERT INTO bot_competition_experiments(engine,ticker,side,strategy,time_bucket,"
            "raw_fair_value_yes,learned_fair_value_yes,entry_quote,entry_fill_price,entry_fee,"
            "visible_contracts,created_at) VALUES(?,?,?,?,1,.8,.8,.55,.56,.02,10,?)",
            ("original_champion", ticker, side, strategy,
             (self.now-dt.timedelta(minutes=10)).isoformat()))
        self.conn.commit()

    async def test_experiment_only_market_gets_official_label_without_account_change(self):
        ticker = "KXBTC15M-TEST-1"
        data = self._market(ticker)
        self._experiment(ticker)
        self._experiment(ticker, "no")
        before = self.conn.execute("SELECT engine,cash,realized_net FROM bot_competition_accounts ORDER BY engine").fetchall()
        class Client:
            calls = []
            async def get_market(inner, requested):
                inner.calls.append(requested)
                return {**data, "ticker": requested, "status": "determined", "result": "yes"}
        client = Client()
        self.assertEqual(await settle.settle_open_positions(client, self.conn, "paper",
                                                             max_positions=1), [])
        self.assertEqual(client.calls, [ticker])
        rows = self.conn.execute("SELECT side,status,market_result,hold_net FROM bot_competition_experiments ORDER BY side").fetchall()
        self.assertEqual([(r[0],r[1],r[2]) for r in rows],
                         [("no","settled","yes"),("yes","settled","yes")])
        self.assertAlmostEqual(rows[0][3], -.58)
        self.assertAlmostEqual(rows[1][3], .42)
        await settle.settle_open_positions(client, self.conn, "paper", max_positions=1)
        self.assertEqual(client.calls, [ticker])
        after = self.conn.execute("SELECT engine,cash,realized_net FROM bot_competition_accounts ORDER BY engine").fetchall()
        self.assertEqual(before, after)

    async def test_active_market_not_looked_up_and_nonterminal_not_labeled(self):
        active = "KXBTC15M-ACTIVE-1"
        expired = "KXETH15M-EXPIRED-1"
        self._market(active, expired=False)
        data = self._market(expired)
        self._experiment(active)
        self._experiment(expired)
        self.assertEqual(settle._original_learning_queue(self.conn,self.now.timestamp()),[expired])
        class Client:
            calls = []
            async def get_market(inner, requested):
                inner.calls.append(requested)
                return {**data,"ticker":requested,"status":"active","result":"yes"}
        client = Client()
        await settle.settle_open_positions(client,self.conn,"paper",max_positions=1)
        self.assertEqual(client.calls,[expired])
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM bot_competition_experiments WHERE status='settled'").fetchone()[0],0)
        await settle.settle_open_positions(client,self.conn,"paper",max_positions=1)
        self.assertEqual(client.calls,[expired])

    async def test_feature_only_queue_covers_every_direct_crypto_series(self):
        from kalshi_bot.execution.intelligence import record_feature_sample
        from kalshi_bot.strategies.cross_market_candles import DIRECTIONAL_CRYPTO_15M_SERIES
        expected = {series + "-FEATURE-1" for series in DIRECTIONAL_CRYPTO_15M_SERIES}
        for ticker in sorted(expected | {"KXCRYPTOLEAD15M-FEATURE-1", "KXBTC15M-ACTIVE-2"}):
            self._market(ticker, expired=ticker != "KXBTC15M-ACTIVE-2")
            record_feature_sample(self.conn, ticker, {"observation_allowed": True},
                                  self.now.isoformat())
        self.assertEqual(set(settle._original_learning_queue(self.conn, self.now.timestamp())), expected)
        before = self.conn.execute("SELECT engine,cash,realized_net FROM bot_competition_accounts ORDER BY engine").fetchall()
        class Client:
            async def get_market(inner, ticker):
                return {"ticker": ticker, "status": "determined", "result": "no"}
        await settle.settle_open_positions(Client(), self.conn, "paper", max_positions=12)
        labeled = self.conn.execute("SELECT ticker FROM bot_market_feature_samples WHERE result='no'").fetchall()
        self.assertEqual({row[0] for row in labeled}, expected)
        after = self.conn.execute("SELECT engine,cash,realized_net FROM bot_competition_accounts ORDER BY engine").fetchall()
        self.assertEqual(before, after)

    async def test_scanner_diversifies_without_expanding_budget_and_keeps_crypto_priority(self):
        markets = [{"ticker": f"KXBTC-TEST-{i}", "series_ticker": "KXBTC", "_paper_category": "Crypto",
                    "yes_bid_dollars": "0.00", "yes_ask_dollars": "0.01"} for i in range(30)]
        markets += [{"ticker": f"{series}-TEST-0", "series_ticker": series, "_paper_category":"Financials",
                    "yes_bid_dollars": "0.59", "yes_ask_dollars": "0.61"}
                    for series in ("KXSTOCK", "KXWTI", "KXEUR")]
        direct = {"ticker":"KXBTC15M-TEST-0","_paper_category":"Crypto",
                  "_paper_market_type":"15_minute"}
        markets.append(direct)
        chosen = _original_diverse_candidates(markets, 5)
        self.assertEqual(len(chosen),5)
        self.assertEqual(chosen[0],direct)
        self.assertEqual(len({m.get("series_ticker",m["ticker"].split("-")[0]) for m in chosen}),5)
        self.assertEqual(_original_diverse_candidates(markets,0),[])

    async def test_qualified_validated_early_signal_reaches_real_paper_ledger_and_settles(self):
        ticker = "KXBTC15M-ENTRY-1"
        data = self._market(ticker, expired=False)
        data["_paper_intelligence"] = {
            "entry_allowed": True, "underlying_asset":"BTC", "spot_threshold_distance_pct": .001,
            "spot_momentum_1m": .001, "spot_momentum_2m": .002, "spot_momentum_4m": .003,
            "realized_volatility": .08, "active_model_yes_probability": .84,
        }
        book=Book(bids=[(.59,40)],asks=[(.60,40)])
        market=MarketState(ticker,self.now,.59,.60,.595,meta=data)
        # The model is injected solely to exercise a genuinely eligible
        # execution path; this is NOT evidence that current market data validates it.
        with patch("kalshi_bot.execution.competition.predict_yes",return_value=.84):
            result=self.arena.run([market],{ticker:book},Context(),[],{"validated":True},
                                  engine_names=("original_champion",),include_audits=False)
        self.assertEqual(result["engines"]["original_champion"]["entries"],1)
        trade=self.conn.execute("SELECT side,contracts,entry_price,entry_fee,strategy FROM bot_competition_trades WHERE ticker=?",(ticker,)).fetchone()
        self.assertEqual(trade[0],"yes")
        self.assertEqual(trade[4],"early_underlying_momentum")
        self.assertLessEqual(trade[1]*trade[2]+trade[3],ORIGINAL_POSITION_CAP_DOLLARS)
        self.arena._settle_ticker(ticker,"yes")
        after=self.conn.execute("SELECT status,realized_net FROM bot_competition_trades WHERE ticker=?",(ticker,)).fetchone()
        self.assertEqual(after[0],"closed")
        self.assertGreater(after[1],0)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM bot_competition_trades WHERE engine!='original_champion'").fetchone()[0],0)

    async def test_disabled_model_does_not_force_an_early_entry(self):
        ticker="KXBTC15M-NOMODEL-1"
        data=self._market(ticker,expired=False)
        data["_paper_intelligence"]={"entry_allowed":True,"underlying_asset":"BTC",
            "spot_threshold_distance_pct":.001,"spot_momentum_1m":.001,"spot_momentum_2m":.002}
        book=Book(bids=[(.59,40)],asks=[(.60,40)])
        market=MarketState(ticker,self.now,.59,.60,.595,meta=data)
        self.arena.run([market],{ticker:book},Context(),[],{"validated":True,"live_eligible":False},
                       engine_names=("original_champion",),include_audits=False)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM bot_competition_trades").fetchone()[0],0)

    async def test_disabled_retained_model_records_hypothetical_outcomes_only(self):
        import math
        ticker="KXBTC15M-SHADOW-1"
        data=self._market(ticker,expired=False)
        data["_paper_intelligence"]={"entry_allowed":True,"mid":.60,"underlying_asset":"BTC",
            "spot_threshold_distance_pct":.001,"spot_momentum_1m":.001,"spot_momentum_2m":.002}
        model={"validated":True,"live_eligible":False,"feature_names":["mid"],
               "means":[0.0],"scales":[1.0],"weights":[0.0],"bias":math.log(.84/.16)}
        market=MarketState(ticker,self.now,.59,.60,.595,meta=data)
        report=self.arena.run([market],{ticker:Book(bids=[(.59,40)],asks=[(.60,40)])},
                              Context(),[],model,engine_names=("original_champion",),include_audits=False)
        self.assertEqual(report["engines"]["original_champion"]["entries"],0)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM bot_competition_trades").fetchone()[0],0)
        rows=self.conn.execute("SELECT side,status FROM bot_competition_experiments WHERE strategy='early_underlying_momentum' ORDER BY side").fetchall()
        self.assertEqual([tuple(r) for r in rows],[("no","pending"),("yes","pending")])

    async def test_direct_15m_can_read_new_minute_without_discarding_staleness_guard(self):
        import time
        from kalshi_bot.config import Settings
        from kalshi_bot.execution.engine import ExecutionEngine, _contract_threshold
        from kalshi_bot.execution.paper import PaperExecutor
        ticker="KXBTC15M-CANDLE-1"
        data=self._market(ticker,expired=False)
        data.update(strike_type="greater",floor_strike=87559.25)
        self.assertEqual(_contract_threshold(data),87559.25)
        class Client:
            base_url="paper"
        client=Client()
        engine=ExecutionEngine(Settings(_env_file=None,trading_mode="paper"),"paper",[],["AUTO"],
                               client,PaperExecutor(client,self.conn,starting_cash=1000),conn=self.conn,
                               active_competition_engines=("original_champion",))
        market=MarketState(ticker,self.now,.59,.60,.595,meta=data)
        book=Book(bids=[(.59,40)],asks=[(.60,40)])
        clock=time.monotonic()
        engine._original_recently_reviewed[ticker]=clock-61
        engine._copy_b_shared_quotes[ticker]=(book,clock)
        self.assertIsNone(engine._original_late_entry_skip_reason(market,book,clock,self.now))
        engine._copy_b_shared_quotes[ticker]=(book,clock-16)
        self.assertEqual(engine._original_late_entry_skip_reason(market,book,clock,self.now),"quote_stale")

    async def test_qualified_no_signal_can_enter_independently(self):
        ticker="KXETH15M-NO-1"
        data=self._market(ticker,expired=False)
        data["_paper_intelligence"]={"entry_allowed":True,"underlying_asset":"ETH",
            "spot_threshold_distance_pct":-.001,"spot_momentum_1m":-.001,"spot_momentum_2m":-.002,
            "realized_volatility":.08}
        book=Book(bids=[(.40,40)],asks=[(.41,40)])
        market=MarketState(ticker,self.now,.40,.41,.405,meta=data)
        with patch("kalshi_bot.execution.competition.predict_yes",return_value=.16):
            result=self.arena.run([market],{ticker:book},Context(),[],{"validated":True},
                                  engine_names=("original_champion",),include_audits=False)
        self.assertEqual(result["engines"]["original_champion"]["entries"],1)
        self.assertEqual(self.conn.execute("SELECT side FROM bot_competition_trades").fetchone()[0],"no")
        self.arena._settle_ticker(ticker,"no")
        self.assertGreater(self.conn.execute("SELECT realized_net FROM bot_competition_trades").fetchone()[0],0)
