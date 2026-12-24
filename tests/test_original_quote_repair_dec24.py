"""Regression coverage for fresh bounded Original-only scan batches."""
import asyncio
import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from kalshi_bot.config import Settings
from kalshi_bot.execution import state
from kalshi_bot.execution.engine import ExecutionEngine
from kalshi_bot.execution.paper import PaperExecutor
from kalshi_bot.strategies.base import MarketState
from kalshi_bot.execution.util import Book

class DelayedClient:
    base_url="paper"
    request_stats={"requests":0,"rate_limited":0,"retries":0}
    def __init__(self):
        self.calls=0; self.active=0; self.peak=0
    async def get_orderbook(self,ticker,depth=20):
        self.calls+=1;self.active+=1;self.peak=max(self.peak,self.active)
        try:
            await asyncio.sleep(.04)
            return {"orderbook_fp":{"yes_dollars":[["0.35","20"]],"no_dollars":[["0.64","20"]]}}
        finally:
            self.active-=1

class QuoteRepairTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.conn=state.connect(Path(self.tmp.name)/"test.db")
        self.client=DelayedClient()
        self.engine=ExecutionEngine(Settings(_env_file=None,trading_mode="paper"),"paper",[],["AUTO"],
              self.client,PaperExecutor(self.client,self.conn,starting_cash=1000),conn=self.conn,
              active_competition_engines=("original_champion",))
        self.seen=[]
        class Arena:
            def run(inner,markets,books,*args,**kwargs):
                self.seen.extend(markets)
                return {"engines":{"original_champion":{"entries":0}}}
        self.engine.competition=Arena()
        for i in range(10):
            ticker=f"KXSTOCK-QUOTE-{i:03}"
            self.engine.discovery.market_cache[ticker]={"ticker":ticker,"_paper_category":"Financials","_paper_market_type":"general"}
    def tearDown(self):
        self.conn.close();self.tmp.cleanup()

    async def test_bounded_overlap_keeps_first_fresh_quotes_until_review(self):
        with patch("kalshi_bot.execution.engine.CHAMPION_COPY_B_SHARED_QUOTE_MAX_AGE_SECONDS",.19), \
             patch("kalshi_bot.execution.engine.extract_market_features",return_value={}), \
             patch("kalshi_bot.execution.engine.predict_yes",return_value=None):
            self.assertEqual(await self.engine._scan_competition_engine_once("original_champion"),0)
        self.assertEqual(self.client.calls,10)
        self.assertGreater(self.client.peak,1)
        self.assertLessEqual(self.client.peak,4)
        self.assertEqual(len(self.seen),10)
        self.assertEqual(self.engine._original_coverage_metrics["last_scan_late_entry_gate_skips"],0)
        # Quote state must carry its observation time, not the earlier batch start.
        self.assertGreater(max(m.ts for m in self.seen),min(m.ts for m in self.seen))

    async def test_true_two_sided_coverage_counts_only_two_sided_markets(self):
        now=dt.datetime.now(dt.UTC)
        both=MarketState("KXSTOCK-BOTH",now,.35,.36,.35,meta={"_paper_category":"Financials"})
        one=MarketState("KXSTOCK-ONE",now,None,.36,.36,meta={"_paper_category":"Financials"})
        self.engine._mark_original_reviewed([both,one])
        self.assertEqual(len(self.engine._original_coverage_reviewed),2)
        self.assertEqual(set(self.engine._original_two_sided_reviewed),{both.ticker})

    async def test_recent_and_expired_quotes_still_fail_closed(self):
        from kalshi_bot.execution import engine
        now=dt.datetime.now(dt.UTC)
        m=MarketState("KXSTOCK-GUARD",now,.35,.36,.35,meta={"_paper_category":"Financials"})
        book=Book(bids=[(.35,10)],asks=[(.36,10)])
        self.engine._copy_b_shared_quotes[m.ticker]=(book,engine.time.monotonic()-40)
        self.assertEqual(self.engine._original_late_entry_skip_reason(m,book,engine.time.monotonic(),now),"quote_stale")
        self.engine._copy_b_shared_quotes[m.ticker]=(book,engine.time.monotonic())
        self.engine._original_recently_reviewed[m.ticker]=engine.time.monotonic()
        self.assertEqual(self.engine._original_late_entry_skip_reason(m,book,engine.time.monotonic(),now),"recently_reviewed")
        self.engine._original_recently_reviewed.clear()
        m.meta["close_time"]=(now-dt.timedelta(seconds=1)).isoformat()
        self.assertEqual(self.engine._original_late_entry_skip_reason(m,book,engine.time.monotonic(),now),"market_no_longer_open")


    async def test_expiry_shadow_fair_value_is_yes_probability_on_both_sides(self):
        from kalshi_bot.strategies.expiry_convergence import ExpiryConvergence
        from kalshi_bot.strategies.base import Context
        now=dt.datetime.now(dt.UTC)
        strategy=ExpiryConvergence(assumed_win_rate_margin=.04)
        for side,bid,ask in (("yes",.94,.95),("no",.05,.06)):
            with self.subTest(side=side):
                m=MarketState("KXEXPIRY-TEST",now,bid,ask,bid,
                              meta={"close_time":(now+dt.timedelta(hours=1)).isoformat()})
                signals=strategy.generate_signals(m,Context())
                self.assertEqual(len(signals),1)
                self.assertEqual(signals[0].side,side)
                self.assertAlmostEqual(signals[0].fair_value,.99 if side=="yes" else .01)
