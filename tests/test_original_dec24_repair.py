"""Offline synthetic integration tests; use isolated temporary SQLite accounts."""
import datetime as dt
import tempfile
import unittest
from pathlib import Path
from kalshi_bot.execution import state
from kalshi_bot.execution.competition import CompetitionArena
from kalshi_bot.execution.util import Book
from kalshi_bot.strategies.base import Context, MarketState, Signal, Strategy

class Candidate(Strategy):
    name = "test_original_repair"
    def __init__(self, contracts=10, side="yes"):
        self.contracts = contracts
        self.side = side
    def generate_signals(self, market, ctx):
        if ctx.positions.get(market.ticker):
            return []
        return [Signal(market.ticker, self.side, self.contracts, .8 if self.side == "yes" else .2, reason="synthetic", strategy=self.name)]

def market():
    now = dt.datetime.now(dt.UTC)
    return MarketState(ticker="KXTEST-EVENT", ts=now, yes_bid=.35, yes_ask=.36, last=.35,
                       volume=100, meta={"event_ticker":"KXTEST-EVENT","_paper_category":"Financials",
                        "_paper_duration_bucket":"under_1h", "close_time":(now+dt.timedelta(minutes=30)).isoformat()})

class OriginalExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = state.connect(Path(self.tmp.name)/"synthetic.db")
        self.arena = CompetitionArena(self.db, active_engines=("original_champion",))
        self.m = market()
    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()
    def cycle(self, book, strategy=None):
        return self.arena.run([self.m], {self.m.ticker: book} if book is not None else {},
            Context(), [strategy or Candidate()], None, engine_names=("original_champion",), include_audits=False)
    def account(self):
        return self.db.execute("SELECT cash,realized_net FROM bot_competition_accounts WHERE engine='original_champion'").fetchone()
    def trades(self):
        return self.db.execute("SELECT contracts,entry_price,entry_fee,status,realized_net,exit_fee FROM bot_competition_trades WHERE engine='original_champion' AND strategy=?", (Candidate.name,)).fetchall()
    def test_global_fee_inclusive_cap(self):
        self.cycle(Book(bids=[(.35,100)],asks=[(.36,1),(.37,100)]), Candidate(1000))
        n,p,f,*_=self.trades()[0]
        self.assertGreater(n,10)
        self.assertLessEqual(n*p+f,10.000000001)
        self.assertAlmostEqual(self.account()[0],1000-n*p-f)
    def test_official_settlement_no_book(self):
        self.cycle(Book(bids=[(.35,100)],asks=[(.36,100)]))
        n,p,f,*_=self.trades()[0]
        self.m.meta.update(status="settled",result="yes")
        self.cycle(None)
        n,p,f,status,net,exit_fee=self.trades()[0]
        self.assertEqual(status,"closed")
        self.assertAlmostEqual(net,n*(1-p)-f)
        self.assertEqual(exit_fee,0)
        self.assertAlmostEqual(self.account()[0],1000+net)
    def test_no_same_cycle_reentry(self):
        self.cycle(Book(bids=[(.35,100)],asks=[(.36,100)]))
        self.assertEqual(len(self.trades()),1)
        self.m.yes_bid,self.m.yes_ask,self.m.last=.20,.21,.20
        self.m.ts+=dt.timedelta(minutes=5)
        r=self.cycle(Book(bids=[(.20,100)],asks=[(.21,100)]))
        self.assertEqual(len(self.trades()),1)
        self.assertEqual(self.trades()[0][3],"closed")
        self.assertGreaterEqual(r["engines"]["original_champion"]["reason_counts"].get("original_position_closed_this_cycle",0),1)
    def test_immediate_stop_not_entered(self):
        self.cycle(Book(bids=[(.35,100)],asks=[(.36,1),(.40,20)]), Candidate())
        self.assertEqual(len(self.trades()),0)
        reason=self.db.execute("SELECT reason FROM bot_competition_decisions WHERE strategy=? AND side='yes'",(Candidate.name,)).fetchone()[0]
        self.assertEqual(reason,"original_entry_already_at_dynamic_stop")
        self.assertEqual(self.account()[0],1000)
    def test_unresolved_position_without_book_stays_open(self):
        self.cycle(Book(bids=[(.35,100)],asks=[(.36,100)]))
        cash=self.account()[0]
        self.cycle(None)
        self.assertEqual(self.trades()[0][3],"open")
        self.assertEqual(self.account()[0],cash)
    def test_new_sports_entries_remain_disabled(self):
        self.m.ticker="KXNBAGAME-TEST-EVENT"
        self.m.meta.update(event_ticker=self.m.ticker,series_ticker="KXNBAGAME",_paper_category="Sports")
        self.cycle(Book(bids=[(.35,100)],asks=[(.36,100)]))
        self.assertEqual(len(self.trades()),0)
        self.assertEqual(self.account()[0],1000)
    def test_trailing_profit_closes_without_immediate_reentry(self):
        self.cycle(Book(bids=[(.35,100)],asks=[(.36,100)]))
        self.m.ts+=dt.timedelta(minutes=1)
        self.m.yes_bid,self.m.yes_ask,self.m.last=.60,.61,.60
        self.cycle(Book(bids=[(.60,100)],asks=[(.61,100)]))
        self.assertEqual(self.trades()[0][3],"open")
        self.m.ts+=dt.timedelta(minutes=1)
        self.m.yes_bid,self.m.yes_ask,self.m.last=.48,.49,.48
        self.cycle(Book(bids=[(.48,100)],asks=[(.49,100)]))
        n,p,f,status,net,exit_fee=self.trades()[0]
        self.assertEqual(status,"closed")
        self.assertGreater(net,0)
        self.assertEqual(len(self.trades()),1)
        self.assertAlmostEqual(self.account()[0],1000+net)
    def test_negative_holdout_not_promoted(self):
        start=dt.datetime.now(dt.UTC)-dt.timedelta(days=60)
        for i in range(40):
            observed=start+dt.timedelta(days=i)
            price=.75 if 28<=i<34 else .55
            self.db.execute("INSERT INTO bot_competition_experiments (engine,ticker,side,strategy,event_ticker,time_bucket,raw_fair_value_yes,learned_fair_value_yes,entry_fill_price,entry_fee,visible_contracts,hold_net,market_result,status,created_at,resolved_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
              ("original_champion",f"TEST-{i}","yes","test_calibration",f"EVENT-{i}",i,.8,.8,price,.01,10,-price-.01,"no","settled",observed.isoformat(),(observed+dt.timedelta(hours=1)).isoformat()))
        self.db.commit()
        p,report=self.arena._unified_shadow_calibration("test_calibration","NEW",.8)
        self.assertGreater(report["holdout_brier_gain"],.005)
        self.assertGreater(report["updated_holdout_net"],report["frozen_holdout_net"])
        self.assertLess(report["updated_holdout_net"],0)
        self.assertFalse(report["active"])
        self.assertEqual(p,.8)
    def test_qualified_no_entry_and_loss_settlement(self):
        self.m.yes_bid,self.m.yes_ask,self.m.last=.64,.65,.65
        self.cycle(Book(bids=[(.64,100)],asks=[(.65,100)]),Candidate(10,"no"))
        n,p,f,*_=self.trades()[0]
        self.assertLessEqual(n*p+f,10.000000001)
        self.m.meta.update(status="settled",result="yes")
        self.cycle(None,Candidate(10,"no"))
        n,p,f,status,net,exit_fee=self.trades()[0]
        self.assertEqual(status,"closed")
        self.assertAlmostEqual(net,-n*p-f)
        self.assertAlmostEqual(self.account()[0],1000+net)
if __name__=="__main__":
    unittest.main()
