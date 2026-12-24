"""Original-only candle collection and research regression tests (stdlib)."""
import datetime as dt
import tempfile
import unittest
from pathlib import Path
from kalshi_bot.execution import state
from kalshi_bot.execution.competition import CompetitionArena
from kalshi_bot.execution.engine import _original_candle_lane
from kalshi_bot.execution.util import Book
from kalshi_bot.strategies.base import Context, MarketState
from kalshi_bot.strategies import cross_market_candles as candles

def market(series, suffix="00"):
    return {"ticker": f"{series}-26DEC241500-{suffix}", "series_ticker": series,
            "event_ticker": f"{series}-26DEC241500", "_paper_market_type": "15_minute",
            "_paper_category": "Crypto"}

class CandleRepairTests(unittest.TestCase):
    def test_benchmark_pair_keeps_slots_amid_older_leader_contracts(self):
        core = [market("KXBTC15M"), market("KXETH15M")]
        rivals = [market("KXCRYPTOLEAD15M", str(i)) for i in range(16)]
        others = [market("KXSOL15M"), market("KXZEC15M")]
        attempted = {m["ticker"]: 0 for m in rivals + others}
        attempted.update({m["ticker"]: 100 for m in core})
        sampled = dict(attempted)
        lane = _original_candle_lane(rivals + others + core, attempted, sampled, 161, 4)
        self.assertEqual(len(lane), 4)
        self.assertEqual(set(m["series_ticker"] for m in lane),
                         {"KXBTC15M", "KXETH15M", "KXSOL15M", "KXZEC15M"})

    def test_failed_quote_retry_still_enforced(self):
        btc, eth = market("KXBTC15M"), market("KXETH15M")
        attempted = {btc["ticker"]: 100, eth["ticker"]: 100}
        sampled = {eth["ticker"]: 100}
        self.assertEqual(_original_candle_lane([btc, eth], attempted, sampled, 161, 4), [eth])
        self.assertIn(btc, _original_candle_lane([btc, eth], attempted, sampled, 221, 4))

    def fixture(self, side="yes", include_peer=True, include_leader=True):
        now = dt.datetime.now(dt.UTC)
        minute = int(now.timestamp()) // 60 * 60
        btc, eth, leader = market("KXBTC15M"), market("KXETH15M"), market("KXCRYPTOLEAD15M")
        def bars(m, values):
            return [{**m, "end_ts": minute + offset, "close": val}
                    for offset, val in zip((-300,-180,-60), values)]
        own = (.50,.55,.61) if side=="yes" else (.50,.45,.39)
        peer = (.50,.51,.54) if side=="yes" else (.50,.49,.46)
        unrelated = (.80,.60,.30) if side=="yes" else (.20,.40,.70)
        history = {btc["ticker"]:bars(btc,own)}
        if include_peer: history[eth["ticker"]] = bars(eth,peer)
        if include_leader: history[leader["ticker"]] = bars(leader,unrelated)
        px = (.59,.60) if side=="yes" else (.40,.41)
        m = MarketState(ticker=btc["ticker"], ts=now, yes_bid=px[0], yes_ask=px[1],
                        last=sum(px)/2, meta={**btc, "close_time": (now+dt.timedelta(minutes=10)).isoformat()})
        return m, Context(market_candles=history), Book(bids=[(px[0],100)],asks=[(px[1],100)])

    def test_same_interval_leader_does_not_poison_directional_peers(self):
        cls = getattr(candles,"CrossMarketCandleEarlyResearch")
        for side in ("yes","no"):
            m, ctx, book = self.fixture(side)
            self.assertEqual([s.side for s in cls().generate_signals(m,ctx)],[side])
            m, ctx, book = self.fixture(side,include_peer=False)
            self.assertEqual(cls().generate_signals(m,ctx),[])

    def test_different_intervals_and_stale_bars_do_not_supply_evidence(self):
        cls = getattr(candles,"CrossMarketCandleEarlyResearch")
        m, ctx, book = self.fixture(include_leader=False)
        peer = next(k for k in ctx.market_candles if k != m.ticker)
        rows = ctx.market_candles.pop(peer)
        ctx.market_candles[peer.replace("241500", "241515")] = rows
        self.assertEqual(cls().generate_signals(m,ctx),[])
        m, ctx, book = self.fixture(include_leader=False)
        peer = next(k for k in ctx.market_candles if k != m.ticker)
        for row in ctx.market_candles[peer]:
            row["end_ts"] -= 180
        self.assertEqual(cls().generate_signals(m,ctx),[])

    def test_shadow_does_not_expand_funded_fee_gate(self):
        cls = getattr(candles,"CrossMarketCandleEarlyResearch")
        m,ctx,book = self.fixture(include_leader=False)
        original = candles.CrossMarketCandles()
        original.exact_lookback = True
        self.assertEqual(original.generate_signals(m,ctx),[])
        self.assertEqual([s.side for s in cls().generate_signals(m,ctx)],["yes"])
        m.yes_bid, m.yes_ask = .81, .82
        self.assertEqual(cls().generate_signals(m,ctx),[])

    def test_research_is_original_only_and_never_in_funded_set(self):
        cls = getattr(candles,"CrossMarketCandleEarlyResearch")
        funded = CompetitionArena.strategy_sets([cls()])
        self.assertTrue(all(s.name != cls.name for ss in funded.values() for s in ss))
        shadows = CompetitionArena.experimental_strategy_sets(funded)
        self.assertEqual([e for e,ss in shadows.items() if any(s.name==cls.name for s in ss)], ["original_champion"])

    def test_research_records_experiment_without_trade_or_balance_change(self):
        cls = getattr(candles,"CrossMarketCandleEarlyResearch")
        m, ctx, book = self.fixture()
        with tempfile.TemporaryDirectory() as d:
            conn=state.connect(Path(d)/"isolated.db")
            arena=CompetitionArena(conn,active_engines=("original_champion",))
            arena.run([m],{m.ticker:book},ctx,[cls()],None,engine_names=("original_champion",),include_audits=False)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM bot_competition_trades WHERE strategy=?",(cls.name,)).fetchone()[0],0)
            self.assertEqual(conn.execute("SELECT side FROM bot_competition_experiments WHERE strategy=?",(cls.name,)).fetchone()[0],"yes")
            self.assertEqual(conn.execute("SELECT cash FROM bot_competition_accounts WHERE engine='original_champion'").fetchone()[0],1000)
            conn.close()
