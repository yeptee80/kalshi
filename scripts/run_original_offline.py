"""Bounded public-data testing of Original using a new, isolated paper ledger.

Requires curl and project dependencies. No credentials or order endpoints.
Example: python -m scripts.run_original_offline --output ./offline-run --cycles 8
Resume ONLY a previous run created by this script with --resume.
The ledger starts at a simulated $1,000 and is not the original account.
"""
import argparse, datetime as dt, json, subprocess, urllib.parse, time, logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from kalshi_bot.execution import state
from kalshi_bot.execution.competition import CompetitionArena
from kalshi_bot.execution.util import parse_orderbook, market_accepts_entries
from kalshi_bot.execution.intelligence import extract_market_features
from kalshi_bot.strategies.base import Context,MarketState
from kalshi_bot.strategies.cross_market_candles import CrossMarketCandles
base="https://api.elections.kalshi.com/trade-api/v2"
series_list=["KXBTC15M","KXETH15M","KXZEC15M","KXSOL15M","KXXRP15M"]
RUN_MARKER = "isolated-original-public-paper-v1"
def get(path,params=None):
 url=base+path+("?"+urllib.parse.urlencode(params) if params else "")
 p=subprocess.run(["curl","-fsS","--max-time","12",url],capture_output=True,text=True)
 if p.returncode: raise RuntimeError(p.stderr[:160])
 return json.loads(p.stdout)
def f(o,k):
 v=o.get(k+"_dollars",o.get(k))
 return float(v) if v is not None else None
def collect(series):
 try:
  r=get("/markets",{"series_ticker":series,"status":"open","limit":10})
  m=next((m for m in r.get("markets",[]) if market_accepts_entries(m,dt.datetime.now(dt.UTC))),None)
  if not m:return {"series":series,"unavailable":"no open market"}
  start=int(dt.datetime.now(dt.UTC).timestamp())-900
  rows=get(f"/series/{series}/markets/{m['ticker']}/candlesticks",{"start_ts":start,"end_ts":int(dt.datetime.now(dt.UTC).timestamp())//60*60,"period_interval":1})["candlesticks"]
  raw=get(f"/markets/{m['ticker']}/orderbook",{"depth":20})
  return {"series":series,"market":m,"candles":rows,"book":raw,"observed":dt.datetime.now(dt.UTC).isoformat()}
 except Exception as e:return {"series":series,"error":str(e)}
def settle(ticker):
 try:
  m=get(f"/markets/{ticker}")["market"]
  return {"ticker":ticker,"market":m}
 except Exception as e:return {"ticker":ticker,"error":str(e)}
def normalize(c):
 m=c["market"];ticker=m["ticker"];observed=dt.datetime.fromisoformat(c["observed"]);book=parse_orderbook(c["book"])
 if not market_accepts_entries(m,dt.datetime.now(dt.UTC)) or book.empty:return None
 b=[]
 for row in c["candles"]:
  p=row["price"];ohlc={k:f(p,k) for k in ("open","high","low","close")}
  if any(v is None for v in ohlc.values()):continue
  t=int(row["end_period_ts"])
  if t>int(observed.timestamp())//60*60:continue
  b.append({**ohlc,"end_ts":t-60,"period_minutes":1,"event_ticker":m["event_ticker"],"series_ticker":c["series"]})
 b.sort(key=lambda x:x["end_ts"])
 remaining=(dt.datetime.fromisoformat(m["close_time"])-observed).total_seconds()/60
 features=extract_market_features(book,b,observed_at=observed.timestamp(),market_volume=float(m.get("volume_fp") or 0),remaining_minutes=remaining,category="crypto")
 meta={**m,"_paper_category":"Crypto","_paper_market_type":"15_minute","series_ticker":c["series"],"_paper_intelligence":features}
 return MarketState(ticker,observed,book.best_bid,book.best_ask,f(m,"last_price"),meta=meta),book,b
def ledger(conn):
 acc=dict(conn.execute("SELECT starting_cash,cash,realized_net,fees_paid FROM bot_competition_accounts WHERE engine='original_champion'").fetchone())
 trades=[dict(r) for r in conn.execute("SELECT ticker,side,contracts,entry_price,entry_fee,exit_price,exit_fee,realized_net,strategy,status,close_reason,opened_at,closed_at FROM bot_competition_trades WHERE engine='original_champion' ORDER BY id")]
 sh=[dict(r) for r in conn.execute("SELECT strategy,status,COUNT(*) AS observations,SUM(hold_net) AS net FROM bot_competition_experiments WHERE engine='original_champion' GROUP BY strategy,status")]
 settled=[t["realized_net"] for t in trades if t["status"]=="closed"]
 wins=[n for n in settled if n>0];losses=[n for n in settled if n<0]
 return {"account":acc,"trades":trades,"shadow":sh,"wins":len(wins),"losses":len(losses),"average_win":sum(wins)/len(wins) if wins else None,"average_loss":sum(losses)/len(losses) if losses else None}
def prepare_run(output: Path, resume: bool) -> tuple[int, dict[str, str]]:
    marker=output/"run-marker.txt"
    if not resume:
        output.mkdir(parents=True,exist_ok=False)
        marker.write_text(RUN_MARKER+"\n")
        return 0, {}
    if not marker.is_file() or marker.read_text().strip()!=RUN_MARKER:
        raise ValueError("Refusing to open anything other than an isolated run created by this script")
    database=output/"isolated-paper.db"
    if not database.is_file() or database.is_symlink() or output.is_symlink():
        raise ValueError("Missing or unsafe isolated paper ledger")
    cycles=output/"cycles.jsonl"
    cycle_zero=0
    seen={}
    if cycles.exists():
        for line in cycles.read_text().splitlines():
            cycle_zero=max(cycle_zero,int(json.loads(line)["cycle"]))
    for file in sorted(output.glob("capture-*.json")):
        for capture in json.loads(file.read_text()).get("captures",[]):
            m=capture.get("market")
            if m:
                seen[m["ticker"]]=m["close_time"]
    return cycle_zero,seen

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--output",type=Path,required=True)
 p.add_argument("--cycles",type=int,default=8)
 p.add_argument("--interval",type=float,default=20)
 p.add_argument("--resume",action="store_true")
 args=p.parse_args()
 if not 1<=args.cycles<=30 or not 10<=args.interval<=300:raise ValueError("bounded cycles/interval required")
 offset,seen=prepare_run(args.output,args.resume)
 conn=state.connect(args.output/"isolated-paper.db");arena=CompetitionArena(conn,active_engines=("original_champion",))
 logging.basicConfig(filename=args.output/"engine.log",level=logging.INFO)
 for index in range(offset+1,offset+args.cycles+1):
  start=time.monotonic()
  with ThreadPoolExecutor(max_workers=3) as ex: captures=list(ex.map(collect,series_list))
  states=[];books={};context={}
  for c in captures:
   if "market" not in c:continue
   m=c["market"];seen[m["ticker"]]=m["close_time"]
   n=normalize(c)
   if n:
    market,book,b=n;states.append(market);books[market.ticker]=book;context[market.ticker]=b
  # Check only expired, unsettled local positions/observations, never guess.
  pending={r[0] for r in conn.execute("SELECT DISTINCT ticker FROM bot_competition_experiments WHERE status='pending' UNION SELECT DISTINCT ticker FROM bot_competition_trades WHERE status='open'")}
  now=dt.datetime.now(dt.UTC)
  expired=sorted(t for t in pending if t in seen and dt.datetime.fromisoformat(seen[t])<=now)
  with ThreadPoolExecutor(max_workers=3) as ex: outcomes=list(ex.map(settle,expired))
  for o in outcomes:
   m=o.get("market")
   if m and str(m.get("result") or "").lower() in {"yes","no","void","scalar"}:
    states.append(MarketState(m["ticker"],dt.datetime.now(dt.UTC),None,None,None,meta=m))
  result=arena.run(states,books,Context(market_candles=context),[CrossMarketCandles()],None,
                   engine_names=("original_champion",),include_audits=False)
  captured={"cycle":index,"observed_at":dt.datetime.now(dt.UTC).isoformat(),"captures":captures,"official_checks":outcomes}
  (args.output/f"capture-{index:02d}.json").write_text(json.dumps(captured))
  report={"cycle":index,"markets":len(books),"candles":{k:len(v) for k,v in context.items()},
          "errors":[{"series":c["series"],"error":c["error"]} for c in captures if "error" in c],
          "unavailable":[c["series"] for c in captures if "unavailable" in c],
          "official_results":sum(1 for o in outcomes if o.get("market",{}).get("result") in {"yes","no","void","scalar"}),
          "engine":result["engines"]["original_champion"],"ledger":ledger(conn)}
  with (args.output/"cycles.jsonl").open("a") as fp:fp.write(json.dumps(report)+"\n")
  print(json.dumps({k:v for k,v in report.items() if k!="ledger"}),flush=True)
  if index<offset+args.cycles:time.sleep(max(0,args.interval-(time.monotonic()-start)))
 (args.output/"final-report.json").write_text(json.dumps(ledger(conn),indent=2))
 conn.close()
if __name__=="__main__":main()
