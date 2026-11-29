"""
Traders @ SMU - Pension rebalancing front-run (paper trading bot)

Strategy (same rules as the backtest):
  - Signal day = ENTRY_DAYS trading days before the last trading day of the month.
  - Gap = SPY month-to-date return minus TLT month-to-date return.
  - Gap > 0 (stocks led)   -> short SPY, buy TLT.
  - Gap < 0 (stocks lagged) -> buy SPY, short TLT.
  - Orders are regular market orders during market hours (Alpaca paper does not fill
    closing-auction orders).
  - On the last trading day of the month, close trade 1 and open trade 2 (VOO/VGLT);
    trade 2 closes on trading day 3 of the next month.

Runs from GitHub Actions a few times each weekday afternoon. It only acts inside a
window while the market is open, and it never places the same trade twice.
"""
import csv, json, math, os, sys, urllib.request
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetCalendarRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestTradeRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import Adjustment, DataFeed

ET = ZoneInfo("America/New_York")
STOCK, BOND = "SPY", "TLT"          # trade 1: last days of the month
STOCK2, BOND2 = "VOO", "VGLT"       # trade 2: first 3 days of next month (twin ETFs, so no long/short flip)
ALL = (STOCK, BOND, STOCK2, BOND2)

# ---- Settings (change in the workflow file, not here) ----
ENTRY_DAYS = int(os.getenv("ENTRY_DAYS", "5"))          # trading days before month-end
POSITION_USD = float(os.getenv("POSITION_USD", "10000")) # dollars per side
MIN_GAP = float(os.getenv("MIN_GAP", "0"))               # e.g. 0.03 = only trade gaps over 3%
DRY_RUN = os.getenv("DRY_RUN", "false").lower() == "true"
FORCE = os.getenv("FORCE", "false").lower() == "true"    # ignore the time window (testing only)
PRETEND = os.getenv("PRETEND", "none").lower()           # manual runs only: "signal" = enter today; "exit" = dry-run practice
LOG_FILE = os.getenv("LOG_FILE", "trade_log.csv")
TOM_TRADE = os.getenv("TOM_TRADE", "true").lower() == "true"   # trade 2 on/off
TOM_DAYS = int(os.getenv("TOM_DAYS", "3"))                     # trade 2 exits at close of this trading day of the month
MODE = os.getenv("MODE", "trade").lower()                # "trade" (place orders) or "report" (daily Discord update)
DISCORD = os.getenv("DISCORD_WEBHOOK_URL", "").strip()   # optional: Discord channel webhook

KEY, SECRET = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
if not KEY or not SECRET:
    sys.exit("Missing ALPACA_API_KEY / ALPACA_SECRET_KEY secrets.")

trading = TradingClient(KEY, SECRET, paper=True)   # paper=True: this bot never touches real money
data = StockHistoricalDataClient(KEY, SECRET)


def discord(title, lines, color=0x2B6CB0):
    """Post to the Discord channel. Does nothing if no webhook is set."""
    print(f"[discord] {title}\n  " + "\n  ".join(lines))
    if not DISCORD or DRY_RUN:
        print("[discord] not sent: " + ("dry run" if DRY_RUN else "no DISCORD_WEBHOOK_URL secret")); return
    body = json.dumps({"username": "Pension Rebalance Bot",
                       "embeds": [{"title": title, "description": "\n".join(lines), "color": color}]}).encode()
    req = urllib.request.Request(DISCORD, data=body, headers={"Content-Type": "application/json",
                                                              "User-Agent": "pension-rebalance-bot"})
    try:
        urllib.request.urlopen(req, timeout=15); print("[discord] posted")
    except Exception as e:
        print("Discord post failed:", e)


def log(row):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp_et", "action", "gap", "spy_price", "tlt_price",
                                          "spy_qty", "tlt_qty", "note"])
        if new:
            w.writeheader()
        w.writerow(row)
    print("LOGGED:", row)


def trading_days(start, end):
    cal = trading.get_calendar(GetCalendarRequest(start=start, end=end))
    return [(c.date if isinstance(c.date, date) else c.date.date(), c.close) for c in cal]


def prices_now():
    t = data.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=[STOCK, BOND], feed=DataFeed.IEX))
    return float(t[STOCK].price), float(t[BOND].price)


def adjusted_close_on(day):
    """Dividend-adjusted close on a past day (matches the backtest's Yahoo adjusted closes)."""
    bars = data.get_stock_bars(StockBarsRequest(
        symbol_or_symbols=[STOCK, BOND], timeframe=TimeFrame.Day,
        start=datetime.combine(day - timedelta(days=5), datetime.min.time(), ET),
        end=datetime.combine(day + timedelta(days=1), datetime.min.time(), ET),
        adjustment=Adjustment.ALL, feed=DataFeed.SIP)).df.reset_index()
    bars["d"] = bars["timestamp"].dt.tz_convert(ET).dt.date
    bars = bars[bars["d"] == day]
    out = {r.symbol: float(r.close) for r in bars.itertuples()}
    return out[STOCK], out[BOND]


def our_positions(symbols=(STOCK, BOND)):
    return {p.symbol: int(float(p.qty)) for p in trading.get_all_positions() if p.symbol in symbols}


def open_orders(symbols=ALL):
    return trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=list(symbols)))


def prices(symbols):
    t = data.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=list(symbols), feed=DataFeed.IEX))
    return {k: float(v.price) for k, v in t.items()}


def close_all(pos, label, now):
    for sym, q in pos.items():
        moc(sym, abs(q), OrderSide.SELL if q > 0 else OrderSide.BUY)
    px = prices(pos.keys())
    discord(f"Closing {label}",
            [f"{'Sell' if q > 0 else 'Buy back'} {abs(q)} {sym} (~${px[sym]:,.2f})" for sym, q in pos.items()] +
            ["Market orders: fill right away during market hours."], 0xD9822B)
    log(dict(timestamp_et=now.strftime("%Y-%m-%d %H:%M"), action=f"EXIT {label}", gap="",
             spy_price=px.get(STOCK, px.get(STOCK2, "")), tlt_price=px.get(BOND, px.get(BOND2, "")),
             spy_qty=-pos.get(STOCK, pos.get(STOCK2, 0)), tlt_qty=-pos.get(BOND, pos.get(BOND2, 0)),
             note=" ".join(pos.keys()) + (" dry run" if DRY_RUN else "")))


def moc(symbol, qty, side):
    """Regular market order (DAY). Alpaca paper does not fill closing-auction (CLS) orders,
    so we use plain market orders during market hours. Positive qty only."""
    print(f"{'DRY RUN: ' if DRY_RUN else ''}{side.value.upper()} {qty} {symbol} market (day)")
    if not DRY_RUN:
        o = trading.submit_order(MarketOrderRequest(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY))
        print(f"  order accepted: id {o.id}, status {o.status}")


def schedule_for(month_start):
    nxt = (month_start + timedelta(days=32)).replace(day=1)
    ds = [d for d, _ in trading_days(month_start, nxt - timedelta(days=1))]
    return (ds[-1 - ENTRY_DAYS] if len(ds) > ENTRY_DAYS else None), ds[-1]


def report():
    today = datetime.now(ET).date()
    if today not in [d for d, _ in trading_days(today, today)]:
        print("Market closed today. No report."); return
    acct = trading.get_account()
    eq, last = float(acct.equity), float(acct.last_equity)
    start = 100000.0
    lines = [f"Account value: **${eq:,.2f}**  (today {eq - last:+,.2f}, since start {eq - start:+,.2f})"]
    pos = [p for p in trading.get_all_positions() if p.symbol in ALL]
    if pos:
        tot = 0.0
        for p in pos:
            q, upl = int(float(p.qty)), float(p.unrealized_pl); tot += upl
            lines.append(f"{p.symbol} {q:+d} @ ${float(p.avg_entry_price):,.2f} -> ${float(p.current_price):,.2f}: {upl:+,.2f}")
        lines.append(f"Open P&L: **{tot:+,.2f}**")
    else:
        waiting = open_orders()
        if waiting:
            lines.append("Orders waiting to fill: " + ", ".join(
                f"{o.side.value} {int(float(o.qty))} {o.symbol}" for o in waiting))
        else:
            lines.append("No open position (waiting for the next signal day).")
    ms = today.replace(day=1)
    nxt = (ms + timedelta(days=32)).replace(day=1)
    sig, end = schedule_for(ms)
    nds = [d for d, _ in trading_days(nxt, (nxt + timedelta(days=12)))]
    tom_exit = nds[TOM_DAYS - 1] if len(nds) >= TOM_DAYS else None
    held = {p.symbol for p in pos}
    if held & {STOCK, BOND}:
        lines.append(f"Trade 1 (SPY/TLT) exits on **{end:%a %b %d}**; trade 2 opens the same day")
    if held & {STOCK2, BOND2}:
        mds = [d for d, _ in trading_days(ms, ms + timedelta(days=12))]
        ex = mds[TOM_DAYS - 1] if today <= mds[TOM_DAYS - 1] else tom_exit
        lines.append(f"Trade 2 (VOO/VGLT) exits on **{ex:%a %b %d}**")
    if sig and today < sig:
        lines.append(f"Next trade 1 signal: **{sig:%a %b %d}**")
    elif not (held & {STOCK, BOND}):
        s2, e2 = schedule_for(nxt)
        lines.append(f"Next trade 1 signal: **{s2:%a %b %d}**")
    discord(f"Daily update: {today:%a %b %d, %Y}", lines, 0x14213D)


def status():
    """Diagnostics: recent orders and their outcome."""
    acct = trading.get_account()
    print(f"equity {acct.equity} cash {acct.cash} shorting_enabled {getattr(acct, 'shorting_enabled', '?')}")
    orders = trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, limit=20))
    for o in orders:
        print(f"ORDER {o.submitted_at:%Y-%m-%d %H:%M} {o.symbol} {o.side.value} {o.qty} {o.type.value} tif={o.time_in_force.value} "
              f"status={o.status.value} filled={o.filled_qty}@{o.filled_avg_price} canceled={o.canceled_at} expired={o.expired_at} failed={o.failed_at}")
    for p in trading.get_all_positions():
        print(f"POSITION {p.symbol} {p.qty} @ {p.avg_entry_price}")


def main():
    if MODE == "status":
        status(); return
    if MODE == "report":
        report(); return
    now = datetime.now(ET)
    today = now.date()
    month_start = today.replace(day=1)
    next_month = (month_start + timedelta(days=32)).replace(day=1)
    days = trading_days(month_start - timedelta(days=10), next_month - timedelta(days=1))
    dates = [d for d, _ in days]
    if today not in dates:
        print("Market closed today. Nothing to do."); return

    this_month = [d for d in dates if d >= month_start]
    month_end = this_month[-1]
    signal_day = this_month[-1 - ENTRY_DAYS] if len(this_month) > ENTRY_DAYS else None
    prior_month_end = max(d for d in dates if d < month_start)
    close_dt = dict(days)[today]
    close_dt = close_dt if close_dt.tzinfo else close_dt.replace(tzinfo=ET)
    print(f"Today {today} | signal day {signal_day} | month-end {month_end} | close {close_dt:%H:%M} ET")

    # GitHub's scheduler can run hours late, so act any time the market is open
    # (5 minutes after the open to 5 minutes before the close).
    cal_today = trading.get_calendar(GetCalendarRequest(start=today, end=today))[0]
    open_dt = cal_today.open if cal_today.open.tzinfo else cal_today.open.replace(tzinfo=ET)
    in_window = open_dt + timedelta(minutes=5) <= now <= close_dt - timedelta(minutes=5)
    if not (in_window or FORCE):
        print("Market not open right now. Nothing to do."); return
    if open_orders():
        print("Orders already waiting to fill. Nothing to do."); return

    pos = our_positions()
    if PRETEND == "signal":
        print("MANUAL ENTRY: treating today as the signal day" + (" (dry run, no orders)." if DRY_RUN else " (REAL paper orders)."))
        signal_day, month_end = today, None
        if DRY_RUN: pos = {}
    elif DRY_RUN and PRETEND == "exit":
        print("PRACTICE: pretending today is month-end with a sample position (dry run, no orders).")
        month_end, pos = today, (pos or {STOCK: 13, BOND: -122})

    pos2 = our_positions((STOCK2, BOND2))
    tom_exit_day = this_month[TOM_DAYS - 1] if len(this_month) >= TOM_DAYS else None

    # Trade 2 exit: close VOO/VGLT on the TOM_DAYS-th trading day of the month.
    if today == tom_exit_day and pos2:
        close_all(pos2, "trade 2 (VOO/VGLT)", now)
        return

    if today == month_end:
        # Trade 1 exit: close SPY/TLT.
        if pos:
            close_all(pos, "trade 1 (SPY/TLT)", now)
        else:
            print("Month-end: no SPY/TLT position to close.")
        # Trade 2 entry: follow this month's full gap into the first days of next month.
        if TOM_TRADE and not pos2:
            spy0, tlt0 = adjusted_close_on(prior_month_end)
            px = prices((STOCK, BOND, STOCK2, BOND2))
            gap = (px[STOCK] / spy0 - 1) - (px[BOND] / tlt0 - 1)
            q_s, q_b = math.floor(POSITION_USD / px[STOCK2]), math.floor(POSITION_USD / px[BOND2])
            if gap > 0:   # stocks led this month -> pension selling pushed stocks down -> expect a bounce
                moc(STOCK2, q_s, OrderSide.BUY); moc(BOND2, q_b, OrderSide.SELL); q_b = -q_b
                side = "Buy VOO / short VGLT (stocks led; month-end selling should unwind)"
            else:
                moc(STOCK2, q_s, OrderSide.SELL); moc(BOND2, q_b, OrderSide.BUY); q_s = -q_s
                side = "Short VOO / buy VGLT (stocks lagged; month-end buying should unwind)"
            discord("Trade 2 placed (market orders)",
                    [f"Month gap: SPY minus TLT = **{gap:+.2%}**", f"Trade: **{side}**",
                     f"VOO {q_s:+d} shares, VGLT {q_b:+d} shares (~${POSITION_USD:,.0f} a side)",
                     f"Exit: on trading day {TOM_DAYS} of next month"])
            log(dict(timestamp_et=now.strftime("%Y-%m-%d %H:%M"), action="ENTER trade 2 (VOO/VGLT)", gap=round(gap, 5),
                     spy_price=px[STOCK2], tlt_price=px[BOND2], spy_qty=q_s, tlt_qty=q_b,
                     note="VOO VGLT" + (" dry run" if DRY_RUN else "")))
        return

    if today == signal_day:
        if pos:
            print("Already holding SPY/TLT. Not entering again."); return
        spy0, tlt0 = adjusted_close_on(prior_month_end)
        spy_px, tlt_px = prices_now()
        gap = (spy_px / spy0 - 1) - (tlt_px / tlt0 - 1)
        print(f"SPY MTD {spy_px/spy0-1:+.2%} | TLT MTD {tlt_px/tlt0-1:+.2%} | gap {gap:+.2%}")
        if abs(gap) <= MIN_GAP:
            discord("No trade this month", [f"Gap {gap:+.2%} is inside the {MIN_GAP:.1%} minimum."], 0x5F6673)
            log(dict(timestamp_et=now.strftime("%Y-%m-%d %H:%M"), action="SKIP (gap too small)", gap=round(gap, 5),
                     spy_price=spy_px, tlt_price=tlt_px, spy_qty=0, tlt_qty=0, note=f"min gap {MIN_GAP:.1%}"))
            return
        spy_q, tlt_q = math.floor(POSITION_USD / spy_px), math.floor(POSITION_USD / tlt_px)
        if gap > 0:   # stocks led -> pensions sell stocks -> short SPY, buy TLT
            moc(STOCK, spy_q, OrderSide.SELL); moc(BOND, tlt_q, OrderSide.BUY); spy_q = -spy_q
        else:         # stocks lagged -> pensions buy stocks -> buy SPY, short TLT
            moc(STOCK, spy_q, OrderSide.BUY); moc(BOND, tlt_q, OrderSide.SELL); tlt_q = -tlt_q
        side = "Short SPY / buy TLT (stocks led, pensions sell stocks)" if gap > 0 else "Buy SPY / short TLT (stocks lagged, pensions buy stocks)"
        discord("Trade 1 placed (market orders)",
                [f"Gap: SPY {spy_px/spy0-1:+.2%} vs TLT {tlt_px/tlt0-1:+.2%} this month = **{gap:+.2%}**",
                 f"Trade: **{side}**", f"SPY {spy_q:+d} shares, TLT {tlt_q:+d} shares (~${POSITION_USD:,.0f} a side)",
                 f"Exit: on {month_end if month_end else 'the last trading day of the month'}"])
        log(dict(timestamp_et=now.strftime("%Y-%m-%d %H:%M"), action="ENTER trade 1 (SPY/TLT)", gap=round(gap, 5),
                 spy_price=spy_px, tlt_price=tlt_px, spy_qty=spy_q, tlt_qty=tlt_q,
                 note="dry run" if DRY_RUN else ""))
        return

    print("Not a signal day or month-end. Nothing to do.")


if __name__ == "__main__":
    main()
