# Pension Rebalancing: Backtest and Paper-Trading Bot

Next-semester strategy idea for the stat arb sector. Pension funds hold fixed
stock/bond mixes (e.g. 60/40). When stocks beat bonds during a month, they must
sell stocks and buy bonds at month-end. We trade ahead of that flow.

Research basis: Harvey, Mazzoleni & Melone, "The Unintended Consequences of
Rebalancing," NBER Working Paper 33554 (2025).

## The rule
- **Trade 1:** 5 trading days before month-end, compute the gap = SPY return
  month-to-date minus TLT return month-to-date. Trade against it (stocks ahead:
  short SPY / long TLT; stocks behind: long SPY / short TLT). $10K a side.
  Exit at month-end.
- **Trade 2:** at month-end, open the opposite bet (with the gap) in VOO/VGLT
  for the first 3 trading days of the next month, to catch the unwind.

## Backtest results (trade 1, SPY vs TLT, net of 0.08% cost per trade)
| Period | Avg / month | Months won | t-stat | Sharpe |
|---|---|---|---|---|
| 2004–2024 | +0.63% | 61% | 3.25 | 0.71 |
| 2025–Oct 2026 | −0.43% | | | |

Data: Yahoo Finance daily closes, Feb 2004 – Oct 2026 (273 months).
Every month is a row in `backtest/Pension_Rebalancing_Backtest.xlsx`.

## Folders
- `backtest/` — scripts (`bt.py` main backtest, `rob.py` robustness,
  `tests.py` random-sign placebo, `freq.py`, `charts.py`), data, charts, Excel.
- `bot/` — `pension_rebalance.py`, the Alpaca paper-trading bot. Modes:
  `trade` (default), `report` (daily Discord update), `status` (diagnostics).
  `trade.yml.example` is the GitHub Actions schedule. It is renamed on purpose
  so it does not run in this repo.
- `live/` — the trade log and the Discord daily reports.

## Running the bot
Needs environment variables `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` (paper account)
and `DISCORD_WEBHOOK_URL`. No keys are stored in this repo. `pip install -r
bot/requirements.txt`, then `python bot/pension_rebalance.py`. Paper only
(`paper=True`).

## Status and known issues
- First live paper trade entered Nov 25, 2026 (late: the signal day was Nov 23,
  while the bot was being set up). Open P&L +$488 at the Nov 27 close. One trade
  proves the system works; it does not prove the edge.
- GitHub's scheduled runs have fired hours late, so trades have been triggered
  manually on trade days. Fix in progress: an outside timer.
- Sides are equal dollars, not equal risk, so the trade keeps some stock-market
  exposure. Volatility sizing is a planned fix.
- Paper fills ignore slippage, borrow cost for shorts and market impact.
- The effect has weakened since the paper was published.

## Next steps
Paper trade Dec – May with a monthly live-vs-backtest scorecard, then model
real pension rebalancing bands (GPIF, CalPERS) for more frequent signals.
Go/no-go in May.
