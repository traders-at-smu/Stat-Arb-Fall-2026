# News Signal

Sector news signals with the S&P 500 hedged out by a Kalman-filter beta.
Motivated by Didisheim, Kelly, Pourmohammadi & Tian, *The Inefficient Pricing
of News* (SSRN 6540399, 2026). The paper finds that investors underreact to news
text, and most of all to the part of it that stock characteristics can't predict.
This project tests a deliberately simple, tradable version of that idea at the
industry level with the eleven Select Sector SPDRs.

## Pipeline

1. **News**: Alpaca's historical news API (Benzinga and fiscal.ai,
   ticker-tagged) is the only source with history, so it drives the backtest.
   FT/WSJ RSS and Yahoo Finance (`yf.Search`; per-ticker `get_news` returns
   nothing in yfinance 1.7) carry only recent items. `collect` appends each pull
   to `data/rss_archive.csv` and `data/yahoo_archive.csv`. Run it daily so those
   archives grow into a forward test.
2. **Session timing**: an article counts toward the first session whose 16:00 ET
   close is at or after it was published, so after-close news rolls forward.
3. **Classifier** (`news_model.py`): log bag-of-words features on headline plus
   summary, two L2 logistic regressions written in numpy/scipy:
   - *sector router*: 11 GICS sectors, labelled from the article's tagged S&P 500
     tickers (articles that tag more than one sector are left out of training). It
     returns probabilities, so an untagged RSS headline still routes to sectors.
   - *tone*: up/down, labelled by the tagged stocks' SPY-adjusted return in the
     article's session, with a configurable dead zone.

   Both are refit walk-forward, so an article is only scored by a model trained
   on earlier sessions.

   **Jev** (`jev.py`): TypeSafe's Jev model scores each article zero-shot. One
   request asks four questions: sector (11 plus "macro"), tone (5 levels), novelty
   (new information or a recap) and topic (the paper's 12 themes). Answers are
   cached in `data/jev_scores.csv`. Jev 1.14 was released 2026-10-14 and its
   training cutoff isn't published, so any backtest window before release may
   include look-ahead. Only the forward test is clean.
3b. **Signal variants** (`variants.py`), each backtested under every hedge:
   `bow` (bag-of-words); `jev` (Jev sector and tone); `jev_novelty` (tone x
   novelty, closer to the paper's "pure news"); `jev_topic` (tone signed by topic,
   with topics the paper finds overreact to, such as price-move stories, traded
   against); `bow_jev_window` (bow restricted to the Jev window, for a fair
   comparison).
4. **Signal** (`signal.py`): an exponentially weighted, probability-weighted
   average tone per sector. Sectors with too little recent news sit out.
   Optionally each sector's own historical average tone is subtracted (a crude
   analog of the paper's "pure news"), then the scores are demeaned across sectors
   and scaled to gross 1.
5. **Hedge** (`kalman.py`): each ETF's beta to SPY follows a random walk
   ([alpha, beta] state). The hedge for session t uses only the filter estimate
   from before t. Static rolling-OLS and no-hedge baselines run alongside.
6. **Backtest** (`backtest.py`): weights formed at session d's close earn session
   d+1's return. SPY hedge = -sum(weight x beta). Costs are charged in bps on
   turnover in both legs.

The backtest summary compares hedge methods. `beta_to_spy` and
`diagnostics.csv` (residual correlation to SPY) show whether the Kalman hedge
removes market risk better than the baselines. Sharpe shows whether the news
signal survives once market risk is taken out.

## Setup

```sh
uv sync --extra test
uv run --no-sync python -m pytest -q
cp example.env .env   # ALPACA_API_KEY, ALPACA_SECRET_KEY, JEV_API_KEY
```

Keys are read from `News Signal/.env`, then from the repo-root `.env`
(`env_files` in `config.json`).

## Commands

```sh
uv run --no-sync python main.py fetch      # cache Alpaca news (monthly) + closes
uv run --no-sync python main.py collect    # append RSS + Yahoo to archives
uv run --no-sync python main.py jev        # Jev-score articles since jev.start
uv run --no-sync python main.py backtest   # all variants x hedges -> reports/
uv run --no-sync python main.py live       # refresh, collect, print targets
```

The first `fetch` downloads every Alpaca news article since `start`. That is
hundreds of thousands of articles at 50 per request, so expect it to take a
while. Months are cached and the download resumes where it stopped. `live` is
meant to be run after the close, and it only prints targets: there is no order
code.

## Configuration

Everything is in `config.json`: dates, sector-to-ETF map, classifier size and
retrain cadence, signal half-life, Kalman `delta` / `obs_var`, the rolling-OLS
window, costs and RSS feeds. Point `NEWS_SIGNAL_CONFIG` at a `config.local.json`
for private variations.

## Known limitations

- The sector map is the current-membership Compustat map in `Mean Reversion/`,
  so labels have survivorship bias in early years.
- The tone label uses the same-session return, so it partly captures moves that
  happened before the article.
- Benzinga and FT/WSJ differ in style. The live classifier is trained on Benzinga
  and only applied to RSS, so expect some loss of accuracy on RSS.
- Bag-of-words is far weaker than the paper's E5-Mistral embeddings, and the
  "pure news" purge here only removes a sector's average tone, not the
  characteristic-predictable component.

## Assumptions

**Data**
- Alpaca news (Benzinga, fiscal.ai) is complete and timestamped at publication;
  only articles that tag a current S&P 500 member are used.
- The sector map is today's membership (survivorship bias); a ticker's sector
  never changes.
- Daily closes are Alpaca SIP, split- and dividend-adjusted; returns are
  close to close.

**Timing**
- Every session closes at 16:00 ET (half days are ignored). News published by
  the close is tradable at that close; later news rolls to the next session.
- Positions trade at the close price, with no market impact.

**Classifiers**
- Bag-of-words tone labels are the tagged stocks' same-session return versus
  SPY, so the label partly reflects moves made before the article.
- Jev answers are zero-shot and not point-in-time: its training cutoff is not
  published, so backtests before its 2026-10-14 release may contain look-ahead.

**Hedging**
- Each beta follows a random walk with fixed `delta` / `obs_var` (not tuned).
  A missing price carries the last estimate forward.
- Abnormal return = return - prior-day beta x benchmark (SPY, or the stock's
  own sector ETF). Hedge-leg trading costs are not charged in the equity
  strategy.

**Strategies**
- Equity strategy: each day's news names form a dollar-neutral cohort weighted
  by the z-scored tone, held for N sessions with 1/N of capital, at gross 1.
  Costs are 5 bps on stock turnover. Shorts are always available with no
  borrow fee.
- Options are model-priced, not backtested on quotes: implied vol = trailing
  21-day realized vol x 1.2 at entry and x 0.9 of that at exit (Black-Scholes),
  with no skew or term structure, no dividends, a 4% rate, a 3% half-spread per
  leg, and European exercise.

**Statistics**
- t-stats cluster by date, but overlapping multi-day windows still overstate
  them. Several horizons and variants were tried on the same 6 months, so the
  best results are subject to selection.
