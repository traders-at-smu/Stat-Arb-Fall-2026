# Does post-news reversal scale with article severity or reaction size?
# Runs the event study at stock level (breadth) and sector-ETF level (what
# the strategy trades), with Kalman-hedged abnormal returns
import numpy as np
import pandas as pd

from news_signal.event_study import (add_returns, bucket_table, fama_macbeth,
                                     sector_events, stock_events)
from news_signal.kalman import beta_path
from news_signal.research import jev_by_article, prepare_articles

REGRESSORS = ['reaction', 'tone', 'reaction_x_severity',
              'reaction_x_novelty', 'reaction_x_momentum']


def abnormal_returns(returns, bench, method, settings):
    # bench is one Series for every column (SPY) or a frame matched by
    # column (each stock's own sector ETF); betas use only past data
    out = {}
    for col in returns:
        x = bench[col] if isinstance(bench, pd.DataFrame) else bench
        beta = beta_path(returns[col], x, method, settings)[:-1]
        out[col] = returns[col] - np.nan_to_num(beta) * x
    return pd.DataFrame(out, index=returns.index)


def sector_benchmark(returns, sector_of, etfs):
    # Stocks whose sector ETF is in the data, each paired with that ETF
    pairs = {t: etfs[s] for t, s in sector_of.items()
             if t in returns and etfs.get(s) in returns}
    return pd.DataFrame({t: returns[e] for t, e in pairs.items()})


def with_regressors(events):
    return events.assign(
        reaction_x_severity=events['reaction'] * events['tone'].abs(),
        reaction_x_novelty=events['reaction'] * events['novelty'],
        reaction_x_momentum=events['reaction']
        * (events['topic'] == 'momentum'))


def study(events, cfg):
    horizons = cfg['horizons']
    edges = np.nanquantile(events['reaction'],
                           np.linspace(0, 1, cfg['reaction_quantiles'] + 1))
    edges[0] -= 1e-9
    y = f"car_{cfg['regression_horizon']}"
    return {
        'by_tone': bucket_table(events, 'tone', cfg['tone_bins'], horizons),
        'by_reaction': bucket_table(events, 'reaction', edges, horizons),
        'regression': fama_macbeth(with_regressors(events), y, REGRESSORS,
                                   cfg['min_obs']),
    }


def build_panels(news, closes, sector_of, settings, jev_scores):
    # Jev-scored articles plus abnormal returns against SPY and against each
    # stock's own sector ETF; stock events carry reaction and forward CARs
    cfg = settings['event_study']
    returns = closes.pct_change().iloc[1:]
    spy = returns[settings['benchmark']]
    articles = prepare_articles(news, returns.index, sector_of, returns,
                                settings)
    jev = jev_by_article(articles, jev_scores)
    articles = articles.loc[jev.index].join(jev)
    stocks = returns.drop(columns=settings['benchmark'])
    abnormal = {
        'spy': abnormal_returns(stocks, spy, cfg['hedge'], settings),
        'sector': abnormal_returns(
            *_paired(stocks, sector_of, settings['sector_etfs']),
            cfg['hedge'], settings),
    }
    events = {name: add_returns(stock_events(articles, set(ab.columns)),
                                ab, cfg['horizons'])
              for name, ab in abnormal.items()}
    return {'articles': articles, 'returns': returns, 'abnormal': abnormal,
            'events': events}


def _paired(stocks, sector_of, etfs):
    bench = sector_benchmark(stocks, sector_of, etfs)
    return stocks[bench.columns], bench


def run_reversion(panels, settings):
    cfg = settings['event_study']
    out = {}
    for name, events in panels['events'].items():
        out.update({f'stock_vs_{name}_{k}': v
                    for k, v in study(events, cfg).items()})
    sectors = add_returns(
        sector_events(panels['articles'], settings['sector_etfs'],
                      cfg['sector_min_weight']),
        panels['abnormal']['spy'], cfg['horizons'])
    sector_cfg = {**cfg, 'min_obs': cfg['sector_min_obs']}
    out.update({f'sector_vs_spy_{k}': v
                for k, v in study(sectors, sector_cfg).items()})
    return out
