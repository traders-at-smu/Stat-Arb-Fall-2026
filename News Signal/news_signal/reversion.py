# Does post-news reversal scale with article severity or reaction size?
# Runs the event study at stock level (breadth) and sector-ETF level (what
# the strategy trades), with Kalman-hedged abnormal returns
import numpy as np
import pandas as pd

from news_signal.event_study import (add_returns, bucket_table, fama_macbeth,
                                     sector_events, stock_events)
from news_signal.research import betas_for, jev_by_article, prepare_articles

REGRESSORS = ['reaction', 'tone', 'reaction_x_severity',
              'reaction_x_novelty', 'reaction_x_momentum']


def abnormal_returns(returns, spy, method, settings):
    betas = betas_for(returns, spy, method, settings).iloc[:-1]
    betas.index = returns.index
    return returns - betas.mul(spy, axis=0)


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


def run_reversion(news, closes, sector_of, settings, jev_scores):
    cfg = settings['event_study']
    returns = closes.pct_change().iloc[1:]
    spy = returns[settings['benchmark']]
    articles = prepare_articles(news, returns.index, sector_of, returns,
                                settings)
    jev = jev_by_article(articles, jev_scores)
    articles = articles.loc[jev.index].join(jev)
    abnormal = abnormal_returns(returns.drop(columns=settings['benchmark']),
                                spy, cfg['hedge'], settings)

    stocks = add_returns(stock_events(articles, set(abnormal.columns)),
                         abnormal, cfg['horizons'])
    sectors = add_returns(
        sector_events(articles, settings['sector_etfs'],
                      cfg['sector_min_weight']),
        abnormal, cfg['horizons'])
    out = {f'stock_{k}': v for k, v in study(stocks, cfg).items()}
    sector_cfg = {**cfg, 'min_obs': cfg['sector_min_obs']}
    out.update({f'sector_{k}': v
                for k, v in study(sectors, sector_cfg).items()})
    out['events'] = pd.concat([stocks.assign(level='stock'),
                               sectors.assign(level='sector')])
    return out
