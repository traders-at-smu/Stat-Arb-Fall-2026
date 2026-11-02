# Current targets: fit on all labelled history, score recent Alpaca and RSS
# articles, and size each ETF's SPY hedge with the latest Kalman beta
import pandas as pd

from news_signal.labels import assign_session
from news_signal.news_model import NewsModel
from news_signal.research import betas_for, prepare_articles, sector_weights


def live_targets(news, rss, closes, sector_of, settings, now=None):
    returns = closes.pct_change().iloc[1:]
    sessions = returns.index
    upcoming = sessions.append(
        pd.DatetimeIndex([sessions[-1] + pd.offsets.BDay(1)]))
    etfs = settings['sector_etfs']

    history = prepare_articles(news, upcoming, sector_of, returns, settings)
    model = NewsModel(settings['classifier'], list(etfs)).fit(history)

    rss = rss.assign(session=assign_session(
        rss['created_at'], upcoming, settings['labels']['market_close']))
    recent = pd.concat([history, rss.dropna(subset=['session'])],
                       ignore_index=True)
    now = now or pd.Timestamp.now(tz='UTC')
    cutoff = now - pd.Timedelta(days=settings['live_lookback_days'])
    recent = recent[recent['created_at'] >= cutoff]

    weights = sector_weights(model.score(recent), upcoming, settings).iloc[-1]
    spy = returns[settings['benchmark']]
    betas = betas_for(returns[list(etfs.values())], spy, 'kalman',
                      settings).iloc[-1]
    out = pd.DataFrame({'weight': weights, 'kalman_beta': betas})
    out['spy_hedge'] = -out['weight'] * out['kalman_beta']
    out.attrs['session'] = upcoming[-1]
    return out
