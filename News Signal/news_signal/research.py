# End-to-end research run on in-memory data: label articles, score them
# walk-forward, build sector weights, and backtest each hedge method
import pandas as pd

from news_signal.backtest import hedge_diagnostics, performance, run_backtest
from news_signal.kalman import beta_path
from news_signal.labels import (assign_session, sector_labels, split_symbols,
                                tone_labels)
from news_signal.news_model import walk_forward
from news_signal.signal import sector_scores, target_weights


def prepare_articles(news, sessions, sector_of, returns, settings):
    lab = settings['labels']
    # Unique row labels; concatenated monthly caches each restart at zero
    articles = news.reset_index(drop=True)
    articles['session'] = assign_session(articles['created_at'], sessions,
                                         lab['market_close'])
    articles = articles.dropna(subset=['session'])
    if settings['sp500_tagged_only']:
        tagged = articles['symbols'].map(
            lambda s: any(t in sector_of for t in split_symbols(s)))
        articles = articles[tagged]
    articles['sector_label'] = sector_labels(articles['symbols'], sector_of)
    articles['tone_label'] = tone_labels(
        articles, returns, returns[settings['benchmark']],
        lab['tone_min_abs_return'])
    return articles


def betas_for(etf_returns, spy, method, settings):
    # Full paths, len(dates) + 1 rows; the last row is the next-session beta
    index = etf_returns.index.append(pd.DatetimeIndex([pd.NaT]))
    return pd.DataFrame({
        col: beta_path(etf_returns[col], spy, method, settings)
        for col in etf_returns}, index=index).fillna(0.0)


def sector_weights(scored, sessions, settings):
    etfs = settings['sector_etfs']
    sig = settings['signal']
    num, den = sector_scores(scored, sessions, list(etfs))
    weights = target_weights(num, den, sig['halflife_sessions'],
                             sig['min_article_weight'],
                             sig['purge_sector_mean'],
                             sig['demean_across_sectors'])
    return weights.rename(columns=etfs)


def classifier_accuracy(scored, articles, sectors):
    rows = articles.loc[scored.index]
    known = rows['sector_label'].notna()
    picked = scored.loc[known, sectors].idxmax(axis=1)
    toned = rows['tone_label'].notna()
    tone_hit = (scored.loc[toned, 'tone'] > 0) == (rows.loc[toned,
                                                            'tone_label'] == 1)
    return {'sector_accuracy': (picked == rows.loc[known,
                                                   'sector_label']).mean(),
            'tone_accuracy': tone_hit.mean(),
            'scored_articles': len(scored)}


def run_research(news, closes, sector_of, settings):
    returns = closes.pct_change().iloc[1:]
    sessions = returns.index
    spy = returns[settings['benchmark']]
    etf_returns = returns[list(settings['sector_etfs'].values())]
    sectors = list(settings['sector_etfs'])

    articles = prepare_articles(news, sessions, sector_of, returns, settings)
    scored = walk_forward(articles, sessions, settings['classifier'], sectors)
    weights = sector_weights(scored, sessions, settings)
    live = sessions >= scored['session'].min()

    summary, daily, diagnostics = {}, {}, []
    for method in settings['hedge_methods']:
        betas = betas_for(etf_returns, spy, method, settings).iloc[:-1]
        betas.index = sessions
        result = run_backtest(weights, etf_returns, spy, betas,
                              settings['cost_bps'])[live]
        summary[method] = {**performance(result['net'], spy[live]),
                           'avg_turnover': result['turnover'].mean()}
        daily[method] = result['net']
        diagnostics.append(hedge_diagnostics(
            etf_returns[live], spy[live], betas[live]).assign(method=method))
    return {
        'summary': pd.DataFrame(summary).T,
        'daily': pd.DataFrame(daily),
        'diagnostics': pd.concat(diagnostics),
        'weights': weights[live],
        'classifier': classifier_accuracy(scored, articles, sectors),
    }
