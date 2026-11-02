# End-to-end research run on in-memory data: label articles, score them
# walk-forward, build sector weights, and backtest each hedge method
import pandas as pd

from news_signal.backtest import hedge_diagnostics, performance, run_backtest
from news_signal.kalman import beta_path
from news_signal.labels import (assign_session, sector_labels, split_symbols,
                                tone_labels)
from news_signal.news_model import walk_forward
from news_signal.signal import sector_scores, target_weights
from news_signal.variants import signal_variants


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


def jev_by_article(articles, jev_scores):
    # Cached Jev answers are keyed by article id; re-key to article rows
    if jev_scores is None or jev_scores.empty:
        return None
    ids = articles['id'].astype(str).rename('id').reset_index()
    jev = ids.merge(jev_scores.assign(id=jev_scores['id'].astype(str)),
                    on='id')
    return jev.set_index('index').drop(columns='id')


def run_research(news, closes, sector_of, settings, jev_scores=None):
    returns = closes.pct_change().iloc[1:]
    sessions = returns.index
    spy = returns[settings['benchmark']]
    etf_returns = returns[list(settings['sector_etfs'].values())]
    sectors = list(settings['sector_etfs'])

    articles = prepare_articles(news, sessions, sector_of, returns, settings)
    bow = walk_forward(articles, sessions, settings['classifier'], sectors)
    variants = signal_variants(bow, jev_by_article(articles, jev_scores),
                               sectors, settings['jev'])
    # Jev-based variants are compared with bow over their shared window
    if len(variants) > 1:
        variants['bow_jev_window'] = bow[bow['session'] >= variants[
            'jev']['session'].min()]
    betas = {}
    for method in settings['hedge_methods']:
        betas[method] = betas_for(etf_returns, spy, method, settings).iloc[:-1]
        betas[method].index = sessions

    summary, daily, weights = {}, {}, {}
    for name, scored in variants.items():
        live = sessions >= scored['session'].min()
        weights[name] = sector_weights(scored, sessions, settings)[live]
        for method, beta in betas.items():
            result = run_backtest(weights[name], etf_returns[live], spy[live],
                                  beta[live], settings['cost_bps'])
            summary[(name, method)] = {
                **performance(result['net'], spy[live]),
                'avg_turnover': result['turnover'].mean(),
                'start': sessions[live][0].date(), 'sessions': live.sum()}
            daily[f'{name}:{method}'] = result['net']
    first = sessions >= bow['session'].min()
    diagnostics = pd.concat([
        hedge_diagnostics(etf_returns[first], spy[first],
                          beta[first]).assign(method=method)
        for method, beta in betas.items()])
    accuracy = {name: classifier_accuracy(variants[name], articles, sectors)
                for name in ('bow', 'jev') if name in variants}
    return {
        'summary': pd.DataFrame(summary).T,
        'daily': pd.DataFrame(daily),
        'diagnostics': diagnostics,
        'weights': pd.concat(weights, axis=1),
        'classifier': pd.DataFrame(accuracy).T,
    }
