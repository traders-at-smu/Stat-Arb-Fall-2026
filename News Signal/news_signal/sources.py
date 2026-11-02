# Article scorers share one schema (first used for Jev): id, jev_<sector>,
# jev_macro, jev_tone, novelty, topic. Any new model, e.g. an open-source
# one, only has to emit these columns to plug into the event pipeline.
import pandas as pd

from news_signal.news_model import walk_forward
from news_signal.research import prepare_articles


def bow_as_scores(scored, articles, sectors):
    out = pd.DataFrame({'id': articles.loc[scored.index, 'id'].astype(str)})
    for s in sectors:
        out[f'jev_{s}'] = scored[s]
    out['jev_macro'] = 0.0
    out['jev_tone'] = scored['tone']
    out['novelty'] = 1.0
    out['topic'] = 'other'
    return out.reset_index(drop=True)


def bow_scores(news, closes, sector_of, settings):
    # Walk-forward bag-of-words scores for every article after burn-in
    returns = closes.pct_change().iloc[1:]
    sectors = list(settings['sector_etfs'])
    articles = prepare_articles(news, returns.index, sector_of, returns,
                                settings)
    scored = walk_forward(articles, returns.index, settings['classifier'],
                          sectors)
    return bow_as_scores(scored, articles, sectors)
