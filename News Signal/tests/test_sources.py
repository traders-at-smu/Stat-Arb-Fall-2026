import pandas as pd
from news_signal.sources import bow_as_scores, bow_scores
from tests.test_research import SECTOR_OF, small_settings, synthetic_market


def test_bow_scores_match_the_common_schema():
    articles = pd.DataFrame({'id': ['a', 'b']}, index=[3, 4])
    scored = pd.DataFrame({'10': [0.7, 0.2], '45': [0.3, 0.8],
                           'tone': [0.5, -0.1]}, index=[3, 4])
    out = bow_as_scores(scored, articles, ['10', '45'])
    assert list(out['id']) == ['a', 'b']
    assert list(out.columns) == ['id', 'jev_10', 'jev_45', 'jev_macro',
                                 'jev_tone', 'novelty', 'topic']
    assert (out['novelty'] == 1.0).all() and (out['topic'] == 'other').all()


def test_bow_scores_cover_articles_after_burn_in():
    news, closes = synthetic_market()
    out = bow_scores(news, closes, SECTOR_OF, small_settings())
    assert 0 < len(out) < len(news)
    assert out['jev_tone'].between(-1, 1).all()
