import pandas as pd
from news_signal.laya_model import score_articles_local

CFG = {'tone_levels': ['Very negative', 'Negative', 'Neutral', 'Positive',
                       'Very positive'],
       'topics': {'other': 'Anything else'}, 'questions': ['sector', 'tone'],
       'short_sector_names': True, 'batch_size': 2}
NORM = {'enabled': False}


class FakeAgent:

    def __init__(self):
        self.seen = []

    def predict_batch(self, states, questions, batch_size=None,
                      sort_by_length=False):
        self.seen += states
        assert set(questions) == {'sector', 'tone'}
        return [{'answers': {
            'sector': {'probabilities': {'10': 0.9, 'macro': 0.1}},
            'tone': {'score': 4.0 if 'beats' in s else 0.0}}}
            for s in states]


def test_local_scorer_batches_caches_and_uses_shared_schema(tmp_path):
    agent = FakeAgent()
    articles = pd.DataFrame({'id': ['a', 'b', 'c'],
                             'headline': ['XOM beats', 'XOM misses', 'x'],
                             'summary': ['', '', '']})
    cache = tmp_path / 'laya.csv'
    out = score_articles_local(articles, agent, {'10': 'Energy: oil'}, CFG,
                               cache, NORM, flush_every=2)
    assert len(out) == 3 and len(agent.seen) == 3
    row = out.set_index('id').loc['a']
    assert row['jev_tone'] == 1.0 and row['jev_10'] == 0.9
    assert out.set_index('id').loc['b', 'jev_tone'] == -1.0
    score_articles_local(articles, agent, {'10': 'Energy: oil'}, CFG, cache,
                         NORM)
    assert len(agent.seen) == 3
