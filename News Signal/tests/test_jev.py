import pandas as pd
import pytest
from news_signal import jev

CFG = {
    'model': 'jev-latest', 'url': 'https://api.example/v1/systemone',
    'workers': 2, 'max_retries': 3, 'backoff_seconds': 0,
    'tone_levels': ['Very negative', 'Negative', 'Neutral', 'Positive',
                    'Very positive'],
    'topics': {'earnings': 'Earnings and results', 'other': 'Anything else'},
    'topic_weights': {'earnings': 1.0, 'other': 0.0},
}
SECTORS = {'10': 'Energy', '45': 'Information technology'}


def answer(sector='45', tone=4.0, novel=0.7, topic='earnings'):
    return {'answers': {
        'sector': {'probabilities': {'10': 0.1, '45': 0.6, 'macro': 0.3}},
        'tone': {'score': tone},
        'novelty': {'noul': novel},
        'topic': {'choice': topic},
    }}


class FakeResponse:

    def __init__(self, status, body=None):
        self.status_code = status
        self.body = body

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_questions_cover_sectors_macro_and_topics():
    q = jev.build_questions(SECTORS, CFG)
    assert set(q['sector']['criteria']) == {'10', '45', 'macro'}
    assert q['tone']['criteria'] == CFG['tone_levels']
    assert set(q['topic']['criteria']) == {'earnings', 'other'}


def test_parse_answer_maps_tone_to_unit_interval():
    row = jev.parse_answer(answer(tone=4.0), CFG)
    assert row['jev_tone'] == 1.0
    assert row['jev_10'] == 0.1 and row['jev_macro'] == 0.3
    assert row['novelty'] == 0.7 and row['topic'] == 'earnings'
    assert jev.parse_answer(answer(tone=2.0), CFG)['jev_tone'] == 0.0


def test_ask_retries_on_rate_limit(monkeypatch):
    calls = iter([FakeResponse(429), FakeResponse(200, answer())])
    monkeypatch.setattr(jev.requests, 'post', lambda *a, **k: next(calls))
    out = jev.ask('key', 'text', {}, CFG)
    assert out['answers']['topic']['choice'] == 'earnings'


def test_score_articles_caches_and_skips_done(monkeypatch, tmp_path):
    seen = []

    def fake_ask(key, text, questions, cfg):
        seen.append(text)
        return answer()
    monkeypatch.setattr(jev, 'ask', fake_ask)
    articles = pd.DataFrame({'id': ['a', 'b'], 'headline': ['h1', 'h2'],
                             'summary': ['', 's2']})
    cache = tmp_path / 'jev.csv'
    first = jev.score_articles(articles, 'key', SECTORS, CFG, cache)
    assert len(first) == 2 and len(seen) == 2
    again = jev.score_articles(articles, 'key', SECTORS, CFG, cache)
    assert len(again) == 2 and len(seen) == 2
    assert set(again['id'].astype(str)) == {'a', 'b'}


def test_ask_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr(jev.requests, 'post',
                        lambda *a, **k: FakeResponse(529))
    with pytest.raises(RuntimeError):
        jev.ask('key', 'text', {}, CFG)


def test_lean_schema_asks_only_configured_questions():
    lean = {**CFG, 'questions': ['sector', 'tone'],
            'short_sector_names': True}
    q = jev.build_questions({'10': 'Energy: oil, gas'}, lean)
    assert set(q) == {'sector', 'tone'}
    assert q['sector']['criteria']['10'] == 'Energy'
    body = {'answers': {'sector': {'probabilities': {'10': 1.0}},
                        'tone': {'score': 3.0}}}
    row = jev.parse_answer(body, lean)
    assert row['novelty'] == 1.0 and row['topic'] == 'other'
