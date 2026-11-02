# Zero-shot article scoring with TypeSafe's Jev: sector, tone, novelty and
# topic answered in one request per article, cached by article id
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from news_signal.news_model import article_text


def build_questions(sectors, cfg):
    return {
        'sector': {
            'type': 'choice',
            'instructions': 'Which GICS sector is this news mainly about?',
            'criteria': {**sectors,
                         'macro': 'Economy-wide or market-wide news'},
        },
        'tone': {
            'type': 'score',
            'instructions': 'How good is this news for the stock price of '
                            'the company or sector it is about?',
            'criteria': cfg['tone_levels'],
        },
        'novelty': {
            'type': 'noul',
            'instructions': 'Does this report genuinely new information, '
                            'rather than recapping known facts or price '
                            'moves?',
        },
        'topic': {
            'type': 'choice',
            'instructions': 'What is the main topic of this news?',
            'criteria': cfg['topics'],
        },
    }


def ask(key, text, questions, cfg):
    # Exponential backoff on rate limits (429) and overload (529)
    body = {'model': cfg['model'], 'state': text, 'questions': questions}
    for attempt in range(cfg['max_retries']):
        resp = requests.post(cfg['url'], json=body, timeout=60,
                             headers={'Authorization': f'Bearer {key}'})
        if resp.status_code not in (429, 529):
            resp.raise_for_status()
            return resp.json()
        time.sleep(cfg['backoff_seconds'] * 2 ** attempt)
    raise RuntimeError(f'Jev still overloaded after {attempt + 1} tries')


def parse_answer(body, cfg):
    a = body['answers']
    top = len(cfg['tone_levels']) - 1
    row = {f'jev_{k}': v for k, v in a['sector']['probabilities'].items()}
    row['jev_tone'] = 2 * a['tone']['score'] / top - 1
    row['novelty'] = a['novelty']['noul']
    row['topic'] = a['topic']['choice']
    return row


def score_articles(articles, key, sectors, cfg, cache_path, flush_every=2000):
    # Resumable: ids already in the cache are skipped, progress is flushed
    done = (pd.read_csv(cache_path, dtype={'id': str})
            if cache_path.exists() else pd.DataFrame({'id': []}))
    todo = articles[~articles['id'].astype(str).isin(done['id'])]
    questions = build_questions(sectors, cfg)

    def one(item):
        art_id, text = item
        try:
            return {'id': art_id, **parse_answer(
                ask(key, text, questions, cfg), cfg)}
        except Exception as err:
            print(f'jev {art_id}: {err}')
            return None

    items = list(zip(todo['id'].astype(str), article_text(todo)))
    with ThreadPoolExecutor(cfg['workers']) as pool:
        for i in range(0, len(items), flush_every):
            rows = [r for r in pool.map(one, items[i:i + flush_every]) if r]
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(cache_path, index=False)
            print(f'jev scored {min(i + flush_every, len(items))}'
                  f'/{len(items)}')
    return done
