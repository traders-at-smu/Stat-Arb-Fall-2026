# FT / WSJ RSS ingestion into the same article schema as Alpaca news
import calendar
import html
import re

import feedparser
import pandas as pd

COLUMNS = ['id', 'created_at', 'headline', 'summary', 'symbols', 'source']
TAG = re.compile(r'<[^>]+>')


def parse_feed(url_or_text, name):
    rows = []
    for e in feedparser.parse(url_or_text).entries:
        stamp = e.get('published_parsed') or e.get('updated_parsed')
        if stamp is None:
            continue
        rows.append({
            'id': e.get('id') or e.get('link'),
            'created_at': pd.Timestamp(calendar.timegm(stamp), unit='s',
                                       tz='UTC'),
            'headline': e.get('title', ''),
            'summary': html.unescape(TAG.sub('', e.get('summary', ''))),
            'symbols': '',
            'source': name,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def update_archive(feeds, path):
    from news_signal.archive import append_archive

    return append_archive(
        [parse_feed(url, name) for name, url in feeds.items()], path)
