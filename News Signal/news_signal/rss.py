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
    # Feeds only carry recent items, so each pull is appended to a local
    # archive that grows into history for forward testing
    frames = [parse_feed(url, name) for name, url in feeds.items()]
    if path.exists():
        frames.append(pd.read_csv(path, parse_dates=['created_at']))
    archive = pd.concat(frames, ignore_index=True)
    archive['created_at'] = pd.to_datetime(archive['created_at'], utc=True)
    archive = archive.drop_duplicates('id').sort_values('created_at')
    path.parent.mkdir(parents=True, exist_ok=True)
    archive.to_csv(path, index=False)
    return archive
