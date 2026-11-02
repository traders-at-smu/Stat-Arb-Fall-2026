# Yahoo Finance news via yfinance search; recent items only, no history
import time

import pandas as pd

from news_signal.archive import append_archive
from news_signal.rss import COLUMNS


def search_to_frame(items):
    rows = [{
        'id': item['uuid'],
        'created_at': pd.Timestamp(item['providerPublishTime'], unit='s',
                                   tz='UTC'),
        'headline': item.get('title', ''),
        'summary': '',
        'symbols': '|'.join(item.get('relatedTickers', [])),
        'source': f"yahoo:{item.get('publisher', '')}",
    } for item in items if 'providerPublishTime' in item]
    return pd.DataFrame(rows, columns=COLUMNS)


def update_yahoo_archive(tickers, news_count, pause_seconds, path):
    import yfinance as yf

    frames = []
    for ticker in tickers:
        try:
            items = yf.Search(ticker, news_count=news_count,
                              max_results=0).news
        except Exception as err:
            print(f'yahoo {ticker}: {err}')
            continue
        frames.append(search_to_frame(items))
        time.sleep(pause_seconds)
    return append_archive(frames, path)
