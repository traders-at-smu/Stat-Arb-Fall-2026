# CLI: fetch Alpaca history, run the walk-forward backtest, or print the
# current hedged sector targets. No orders are ever submitted.
import argparse

import pandas as pd

from news_signal.alpaca_data import fetch_closes, fetch_news
from news_signal.config import (alpaca_keys, load_sector_map, load_settings,
                                resolve)
from news_signal.live import live_targets
from news_signal.research import run_research
from news_signal.rss import update_archive


def fetch(settings, sector_of, start):
    data = resolve(settings['data_directory'])
    end = settings['end'] or pd.Timestamp.now().strftime('%Y-%m-%d')
    keys = alpaca_keys(settings['env_files'])
    tagged = sorted(sector_of) if settings['sp500_tagged_only'] else None
    news = fetch_news(keys, start, end, data / 'news', tagged)
    symbols = sorted({settings['benchmark'], *settings['sector_etfs'].values(),
                      *sector_of})
    closes = fetch_closes(keys, symbols, settings['start'], end,
                          settings['bar_feed'])
    closes.to_csv(data / 'closes.csv')
    print(f'{len(news)} articles, {closes.shape} closes cached in {data}')
    return news, closes


def load_cache(settings):
    data = resolve(settings['data_directory'])
    news = pd.concat([pd.read_csv(p, keep_default_na=False)
                      for p in sorted((data / 'news').glob('*.csv'))])
    news['created_at'] = pd.to_datetime(news['created_at'], utc=True)
    closes = pd.read_csv(data / 'closes.csv', index_col=0, parse_dates=True)
    # The cache can hold months outside the configured window
    news = news[news['created_at'] >= pd.Timestamp(settings['start'],
                                                   tz='UTC')]
    return news.drop_duplicates('id'), closes


def backtest(settings, sector_of):
    news, closes = load_cache(settings)
    out = run_research(news, closes, sector_of, settings)
    reports = resolve(settings['report_directory'])
    reports.mkdir(parents=True, exist_ok=True)
    for name in ('summary', 'daily', 'diagnostics', 'weights'):
        out[name].to_csv(reports / f'{name}.csv')
    print('Classifier (out of sample):', out['classifier'])
    print(out['summary'].round(4).to_string())


def live(settings, sector_of):
    data = resolve(settings['data_directory'])
    start = (pd.Timestamp.now() - pd.DateOffset(months=1)).strftime('%Y-%m')
    fetch(settings, sector_of, start + '-01')
    rss = update_archive(settings['rss_feeds'], data / 'rss_archive.csv')
    news, closes = load_cache(settings)
    out = live_targets(news, rss, closes, sector_of, settings)
    reports = resolve(settings['report_directory'])
    reports.mkdir(parents=True, exist_ok=True)
    out.to_csv(reports / 'live_targets.csv')
    print(f"Targets to hold over {out.attrs['session'].date()}:")
    print(out.round(4).to_string())
    print(f"Net SPY hedge: {out['spy_hedge'].sum():.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='News sector signal')
    parser.add_argument('command', choices=['fetch', 'backtest', 'live'])
    args = parser.parse_args()
    settings = load_settings()
    sector_of = load_sector_map(resolve(settings['sector_map_path']))
    if args.command == 'fetch':
        fetch(settings, sector_of, settings['start'])
    elif args.command == 'backtest':
        backtest(settings, sector_of)
    else:
        live(settings, sector_of)
