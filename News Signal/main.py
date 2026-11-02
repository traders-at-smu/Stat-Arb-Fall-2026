# CLI: fetch Alpaca history, collect forward-only feeds, score with Jev,
# run the walk-forward backtest, or print current hedged sector targets.
# No orders are ever submitted.
import argparse

import pandas as pd

from news_signal.alpaca_data import (fetch_bars, fetch_news,
                                    fetch_shortability)
from news_signal.config import (alpaca_keys, load_sector_map, load_settings,
                                resolve, secret)
from news_signal.jev import score_articles
from news_signal.labels import split_symbols
from news_signal.laya_model import load_agent, score_articles_local
from news_signal.live import live_targets
from news_signal.research import run_research
from news_signal.reversion import build_panels, run_reversion
from news_signal.full_sample import run_full_sample
from news_signal.oos import grid_robustness, select_and_test
from news_signal.signed_strategy import signed_grid
from news_signal.strategies import run_equities, run_options
from news_signal.rss import update_archive
from news_signal.sources import bow_scores
from news_signal.yahoo import update_yahoo_archive


def fetch(settings, sector_of, start):
    data = resolve(settings['data_directory'])
    end = settings['end'] or pd.Timestamp.now().strftime('%Y-%m-%d')
    keys = alpaca_keys(settings['env_files'])
    tagged = sorted(sector_of) if settings['sp500_tagged_only'] else None
    news = fetch_news(keys, start, end, data / 'news', tagged)
    symbols = sorted({settings['benchmark'], *settings['sector_etfs'].values(),
                      *sector_of})
    bars = fetch_bars(keys, symbols, settings['start'], end,
                      settings['bar_feed'])
    bars['close'].to_csv(data / 'closes.csv')
    bars['volume'].to_csv(data / 'volumes.csv')
    fetch_shortability(keys, settings['alpaca_paper']).to_csv(
        data / 'shortability.csv')
    print(f"{len(news)} articles, {bars['close'].shape} bars cached in {data}")
    return news, bars['close']


def collect(settings, sector_of):
    # Forward-only feeds; run daily so the archives become usable history
    data = resolve(settings['data_directory'])
    rss = update_archive(settings['rss_feeds'], data / 'rss_archive.csv')
    cfg = settings['yahoo']
    tickers = (sorted(sector_of) if cfg['tickers'] == 'sector_map'
               else cfg['tickers'])
    yahoo = update_yahoo_archive(tickers, cfg['news_count'],
                                 cfg['pause_seconds'],
                                 data / 'yahoo_archive.csv')
    print(f'archives: {len(rss)} RSS, {len(yahoo)} Yahoo articles')
    return pd.concat([rss, yahoo], ignore_index=True)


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


def jev_cache(settings):
    return resolve(settings['data_directory']) / 'jev_scores.csv'


def model_window(settings, sector_of, start):
    # Articles a model should score: from its start date, index-tagged only
    news, _ = load_cache(settings)
    news = news[news['created_at'] >= pd.Timestamp(start, tz='UTC')]
    if settings['sp500_tagged_only']:
        news = news[news['symbols'].map(
            lambda s: any(t in sector_of for t in split_symbols(s)))]
    return news


def score_laya(settings, sector_of):
    # Same questions as Jev (shared question settings), run locally
    cfg = {**settings['jev'], **settings['laya']}
    news = model_window(settings, sector_of, cfg['start'])
    print(f'{len(news)} articles in the Laya window')
    score_articles_local(news, load_agent(cfg), settings['sector_names'],
                         cfg, resolve(settings['data_directory'])
                         / 'laya_scores.csv', settings['normalize'])


def score_jev(settings, sector_of):
    cfg = settings['jev']
    news = model_window(settings, sector_of, cfg['start'])
    key = secret(cfg['api_key_env'], settings['env_files'])
    print(f'{len(news)} articles in the Jev window')
    score_articles(news, key, settings['sector_names'], cfg,
                   jev_cache(settings), norm_cfg=settings['normalize'])


def score_bow(settings, sector_of):
    # Free walk-forward scores in the shared schema, cached for reuse
    news, closes = load_cache(settings)
    out = bow_scores(news, closes, sector_of, settings)
    out.to_csv(resolve(settings['data_directory']) / 'bow_scores.csv',
               index=False)
    print(f'{len(out)} articles scored walk-forward')


def backtest(settings, sector_of):
    news, closes = load_cache(settings)
    path = jev_cache(settings)
    jev = pd.read_csv(path, dtype={'id': str}) if path.exists() else None
    out = run_research(news, closes, sector_of, settings, jev)
    reports = resolve(settings['report_directory'])
    reports.mkdir(parents=True, exist_ok=True)
    for name in ('summary', 'daily', 'diagnostics', 'weights', 'classifier'):
        out[name].to_csv(reports / f'{name}.csv')
    print('Classifiers (out of sample):')
    print(out['classifier'].round(4).to_string())
    print(out['summary'].round(4).to_string())


def write_tables(tables, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f'{name}.csv')
        print(f'\n== {name}\n{table.round(4).to_string()}')


def events(settings, sector_of):
    # Event study, equity strategy (vs SPY and vs sector) and options
    news, closes = load_cache(settings)
    jev = pd.read_csv(jev_cache(settings), dtype={'id': str})
    panels = build_panels(news, closes, sector_of, settings, jev)
    reports = resolve(settings['report_directory'])
    write_tables(run_reversion(panels, settings), reports / 'events')
    summary, daily = run_equities(panels, settings)
    daily.to_csv(reports / 'equity_daily.csv')
    write_tables({'equity_summary': summary,
                  'options_summary': run_options(panels, closes, settings)},
                 reports)


def full(settings, sector_of):
    # Full-sample stock strategy on free bow scores: grid, in-sample pick,
    # out-of-sample report, capacity and borrow for the pick
    data = resolve(settings['data_directory'])
    news, closes = load_cache(settings)
    scores = pd.read_csv(data / 'bow_scores.csv', dtype={'id': str})
    volumes = pd.read_csv(data / 'volumes.csv', index_col=0,
                          parse_dates=True)
    flags = pd.read_csv(data / 'shortability.csv', index_col=0)
    flags = flags[~flags.index.duplicated()]
    panels = build_panels(news, closes, sector_of, settings, scores)
    out = run_full_sample(panels, closes, volumes, flags, sector_of,
                          settings)
    reports = resolve(settings['report_directory']) / 'full_sample'
    print(f"Selected on in-sample: {out['selected']}")
    write_tables({k: v for k, v in out.items()
                  if k not in ('selected', 'gross_names')}, reports)
    print(f"Names held per day: median {out['gross_names'].median():.0f}")


def signed(settings, sector_of, source):
    # Directional news book over the full sample for one tone source:
    # whole grid, in-sample pick, out-of-sample report and robustness
    cfg = settings['signed_strategy']
    data = resolve(settings['data_directory'])
    news, closes = load_cache(settings)
    scores = pd.read_csv(data / f'{source}_scores.csv', dtype={'id': str})
    panels = build_panels(news, closes, sector_of, settings, scores)
    benches = cfg['benchmarks']
    daily = signed_grid({b: panels['events'][b] for b in benches},
                        {b: panels['abnormal'][b] for b in benches}, cfg)
    spy = panels['returns'][settings['benchmark']]
    periods = {k: tuple(v) for k, v in settings['oos']['periods'].items()}
    table = select_and_test(daily, spy, periods, settings['oos']['select_on'])
    robust = grid_robustness(table, settings['oos']['select_on'],
                             cfg['top_k'])
    reports = resolve(settings['report_directory']) / f'signed_{source}'
    daily.to_csv(reports.parent / f'signed_{source}_daily.csv')
    sharpe = table.xs('sharpe', axis=1, level=1)
    best = sharpe.sort_values(settings['oos']['select_on'],
                              ascending=False).head(10)
    write_tables({'grid': table, 'robustness': robust,
                  'top10_by_in_sample_sharpe': best}, reports)
    print(f"Selected on in-sample: {table.index[table['selected']][0]}")


def live(settings, sector_of):
    start = (pd.Timestamp.now() - pd.DateOffset(months=1)).strftime('%Y-%m')
    fetch(settings, sector_of, start + '-01')
    forward = collect(settings, sector_of)
    news, closes = load_cache(settings)
    out = live_targets(news, forward, closes, sector_of, settings)
    reports = resolve(settings['report_directory'])
    reports.mkdir(parents=True, exist_ok=True)
    out.to_csv(reports / 'live_targets.csv')
    print(f"Targets to hold over {out.attrs['session'].date()}:")
    print(out.round(4).to_string())
    print(f"Net SPY hedge: {out['spy_hedge'].sum():.4f}")


COMMANDS = {'fetch': lambda s, m: fetch(s, m, s['start']),
            'collect': collect, 'jev': score_jev, 'laya': score_laya, 'bow': score_bow, 'backtest': backtest,
            'events': events, 'full': full, 'live': live}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='News sector signal')
    parser.add_argument('command', choices=[*COMMANDS, 'signed'])
    parser.add_argument('--source', default='bow',
                        choices=['bow', 'laya', 'jev'],
                        help='article scores used by the signed command')
    args = parser.parse_args()
    settings = load_settings()
    sector_of = load_sector_map(resolve(settings['sector_map_path']))
    if args.command == 'signed':
        signed(settings, sector_of, args.source)
    else:
        COMMANDS[args.command](settings, sector_of)
