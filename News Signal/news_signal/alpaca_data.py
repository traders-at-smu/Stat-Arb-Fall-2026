# Historical news and daily bars from Alpaca, cached as CSV
import pandas as pd

from news_signal.rss import COLUMNS


def window_end(end, now=None):
    # Inclusive end date as an exclusive naive-UTC bound, kept 16 minutes
    # behind now because free accounts cannot query recent SIP data
    now = now or pd.Timestamp.now(tz='UTC').tz_localize(None)
    return min(pd.Timestamp(end) + pd.Timedelta(days=1),
               now - pd.Timedelta(minutes=16))


def news_to_frame(items):
    df = pd.DataFrame(items).reindex(columns=COLUMNS)
    df['created_at'] = pd.to_datetime(df['created_at'], utc=True)
    df['symbols'] = df['symbols'].map(
        lambda s: '|'.join(s) if isinstance(s, list) else '')
    df[['headline', 'summary']] = df[['headline', 'summary']].fillna('')
    return df


def fetch_news(keys, start, end, cache_dir, symbols=None):
    # One CSV per month so a long download can resume; the current month is
    # always refreshed because it is still filling in
    from alpaca.data.historical.news import NewsClient
    from alpaca.data.requests import NewsRequest

    client = NewsClient(*keys, raw_data=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now(tz='UTC').normalize().tz_localize(None)
    stop = window_end(end)
    tickers = ','.join(symbols) if symbols else None
    frames = []
    for month in pd.period_range(start, end, freq='M'):
        path = cache_dir / f'{month}.csv'
        if path.exists() and month != today.to_period('M'):
            frames.append(pd.read_csv(path, keep_default_na=False))
            continue
        lo = max(month.start_time, pd.Timestamp(start))
        hi = min(month.end_time, stop)
        raw = client.get_news(NewsRequest(start=lo, end=hi, sort='asc',
                                          symbols=tickers))
        df = news_to_frame(raw.get('news', []))
        df.to_csv(path, index=False)
        frames.append(df)
        print(f'news {month}: {len(df)} articles')
    news = pd.concat(frames, ignore_index=True)
    news['created_at'] = pd.to_datetime(news['created_at'], utc=True)
    return news.drop_duplicates('id')


def fetch_bars(keys, symbols, start, end, feed, fields=('close', 'volume'),
               chunk=100):
    # Dividend- and split-adjusted daily bars, one frame per field with one
    # column per symbol; close x volume approximates dollar volume
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = StockHistoricalDataClient(*keys)
    parts = {f: [] for f in fields}
    for i in range(0, len(symbols), chunk):
        bars = client.get_stock_bars(StockBarsRequest(
            symbol_or_symbols=symbols[i:i + chunk], timeframe=TimeFrame.Day,
            start=pd.Timestamp(start), end=window_end(end),
            adjustment=Adjustment.ALL, feed=DataFeed(feed))).df
        for f in fields:
            parts[f].append(bars[f].unstack(level=0))
    out = {}
    for f, frames in parts.items():
        frame = pd.concat(frames, axis=1)
        frame.index = pd.DatetimeIndex(frame.index).tz_convert(
            'America/New_York').normalize().tz_localize(None)
        out[f] = frame.sort_index()
    return out


def fetch_shortability(keys, paper):
    # Current snapshot only: Alpaca does not publish borrow history
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import AssetClass
    from alpaca.trading.requests import GetAssetsRequest

    # Raw dicts: the SDK's exchange enum rejects newer venues such as TXSE
    assets = TradingClient(*keys, paper=paper, raw_data=True).get_all_assets(
        GetAssetsRequest(asset_class=AssetClass.US_EQUITY))
    return pd.DataFrame(assets)[['symbol', 'shortable', 'easy_to_borrow']
                                ].set_index('symbol')
