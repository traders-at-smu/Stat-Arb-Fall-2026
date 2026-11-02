# Training labels and session timing for articles
import numpy as np
import pandas as pd

MARKET_TZ = 'America/New_York'


def assign_session(published, sessions, close_time='16:00'):
    # First session whose close is at or after publication; NaT past the end
    closes = (sessions + pd.Timedelta(close_time + ':00')).tz_localize(
        MARKET_TZ).tz_convert('UTC')
    pos = closes.searchsorted(pd.DatetimeIndex(published), side='left')
    out = pd.Series(pd.NaT, index=published.index, dtype='datetime64[ns]')
    valid = pos < len(sessions)
    out[valid] = sessions[pos[valid]]
    return out


def split_symbols(symbols):
    return [s for s in str(symbols).split('|') if s and s != 'nan']


def sector_labels(symbols, sector_of):
    # Sector of the tagged index members; ambiguous or untagged gives NaN
    def label(tags):
        found = {sector_of[t] for t in split_symbols(tags) if t in sector_of}
        return found.pop() if len(found) == 1 else np.nan
    return symbols.map(label)


def tone_labels(articles, stock_returns, market_returns, min_abs):
    # 1/0 on the sign of the tagged stocks' mean market-adjusted return in
    # the article's session; NaN inside the dead zone or without prices
    abnormal = stock_returns.sub(market_returns, axis=0)
    labels = np.full(len(articles), np.nan)
    for i, (session, tags) in enumerate(
            zip(articles['session'], articles['symbols'])):
        cols = [t for t in split_symbols(tags) if t in abnormal.columns]
        if not cols or session not in abnormal.index:
            continue
        move = abnormal.loc[session, cols].mean()
        if move > min_abs:
            labels[i] = 1
        elif move < -min_abs:
            labels[i] = 0
    return labels
