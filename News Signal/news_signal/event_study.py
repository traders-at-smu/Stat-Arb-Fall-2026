# Post-news drift or reversal: the abnormal return on the news session is
# the reaction (known at that close); cumulative abnormal returns over the
# following sessions are what a strategy trading at that close would earn
import numpy as np
import pandas as pd

from news_signal.labels import split_symbols


def _collapse(frame, keys):
    # One event per entity-session: weighted tone/novelty, dominant topic
    w = frame['w']
    frame = frame.assign(tw=frame['jev_tone'] * w, nw=frame['novelty'] * w)
    grouped = frame.groupby(keys)
    out = grouped[['w', 'tw', 'nw']].sum()
    out['topic'] = frame.groupby(keys + ['topic'])['w'].sum().reset_index(
    ).sort_values('w').drop_duplicates(keys, keep='last').set_index(
        keys)['topic']
    return pd.DataFrame({'n': out['w'], 'tone': out['tw'] / out['w'],
                         'novelty': out['nw'] / out['w'],
                         'topic': out['topic']}).reset_index()


def stock_events(articles, universe):
    rows = articles.assign(entity=articles['symbols'].map(
        lambda s: [t for t in split_symbols(s) if t in universe]))
    rows = rows.explode('entity').dropna(subset=['entity']).assign(w=1.0)
    return _collapse(rows, ['entity', 'session'])


def sector_events(articles, etfs, min_weight):
    frames = [articles.assign(entity=etf, w=articles[f'jev_{code}'])
              for code, etf in etfs.items()]
    events = _collapse(pd.concat(frames, ignore_index=True),
                       ['entity', 'session'])
    return events[events['n'] >= min_weight].reset_index(drop=True)


def add_returns(events, abnormal, horizons):
    # Cumulative sums let car_h = cum[t + h] - cum[t] for any event row
    cum = abnormal.fillna(0.0).cumsum()
    pos = abnormal.index.get_indexer(events['session'])
    col = abnormal.columns.get_indexer(events['entity'])
    ok = (pos >= 0) & (col >= 0)
    out = events.copy()
    out['reaction'] = np.where(ok, abnormal.to_numpy()[pos, col], np.nan)
    values = cum.to_numpy()
    for h in horizons:
        end = pos + h
        valid = ok & (end < len(abnormal))
        car = np.full(len(events), np.nan)
        car[valid] = values[end[valid], col[valid]] - values[pos[valid],
                                                             col[valid]]
        out[f'car_{h}'] = car
    return out


def bucket_table(events, col, bins, horizons):
    # Means per bucket; t-stats from daily bucket means to respect the
    # cross-sectional correlation of same-day events
    events = events.assign(bucket=pd.cut(events[col], bins))
    rows = {}
    for bucket, group in events.groupby('bucket', observed=True):
        row = {'n': len(group), col: group[col].mean(),
               'reaction': group['reaction'].mean()}
        for h in horizons:
            daily = group.groupby('session')[f'car_{h}'].mean().dropna()
            row[f'car_{h}'] = group[f'car_{h}'].mean()
            row[f't_{h}'] = (daily.mean() / daily.std() * np.sqrt(len(daily))
                             if len(daily) > 1 else np.nan)
        rows[str(bucket)] = row
    return pd.DataFrame(rows).T


def fama_macbeth(events, y, xs, min_obs):
    # Daily cross-sectional OLS, coefficients averaged over days
    coefs = []
    for _, day in events.dropna(subset=[y, *xs]).groupby('session'):
        if len(day) < min_obs:
            continue
        X = np.column_stack([np.ones(len(day)), day[xs].to_numpy(float)])
        coefs.append(np.linalg.lstsq(X, day[y].to_numpy(float), rcond=None)[0])
    coefs = pd.DataFrame(coefs, columns=['const', *xs])
    return pd.DataFrame({
        'coef': coefs.mean(),
        't': coefs.mean() / coefs.std() * np.sqrt(len(coefs)),
        'days': len(coefs)})


def strength_horizon_table(events, col, horizons, n_buckets):
    # Returns in the direction of the news (sign of col) by strength
    # quantile; positive = drift, negative = reversal. best_horizon is where
    # the signed CAR peaks, i.e. the hold that would have earned most
    strength = events[col].abs()
    events = events.assign(bucket=pd.qcut(strength.rank(method='first'),
                                          n_buckets, labels=False))
    sign = np.sign(events[col])
    rows = {}
    for bucket, group in events.groupby('bucket'):
        g_sign = sign.loc[group.index]
        row = {'n': len(group), f'mean_abs_{col}': group[col].abs().mean()}
        for h in horizons:
            signed = (group[f'car_{h}'] * g_sign).rename('s')
            daily = signed.groupby(group['session']).mean().dropna()
            row[f'signed_car_{h}'] = signed.mean()
            row[f't_{h}'] = (daily.mean() / daily.std() * np.sqrt(len(daily))
                             if len(daily) > 1 else np.nan)
        cars = {h: row[f'signed_car_{h}'] for h in horizons}
        row['best_horizon'] = max(cars, key=lambda h: cars[h])
        row['best_signed_car'] = cars[row['best_horizon']]
        rows[f'q{bucket + 1}'] = row
    return pd.DataFrame(rows).T
