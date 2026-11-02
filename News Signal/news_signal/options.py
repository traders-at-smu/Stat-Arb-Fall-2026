# Model-priced option structures on news events. There is no option price
# history here: implied vol is proxied by trailing realized vol times a
# markup, and positions are marked with Black-Scholes at exit. Results are
# a feasibility check, not a fill-level backtest.
import numpy as np
import pandas as pd
from scipy.stats import norm

YEAR = 252


def bs_price(kind, S, K, T, vol, rate):
    S, K, T, vol = (np.asarray(a, float) for a in (S, K, T, vol))
    intrinsic = np.maximum(S - K, 0) if kind == 'call' else np.maximum(K - S,
                                                                        0)
    live = (T > 0) & (vol > 0)
    T_, vol_ = np.where(live, T, 1.0), np.where(live, vol, 1.0)
    d1 = (np.log(S / K) + (rate + vol_ ** 2 / 2) * T_) / (vol_ * np.sqrt(T_))
    d2 = d1 - vol_ * np.sqrt(T_)
    disc = K * np.exp(-rate * T_)
    price = (S * norm.cdf(d1) - disc * norm.cdf(d2) if kind == 'call'
             else disc * norm.cdf(-d2) - S * norm.cdf(-d1))
    return np.where(live, price, intrinsic)


def trailing_vol(returns, window):
    # Annualized vol from returns up to and including each session
    return returns.rolling(window).std() * np.sqrt(YEAR)


def structure_pnl(events, closes, vols, legs, cfg):
    # P&L per event as a fraction of spot; NaN when the exit is past the data
    pos = closes.index.get_indexer(events['session'])
    col = closes.columns.get_indexer(events['entity'])
    vols = vols.reindex(index=closes.index, columns=closes.columns)
    px, vv = closes.to_numpy(), vols.to_numpy()
    ok = (pos >= 0) & (col >= 0)
    S0 = np.where(ok, px[pos, col], np.nan)
    iv0 = np.where(ok, vv[pos, col], np.nan) * cfg['iv_markup']
    pnl = np.zeros(len(events))
    premium = np.zeros(len(events))
    for leg in legs:
        end = pos + leg['exit_sessions']
        valid = ok & (end < len(closes))
        S1 = np.full(len(events), np.nan)
        S1[valid] = px[end[valid], col[valid]]
        K = S0 * leg['moneyness']
        entry = bs_price(leg['type'], S0, K, leg['expiry_sessions'] / YEAR,
                         iv0, cfg['rate'])
        left = (leg['expiry_sessions'] - leg['exit_sessions']) / YEAR
        exit_ = bs_price(leg['type'], S1, K, left,
                         iv0 * cfg['exit_iv_ratio'], cfg['rate'])
        spread = cfg['half_spread'] * abs(leg['qty']) * (entry + exit_)
        pnl += leg['qty'] * (exit_ - entry) - spread
        premium += leg['qty'] * entry
    out = events[['session', 'entity']].reset_index(drop=True)
    out['pnl'] = pnl / S0
    out['premium'] = premium / S0
    return out


def summarize(pnl):
    # Event-level stats with t-stats from daily average P&L by entry date
    daily = pnl.groupby('session')['pnl'].mean().dropna()
    p = pnl['pnl'].dropna()
    return {'events': len(p), 'mean_pnl': p.mean(), 'median_pnl': p.median(),
            'hit_rate': (p > 0).mean(), 'p05': p.quantile(0.05),
            'mean_premium': pnl.loc[p.index, 'premium'].mean(),
            'pnl_per_premium': p.mean() / pnl.loc[p.index,
                                                  'premium'].abs().mean(),
            't': daily.mean() / daily.std() * np.sqrt(len(daily))}
