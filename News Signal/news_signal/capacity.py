# How much capital the stock book can run before trading costs and
# liquidity bite. Trades are sized against trailing average dollar volume
# (ADV) and charged square-root market impact on top of fixed costs.
import numpy as np
import pandas as pd


def dollar_volume(closes, volumes, window):
    # Trailing mean known before each session's trading
    return (closes * volumes).rolling(window).mean().shift(1)


def capacity_table(weights, abnormal, dollar_vol, daily_vol, aums, cfg):
    # weights: target fraction of capital per name, traded at each close
    held = weights.shift(1).fillna(0.0)
    trades = weights.diff().fillna(weights).abs()
    gross = (held * abnormal.reindex_like(held).fillna(0.0)).sum(axis=1)
    dv = dollar_vol.reindex_like(weights)
    vol = daily_vol.reindex_like(weights)
    rows = {}
    for aum in aums:
        part = (trades * aum / dv).where(trades > 0)
        impact = (trades * cfg['impact_coef'] * vol
                  * np.sqrt(part)).fillna(0.0).sum(axis=1)
        net = gross - impact - trades.sum(axis=1) * cfg['cost_bps'] / 1e4
        stacked = part.stack().dropna()
        position = (weights.abs() * aum / dv).where(weights != 0)
        rows[aum] = {
            'ann_return': net.mean() * 252,
            'sharpe': net.mean() / net.std() * np.sqrt(252),
            'impact_cost_ann': impact.mean() * 252,
            'median_participation': stacked.median(),
            'p99_participation': stacked.quantile(0.99),
            'max_participation': stacked.max(),
            'trades_over_limit': (stacked > cfg['participation_limit']).mean(),
            'max_position_adv': position.stack().max(),
        }
    return pd.DataFrame(rows).T


def hedge_participation(weights, betas, bench_of, dollar_vol, aum):
    # Hedge leg per benchmark = -sum(beta x weight) over the names it hedges;
    # longs and shorts in the same benchmark net against each other
    names = [n for n in weights if n in bench_of]
    exposure = weights[names] * betas.reindex_like(weights)[names].fillna(1.0)
    hedges = -exposure.T.groupby(pd.Series(bench_of)[names]).sum().T
    trades = hedges.diff().fillna(hedges).abs() * aum
    part = (trades / dollar_vol[hedges.columns].reindex(hedges.index))
    stacked = part.stack().dropna()
    return {'max_trade_participation': stacked.max(),
            'p99_trade_participation': stacked.quantile(0.99),
            'max_hedge_notional_frac': hedges.abs().max().max()}


def short_availability(weights, flags):
    # Share of short notional in names Alpaca currently flags; a snapshot,
    # so historical borrow conditions are assumed equal to today's
    shorts = (-weights.clip(upper=0)).sum()
    shorts = shorts[shorts > 0]
    flags = flags.reindex(shorts.index).fillna(False).astype(bool)
    total = shorts.sum()
    return {'not_shortable_share': shorts[~flags['shortable']].sum() / total,
            'not_easy_to_borrow_share':
                shorts[~flags['easy_to_borrow']].sum() / total}
