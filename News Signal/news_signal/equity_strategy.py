# Stock-level news strategy on hedged (abnormal) returns. Each session's
# news names form a dollar-neutral cohort held for `hold` sessions with
# 1/hold of capital, so cohorts overlap (Jegadeesh-Titman style)
import numpy as np
import pandas as pd


def cohort_weights(events, sessions, names, hold, min_names, demean=True):
    # events need session, entity, score; days with too few names sit out.
    # demean=False keeps each cohort's net tilt (hedged name by name)
    new = pd.DataFrame(0.0, index=sessions, columns=names)
    for session, day in events.groupby('session'):
        day = day[day['entity'].isin(names)]
        if len(day) < min_names or session not in new.index:
            continue
        score = day.groupby('entity')['score'].mean()
        if demean:
            score = score - score.mean()
        gross = score.abs().sum()
        if gross > 0:
            new.loc[session, score.index] = score / gross
    return new.rolling(hold, min_periods=1).sum() / hold


def zscore_by_day(events, col):
    grouped = events.groupby('session')[col]
    return ((events[col] - grouped.transform('mean'))
            / grouped.transform('std').replace(0, np.nan)).fillna(0.0)


def equity_weights(events, abnormal, cfg):
    # Score = direction x (weighted z of tone and reaction); direction -1
    # bets on reversal
    events = events.dropna(subset=['tone', 'reaction']).copy()
    events['score'] = cfg['direction'] * (
        cfg['tone_weight'] * zscore_by_day(events, 'tone')
        + cfg['reaction_weight'] * zscore_by_day(events, 'reaction'))
    return cohort_weights(events, abnormal.index, list(abnormal.columns),
                          cfg['hold_sessions'], cfg['min_names'])


def run_equity_strategy(events, abnormal, cfg):
    return book_pnl(equity_weights(events, abnormal, cfg), abnormal,
                    cfg['cost_bps'])


def book_pnl(weights, abnormal, cost_bps):
    # Weights formed at a close earn the next session's hedged return
    held = weights.shift(1).fillna(0.0)
    gross = (held * abnormal.fillna(0.0)).sum(axis=1)
    turnover = held.diff().fillna(held).abs().sum(axis=1)
    cost = turnover * cost_bps / 1e4
    return pd.DataFrame({'gross': gross, 'cost': cost, 'net': gross - cost,
                         'turnover': turnover,
                         'gross_exposure': held.abs().sum(axis=1)})
