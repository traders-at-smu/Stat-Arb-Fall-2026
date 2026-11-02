# Stock-level strategies on the event panels: the equity strategy against
# each benchmark (SPY, own sector ETF) and model-priced option structures
import pandas as pd

from news_signal.backtest import performance
from news_signal.equity_strategy import run_equity_strategy
from news_signal.options import structure_pnl, summarize, trailing_vol

DIRECTIONS = {'reversal': -1, 'momentum': 1}


def run_equities(panels, settings):
    cfg = settings['equity_strategy']
    spy = panels['returns'][settings['benchmark']]
    summary, daily = {}, {}
    for bench, events in panels['events'].items():
        start = events['session'].min()
        for label, sign in DIRECTIONS.items():
            for hold in cfg['hold_sessions']:
                run_cfg = {**cfg, 'direction': sign, 'hold_sessions': hold}
                res = run_equity_strategy(events, panels['abnormal'][bench],
                                          run_cfg)
                res = res[res.index > start]
                key = (bench, label, hold)
                summary[key] = {**performance(res['net'], spy[res.index]),
                                'avg_turnover': res['turnover'].mean(),
                                'sessions': len(res)}
                daily['_'.join(map(str, key))] = res['net']
    return pd.DataFrame(summary).T, pd.DataFrame(daily)


def run_options(panels, closes, settings):
    cfg = settings['options']
    vols = trailing_vol(panels['returns'], cfg['vol_window'])
    events = panels['events']['spy']
    rows = {}
    for name, spec in cfg['structures'].items():
        lo, hi = spec['tone_range']
        chosen = events[(events['tone'] > lo) & (events['tone'] <= hi)]
        rows[name] = summarize(structure_pnl(chosen, closes, vols,
                                             spec['legs'], cfg))
    return pd.DataFrame(rows).T
