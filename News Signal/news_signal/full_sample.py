# Full-sample run of the stock-level strategy: every grid candidate over the
# whole period, selection on the in-sample window only, then capacity,
# hedge-leg sizing and borrow availability for the selected configuration
import numpy as np
import pandas as pd

from news_signal.capacity import (capacity_table, dollar_volume,
                                  hedge_participation, short_availability)
from news_signal.equity_strategy import equity_weights
from news_signal.oos import select_and_test
from news_signal.strategies import DIRECTIONS, run_equities


def hedge_map(bench, names, sector_of, settings):
    if bench == 'spy':
        return {n: settings['benchmark'] for n in names}
    etfs = settings['sector_etfs']
    return {n: etfs[sector_of[n]] for n in names if sector_of.get(n) in etfs}


def run_full_sample(panels, closes, volumes, flags, sector_of, settings):
    oos_cfg, cap = settings['oos'], settings['capacity']
    spy = panels['returns'][settings['benchmark']]
    summary, daily = run_equities(panels, settings)
    periods = {k: tuple(v) for k, v in oos_cfg['periods'].items()}
    oos = select_and_test(daily, spy, periods, oos_cfg['select_on'])

    bench, label, hold = oos.index[oos['selected']][0].split('_')
    run_cfg = {**settings['equity_strategy'], 'direction': DIRECTIONS[label],
               'hold_sessions': int(hold)}
    abnormal = panels['abnormal'][bench]
    weights = equity_weights(panels['events'][bench], abnormal, run_cfg)
    dv = dollar_volume(closes, volumes, cap['adv_window'])
    vol = panels['returns'].rolling(cap['vol_window']).std().shift(1)
    capacity = capacity_table(weights, abnormal, dv, vol, cap['aums'], cap)
    bench_of = hedge_map(bench, weights.columns, sector_of, settings)
    hedges = pd.DataFrame({
        aum: hedge_participation(weights, panels['betas'][bench], bench_of,
                                 dv, aum) for aum in cap['aums']}).T
    capacity = capacity.join(hedges.add_prefix('hedge_'))
    shorts = pd.Series(short_availability(weights, flags), name=bench)
    return {'grid_full_sample': summary, 'oos': oos,
            'capacity': capacity, 'short_availability': shorts.to_frame(),
            'selected': f'{bench}_{label}_{hold}',
            'gross_names': (weights != 0).sum(axis=1).replace(0, np.nan)}
