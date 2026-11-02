# Out-of-sample protocol: pick the configuration on the in-sample period
# only, then report every candidate (and the pick) on each period
import pandas as pd

from news_signal.backtest import performance


def select_and_test(daily, spy, periods, select_on, metric='sharpe'):
    rows = {}
    for name in daily:
        row = {}
        for period, (start, end) in periods.items():
            net = daily[name].loc[start:end].dropna()
            perf = performance(net, spy.reindex(net.index))
            row.update({(period, k): perf[k] for k in
                        ('ann_return', 'sharpe', 'max_drawdown',
                         'beta_to_spy')})
            row[(period, 'sessions')] = len(net)
        rows[name] = row
    out = pd.DataFrame(rows).T
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    out['selected'] = out[(select_on, metric)] == out[(select_on,
                                                       metric)].max()
    return out
