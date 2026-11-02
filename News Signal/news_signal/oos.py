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


def grid_robustness(table, select_on, top_k, metric='sharpe'):
    # How the whole grid, and its in-sample top k, fare in every period;
    # a real effect should survive outside the period it was picked on
    top = table[(select_on, metric)].nlargest(top_k).index
    periods = table.columns.get_level_values(0).unique()
    rows = {}
    for period in periods:
        if (period, metric) not in table:
            continue
        col = table[(period, metric)]
        rows[period] = {'candidates': len(col),
                        'share_positive': (col > 0).mean(),
                        'median': col.median(),
                        'top_k_mean': col[top].mean()}
    return pd.DataFrame(rows).T
