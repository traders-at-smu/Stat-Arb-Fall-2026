# Time-varying hedge ratios. Each path has len(y) + 1 entries: entry t is
# the estimate built only from observations before t, so path[t] is the
# hedge ratio held over return t and path[-1] is the next-session forecast.
import numpy as np
import pandas as pd


def kalman_beta(y, x, delta, obs_var, init_beta=1.0, init_var=1.0):
    # State [alpha, beta] follows a random walk; observation y = alpha + beta*x
    y, x = np.asarray(y, float), np.asarray(x, float)
    state = np.array([0.0, init_beta])
    cov = np.eye(2) * init_var
    process = np.eye(2) * delta / (1 - delta)
    path = np.empty(len(y) + 1)
    for t in range(len(y)):
        cov = cov + process
        path[t] = state[1]
        # Missing prices (pre-listing, halts) predict forward without update
        if not (np.isfinite(y[t]) and np.isfinite(x[t])):
            continue
        h = np.array([1.0, x[t]])
        err = y[t] - h @ state
        gain = cov @ h / (h @ cov @ h + obs_var)
        state = state + gain * err
        cov = cov - np.outer(gain, h) @ cov
    path[-1] = state[1]
    return path


def rolling_beta(y, x, window):
    y, x = pd.Series(y, dtype=float), pd.Series(x, dtype=float)
    beta = (y.rolling(window).cov(x) / x.rolling(window).var()).to_numpy()
    return np.concatenate([[np.nan], beta])


def beta_path(y, x, method, settings):
    if method == 'kalman':
        cfg = settings['kalman']
        return kalman_beta(y, x, cfg['delta'], cfg['obs_var'],
                           cfg['init_beta'], cfg['init_var'])
    if method == 'rolling_ols':
        return rolling_beta(y, x, settings['rolling_ols_window'])
    if method == 'none':
        return np.zeros(len(y) + 1)
    raise ValueError(f'Unknown hedge method: {method}')
