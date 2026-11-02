import numpy as np
from news_signal.kalman import kalman_beta, rolling_beta


def make_series(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.01, n)
    beta = np.where(np.arange(n) < n // 2, 0.6, 1.4)
    y = beta * x + rng.normal(0, 0.002, n)
    return y, x


def test_kalman_tracks_beta_shift():
    y, x = make_series()
    path = kalman_beta(y, x, delta=1e-3, obs_var=4e-6)
    assert len(path) == len(y) + 1
    assert abs(path[290] - 0.6) < 0.1
    assert abs(path[-1] - 1.4) < 0.1


def test_kalman_uses_only_past_observations():
    y, x = make_series()
    base = kalman_beta(y, x, delta=1e-3, obs_var=4e-6)
    y2 = y.copy()
    y2[400:] += 0.05
    bumped = kalman_beta(y2, x, delta=1e-3, obs_var=4e-6)
    np.testing.assert_allclose(base[:401], bumped[:401])
    assert not np.allclose(base[401:], bumped[401:])


def test_rolling_beta_is_lagged_and_correct():
    y, x = make_series()
    path = rolling_beta(y, x, window=60)
    assert len(path) == len(y) + 1
    assert np.isnan(path[59]) and not np.isnan(path[60])
    assert abs(path[-1] - 1.4) < 0.05


def test_kalman_skips_missing_observations():
    y, x = make_series()
    y = y.copy()
    y[:20] = np.nan
    y[400] = np.nan
    path = kalman_beta(y, x, delta=1e-3, obs_var=4e-6)
    assert np.isfinite(path).all()
    assert path[401] == path[400]
    assert abs(path[-1] - 1.4) < 0.1
