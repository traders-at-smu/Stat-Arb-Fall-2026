import numpy as np
import pandas as pd
from news_signal.signal import sector_scores, target_weights

SESSIONS = pd.date_range('2026-01-05', periods=4, freq='B')
SECTORS = ['10', '40', '45']


def scored_articles():
    return pd.DataFrame({
        'session': [SESSIONS[0], SESSIONS[0], SESSIONS[2]],
        '10': [1.0, 0.0, 0.0],
        '40': [0.0, 0.5, 1.0],
        '45': [0.0, 0.5, 0.0],
        'tone': [0.8, -0.4, 0.2],
    })


def test_scores_are_probability_weighted_tone_sums():
    num, den = sector_scores(scored_articles(), SESSIONS, SECTORS)
    assert num.loc[SESSIONS[0], '10'] == 0.8
    assert num.loc[SESSIONS[0], '40'] == -0.2
    assert den.loc[SESSIONS[0], '45'] == 0.5
    assert (num.loc[SESSIONS[1]] == 0).all()


def test_weights_are_demeaned_with_unit_gross():
    num, den = sector_scores(scored_articles(), SESSIONS, SECTORS)
    w = target_weights(num, den, halflife=2, min_weight=0.1,
                       purge=False, demean=True)
    np.testing.assert_allclose(w.abs().sum(axis=1), 1)
    np.testing.assert_allclose(w.sum(axis=1), 0, atol=1e-12)
    assert w.loc[SESSIONS[0], '10'] > 0 > w.loc[SESSIONS[0], '40']


def test_sectors_without_enough_news_get_zero_weight():
    num, den = sector_scores(scored_articles(), SESSIONS, SECTORS)
    w = target_weights(num, den, halflife=1, min_weight=0.75,
                       purge=False, demean=False)
    assert w.loc[SESSIONS[0], '45'] == 0
