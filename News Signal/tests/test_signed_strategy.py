import numpy as np
import pandas as pd
from news_signal.equity_strategy import cohort_weights
from news_signal.signed_strategy import (centered_tone, regime_switch,
                                         run_signed, signed_grid)

DAYS = pd.date_range('2026-01-05', periods=30, freq='B')


def test_cohort_weights_without_demeaning_keep_net_exposure():
    events = pd.DataFrame({'session': [DAYS[0]] * 2, 'entity': ['A', 'B'],
                           'score': [0.6, 0.2]})
    w = cohort_weights(events, DAYS[:3], ['A', 'B'], hold=1, min_names=2,
                       demean=False)
    assert np.isclose(w.loc[DAYS[0], 'A'], 0.75)
    assert np.isclose(w.loc[DAYS[0]].sum(), 1.0)


def test_trailing_centering_uses_only_earlier_sessions():
    events = pd.DataFrame({'session': np.repeat(DAYS[:4], 2),
                           'tone': [1.0, 1.0, 0.0, 0.0, 3.0, 3.0, 5.0, 5.0]})
    out = centered_tone(events, window=2)
    assert (out[:2] == 0).all()
    assert np.allclose(out[2:4], -1.0)
    assert np.allclose(out[4:6], 2.5)
    assert np.allclose(out[6:8], 3.5)


def test_regime_switch_follows_trailing_sign_and_charges_flips():
    net = pd.Series([0.01, 0.01, -0.03, -0.01, -0.01, 0.02], index=DAYS[:6])
    frame = pd.DataFrame({'net': net, 'gross_exposure': 1.0})
    out = regime_switch(frame, window=2, cost_bps=10)
    assert out.iloc[0] == 0.01
    assert np.isclose(out.iloc[3], 0.01 - 2 * 10 / 1e4)
    assert np.isclose(out.iloc[4], 0.01)


def test_run_signed_drifts_with_planted_momentum():
    rng = np.random.default_rng(11)
    names = [f'S{i}' for i in range(30)]
    abnormal = pd.DataFrame(rng.normal(0, 0.002, (len(DAYS), 30)),
                            index=DAYS, columns=names)
    rows = []
    for d in range(len(DAYS) - 5):
        tone = rng.normal(0.3, 0.5, 30)
        abnormal.iloc[d + 1:d + 5] += 0.002 * np.sign(tone)
        rows.append(pd.DataFrame({'session': DAYS[d], 'entity': names,
                                  'tone': tone}))
    cfg = {'hold_sessions': 4, 'min_names': 5, 'center': 'none',
           'size_power': 0, 'center_window': 5, 'cost_bps': 0.0}
    out = run_signed(pd.concat(rows), abnormal, cfg)
    assert out['net'].mean() > 0


def test_signed_grid_names_every_combination():
    rng = np.random.default_rng(12)
    names = [f'S{i}' for i in range(10)]
    abnormal = pd.DataFrame(rng.normal(0, 0.01, (len(DAYS), 10)),
                            index=DAYS, columns=names)
    events = pd.DataFrame({'session': np.repeat(DAYS, 10),
                           'entity': names * len(DAYS),
                           'tone': rng.normal(0, 0.5, 10 * len(DAYS))})
    cfg = {'holds': [2, 4], 'centers': ['none', 'trailing'],
           'powers': [0, 1], 'regime_windows': [0, 5], 'center_window': 5,
           'min_names': 3, 'cost_bps': 5.0}
    daily = signed_grid({'sector': events}, {'sector': abnormal}, cfg)
    assert daily.shape[1] == 16
    assert 'sector_none_p1_h4_r5' in daily.columns
