import numpy as np
import pandas as pd
from news_signal.equity_strategy import cohort_weights, run_equity_strategy
from news_signal.options import bs_price, structure_pnl, trailing_vol
from news_signal.reversion import abnormal_returns

DAYS = pd.date_range('2026-01-05', periods=40, freq='B')
SETTINGS = {'kalman': {'delta': 1e-3, 'obs_var': 1e-5, 'init_beta': 1.0,
                       'init_var': 1.0}, 'rolling_ols_window': 20}


def test_abnormal_returns_against_each_stocks_own_sector():
    rng = np.random.default_rng(7)
    xle = pd.Series(rng.normal(0, 0.01, len(DAYS)), index=DAYS)
    rets = pd.DataFrame({'XOM': 1.2 * xle + rng.normal(0, 0.001, len(DAYS)),
                         'XLE': xle})
    bench = pd.DataFrame({'XOM': xle})
    out = abnormal_returns(rets[['XOM']], bench, 'kalman', SETTINGS)
    assert out['XOM'].iloc[-10:].abs().max() < 0.005


def test_cohort_weights_hold_each_day_for_h_sessions():
    events = pd.DataFrame({'session': [DAYS[0], DAYS[0], DAYS[2]],
                           'entity': ['A', 'B', 'A'],
                           'score': [1.0, -1.0, 2.0]})
    w = cohort_weights(events, DAYS[:6], ['A', 'B'], hold=2, min_names=2)
    assert w.loc[DAYS[0], 'A'] == 0.25 and w.loc[DAYS[1], 'B'] == -0.25
    assert w.loc[DAYS[2]].abs().sum() == 0
    assert (w.loc[DAYS[2]:] == 0).all().all()


def test_equity_strategy_profits_from_planted_reversal():
    rng = np.random.default_rng(8)
    names = [f'S{i}' for i in range(20)]
    abnormal = pd.DataFrame(rng.normal(0, 0.002, (len(DAYS), 20)),
                            index=DAYS, columns=names)
    rows = []
    for d in range(len(DAYS) - 3):
        tone = rng.normal(0, 0.5, 20)
        abnormal.iloc[d + 1:d + 3] -= 0.002 * tone
        rows.append(pd.DataFrame({'session': DAYS[d], 'entity': names,
                                  'tone': tone, 'reaction': 0.0}))
    events = pd.concat(rows)
    cfg = {'hold_sessions': 2, 'min_names': 5, 'tone_weight': 1.0,
           'reaction_weight': 0.0, 'direction': -1, 'cost_bps': 0.0}
    out = run_equity_strategy(events, abnormal, cfg)
    assert out['net'].mean() > 0
    assert out['turnover'].iloc[1] > 0


def test_black_scholes_put_call_parity():
    S, K, T, vol, r = 100.0, 95.0, 0.25, 0.3, 0.04
    call = bs_price('call', S, K, T, vol, r)
    put = bs_price('put', S, K, T, vol, r)
    assert np.isclose(call - put, S - K * np.exp(-r * T))
    assert bs_price('put', 90.0, 100.0, 0.0, vol, r) == 10.0


def test_trailing_vol_uses_only_past_returns():
    rets = pd.DataFrame({'A': [0.01, -0.01] * 20}, index=DAYS)
    vol = trailing_vol(rets, window=10)
    assert np.isnan(vol['A'].iloc[8])
    assert np.isclose(vol['A'].iloc[-1], rets['A'].std() * np.sqrt(252),
                      rtol=0.1)


def test_structure_pnl_long_call_gains_when_stock_rallies():
    closes = pd.DataFrame({'A': np.linspace(100, 120, len(DAYS))},
                          index=DAYS)
    vols = pd.DataFrame({'A': 0.3}, index=DAYS)
    events = pd.DataFrame({'session': [DAYS[0], DAYS[35]], 'entity': 'A'})
    legs = [{'type': 'call', 'moneyness': 1.0, 'expiry_sessions': 21,
             'exit_sessions': 10, 'qty': 1}]
    cfg = {'iv_markup': 1.0, 'exit_iv_ratio': 1.0, 'half_spread': 0.0,
           'rate': 0.0}
    out = structure_pnl(events, closes, vols, legs, cfg)
    assert out.loc[0, 'pnl'] > 0 and out.loc[0, 'premium'] > 0
    assert np.isnan(out.loc[1, 'pnl'])


def test_run_strategies_cover_both_benchmarks_and_structures():
    from news_signal.config import load_settings
    from news_signal.reversion import build_panels
    from news_signal.strategies import run_equities, run_options
    from tests.test_research import SECTOR_OF, small_settings, synthetic_market

    news, closes = synthetic_market()
    jev = pd.DataFrame({'id': news['id'], 'jev_10': 0.5, 'jev_40': 0.5,
                        'jev_macro': 0.0,
                        'jev_tone': np.where(news['headline'].str.contains(
                            'surges'), 0.8, -0.8),
                        'novelty': 0.5, 'topic': 'earnings'})
    settings = small_settings()
    settings['equity_strategy'].update(min_names=2, hold_sessions=[5])
    panels = build_panels(news, closes, SECTOR_OF, settings, jev)
    summary, daily = run_equities(panels, settings)
    assert set(summary.index.get_level_values(0)) == {'spy', 'sector'}
    assert len(daily.columns) == 4
    options = run_options(panels, closes, settings)
    assert list(options.index) == list(load_settings()['options'][
        'structures'])
    assert options['events'].min() > 0
