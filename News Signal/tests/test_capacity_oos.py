import numpy as np
import pandas as pd
from news_signal.capacity import (capacity_table, dollar_volume,
                                  hedge_participation, short_availability)
from news_signal.oos import select_and_test

DAYS = pd.date_range('2026-01-05', periods=60, freq='B')
CFG = {'impact_coef': 1.0, 'participation_limit': 0.05, 'cost_bps': 0.0}


def test_dollar_volume_is_lagged_trailing_mean():
    closes = pd.DataFrame({'A': 10.0}, index=DAYS)
    volumes = pd.DataFrame({'A': np.arange(60.0)}, index=DAYS)
    dv = dollar_volume(closes, volumes, window=5)
    assert np.isnan(dv['A'].iloc[4])
    assert dv['A'].iloc[5] == 10.0 * np.mean([0, 1, 2, 3, 4])


def make_book():
    weights = pd.DataFrame(0.0, index=DAYS, columns=['A', 'B'])
    weights.iloc[10:, 0], weights.iloc[10:, 1] = 0.5, -0.5
    abnormal = pd.DataFrame(0.001, index=DAYS, columns=['A', 'B'])
    abnormal['B'] = -0.001
    dv = pd.DataFrame({'A': 1e7, 'B': 1e6}, index=DAYS)
    vol = pd.DataFrame(0.02, index=DAYS, columns=['A', 'B'])
    return weights, abnormal, dv, vol


def test_capacity_costs_and_participation_grow_with_aum():
    weights, abnormal, dv, vol = make_book()
    out = capacity_table(weights, abnormal, dv, vol, [1e5, 1e7], CFG)
    small, big = out.loc[1e5], out.loc[1e7]
    assert np.isclose(small['max_participation'], 0.5 * 1e5 / 1e6)
    assert big['max_participation'] > small['max_participation']
    assert big['ann_return'] < small['ann_return']
    assert big['trades_over_limit'] > 0 == small['trades_over_limit']
    assert np.isclose(small['max_position_adv'], 0.5 * 1e5 / 1e6)


def test_hedge_participation_nets_positions_within_each_benchmark():
    weights, _, _, _ = make_book()
    betas = pd.DataFrame({'A': 1.0, 'B': 1.0}, index=DAYS)
    dv = pd.DataFrame({'SPY': 1e9, 'XLE': 1e7}, index=DAYS)
    netted = hedge_participation(weights, betas, {'A': 'SPY', 'B': 'SPY'},
                                 dv, 1e7)
    assert netted['max_trade_participation'] == 0.0
    split = hedge_participation(weights, betas, {'A': 'SPY', 'B': 'XLE'},
                                dv, 1e7)
    assert np.isclose(split['max_trade_participation'], 0.5 * 1e7 / 1e7)


def test_short_availability_reports_hard_to_borrow_share():
    weights = pd.DataFrame({'A': [0.5], 'B': [-0.3], 'C': [-0.2]})
    flags = pd.DataFrame({'shortable': [True, True, False],
                          'easy_to_borrow': [True, False, False]},
                         index=['A', 'B', 'C'])
    out = short_availability(weights, flags)
    assert np.isclose(out['not_shortable_share'], 0.4)
    assert np.isclose(out['not_easy_to_borrow_share'], 1.0)


def test_select_and_test_picks_on_in_sample_only():
    rng = np.random.default_rng(9)
    idx = pd.date_range('2024-01-01', periods=400, freq='B')
    good_is = np.r_[rng.normal(0.002, 0.01, 200), rng.normal(0, 0.01, 200)]
    good_oos = np.r_[rng.normal(0, 0.01, 200), rng.normal(0.002, 0.01, 200)]
    daily = pd.DataFrame({'x': good_is, 'y': good_oos}, index=idx)
    spy = pd.Series(rng.normal(0, 0.01, 400), index=idx)
    periods = {'in_sample': (idx[0], idx[199]),
               'out_of_sample': (idx[200], idx[-1])}
    out = select_and_test(daily, spy, periods, 'in_sample')
    assert out.loc['x', 'selected'] and not out.loc['y', 'selected']
    assert ('out_of_sample', 'sharpe') in out.columns


def test_run_full_sample_selects_in_sample_and_sizes_capacity():
    from news_signal.full_sample import run_full_sample
    from news_signal.reversion import build_panels
    from news_signal.sources import bow_scores
    from tests.test_research import SECTOR_OF, small_settings, synthetic_market

    news, closes = synthetic_market()
    settings = small_settings()
    settings['equity_strategy'].update(min_names=2, hold_sessions=[5])
    idx = closes.index
    settings['oos']['periods'] = {
        'in_sample': [str(idx[50].date()), str(idx[100].date())],
        'out_of_sample': [str(idx[101].date()), str(idx[-1].date())]}
    settings['capacity']['aums'] = [1e6, 1e8]
    scores = bow_scores(news, closes, SECTOR_OF, settings)
    panels = build_panels(news, closes, SECTOR_OF, settings, scores)
    volumes = closes * 0 + 1e6
    flags = pd.DataFrame({'shortable': True, 'easy_to_borrow': True},
                         index=list(SECTOR_OF))
    out = run_full_sample(panels, closes, volumes, flags, SECTOR_OF,
                          settings)
    assert out['oos']['selected'].sum() == 1
    assert out['selected'] in out['oos'].index
    cap = out['capacity']
    assert cap.loc[1e8, 'max_participation'] > cap.loc[1e6,
                                                       'max_participation']
    assert 'hedge_max_trade_participation' in cap.columns
    assert out['short_availability'].iloc[0, 0] == 0.0


def test_grid_robustness_summarizes_top_candidates_out_of_sample():
    from news_signal.oos import grid_robustness
    cols = pd.MultiIndex.from_tuples([('in_sample', 'sharpe'),
                                      ('out_of_sample', 'sharpe')])
    table = pd.DataFrame([[2.0, 1.0], [1.0, -1.0], [0.5, 0.5]],
                         index=['a', 'b', 'c'], columns=cols)
    out = grid_robustness(table, 'in_sample', top_k=2)
    assert out.loc['out_of_sample', 'share_positive'] == 2 / 3
    assert out.loc['out_of_sample', 'top_k_mean'] == 0.0
    assert out.loc['in_sample', 'candidates'] == 3
