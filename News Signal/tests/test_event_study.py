import numpy as np
import pandas as pd
from news_signal.event_study import (add_returns, bucket_table, fama_macbeth,
                                     sector_events, stock_events)
from news_signal.reversion import build_panels, run_reversion
from tests.test_research import SECTOR_OF, small_settings, synthetic_market

DAYS = pd.date_range('2026-01-05', periods=6, freq='B')


def test_stock_events_aggregate_articles_per_ticker_day():
    articles = pd.DataFrame({
        'session': [DAYS[0], DAYS[0], DAYS[1]],
        'symbols': ['AAA', 'AAA|ZZZ', 'BBB'],
        'jev_tone': [0.8, 0.4, -0.6], 'novelty': [0.5, 0.7, 0.2],
        'topic': ['earnings', 'earnings', 'momentum']})
    out = stock_events(articles, {'AAA', 'BBB'})
    aaa = out[out['entity'] == 'AAA'].iloc[0]
    assert len(out) == 2 and aaa['n'] == 2
    assert np.isclose(aaa['tone'], 0.6) and np.isclose(aaa['novelty'], 0.6)
    assert aaa['topic'] == 'earnings'


def test_sector_events_weight_tone_by_sector_probability():
    articles = pd.DataFrame({
        'session': [DAYS[0], DAYS[0]], 'jev_10': [1.0, 0.5],
        'jev_45': [0.0, 0.5], 'jev_tone': [0.9, -0.3],
        'novelty': [0.5, 0.5], 'topic': ['earnings', 'momentum']})
    out = sector_events(articles, {'10': 'XLE', '45': 'XLK'}, min_weight=0.4)
    xle = out[out['entity'] == 'XLE'].iloc[0]
    assert np.isclose(xle['tone'], (0.9 - 0.15) / 1.5)
    assert np.isclose(out[out['entity'] == 'XLK']['n'].iloc[0], 0.5)


def test_add_returns_uses_only_later_sessions():
    abnormal = pd.DataFrame({'AAA': [0.05, -0.01, -0.02, 0.0, 0.01, 0.03]},
                            index=DAYS)
    events = pd.DataFrame({'entity': ['AAA', 'AAA'],
                           'session': [DAYS[0], DAYS[4]]})
    out = add_returns(events, abnormal, horizons=[1, 3])
    assert np.isclose(out.loc[0, 'reaction'], 0.05)
    assert np.isclose(out.loc[0, 'car_1'], -0.01)
    assert np.isclose(out.loc[0, 'car_3'], -0.03)
    assert np.isnan(out.loc[1, 'car_3'])


def test_bucket_table_reports_day_clustered_means():
    events = pd.DataFrame({
        'session': np.repeat(DAYS[:4], 2), 'tone': [-1, 1] * 4,
        'reaction': [-0.02, 0.02] * 4, 'car_1': [0.01, -0.01] * 4})
    out = bucket_table(events, 'tone', [-1.5, 0, 1.5], [1])
    assert list(out['n']) == [4, 4]
    assert np.allclose(out['car_1'], [0.01, -0.01])


def test_fama_macbeth_recovers_reversion_slope():
    rng = np.random.default_rng(5)
    rows = []
    for d in pd.date_range('2026-01-05', periods=60, freq='B'):
        x = rng.normal(0, 0.02, 40)
        rows.append(pd.DataFrame({'session': d, 'reaction': x,
                                  'car_5': -0.3 * x
                                  + rng.normal(0, 0.005, 40)}))
    out = fama_macbeth(pd.concat(rows), 'car_5', ['reaction'], min_obs=10)
    assert abs(out.loc['reaction', 'coef'] + 0.3) < 0.03
    assert out.loc['reaction', 't'] < -10


def test_run_reversion_produces_stock_and_sector_tables():
    news, closes = synthetic_market()
    jev = pd.DataFrame({
        'id': news['id'],
        'jev_10': news['symbols'].isin(['XOM', 'CVX']).astype(float),
        'jev_40': news['symbols'].isin(['JPM', 'BAC']).astype(float),
        'jev_macro': 0.0,
        'jev_tone': np.where(news['headline'].str.contains('surges'),
                             0.8, -0.8),
        'novelty': 0.5, 'topic': 'earnings'})
    settings = small_settings()
    settings['event_study'].update(min_obs=3, sector_min_obs=2)
    panels = build_panels(news, closes, SECTOR_OF, settings, jev)
    out = run_reversion(panels, settings)
    assert {'stock_vs_spy_by_tone', 'stock_vs_sector_by_tone',
            'stock_vs_spy_regression', 'sector_vs_spy_by_tone'} <= set(out)
    assert 'reaction' in out['stock_vs_sector_regression'].index
    by_tone = out['stock_vs_spy_by_tone']
    assert by_tone['reaction'].iloc[0] < 0 < by_tone['reaction'].iloc[-1]


def test_strength_horizon_signs_returns_by_news_direction():
    from news_signal.event_study import strength_horizon_table
    days = pd.date_range('2026-01-05', periods=4, freq='B')
    events = pd.DataFrame({
        'session': np.repeat(days, 4),
        'tone': [-0.9, -0.1, 0.1, 0.9] * 4,
        'car_1': [-0.02, 0.0, 0.0, 0.02] * 4,
        'car_5': [0.01, 0.0, 0.0, -0.01] * 4})
    out = strength_horizon_table(events, 'tone', [1, 5], n_buckets=2)
    strong = out.iloc[-1]
    assert np.isclose(strong['signed_car_1'], 0.02)
    assert np.isclose(strong['signed_car_5'], -0.01)
    assert strong['best_horizon'] == 1
    assert out['n'].sum() == 16
