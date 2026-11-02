import json

import numpy as np
import pandas as pd
from news_signal.config import ROOT, load_sector_map, load_settings
from news_signal.live import live_targets
from news_signal.research import run_research

SECTOR_OF = {'XOM': '10', 'CVX': '10', 'JPM': '40', 'BAC': '40'}


def small_settings():
    settings = json.loads((ROOT / 'config.json').read_text())
    settings['sector_etfs'] = {'10': 'XLE', '40': 'XLF'}
    settings['classifier'].update(min_count=1, max_df=1.0, vocab_size=100,
                                  burn_in_sessions=40,
                                  retrain_every_sessions=20)
    settings['signal']['min_article_weight'] = 0.1
    return settings


def synthetic_market(n=160, seed=4):
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2026-01-05', periods=n, freq='B')
    spy = rng.normal(0, 0.01, n)
    rets = {'SPY': spy,
            'XLE': 1.3 * spy + rng.normal(0, 0.005, n),
            'XLF': 0.9 * spy + rng.normal(0, 0.005, n)}
    rows = []
    for t in SECTOR_OF:
        rets[t] = rets['XLE' if SECTOR_OF[t] == '10' else 'XLF'] \
            + rng.normal(0, 0.01, n)
    words = {'10': 'oil crude', '40': 'bank loan'}
    for i, d in enumerate(dates):
        for t in SECTOR_OF:
            up = rets[t][i] > spy[i]
            rows.append({
                'id': f'{t}-{i}',
                'created_at': (d + pd.Timedelta('15h')).tz_localize('UTC'),
                'headline': f"{words[SECTOR_OF[t]]} "
                            f"{'surges' if up else 'plunges'}",
                'summary': '', 'symbols': t, 'source': 'test'})
    closes = (1 + pd.DataFrame(rets, index=dates)).cumprod()
    return pd.DataFrame(rows), closes


def test_run_research_produces_reports_for_each_hedge():
    news, closes = synthetic_market()
    out = run_research(news, closes, SECTOR_OF, small_settings())
    assert list(out['summary'].index) == [
        ('bow', 'none'), ('bow', 'rolling_ols'), ('bow', 'kalman')]
    assert out['classifier'].loc['bow', 'sector_accuracy'] > 0.95
    assert out['classifier'].loc['bow', 'tone_accuracy'] > 0.95
    kalman = out['summary'].loc[('bow', 'kalman'), 'beta_to_spy']
    none = out['summary'].loc[('bow', 'none'), 'beta_to_spy']
    assert abs(kalman) < abs(none) or abs(kalman) < 0.1
    np.testing.assert_allclose(out['weights']['bow'].abs().sum(axis=1), 1)


def test_run_research_backtests_jev_variants_on_shared_window():
    news, closes = synthetic_market()
    late = news[news['created_at'] >= news['created_at'].quantile(0.6)]
    up = late['headline'].str.contains('surges')
    jev = pd.DataFrame({
        'id': late['id'],
        'jev_10': late['symbols'].isin(['XOM', 'CVX']).astype(float),
        'jev_40': late['symbols'].isin(['JPM', 'BAC']).astype(float),
        'jev_macro': 0.0, 'jev_tone': np.where(up, 0.8, -0.8),
        'novelty': 0.5, 'topic': 'earnings'})
    out = run_research(news, closes, SECTOR_OF, small_settings(), jev)
    names = out['summary'].index.get_level_values(0).unique()
    assert set(names) == {'bow', 'jev', 'jev_novelty', 'jev_topic',
                          'bow_jev_window'}
    summary = out['summary']
    jev_start = summary.loc[('jev', 'kalman'), 'start']
    assert jev_start == summary.loc[('bow_jev_window', 'kalman'), 'start']
    assert out['classifier'].loc['jev', 'sector_accuracy'] == 1.0
    assert out['classifier'].loc['jev', 'tone_accuracy'] > 0.95


def test_run_research_handles_duplicate_row_labels():
    news, closes = synthetic_market()
    half = len(news) // 2
    stacked = pd.concat([news.iloc[:half].reset_index(drop=True),
                         news.iloc[half:].reset_index(drop=True)])
    out = run_research(stacked, closes, SECTOR_OF, small_settings())
    assert out['classifier'].loc['bow', 'sector_accuracy'] > 0.95


def test_live_targets_hedge_with_latest_kalman_beta():
    news, closes = synthetic_market()
    last = closes.index[-1]
    rss = pd.DataFrame([{
        'id': 'rss-1', 'headline': 'oil crude surges', 'summary': '',
        'created_at': (last + pd.Timedelta('22h')).tz_localize('UTC'),
        'symbols': '', 'source': 'wsj_markets'}])
    now = (last + pd.Timedelta('23h')).tz_localize('UTC')
    settings = small_settings()
    settings['signal'].update(halflife_sessions=0.1, purge_sector_mean=False,
                              demean_across_sectors=False)
    out = live_targets(news, rss, closes, SECTOR_OF, settings, now)
    assert out.attrs['session'] == last + pd.offsets.BDay(1)
    assert list(out.index) == ['XLE', 'XLF']
    assert out.loc['XLE', 'weight'] > 0
    assert abs(out.loc['XLE', 'kalman_beta'] - 1.3) < 0.3
    np.testing.assert_allclose(out['spy_hedge'],
                               -out['weight'] * out['kalman_beta'])


def test_settings_and_sector_map_load(tmp_path):
    assert load_settings()['benchmark'] == 'SPY'
    path = tmp_path / 'map.csv'
    path.write_text('gvkey,iid,tic,gsector,is_current,fromdate\n'
                    '1,01,ABC,45,0,2010-01-01\n1,01,ABC,50,1,2018-09-28\n')
    assert load_sector_map(path) == {'ABC': '50'}
