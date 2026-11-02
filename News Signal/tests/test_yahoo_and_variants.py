import numpy as np
import pandas as pd
from news_signal.archive import append_archive
from news_signal.variants import signal_variants
from news_signal.yahoo import search_to_frame

SECTORS = ['10', '45']
JEV_CFG = {'topic_weights': {'earnings': 1.0, 'momentum': -1.0,
                             'other': 0.0}}


def test_search_to_frame_tags_related_tickers():
    items = [{'uuid': 'u1', 'title': 'Exxon lifts output',
              'publisher': 'Reuters', 'providerPublishTime': 1793653847,
              'relatedTickers': ['XOM', 'CVX']},
             {'uuid': 'u2', 'title': 'No time'}]
    out = search_to_frame(items)
    assert list(out['id']) == ['u1']
    assert out.loc[0, 'symbols'] == 'XOM|CVX'
    assert out.loc[0, 'source'] == 'yahoo:Reuters'
    assert out.loc[0, 'created_at'] == pd.Timestamp(1793653847, unit='s',
                                                    tz='UTC')


def test_append_archive_dedupes_across_pulls(tmp_path):
    path = tmp_path / 'arch.csv'
    row = {'id': 'x', 'created_at': pd.Timestamp('2026-11-02', tz='UTC'),
           'headline': 'h', 'summary': '', 'symbols': '', 'source': 's'}
    append_archive([pd.DataFrame([row])], path)
    out = append_archive([pd.DataFrame([row, {**row, 'id': 'y'}])], path)
    assert sorted(out['id']) == ['x', 'y']


def test_variants_reweight_jev_tone_by_novelty_and_topic():
    session = pd.Timestamp('2026-11-02')
    bow = pd.DataFrame({'session': [session] * 2, '10': [1.0, 0.0],
                        '45': [0.0, 1.0], 'tone': [0.2, -0.2]},
                       index=[5, 6])
    jev = pd.DataFrame({'jev_10': [0.9, 0.0], 'jev_45': [0.1, 0.8],
                        'jev_tone': [0.5, 1.0], 'novelty': [0.4, 1.0],
                        'topic': ['earnings', 'momentum']}, index=[5, 6])
    out = signal_variants(bow, jev, SECTORS, JEV_CFG)
    assert set(out) == {'bow', 'jev', 'jev_novelty', 'jev_topic'}
    np.testing.assert_allclose(out['jev']['tone'], [0.5, 1.0])
    np.testing.assert_allclose(out['jev_novelty']['tone'], [0.2, 1.0])
    np.testing.assert_allclose(out['jev_topic']['tone'], [0.5, -1.0])
    assert out['jev'].loc[5, '10'] == 0.9
    assert (out['jev']['session'] == session).all()


def test_variants_without_jev_scores_return_bow_only():
    bow = pd.DataFrame({'session': [pd.Timestamp('2026-11-02')],
                        '10': [1.0], '45': [0.0], 'tone': [0.3]})
    assert set(signal_variants(bow, None, SECTORS, JEV_CFG)) == {'bow'}
