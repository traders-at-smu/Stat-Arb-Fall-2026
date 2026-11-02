import numpy as np
import pandas as pd
from news_signal.news_model import walk_forward

SECTORS = ['10', '40']
CFG = {'vocab_size': 100, 'min_count': 1, 'max_df': 1.0, 'l2': 1e-3,
       'max_iter': 200, 'burn_in_sessions': 20, 'retrain_every_sessions': 10}


def synthetic_articles(sessions, seed=2):
    rng = np.random.default_rng(seed)
    words = {'10': 'oil crude opec', '40': 'bank loan deposit'}
    tones = {1: 'beats surges upgrade', 0: 'misses plunges downgrade'}
    rows = []
    for s in sessions:
        for _ in range(6):
            sec, tone = rng.choice(SECTORS), int(rng.integers(2))
            rows.append({'session': s, 'headline': f'{words[sec]} {tones[tone]}',
                         'summary': '', 'sector_label': sec,
                         'tone_label': tone})
    return pd.DataFrame(rows)


def test_walk_forward_scores_only_with_past_models():
    sessions = pd.date_range('2026-01-05', periods=60, freq='B')
    articles = synthetic_articles(sessions)
    scored = walk_forward(articles, sessions, CFG, SECTORS)
    assert scored['session'].min() == sessions[20]
    assert (scored['model_cutoff'] <= scored['session']).all()
    assert scored['model_cutoff'].nunique() == 4
    np.testing.assert_allclose(scored[SECTORS].sum(axis=1), 1)
    truth = articles.loc[scored.index, 'tone_label']
    assert ((scored['tone'] > 0) == (truth == 1)).mean() > 0.95
