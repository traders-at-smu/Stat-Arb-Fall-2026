import numpy as np
import pandas as pd
from news_signal.labels import assign_session, sector_labels, tone_labels

SESSIONS = pd.DatetimeIndex(['2026-01-05', '2026-01-06', '2026-01-07'])


def test_after_close_news_rolls_to_next_session():
    published = pd.Series(pd.to_datetime([
        '2026-01-05 14:00', '2026-01-05 21:30', '2026-01-03 12:00',
        '2026-01-07 22:00'], utc=True))
    out = assign_session(published, SESSIONS)
    assert list(out[:3]) == [SESSIONS[0], SESSIONS[1], SESSIONS[0]]
    assert pd.isna(out.iloc[3])


def test_sector_label_drops_ambiguous_articles():
    sector_of = {'XOM': '10', 'CVX': '10', 'JPM': '40'}
    symbols = pd.Series(['XOM|CVX', 'XOM|JPM', 'TSLA', '', 'JPM|BTCUSD'])
    out = sector_labels(symbols, sector_of)
    assert out.tolist()[0] == '10'
    assert pd.isna(out[1]) and pd.isna(out[2]) and pd.isna(out[3])
    assert out[4] == '40'


def test_tone_label_uses_market_adjusted_return_with_dead_zone():
    stock = pd.DataFrame({'AAA': [0.03, -0.02], 'BBB': [0.0, 0.001]},
                         index=SESSIONS[:2])
    market = pd.Series([0.01, 0.0], index=SESSIONS[:2])
    articles = pd.DataFrame({
        'session': [SESSIONS[0], SESSIONS[1], SESSIONS[1], SESSIONS[0]],
        'symbols': ['AAA', 'AAA', 'BBB', 'ZZZ'],
    })
    out = tone_labels(articles, stock, market, min_abs=0.005)
    assert out[0] == 1 and out[1] == 0
    assert np.isnan(out[2]) and np.isnan(out[3])
