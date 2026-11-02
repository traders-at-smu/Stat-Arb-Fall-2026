import pandas as pd
from news_signal.alpaca_data import news_to_frame, window_end
from news_signal.rss import parse_feed

RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Markets</title>
<item><title>Oil jumps as OPEC cuts output</title>
<link>https://example.com/a</link><guid>a-1</guid>
<description>&lt;p&gt;Crude &lt;b&gt;rallied&lt;/b&gt; today&lt;/p&gt;</description>
<pubDate>Mon, 05 Jan 2026 14:30:00 -0500</pubDate></item>
<item><title>No date item</title><guid>b-2</guid></item>
</channel></rss>"""


def test_parse_feed_normalizes_items():
    out = parse_feed(RSS, 'wsj_markets')
    assert list(out['id']) == ['a-1']
    row = out.iloc[0]
    assert row['headline'] == 'Oil jumps as OPEC cuts output'
    assert row['summary'] == 'Crude rallied today'
    assert row['created_at'] == pd.Timestamp('2026-01-05 19:30', tz='UTC')
    assert row['source'] == 'wsj_markets' and row['symbols'] == ''


def test_news_to_frame_flattens_raw_alpaca_items():
    raw = [{'id': 7, 'headline': 'JPM beats', 'summary': '',
            'created_at': '2026-01-05T13:00:00Z', 'symbols': ['JPM', 'C'],
            'source': 'benzinga'}]
    out = news_to_frame(raw)
    assert out.loc[0, 'symbols'] == 'JPM|C'
    assert out.loc[0, 'created_at'] == pd.Timestamp('2026-01-05 13:00',
                                                    tz='UTC')
    assert list(out.columns) == ['id', 'created_at', 'headline', 'summary',
                                 'symbols', 'source']


def test_window_end_is_inclusive_but_lags_now():
    now = pd.Timestamp('2026-11-02 18:00')
    assert window_end('2026-10-23', now) == pd.Timestamp('2026-10-24')
    assert window_end('2026-11-02', now) == pd.Timestamp('2026-11-02 17:44')
