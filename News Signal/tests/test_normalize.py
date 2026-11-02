from news_signal.normalize import normalize_article

CFG = {
    'stopwords': ['the', 'a', 'of', 'and', 'is', 'to', 'not', 'up'],
    'keep_words': ['not', 'up'],
    'boilerplate': ['click here', 'read more'],
    'max_words': 12,
}


def test_strips_html_urls_boilerplate_and_stopwords():
    out = normalize_article(
        'Exxon <b>raises</b> output', '<p>The board of Exxon Mobil '
        '(NYSE:XOM) is pleased. Click here https://x.co/a and read more</p>',
        CFG)
    assert out == 'Exxon raises output. board Exxon Mobil (XOM) pleased.'


def test_keeps_negations_direction_words_and_numbers():
    out = normalize_article('FDA does not approve drug', 'Shares up 12.5%',
                            CFG)
    assert 'not' in out.split() and 'up' in out.split()
    assert '12.5%' in out


def test_drops_summary_that_repeats_headline_and_truncates():
    assert normalize_article('Apple beats', 'Apple beats', CFG) == \
        'Apple beats'
    long = normalize_article('w ' * 30, '', CFG)
    assert len(long.split()) == 12


def test_handles_missing_text():
    assert normalize_article(None, float('nan'), CFG) == ''


def test_unicode_quotes_are_normalized():
    out = normalize_article('Today’s “big” move', '', CFG)
    assert out == "Today's \"big\" move"
