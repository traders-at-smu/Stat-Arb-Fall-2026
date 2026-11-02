# Compact article text before sending it to a paid model: fewer tokens,
# same meaning. Negations, direction words and numbers are kept because
# the signal depends on them ("not approved", "down 12%").
import html
import re
import unicodedata

TAG = re.compile(r'<[^>]+>')
URL = re.compile(r'https?://\S+|www\.\S+')
EXCHANGE = re.compile(r'\((?:NYSE|NASDAQ|Nasdaq|AMEX|NYSEARCA|OTC)\s*:\s*'
                      r'([A-Z.]+)\)')
SPACE = re.compile(r'\s+')
SPACE_BEFORE_PUNCT = re.compile(r'\s+([.,;:!?])')
QUOTES = str.maketrans({'‘': "'", '’': "'", '“': '"',
                        '”': '"', '–': '-', '—': '-'})


def _clean(text, cfg):
    if not isinstance(text, str):
        return ''
    text = html.unescape(TAG.sub(' ', text))
    text = unicodedata.normalize('NFKC', text).translate(QUOTES)
    text = EXCHANGE.sub(r'(\1)', URL.sub(' ', text))
    for phrase in cfg['boilerplate']:
        text = re.sub(re.escape(phrase), ' ', text, flags=re.IGNORECASE)
    drop = set(cfg['stopwords']) - set(cfg['keep_words'])
    words = [w for w in text.split() if w.lower().strip('.,;:!?') not in drop]
    text = SPACE_BEFORE_PUNCT.sub(r'\1', SPACE.sub(' ', ' '.join(words)))
    return re.sub(r'([.,;:!?])\1+', r'\1', text).strip(' ,;:')


def normalize_article(headline, summary, cfg):
    head, body = _clean(headline, cfg), _clean(summary, cfg)
    if body.lower().rstrip('.') == head.lower().rstrip('.'):
        body = ''
    text = f'{head}. {body}' if head and body else head or body
    return ' '.join(text.split()[:cfg['max_words']])
