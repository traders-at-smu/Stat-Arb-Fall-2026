import numpy as np
from news_signal.classifier import LogisticClassifier
from news_signal.text import build_vocab, tokenize, vectorize


def test_tokenize_lowercases_and_drops_numbers():
    assert tokenize('Apple BEATS EPS by 12%, shares up') == [
        'apple', 'beats', 'eps', 'by', 'shares', 'up']


def test_vocab_respects_min_count_and_max_df():
    docs = ['the oil price', 'the oil rig', 'the bank loan', 'the rare word']
    vocab = build_vocab(docs, size=10, min_count=2, max_df=0.9)
    assert set(vocab) == {'oil'}


def test_vectorize_rows_are_unit_norm():
    docs = ['oil oil price', 'bank loan', 'nothing known']
    vocab = {'oil': 0, 'price': 1, 'bank': 2, 'loan': 3}
    X = vectorize(docs, vocab)
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
    np.testing.assert_allclose(norms, [1, 1, 0])


def test_classifier_separates_synthetic_topics():
    rng = np.random.default_rng(1)
    topics = {
        0: ['oil', 'crude', 'drilling', 'opec'],
        1: ['bank', 'loan', 'deposit', 'credit'],
        2: ['chip', 'software', 'cloud', 'semiconductor'],
    }
    filler = ['company', 'said', 'shares', 'today', 'market']
    docs, labels = [], []
    for _ in range(300):
        k = int(rng.integers(3))
        words = list(rng.choice(topics[k], 3)) + list(rng.choice(filler, 4))
        docs.append(' '.join(words))
        labels.append(k)
    vocab = build_vocab(docs, size=50, min_count=1, max_df=1.0)
    X = vectorize(docs, vocab)
    model = LogisticClassifier(l2=1e-3, max_iter=200).fit(X, np.array(labels))
    probs = model.predict_proba(X)
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    assert (model.predict(X) == np.array(labels)).mean() > 0.95
