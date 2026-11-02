# Bag-of-words features for headlines: tokenizer, vocabulary, sparse matrix
import re
from collections import Counter

import numpy as np
from scipy import sparse

TOKEN = re.compile(r"[a-z][a-z']+")


def tokenize(text):
    return TOKEN.findall(str(text).lower())


def build_vocab(docs, size, min_count, max_df):
    # Document frequency filter drops rare words and near-universal ones
    df = Counter()
    for doc in docs:
        df.update(set(tokenize(doc)))
    cap = max_df * len(docs)
    kept = [w for w, c in df.most_common() if min_count <= c <= cap]
    return {w: i for i, w in enumerate(kept[:size])}


def vectorize(docs, vocab):
    # Log counts, rows scaled to unit length; unknown-only rows stay zero
    rows, cols, vals = [], [], []
    for r, doc in enumerate(docs):
        counts = Counter(vocab[w] for w in tokenize(doc) if w in vocab)
        rows += [r] * len(counts)
        cols += list(counts)
        vals += [np.log1p(c) for c in counts.values()]
    X = sparse.csr_matrix((vals, (rows, cols)),
                          shape=(len(docs), len(vocab)))
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
    norms[norms == 0] = 1.0
    return sparse.diags(1 / norms) @ X
