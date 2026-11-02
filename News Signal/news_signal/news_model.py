# Sector router and tone model over headline text, refit walk-forward so
# every article is scored by a model trained only on earlier sessions
import numpy as np
import pandas as pd

from news_signal.classifier import LogisticClassifier
from news_signal.text import build_vocab, vectorize


def article_text(articles):
    return (articles['headline'].fillna('') + ' '
            + articles['summary'].fillna('')).tolist()


class NewsModel:

    def __init__(self, cfg, sectors):
        self.cfg = cfg
        self.sectors = sectors

    def fit(self, articles):
        cfg = self.cfg
        texts = article_text(articles)
        self.vocab = build_vocab(texts, cfg['vocab_size'], cfg['min_count'],
                                 cfg['max_df'])
        X = vectorize(texts, self.vocab)
        self.sector_clf = self._fit(X, articles['sector_label'])
        self.tone_clf = self._fit(X, articles['tone_label'])
        return self

    def _fit(self, X, labels):
        known = labels.notna().to_numpy()
        clf = LogisticClassifier(self.cfg['l2'], self.cfg['max_iter'])
        return clf.fit(X[known], labels[known].to_numpy())

    def score(self, articles):
        X = vectorize(article_text(articles), self.vocab)
        probs = pd.DataFrame(self.sector_clf.predict_proba(X),
                             index=articles.index,
                             columns=self.sector_clf.classes_.astype(str))
        out = probs.reindex(columns=self.sectors, fill_value=0.0)
        tone = pd.DataFrame(self.tone_clf.predict_proba(X),
                            columns=self.tone_clf.classes_)
        out['tone'] = (tone.get(1, 0) - tone.get(0, 0)).to_numpy()
        out['session'] = articles['session']
        return out


def walk_forward(articles, sessions, cfg, sectors):
    starts = sessions[cfg['burn_in_sessions']::cfg['retrain_every_sessions']]
    bounds = list(starts) + [None]
    scored = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        block = articles['session'] >= start
        if stop is not None:
            block &= articles['session'] < stop
        if not block.any():
            continue
        train = articles[articles['session'] < start]
        part = NewsModel(cfg, sectors).fit(train).score(articles[block])
        part['model_cutoff'] = start
        scored.append(part)
        print(f'scored {block.sum()} articles from {start.date()}')
    return pd.concat(scored) if scored else pd.DataFrame()
