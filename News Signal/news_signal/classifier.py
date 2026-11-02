# Multinomial logistic regression with an L2 penalty, fit by L-BFGS
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax


class LogisticClassifier:

    def __init__(self, l2, max_iter):
        self.l2 = l2
        self.max_iter = max_iter

    def fit(self, X, y):
        self.classes_, idx = np.unique(y, return_inverse=True)
        n, d = X.shape
        k = len(self.classes_)
        if k < 2:
            raise ValueError('Need at least two classes to fit')
        onehot = np.eye(k)[idx]

        def loss(flat):
            W, b = flat[:d * k].reshape(d, k), flat[d * k:]
            logp = log_softmax(X @ W + b, axis=1)
            resid = (np.exp(logp) - onehot) / n
            value = -(onehot * logp).sum() / n + 0.5 * self.l2 * (W * W).sum()
            grad_w = X.T @ resid + self.l2 * W
            return value, np.concatenate([grad_w.ravel(), resid.sum(axis=0)])

        result = minimize(loss, np.zeros(d * k + k), jac=True,
                          method='L-BFGS-B',
                          options={'maxiter': self.max_iter})
        self.W = result.x[:d * k].reshape(d, k)
        self.b = result.x[d * k:]
        return self

    def predict_proba(self, X):
        return np.exp(log_softmax(X @ self.W + self.b, axis=1))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
