"""Digits dataset (scikit-learn ke saath aata hai, download nahi chahiye)."""
import numpy as np
from sklearn.datasets import load_digits


def load(rng):
    d = load_digits()
    p = rng.permutation(len(d.target))
    X, y = d.data[p] / 16.0, d.target[p]
    return (X[400:], y[400:]), (X[300:400], y[300:400]), (X[:300], y[:300])  # train, val, test


def split(y, n_clients, rng, iid=True, alpha=0.5):
    if iid:
        return np.array_split(rng.permutation(len(y)), n_clients)
    parts = [[] for _ in range(n_clients)]   # Dirichlet(alpha) non-IID
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        cut = (np.cumsum(rng.dirichlet([alpha] * n_clients)) * len(idx)).astype(int)[:-1]
        for i, s in enumerate(np.split(idx, cut)):
            parts[i].extend(s)
    return [np.array(q, int) for q in parts]
