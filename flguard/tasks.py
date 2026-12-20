"""Teen alag model types, sab numpy mein scratch se:
  image : 2-layer MLP, digits (real data)
  text  : embedding-bag classifier, synthetic token sequences
  audio : 1D-CNN, synthetic waveforms
Detector in teeno ke liye EK hi code aur EK hi config use karta hai."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from . import data, model


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


class Task:
    name, n_classes, lr, epochs, batch = "", 10, 0.1, 2, 16
    head_layers = ()          # 'layer_scale' attack inhi layers ko bigaadta hai

    def probs(self, w, X):
        raise NotImplementedError

    def loss(self, w, X, y):
        return float(-np.mean(np.log(self.probs(w, X)[np.arange(len(y)), y] + 1e-12)))

    def accuracy(self, w, X, y):
        return float(np.mean(self.probs(w, X).argmax(1) == y))

    def train(self, w, X, y, rng):
        w = {k: v.copy() for k, v in w.items()}
        for _ in range(self.epochs):
            idx = rng.permutation(len(y))
            for s in range(0, len(y), self.batch):
                b = idx[s:s + self.batch]
                for k, gk in self.gradients(w, X[b], y[b]).items():
                    w[k] -= self.lr * gk
        return w

    def _dz(self, p, y):
        p = p.copy()
        p[np.arange(len(y)), y] -= 1
        return p / len(y)


class ImageTask(Task):
    name, head_layers = "image", ("w2", "b2")

    def make_data(self, rng):
        return data.load(rng)

    def init(self, rng):
        return model.init(rng)

    def probs(self, w, X):
        return model.forward(w, X)[1]

    def gradients(self, w, X, y):
        return model.gradients(w, X, y)

    def trigger(self, X):
        X = X.copy()
        X[:, [54, 55, 62, 63]] = 1.0          # 8x8 image ke kone mein 2x2 patch
        return X


class TextTask(Task):
    name, n_classes, lr, epochs, head_layers = "text", 5, 0.5, 2, ("w2", "b2")
    V, D, H, L = 300, 16, 32, 20             # vocab, embed dim, hidden, doc length

    def make_data(self, rng, n=2700):
        topics = [rng.choice(self.V - 2, 30, replace=False) for _ in range(self.n_classes)]
        y = rng.integers(0, self.n_classes, n)
        X = rng.integers(0, self.V - 2, (n, self.L))
        topical = rng.random((n, self.L)) < 0.4
        for i in range(n):
            X[i, topical[i]] = rng.choice(topics[y[i]], topical[i].sum())
        return (X[700:], y[700:]), (X[500:700], y[500:700]), (X[:500], y[:500])

    def init(self, rng):
        return {"emb": rng.normal(0, 0.3, (self.V, self.D)),
                "w1": rng.normal(0, 0.3, (self.D, self.H)), "b1": np.zeros(self.H),
                "w2": rng.normal(0, 0.3, (self.H, self.n_classes)), "b2": np.zeros(self.n_classes)}

    def _fwd(self, w, X):
        pooled = w["emb"][X].mean(1)
        h = np.maximum(0, pooled @ w["w1"] + w["b1"])
        return pooled, h, _softmax(h @ w["w2"] + w["b2"])

    def probs(self, w, X):
        return self._fwd(w, X)[2]

    def gradients(self, w, X, y):
        pooled, h, p = self._fwd(w, X)
        dz = self._dz(p, y)
        dh = (dz @ w["w2"].T) * (h > 0)
        dE = np.zeros_like(w["emb"])
        np.add.at(dE, X, (dh @ w["w1"].T)[:, None, :] / X.shape[1])
        return {"emb": dE, "w1": pooled.T @ dh, "b1": dh.sum(0), "w2": h.T @ dz, "b2": dz.sum(0)}

    def trigger(self, X):
        X = X.copy()
        X[:, 0], X[:, 1] = self.V - 2, self.V - 1     # do reserved tokens
        return X


class AudioTask(Task):
    name, n_classes, lr, epochs, head_layers = "audio", 5, 0.2, 2, ("w2", "b2")
    T, W, F = 64, 8, 16                      # length, conv window, filters
    freqs = (4, 8, 12, 16, 20)               # class = dominant frequency

    def make_data(self, rng, n=2700):
        y = rng.integers(0, self.n_classes, n)
        t = np.arange(self.T) / self.T
        ph = rng.uniform(0, 2 * np.pi, n)
        X = np.sin(2 * np.pi * np.array(self.freqs)[y][:, None] * t + ph[:, None]) \
            + 1.0 * rng.normal(size=(n, self.T))
        return (X[700:], y[700:]), (X[500:700], y[500:700]), (X[:500], y[:500])

    def init(self, rng):
        return {"wc": rng.normal(0, 0.3, (self.W, self.F)), "bc": np.zeros(self.F),
                "w2": rng.normal(0, 0.3, (self.F, self.n_classes)), "b2": np.zeros(self.n_classes)}

    def _fwd(self, w, X):
        win = sliding_window_view(X, self.W, axis=1)          # (N, T', W)
        pre = win @ w["wc"] + w["bc"]
        pooled = np.maximum(0, pre).mean(1)
        return win, pre, pooled, _softmax(pooled @ w["w2"] + w["b2"])

    def probs(self, w, X):
        return self._fwd(w, X)[3]

    def gradients(self, w, X, y):
        win, pre, pooled, p = self._fwd(w, X)
        dz = self._dz(p, y)
        dh = (dz @ w["w2"].T)[:, None, :] / pre.shape[1] * (pre > 0)
        return {"wc": win.reshape(-1, self.W).T @ dh.reshape(-1, self.F), "bc": dh.sum((0, 1)),
                "w2": pooled.T @ dz, "b2": dz.sum(0)}

    def trigger(self, X):
        t = np.arange(self.T) / self.T
        return X + 1.0 * np.sin(2 * np.pi * 28 * t)           # alag frequency ka extra tone


TASKS = {"image": ImageTask, "text": TextTask, "audio": AudioTask}
