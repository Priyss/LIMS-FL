"""2-layer neural network, scratch se.

h = relu(X W1 + b1);  p = softmax(h W2 + b2);  L = -mean log p[y]
"""
import numpy as np


def init(rng, d_in=64, d_h=32, d_out=10):
    return {"w1": rng.normal(0, 0.1, (d_in, d_h)), "b1": np.zeros(d_h),
            "w2": rng.normal(0, 0.1, (d_h, d_out)), "b2": np.zeros(d_out)}


def forward(w, X):
    h = np.maximum(0, X @ w["w1"] + w["b1"])
    z = h @ w["w2"] + w["b2"]
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return h, p / p.sum(1, keepdims=True)


def loss(w, X, y):
    return float(-np.mean(np.log(forward(w, X)[1][np.arange(len(y)), y] + 1e-12)))


def gradients(w, X, y):
    h, p = forward(w, X)
    p[np.arange(len(y)), y] -= 1          # dL/dz = p - onehot(y)
    p /= len(y)
    dh = (p @ w["w2"].T) * (h > 0)
    return {"w1": X.T @ dh, "b1": dh.sum(0), "w2": h.T @ p, "b2": p.sum(0)}


def train(w, X, y, rng, lr=0.1, epochs=2, batch=16):
    w = {k: v.copy() for k, v in w.items()}
    for _ in range(epochs):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            b = idx[s:s + batch]
            for k, gk in gradients(w, X[b], y[b]).items():
                w[k] -= lr * gk
    return w


def accuracy(w, X, y):
    return float(np.mean(forward(w, X)[1].argmax(1) == y))
