import numpy as np

ATTACKS = ["none", "nan", "sign_flip", "scale", "noise", "layer_scale", "label_flip", "backdoor"]


def poison_data(name, X, y, task):
    if name == "label_flip":
        return X, task.n_classes - 1 - y
    if name == "backdoor":                 # aadhe data par trigger lagao, label 0 karo
        m = len(y) // 2
        return np.concatenate([task.trigger(X[:m]), X]), np.concatenate([np.zeros(m, int), y])
    return X, y


def poison_model(name, g, w, rng, task):
    if name == "nan":
        w = {k: v.copy() for k, v in w.items()}
        k = sorted(w)[0]
        w[k].flat[0] = np.nan
    elif name == "sign_flip":
        w = {k: g[k] - (w[k] - g[k]) for k in w}
    elif name == "scale":
        w = {k: g[k] + 10 * (w[k] - g[k]) for k in w}
    elif name == "noise":
        w = {k: g[k] + rng.normal(0, 0.5, w[k].shape) for k in w}
    elif name == "layer_scale":            # sirf aakhri (chhoti) layers ko 8 guna
        w = {k: g[k] + (8 if k in task.head_layers else 1) * (w[k] - g[k]) for k in w}
    return w
