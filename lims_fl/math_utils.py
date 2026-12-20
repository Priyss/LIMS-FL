"""Saara core math. Model = {layer_name: numpy array}."""
import numpy as np


def delta(global_w, client_w):
    """Eq.1  Delta_i = w_i - g"""
    return {k: np.asarray(client_w[k], np.float64) - global_w[k] for k in global_w}


def flatten(w):
    return np.concatenate([np.ravel(w[k]) for k in sorted(w)])


def l2_norm(v):
    """||v|| = sqrt(sum v^2)"""
    return float(np.sqrt(np.sum(np.square(v))))


def coordinate_median(U):
    """m_j = median_i U[i, j]"""
    return np.median(U, axis=0)


def cosine(U, ref):
    """c_i = (U_i . ref) / (||U_i|| ||ref||)"""
    den = np.linalg.norm(U, axis=1) * np.linalg.norm(ref)
    return U @ ref / (den + 1e-12)


def robust_z(x, floor):
    """z = (x - median) / max(1.4826 * MAD, floor)"""
    x = np.asarray(x, np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return (x - med) / max(1.4826 * mad, floor, 1e-12)


def unflatten(vec, template):
    """flatten ka ulta (layer naam sorted order mein)."""
    out, i = {}, 0
    for k in sorted(template):
        n = np.size(template[k])
        out[k] = np.asarray(vec[i:i + n]).reshape(np.shape(template[k]))
        i += n
    return out
