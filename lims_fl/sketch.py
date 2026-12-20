"""Count sketch: bade vector ko k numbers mein sikodna.

Har coordinate j ko ek bucket h(j) aur ek random sign s(j) milta hai:
    sketch[b] = sum_{j : h(j)=b} s(j) * x[j]
E[||sketch||^2] = ||x||^2,  relative std ~ sqrt(2/k).
Sab clients ke liye hash same hota hai (seed + layer name se), isliye compare ho sakta hai.
"""
import zlib
import numpy as np


class CountSketch:
    def __init__(self, k, seed=0):
        self.k, self.seed, self._tables = int(k), seed, {}

    def _get(self, name, d):
        key = (name, d)
        if key not in self._tables:
            rng = np.random.default_rng([self.seed, zlib.crc32(name.encode())])
            self._tables[key] = (rng.integers(0, self.k, d), rng.choice([-1.0, 1.0], d))
        return self._tables[key]

    def __call__(self, name, vec):
        vec = np.asarray(vec, np.float64).ravel()
        if vec.size <= self.k:              # chhota layer: sikodne ki zarurat nahi
            return vec
        h, s = self._get(name, vec.size)
        return np.bincount(h, weights=s * vec, minlength=self.k)
