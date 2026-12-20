import unittest
import numpy as np
from lims_fl import FLGuard, math_utils as M
from lims_fl.baselines import aggregate
from lims_fl.sketch import CountSketch
from lims_fl.tasks import TextTask, AudioTask, ImageTask


class TestSketch(unittest.TestCase):
    def test_small_layer_identity_and_determinism(self):
        s = CountSketch(64, seed=1)
        x = np.arange(10.0)
        np.testing.assert_array_equal(s("a", x), x)
        y = np.random.default_rng(0).normal(size=5000)
        np.testing.assert_array_equal(s("b", y), CountSketch(64, seed=1)("b", y))

    def test_linear_and_norm(self):
        rng = np.random.default_rng(0)
        s = CountSketch(1024, seed=0)
        a, b = rng.normal(size=100000), rng.normal(size=100000)
        np.testing.assert_allclose(s("l", a + b), s("l", a) + s("l", b), atol=1e-9)
        self.assertLess(abs(np.linalg.norm(s("l", a)) / np.linalg.norm(a) - 1), 0.15)


class TestPerLayer(unittest.TestCase):
    def test_small_layer_attack_hidden_in_whole_norm(self):
        rng = np.random.default_rng(0)
        g = {"big": np.zeros(10000), "small": np.zeros(10)}
        bigb, smallb = rng.normal(size=10000), rng.normal(size=10)
        bigb *= 10 / np.linalg.norm(bigb)
        smallb *= 1 / np.linalg.norm(smallb)
        # imandar clients: bade layer ka size +-30% alag, chhote layer ka +-10% alag
        ws = {i: {"big": bigb * rng.uniform(0.7, 1.3), "small": smallb * rng.uniform(0.9, 1.1)}
              for i in range(15)}
        ws[99] = {"big": bigb, "small": 10 * smallb}                     # sirf chhoti layer 10x
        whole = FLGuard(per_layer=False, use_direction=False, use_trust=False).filter(g, ws)
        layer = FLGuard(use_norm=False, use_direction=False, use_trust=False).filter(g, ws)
        self.assertNotIn(99, whole.rejected)      # poora-model norm: sirf ~40% bada
        self.assertIn(99, layer.rejected)


class TestTasks(unittest.TestCase):
    def test_gradients(self):
        for T in (ImageTask(), TextTask(), AudioTask()):
            rng = np.random.default_rng(1)
            (X, y), _, _ = T.make_data(rng)
            X, y = X[:6], y[:6]
            w = T.init(rng)
            g = T.gradients(w, X, y)
            for k in w:
                for _ in range(3):
                    i = tuple(rng.integers(0, s) for s in w[k].shape)
                    old, e = w[k][i], 1e-6
                    w[k][i] = old + e
                    hi = T.loss(w, X, y)
                    w[k][i] = old - e
                    lo = T.loss(w, X, y)
                    w[k][i] = old
                    self.assertAlmostEqual((hi - lo) / (2 * e), g[k][i], places=5, msg=f"{T.name}.{k}")


class TestBaselines(unittest.TestCase):
    def test_methods(self):
        g = {"w": np.zeros(3)}
        ws = {i: {"w": np.ones(3) + 0.01 * i} for i in range(6)}
        ws[6] = {"w": 100 * np.ones(3)}
        self.assertLess(aggregate("median", g, ws)["w"][0], 1.1)
        self.assertLess(aggregate("trimmed", g, ws, beta=0.2)["w"][0], 1.1)
        self.assertLess(aggregate("krum", g, ws, f=1)["w"][0], 1.1)
        self.assertGreater(aggregate("fedavg", g, ws)["w"][0], 10)

    def test_unflatten(self):
        g = {"a": np.zeros((2, 3)), "b": np.zeros(4)}
        v = np.arange(10.0)
        u = M.unflatten(v, g)
        np.testing.assert_array_equal(M.flatten(u), v)


if __name__ == "__main__":
    unittest.main()
