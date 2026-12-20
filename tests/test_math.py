import unittest
import numpy as np
from flguard import FLGuard, math_utils as M, model
from flguard.aggregate import clipped_fedavg
from flguard.trust import TrustTracker

G = {"w": np.zeros(2)}
EX = {i: {"w": np.array(v, float)} for i, v in
      enumerate([(1, 1), (1.2, .9), (.9, 1.1), (-1, -1), (10, 10)], 1)}


class TestMath(unittest.TestCase):
    def test_robust_z(self):
        z = M.robust_z([1, 2, 3, 4, 100], 0)
        self.assertAlmostEqual(z[4], 97 / 1.4826)

    def test_worked_example(self):
        new, rep = FLGuard().aggregate(G, EX)
        self.assertEqual(rep.accepted, [1, 2, 3])
        np.testing.assert_allclose(new["w"], [1.01, 0.98], atol=0.01)

    def test_clipping(self):
        new = clipped_fedavg(G, {1: {"w": np.array([1., 0])}, 2: {"w": np.array([1., 0])},
                                 3: {"w": np.array([9., 0])}}, [1, 2, 3])
        np.testing.assert_allclose(new["w"], [1, 0])

    def test_corrupted(self):
        ws = dict(EX)
        ws[1] = {"w": np.array([np.nan, 1])}
        ws[2] = {"w": np.zeros(3)}
        rej = FLGuard().filter(G, ws).rejected
        self.assertIn("NaN", rej[1][0])
        self.assertIn("shape", rej[2][0])

    def test_trust(self):
        t = TrustTracker()
        t.update("a", False)
        t.update("a", False)
        self.assertFalse(t.trusted("a"))
        t.update("a", True)
        self.assertAlmostEqual(t.scores["a"], 0.325)
        self.assertFalse(t.trusted("a"))

    def test_gradient(self):
        rng = np.random.default_rng(0)
        w, X, y = model.init(rng, 4, 3, 2), rng.random((5, 4)), np.array([0, 1, 0, 1, 1])
        g = model.gradients(w, X, y)
        for k in w:
            i = (0,) * w[k].ndim
            old, e = w[k][i], 1e-6
            w[k][i] = old + e
            hi = model.loss(w, X, y)
            w[k][i] = old - e
            lo = model.loss(w, X, y)
            w[k][i] = old
            self.assertAlmostEqual((hi - lo) / (2 * e), g[k][i], places=5)


if __name__ == "__main__":
    unittest.main()
