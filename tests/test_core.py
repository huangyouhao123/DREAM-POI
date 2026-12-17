import unittest

import numpy as np
import torch

from dreampoi import SEED
from dreampoi.exploration import Ranker
from dreampoi.fusion import merge
from dreampoi.gate import network
from dreampoi.probe import Probe
from dreampoi.revisit import Revisit
from nbdig import evaluate, gains, quota_reference


class Metrics(unittest.TestCase):
    def test_quota(self):
        r = np.array([2, 12, 18])
        np.testing.assert_allclose(quota_reference(r, 20 - r, True, 10), [1, 5 / 12, 8 / 18])
        np.testing.assert_allclose(quota_reference(r, 20 - r, False, 10), [8 / 18, 5 / 8, 1])
        self.assertEqual(quota_reference(4, 6, True, 1), .125)

    def test_anchors(self):
        b = [.2, .01]
        self.assertEqual(gains(b, b)["NBDIG"], 0.)
        self.assertAlmostEqual(gains([1., 1.], b)["NBDIG"], 100.)
        self.assertLess(gains([0., 0.], b)["NBDIG"], 0.)

    def test_groups(self):
        m = evaluate([0, 1, 2], [10, 20, 40], [1, 1, 0], 100, 1)
        self.assertEqual(m["rev"], 50.)
        self.assertAlmostEqual(m["b_R"], .0375)
        self.assertAlmostEqual(m["b_E"], .5 / 60)
        self.assertAlmostEqual(m["acc"], 100 / 3)


class Models(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(SEED)

    def test_size(self):
        def count(net):
            return sum(p.numel() for p in net.parameters())

        self.assertEqual(count(Probe()), 3073)
        self.assertEqual(count(Revisit()), 11395)
        self.assertEqual(count(Revisit()) + count(Ranker()) + count(network()), 18053)

    def test_padded_pool(self):
        model = Revisit().eval()
        x = torch.randn(2, 4, 52)
        mask = torch.tensor([[True, True, False, False], [True] * 4])
        out = model(x, mask)
        torch.testing.assert_close(out[0, :2], model(x[0, :2]))
        self.assertTrue(torch.isneginf(out[0, 2:]).all())
        model.loss(x, torch.tensor([1, 0]), mask).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_fusion(self):
        p = np.exp(merge(np.array([1., 2.]), np.array([-np.inf, 4., -np.inf]), .3, .8, 1.1))
        self.assertAlmostEqual(p.sum(), 1.)
        self.assertAlmostEqual(p[1], .3)


if __name__ == "__main__":
    unittest.main()
