import unittest

import numpy as np

from Algorithms.OCNN.tlight_ocnn import NU, _objective, fit_ocnn


class NetworkTests(unittest.TestCase):
    def test_derivatives_against_finite_differences(self):
        # Keep every preactivation and residual away from the two kinks.
        x = np.array([[1.0, 2.0], [2.0, 1.0], [1.0, -1.0]])
        hidden = np.array([[0.5, -0.7], [-0.4, 0.5]])
        output = np.array([0.6, 0.7])
        bias = 0.3
        _, dh, dw = _objective(x, hidden, output, bias)
        step = 1e-6
        for weights, gradient in ((hidden, dh), (output, dw)):
            for index in np.ndindex(weights.shape):
                initial = weights[index]
                weights[index] = initial + step
                upper = _objective(x, hidden, output, bias)[0]
                weights[index] = initial - step
                lower = _objective(x, hidden, output, bias)[0]
                weights[index] = initial
                self.assertAlmostEqual((upper - lower) / (2 * step), gradient[index], places=6)

    def test_negative_activation_and_inactive_hinge(self):
        loss, dh, dw = _objective(np.array([[-2.0], [2.0]]), np.ones((1, 1)), np.ones(1), 1.0)
        self.assertAlmostEqual(loss, 0.5 / NU)
        np.testing.assert_array_equal(dh, [[1.0]])
        np.testing.assert_array_equal(dw, [1.0])

    def test_seed_and_quantile(self):
        x = np.random.default_rng(5).random((80, 3))
        model = fit_ocnn(x)
        scores = model.decision_function(x)
        np.testing.assert_array_equal(scores, fit_ocnn(x).decision_function(x))
        self.assertAlmostEqual(float(np.quantile(scores, NU)), 0, places=18)
        self.assertGreater(np.ptp(scores), 0)

    def test_bad_training_matrix(self):
        for x in (np.zeros((0, 1)), np.array([1]), np.array([[np.inf]])):
            with self.assertRaises(ValueError):
                fit_ocnn(x)
