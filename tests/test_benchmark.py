import unittest
from unittest.mock import Mock, patch

import numpy as np

from benchmark import evaluate, evaluate_tables
from report import error_chart


class EvaluationTests(unittest.TestCase):
    def test_ties_and_denominators(self):
        labels = np.array([1, 1, 1, -1, -1])
        margins = np.array([0, -1, 1, 0, -1])
        normal = evaluate(1, "model", labels, margins)
        anomaly = evaluate(1, "model", labels, margins, ties_anomalous=True)
        self.assertEqual(normal.ties, 2)
        self.assertAlmostEqual(normal.false_alarm_rate, 1 / 3)
        self.assertEqual(normal.miss_rate, 0.5)
        self.assertAlmostEqual(anomaly.false_alarm_rate, 2 / 3)
        self.assertEqual(anomaly.miss_rate, 0)

    def test_invalid_evaluations(self):
        for labels, margins in (
            ([1, 1], [0, 1]),
            ([1, -1], [0]),
            ([1, -1], [np.inf, 0]),
            ([1, 0], [1, 2]),
        ):
            with self.assertRaises(ValueError):
                evaluate(1, "invalid", np.array(labels), np.array(margins))

    def test_fit_once_transform_without_clipping_and_restore_counts(self):
        train = np.array([[10.0], [10.0], [20.0]])
        test = np.array([[10.0, 1], [30.0, 1], [30.0, 1], [10.0, -1]])
        model = Mock()
        model.decision_function.return_value = np.array([1.0, -1.0])
        with patch("benchmark.train_models", return_value={"example": model}) as fit:
            rows = list(evaluate_tables(train, [(1, test), (2, test)]))
        fit.assert_called_once()
        np.testing.assert_array_equal(fit.call_args.args[0], [[0], [0], [1]])
        np.testing.assert_array_equal(model.decision_function.call_args.args[0], [[0], [2]])
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual((row.false_alarms, row.misses), (2, 1))

    def test_chart_requires_complete_results(self):
        with self.assertRaises(ValueError):
            error_chart([])
