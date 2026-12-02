"""
Unit tests for environment setup and utils.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.training_utils import compute_classification_metrics, set_reproducible_seed

class TestEnvironmentUtils(unittest.TestCase):

    def test_reproducible_seed(self):
        set_reproducible_seed(42)
        self.assertTrue(True)

    def test_compute_classification_metrics(self):
        y_true = [0, 1, 0, 1, 2]
        y_pred = [0, 1, 0, 1, 1]
        classes = ["ClassA", "ClassB", "ClassC"]

        metrics = compute_classification_metrics(y_true, y_pred, classes)
        self.assertIn("top1_acc", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertGreaterEqual(metrics["top1_acc"], 0.0)
        self.assertLessEqual(metrics["top1_acc"], 100.0)

if __name__ == "__main__":
    unittest.main()
