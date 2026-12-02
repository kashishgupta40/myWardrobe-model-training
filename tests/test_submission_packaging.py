"""
Unit tests for packaging and evaluation.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation.metrics.evaluate_fashion_model import evaluate_checkpoint

class TestEvaluationEngine(unittest.TestCase):

    def test_missing_checkpoint_evaluation(self):
        res = evaluate_checkpoint("non_existent_checkpoint.pt")
        self.assertEqual(res["status"], "CHECKPOINT_NOT_FOUND")

if __name__ == "__main__":
    unittest.main()
