"""
Unit & end-to-end smoke tests for evaluation and submission packaging.
"""

import unittest
import tempfile
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation.metrics.evaluate_fashion_model import evaluate_checkpoint
from scripts.package.package_submission import package_submission

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


class TestEvaluationAndPackaging(unittest.TestCase):

    def test_missing_checkpoint_evaluation(self):
        res = evaluate_checkpoint("non_existent_checkpoint.pt")
        self.assertEqual(res["status"], "CHECKPOINT_NOT_FOUND")

    def test_polyvore_save_evaluate_package_smoke(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        from training.compatibility.train_polyvore_compatibility import run_polyvore_compatibility_training

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = run_polyvore_compatibility_training(
                epochs=1,
                batch_size=16,
                max_samples=32,
                out_dir=tmpdir,
                allow_mock=True,
                pretrained=False,
            )
            ckpt_path = manifest["bestCheckpointPath"]
            self.assertTrue(os.path.exists(ckpt_path))

            report = evaluate_checkpoint(ckpt_path)
            self.assertEqual(report["status"], "EVALUATED")
            self.assertTrue(report["stateDictVerified"])
            self.assertTrue(report["isMockCheckpoint"])
            self.assertGreaterEqual(report["latencyMs"], 0.0)
            self.assertIn("REJECTED", report["acceptanceStatus"])

            out_json = os.path.join(tmpdir, "sub.json")
            with self.assertRaises(ValueError):
                package_submission(ckpt_path, out_json, contributor="test_user", allow_mock=False)

            sub = package_submission(ckpt_path, out_json, contributor="test_user", allow_mock=True)
            self.assertEqual(sub["modelKey"], "polyvore_compatibility")
            self.assertEqual(sub["checkpointSha256"], report["checkpointSha256"])
            self.assertEqual(sub["checkpointSha256"], manifest["checkpointSha256"])
            self.assertTrue(os.path.exists(out_json))


if __name__ == "__main__":
    unittest.main()
