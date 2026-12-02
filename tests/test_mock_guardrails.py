"""
Unit tests for mock guardrails and real dataset enforcement.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets.loaders.fashionpedia_dataset import FashionpediaDataset
from datasets.loaders.indofashion_dataset import IndoFashionDataset
from datasets.loaders.multi_dataset_loader import MultiDatasetFashionLoader
from scripts.package.package_submission import package_submission

class TestMockGuardrails(unittest.TestCase):

    def test_fashionpedia_mock_rejection(self):
        """Verify FashionpediaDataset raises FileNotFoundError when allow_mock=False and dataset is missing."""
        with self.assertRaises(FileNotFoundError):
            FashionpediaDataset(annotation_path="missing_ann.json", image_dir="missing_dir", allow_mock=False)

    def test_indofashion_mock_rejection(self):
        """Verify IndoFashionDataset raises FileNotFoundError when allow_mock=False and dataset is missing."""
        with self.assertRaises(FileNotFoundError):
            IndoFashionDataset(json_path="missing_indo.json", base_dir="missing_dir", allow_mock=False)

    def test_multi_dataset_mock_rejection(self):
        """Verify MultiDatasetFashionLoader raises FileNotFoundError when allow_mock=False and dataset is missing."""
        with self.assertRaises(FileNotFoundError):
            MultiDatasetFashionLoader(manifest_path="missing_manifest.json", allow_mock=False)

    def test_mock_allowed_when_explicit(self):
        """Verify dataset loaders work when allow_mock=True is explicitly set."""
        ds_fp = FashionpediaDataset(annotation_path="missing_ann.json", image_dir="missing_dir", allow_mock=True)
        self.assertTrue(ds_fp.is_mock)

        ds_in = IndoFashionDataset(json_path="missing_indo.json", base_dir="missing_dir", allow_mock=True)
        self.assertTrue(ds_in.is_mock)

if __name__ == "__main__":
    unittest.main()
