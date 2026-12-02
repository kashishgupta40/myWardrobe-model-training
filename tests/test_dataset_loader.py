"""
Unit tests for dataset loaders.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets.loaders.fashionpedia_dataset import FashionpediaDataset
from datasets.loaders.indofashion_dataset import IndoFashionDataset

class TestDatasetLoaders(unittest.TestCase):

    def test_fashionpedia_mock_loader(self):
        ds = FashionpediaDataset(annotation_path="non_existent.json", image_dir="non_existent", split="train", max_samples=20, allow_mock=True)
        self.assertGreater(len(ds), 0)
        self.assertTrue(ds.is_mock)

    def test_indofashion_mock_loader(self):
        ds = IndoFashionDataset(json_path="non_existent.json", base_dir="non_existent", max_samples=20, allow_mock=True)
        self.assertGreater(len(ds), 0)
        self.assertTrue(ds.is_mock)

if __name__ == "__main__":
    unittest.main()
