"""
Unit tests for mock guardrails and real dataset enforcement across all loaders.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets.loaders.fashionpedia_dataset import FashionpediaDataset
from datasets.loaders.indofashion_dataset import IndoFashionDataset
from datasets.loaders.multi_dataset_loader import MultiDatasetFashionLoader
from datasets.loaders.clothing_v5_dataset import ClothingV5Dataset
from datasets.loaders.outfit_compatibility_dataset import OutfitCompatibilityDataset


class TestMockGuardrails(unittest.TestCase):

    def test_fashionpedia_mock_rejection(self):
        with self.assertRaises(FileNotFoundError):
            FashionpediaDataset(annotation_path="missing_ann.json", image_dir="missing_dir", allow_mock=False)

    def test_indofashion_mock_rejection(self):
        with self.assertRaises(FileNotFoundError):
            IndoFashionDataset(json_path="missing_indo.json", base_dir="missing_dir", allow_mock=False)

    def test_multi_dataset_mock_rejection(self):
        with self.assertRaises(FileNotFoundError):
            MultiDatasetFashionLoader(manifest_path="missing_manifest.json", allow_mock=False)

    def test_clothing_v5_mock_rejection(self):
        with self.assertRaises(FileNotFoundError):
            ClothingV5Dataset(manifest_path="missing_v5.csv", allow_mock=False)

    def test_outfit_compatibility_mock_rejection(self):
        with self.assertRaises(FileNotFoundError):
            OutfitCompatibilityDataset(manifest_path="missing_pairs.json", allow_mock=False)

    def test_mock_allowed_when_explicit(self):
        self.assertTrue(FashionpediaDataset(annotation_path="missing.json", image_dir="missing", allow_mock=True).is_mock)
        self.assertTrue(IndoFashionDataset(json_path="missing.json", base_dir="missing", allow_mock=True).is_mock)
        self.assertTrue(ClothingV5Dataset(manifest_path="missing.csv", allow_mock=True).is_mock)
        self.assertTrue(OutfitCompatibilityDataset(manifest_path="missing.json", allow_mock=True).is_mock)


if __name__ == "__main__":
    unittest.main()
