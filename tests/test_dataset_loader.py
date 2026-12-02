"""
Unit tests for all dataset loaders (mock and synthetic local manifest loading).
"""

import unittest
import tempfile
import csv
import json
import os
import sys
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets.loaders.fashionpedia_dataset import FashionpediaDataset
from datasets.loaders.indofashion_dataset import IndoFashionDataset
from datasets.loaders.clothing_v5_dataset import ClothingV5Dataset
from datasets.loaders.outfit_compatibility_dataset import OutfitCompatibilityDataset
from datasets.loaders.multi_dataset_loader import MultiDatasetFashionLoader


class TestDatasetLoaders(unittest.TestCase):

    def test_fashionpedia_mock_loader(self):
        ds = FashionpediaDataset(annotation_path="non_existent.json", image_dir="non_existent", split="train", max_samples=20, allow_mock=True)
        self.assertGreater(len(ds), 0)
        self.assertTrue(ds.is_mock)

    def test_indofashion_mock_loader(self):
        ds = IndoFashionDataset(json_path="non_existent.json", base_dir="non_existent", max_samples=20, allow_mock=True)
        self.assertGreater(len(ds), 0)
        self.assertTrue(ds.is_mock)

    def test_clothing_v5_and_compatibility_real_temp_manifest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img1 = os.path.join(tmpdir, "top.jpg")
            img2 = os.path.join(tmpdir, "jeans.jpg")
            Image.new("RGB", (64, 64), (200, 30, 30)).save(img1)
            Image.new("RGB", (64, 64), (30, 60, 200)).save(img2)

            v5_csv = os.path.join(tmpdir, "v5.csv")
            with open(v5_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["relative_path", "main_category", "subtype", "primary_color", "split"])
                w.writeheader()
                w.writerow({"relative_path": "top.jpg", "main_category": "UPPER_BODY", "subtype": "t_shirt", "primary_color": "red", "split": "train"})
                w.writerow({"relative_path": "jeans.jpg", "main_category": "LOWER_BODY", "subtype": "jeans", "primary_color": "blue", "split": "train"})

            ds_v5 = ClothingV5Dataset(manifest_path=v5_csv, repo_root=tmpdir, split="train", allow_mock=False)
            self.assertEqual(len(ds_v5), 2)
            self.assertFalse(ds_v5.is_mock)
            sample = ds_v5[0]
            self.assertIn("sub_idx", sample)

            pairs_json = os.path.join(tmpdir, "pairs.json")
            with open(pairs_json, "w", encoding="utf-8") as f:
                json.dump({"pairs": [{"item1_path": "top.jpg", "item2_path": "jeans.jpg", "label": 1.0, "split": "train"}]}, f)

            ds_pairs = OutfitCompatibilityDataset(manifest_path=pairs_json, repo_root=tmpdir, split="train", allow_mock=False)
            self.assertEqual(len(ds_pairs), 1)
            self.assertFalse(ds_pairs.is_mock)

    def test_multidataset_mock_loader(self):
        ds = MultiDatasetFashionLoader(manifest_path="non_existent.json", split="train", allow_mock=True)
        self.assertGreater(len(ds), 0)
        self.assertTrue(ds.is_mock)


if __name__ == "__main__":
    unittest.main()
