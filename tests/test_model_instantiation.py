"""
Unit tests for all 6 registered model families and output dimensions.
Uses pretrained=False so unit tests run deterministically offline.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.model_registry import REGISTERED_MODELS, get_registered_model_names
from models.architectures.clothing_v5_model import (
    MobileNetV3ClothingNet,
    ResNet18ClothingNet,
    EfficientNetB0ClothingNet,
    V5_MAIN_CATEGORIES,
    V5_SUBTYPES,
    V5_COLORS,
)
from models.architectures.fashionpedia_model import FashionpediaMultiTaskNet, CATEGORY_CLASSES, SLEEVE_CLASSES, NECKLINE_CLASSES
from models.architectures.indofashion_model import IndoFashionResNet, INDO_CLASSES
from models.architectures.multidataset_model import MultiDatasetFashionNet, MULTI_CATEGORIES, ETHNIC_SUBTYPES
from models.architectures.deep_fashion_vision_model import DeepFashionVisionNet
from models.architectures.polyvore_compatibility_model import PolyvoreOutfitCompatibilityNet

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


class TestModelInstantiation(unittest.TestCase):

    def test_registry_contains_all_models(self):
        names = set(get_registered_model_names())
        expected = {
            "clothing_v5",
            "fashionpedia",
            "indofashion",
            "multi_dataset",
            "deep_fashion_vision",
            "polyvore_compatibility",
        }
        self.assertTrue(expected.issubset(names))
        for k in expected:
            self.assertIn("production_target", REGISTERED_MODELS[k])

    def test_clothing_v5_backbones(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        dummy = torch.randn(2, 3, 224, 224)
        for cls in (MobileNetV3ClothingNet, ResNet18ClothingNet, EfficientNetB0ClothingNet):
            model = cls(pretrained=False)
            model.eval()
            m_out, s_out, c_out, emb = model(dummy)
            self.assertEqual(m_out.shape, (2, len(V5_MAIN_CATEGORIES)))
            self.assertEqual(s_out.shape, (2, len(V5_SUBTYPES)))
            self.assertEqual(c_out.shape, (2, len(V5_COLORS)))
            self.assertEqual(emb.shape, (2, 512))

    def test_fashionpedia_architecture_dimensions(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        model = FashionpediaMultiTaskNet(num_categories=len(CATEGORY_CLASSES), pretrained=False)
        model.eval()
        dummy = torch.randn(2, 3, 224, 224)
        cat_out, sleeve_out, neck_out = model(dummy)
        self.assertEqual(cat_out.shape, (2, len(CATEGORY_CLASSES)))
        self.assertEqual(sleeve_out.shape, (2, len(SLEEVE_CLASSES)))
        self.assertEqual(neck_out.shape, (2, len(NECKLINE_CLASSES)))

    def test_indofashion_architecture_dimensions(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        model = IndoFashionResNet(num_classes=len(INDO_CLASSES), pretrained=False)
        model.eval()
        dummy = torch.randn(2, 3, 224, 224)
        out = model(dummy)
        self.assertEqual(out.shape, (2, len(INDO_CLASSES)))

    def test_multidataset_architecture_dimensions(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        model = MultiDatasetFashionNet(num_categories=len(MULTI_CATEGORIES), num_ethnic=len(ETHNIC_SUBTYPES), pretrained=False)
        model.eval()
        dummy = torch.randn(2, 3, 224, 224)
        cat_out, ethnic_out = model(dummy)
        self.assertEqual(cat_out.shape, (2, len(MULTI_CATEGORIES)))
        self.assertEqual(ethnic_out.shape, (2, len(ETHNIC_SUBTYPES)))

    def test_deep_fashion_vision_dimensions(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        model = DeepFashionVisionNet(pretrained=False)
        model.eval()
        dummy = torch.randn(2, 3, 224, 224)
        c_out, s_out, col_out, emb = model(dummy)
        self.assertEqual(c_out.shape, (2, len(V5_MAIN_CATEGORIES)))
        self.assertEqual(s_out.shape, (2, len(V5_SUBTYPES)))
        self.assertEqual(col_out.shape, (2, len(V5_COLORS)))
        self.assertEqual(emb.shape, (2, 512))

    def test_polyvore_compatibility_dimensions(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        model = PolyvoreOutfitCompatibilityNet(feature_dim=1024)
        model.eval()
        e1 = torch.randn(2, 512)
        e2 = torch.randn(2, 512)
        scores = model(e1, e2)
        self.assertEqual(scores.shape, (2, 1))
        self.assertTrue((scores >= 0.0).all() and (scores <= 1.0).all())


if __name__ == "__main__":
    unittest.main()
