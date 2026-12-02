"""
Unit tests for model architecture instantiation and output dimensions.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.architectures.fashionpedia_model import FashionpediaMultiTaskNet, CATEGORY_CLASSES, SLEEVE_CLASSES, NECKLINE_CLASSES
from models.architectures.indofashion_model import IndoFashionResNet, INDO_CLASSES
from models.architectures.multidataset_model import MultiDatasetFashionNet, MULTI_CATEGORIES, ETHNIC_SUBTYPES

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

class TestModelInstantiation(unittest.TestCase):

    def test_fashionpedia_architecture_dimensions(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        model = FashionpediaMultiTaskNet(num_categories=len(CATEGORY_CLASSES))
        dummy = torch.randn(2, 3, 224, 224)
        cat_out, sleeve_out, neck_out = model(dummy)
        self.assertEqual(cat_out.shape, (2, len(CATEGORY_CLASSES)))
        self.assertEqual(sleeve_out.shape, (2, len(SLEEVE_CLASSES)))
        self.assertEqual(neck_out.shape, (2, len(NECKLINE_CLASSES)))

    def test_indofashion_architecture_dimensions(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        model = IndoFashionResNet(num_classes=len(INDO_CLASSES))
        dummy = torch.randn(2, 3, 224, 224)
        out = model(dummy)
        self.assertEqual(out.shape, (2, len(INDO_CLASSES)))

    def test_multidataset_architecture_dimensions(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        model = MultiDatasetFashionNet(num_categories=len(MULTI_CATEGORIES), num_ethnic=len(ETHNIC_SUBTYPES))
        dummy = torch.randn(2, 3, 224, 224)
        cat_out, ethnic_out = model(dummy)
        self.assertEqual(cat_out.shape, (2, len(MULTI_CATEGORIES)))
        self.assertEqual(ethnic_out.shape, (2, len(ETHNIC_SUBTYPES)))

if __name__ == "__main__":
    unittest.main()
