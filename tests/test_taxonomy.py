"""
Unit tests for master taxonomy resolver.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from taxonomy.taxonomy_resolver import resolve_taxonomy, CANONICAL_CATEGORIES

class TestTaxonomyResolver(unittest.TestCase):

    def test_canonical_categories(self):
        res = resolve_taxonomy("Tops", "Shirt")
        self.assertEqual(res["category"], "Tops")
        self.assertEqual(res["mainCategory"], "UPPER_BODY")

    def test_saree_mapping(self):
        res = resolve_taxonomy("Sarees", "Saree")
        self.assertEqual(res["category"], "Sarees")
        self.assertEqual(res["mainCategory"], "TRADITIONAL_INDIAN")

if __name__ == "__main__":
    unittest.main()
