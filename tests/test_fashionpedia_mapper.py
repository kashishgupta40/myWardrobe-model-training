"""
Unit tests for Fashionpedia mapper.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from taxonomy.fashionpedia_mapper import map_fashionpedia_annotation, map_fashionpedia_attribute

class TestFashionpediaMapper(unittest.TestCase):

    def test_map_fashionpedia_annotation(self):
        res = map_fashionpedia_annotation("shirt, blouse")
        self.assertEqual(res["category"], "Tops")
        self.assertEqual(res["subType"], "Shirt")

    def test_saree_annotation(self):
        res = map_fashionpedia_annotation("saree, sari")
        self.assertEqual(res["category"], "Sarees")

    def test_map_attribute(self):
        res = map_fashionpedia_attribute("v-neck")
        self.assertEqual(res.get("neckline"), "V-Neck")

if __name__ == "__main__":
    unittest.main()
