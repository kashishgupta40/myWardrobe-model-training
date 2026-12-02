"""
Kya Pehnu? — Fashionpedia Dataset Ontology & Taxonomy Mapper.
Maps Fashionpedia categories and attributes to canonical clothing taxonomy.
License: Creative Commons Attribution 4.0 International (CC BY 4.0).
"""

from typing import Dict, Any

FASHIONPEDIA_CATEGORY_MAP = {
    "shirt, blouse": {"category": "Tops", "subType": "Shirt", "mainCategory": "UPPER_BODY"},
    "top, t-shirt, sweatshirt": {"category": "Tops", "subType": "T-shirt", "mainCategory": "UPPER_BODY"},
    "sweater": {"category": "Tops", "subType": "Sweater", "mainCategory": "UPPER_BODY"},
    "cardigan": {"category": "Outerwear", "subType": "Cardigan", "mainCategory": "OUTERWEAR"},
    "jacket": {"category": "Outerwear", "subType": "Jacket", "mainCategory": "OUTERWEAR"},
    "vest": {"category": "Outerwear", "subType": "Vest", "mainCategory": "OUTERWEAR"},
    "pants": {"category": "Bottoms", "subType": "Trousers", "mainCategory": "LOWER_BODY"},
    "shorts": {"category": "Bottoms", "subType": "Shorts", "mainCategory": "LOWER_BODY"},
    "skirt": {"category": "Bottoms", "subType": "Skirt", "mainCategory": "LOWER_BODY"},
    "coat": {"category": "Outerwear", "subType": "Coat", "mainCategory": "OUTERWEAR"},
    "dress": {"category": "Dresses", "subType": "Casual dress", "mainCategory": "ONE_PIECE"},
    "jumpsuit": {"category": "Dresses", "subType": "Jumpsuit", "mainCategory": "ONE_PIECE"},
    "shoe": {"category": "Footwear", "subType": "Casual shoes", "mainCategory": "FOOTWEAR"},
    "bag, wallet": {"category": "Bags", "subType": "Handbag", "mainCategory": "BAGS_AND_ACCESSORIES"},
    "glasses": {"category": "Accessories", "subType": "Glasses", "mainCategory": "BAGS_AND_ACCESSORIES"},
    "hat": {"category": "Accessories", "subType": "Hat", "mainCategory": "BAGS_AND_ACCESSORIES"},
    "watch": {"category": "Accessories", "subType": "Watch", "mainCategory": "BAGS_AND_ACCESSORIES"},
    "belt": {"category": "Accessories", "subType": "Belt", "mainCategory": "BAGS_AND_ACCESSORIES"},
    "scarf": {"category": "Accessories", "subType": "Scarf", "mainCategory": "BAGS_AND_ACCESSORIES"},
    "tie": {"category": "Accessories", "subType": "Tie", "mainCategory": "BAGS_AND_ACCESSORIES"},
    "glove": {"category": "Accessories", "subType": "Gloves", "mainCategory": "BAGS_AND_ACCESSORIES"},
    "hoodie": {"category": "Tops", "subType": "Hoodie", "mainCategory": "UPPER_BODY"},
    "saree, sari": {"category": "Sarees", "subType": "Saree", "mainCategory": "TRADITIONAL_INDIAN"},
    "kurta, kurti": {"category": "Ethnic Wear", "subType": "Kurti", "mainCategory": "TRADITIONAL_INDIAN"},
    "lehenga": {"category": "Ethnic Wear", "subType": "Lehenga", "mainCategory": "TRADITIONAL_INDIAN"}
}

FASHIONPEDIA_ATTRIBUTE_MAP = {
    "sleeveless": {"sleeveType": "Sleeveless"},
    "short sleeve": {"sleeveType": "Short Sleeve"},
    "elbow sleeve": {"sleeveType": "Half Sleeve"},
    "three-quarter sleeve": {"sleeveType": "Three-Quarter Sleeve"},
    "long sleeve": {"sleeveType": "Full Sleeve"},
    "v-neck": {"neckline": "V-Neck"},
    "round neck": {"neckline": "Round Neck"},
    "collared": {"neckline": "Collared"},
    "off-shoulder": {"neckline": "Off-Shoulder"},
    "boat neck": {"neckline": "Boat Neck"},
    "high neck": {"neckline": "High Neck"}
}

def map_fashionpedia_annotation(fp_label: str) -> Dict[str, Any]:
    """Maps raw Fashionpedia category label to canonical taxonomy dictionary."""
    clean_label = fp_label.strip().lower()
    if clean_label in FASHIONPEDIA_CATEGORY_MAP:
        return FASHIONPEDIA_CATEGORY_MAP[clean_label]

    for key, mapped in FASHIONPEDIA_CATEGORY_MAP.items():
        if key in clean_label or clean_label in key:
            return mapped

    return {"category": "UNKNOWN", "subType": "UNKNOWN", "mainCategory": "UNKNOWN"}

def map_fashionpedia_attribute(attr_label: str) -> Dict[str, str]:
    """Maps raw Fashionpedia attribute label to canonical attribute key-value pair."""
    clean_attr = attr_label.strip().lower()
    return FASHIONPEDIA_ATTRIBUTE_MAP.get(clean_attr, {})
