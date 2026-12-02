"""
Kya Pehnu? — Multi-Dataset Label Mapper.
Maps raw multi-dataset labels (IndoFashion, OpenImages, Custom) to canonical categories.
"""

from typing import Dict, Any

MULTI_LABEL_MAP = {
    "saree": {"category": "Sarees", "subType": "Saree", "mainCategory": "TRADITIONAL_INDIAN"},
    "women_kurta": {"category": "Ethnic Wear", "subType": "Kurti", "mainCategory": "TRADITIONAL_INDIAN"},
    "kurta_men": {"category": "Ethnic Wear", "subType": "Kurti", "mainCategory": "TRADITIONAL_INDIAN"},
    "lehenga": {"category": "Ethnic Wear", "subType": "Lehenga", "mainCategory": "TRADITIONAL_INDIAN"},
    "leggings_and_salwars": {"category": "Bottoms", "subType": "Leggings", "mainCategory": "LOWER_BODY"},
    "dupattas": {"category": "Ethnic Wear", "subType": "Dupatta", "mainCategory": "TRADITIONAL_INDIAN"},
    "sherwanis": {"category": "Ethnic Wear", "subType": "Sherwani", "mainCategory": "TRADITIONAL_INDIAN"},
    "nehru_jackets": {"category": "Outerwear", "subType": "Nehru Jacket", "mainCategory": "OUTERWEAR"},
    "dhoti_pants": {"category": "Bottoms", "subType": "Dhoti Pants", "mainCategory": "LOWER_BODY"},
    "palazzos": {"category": "Bottoms", "subType": "Palazzos", "mainCategory": "LOWER_BODY"},
    "blouse": {"category": "Tops", "subType": "Blouse", "mainCategory": "UPPER_BODY"},
    "gowns": {"category": "Dresses", "subType": "Gown", "mainCategory": "ONE_PIECE"},
    "petticoats": {"category": "Bottoms", "subType": "Petticoat", "mainCategory": "LOWER_BODY"},
    "mojaris_women": {"category": "Footwear", "subType": "Mojaris", "mainCategory": "FOOTWEAR"},
    "mojaris_men": {"category": "Footwear", "subType": "Mojaris", "mainCategory": "FOOTWEAR"}
}

def map_multi_dataset_label(raw_label: str) -> Dict[str, Any]:
    """Maps raw dataset label to canonical taxonomy dictionary."""
    clean = raw_label.strip().lower()
    if clean in MULTI_LABEL_MAP:
        return MULTI_LABEL_MAP[clean]

    for k, v in MULTI_LABEL_MAP.items():
        if k in clean or clean in k:
            return v

    return {"category": "Ethnic Wear", "subType": "Kurti", "mainCategory": "TRADITIONAL_INDIAN"}
