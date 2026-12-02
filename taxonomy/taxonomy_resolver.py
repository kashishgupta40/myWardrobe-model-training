"""
Kya Pehnu? — Master Taxonomy Resolver.
Resolves category hierarchy, attribute defaults, and canonical mappings.
"""

from typing import Dict, Any, List

CANONICAL_CATEGORIES = [
    "Tops", "Bottoms", "Dresses", "Sarees", "Ethnic Wear",
    "Outerwear", "Footwear", "Jewellery", "Bags", "Accessories"
]

ETHNIC_SUBTYPES = ["Saree", "Kurti", "Lehenga", "Dupatta", "Anarkali"]

MAIN_CATEGORIES = ["UPPER_BODY", "LOWER_BODY", "ONE_PIECE", "OUTERWEAR", "FOOTWEAR", "BAGS_AND_ACCESSORIES", "TRADITIONAL_INDIAN"]

def resolve_taxonomy(category: str, sub_type: str = "") -> Dict[str, str]:
    """Resolves and validates category and subtype against canonical ontology."""
    c_clean = category.strip() if category else "Tops"
    s_clean = sub_type.strip() if sub_type else "Top"

    if c_clean not in CANONICAL_CATEGORIES:
        c_clean = "Tops"

    main_cat = "UPPER_BODY"
    if c_clean in ["Bottoms"]:
        main_cat = "LOWER_BODY"
    elif c_clean in ["Dresses"]:
        main_cat = "ONE_PIECE"
    elif c_clean in ["Sarees", "Ethnic Wear"]:
        main_cat = "TRADITIONAL_INDIAN"
    elif c_clean in ["Outerwear"]:
        main_cat = "OUTERWEAR"
    elif c_clean in ["Footwear"]:
        main_cat = "FOOTWEAR"
    elif c_clean in ["Bags", "Accessories", "Jewellery"]:
        main_cat = "BAGS_AND_ACCESSORIES"

    return {
        "category": c_clean,
        "subType": s_clean,
        "mainCategory": main_cat
    }
