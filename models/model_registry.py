"""
Model Registry for Training Repository.
Registers supported architectures, defaults, and candidate evaluation metadata.
"""

from typing import Dict, Any, List

REGISTERED_MODELS = {
    "fashionpedia": {
        "class_name": "FashionpediaMultiTaskNet",
        "module": "models.architectures.fashionpedia_model",
        "description": "Multi-task model for Fashionpedia Category, Sleeve, and Neckline prediction"
    },
    "indofashion": {
        "class_name": "IndoFashionResNet",
        "module": "models.architectures.indofashion_model",
        "description": "ResNet-50 classifier for 15 Indian Ethnic Garment Categories"
    },
    "multi_dataset": {
        "class_name": "MultiDatasetFashionNet",
        "module": "models.architectures.multidataset_model",
        "description": "Multi-task classifier for Category and Ethnic Subtype"
    }
}

def get_registered_model_names() -> List[str]:
    """Returns list of registered model keys."""
    return list(REGISTERED_MODELS.keys())
