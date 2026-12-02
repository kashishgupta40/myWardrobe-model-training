"""
Model Registry for Training Repository.
Registers all supported architectures across myWardrobe vision & compatibility pipelines.
"""

from typing import List

REGISTERED_MODELS = {
    "clothing_v5": {
        "class_name": "MobileNetV3ClothingNet",
        "module": "models.architectures.clothing_v5_model",
        "production_target": "ai-service/models/clothing_v5_model.pt",
        "description": "Primary production V5 multi-task classifier (5 main categories, 30 subtypes, 10 colors, 512-d embedding)"
    },
    "fashionpedia": {
        "class_name": "FashionpediaMultiTaskNet",
        "module": "models.architectures.fashionpedia_model",
        "production_target": "ai-service/fashion_ai/models/fashionpedia_checkpoint.pt",
        "description": "Multi-task model for Fashionpedia Category, Sleeve, and Neckline prediction"
    },
    "indofashion": {
        "class_name": "IndoFashionResNet",
        "module": "models.architectures.indofashion_model",
        "production_target": "research/benchmark (non-commercial license)",
        "description": "ResNet-50 classifier for 15 Indian Ethnic Garment Categories"
    },
    "multi_dataset": {
        "class_name": "MultiDatasetFashionNet",
        "module": "models.architectures.multidataset_model",
        "production_target": "ai-service/fashion_ai/models/multi_dataset_checkpoint.pt",
        "description": "Multi-task classifier for Category and Ethnic Subtype"
    },
    "deep_fashion_vision": {
        "class_name": "DeepFashionVisionNet",
        "module": "models.architectures.deep_fashion_vision_model",
        "production_target": "ai-service/checkpoints/deep_fashion_vision_net.pt",
        "description": "ResNet-18 512-d L2 embedding extractor and Category/Subtype/Color classifier"
    },
    "polyvore_compatibility": {
        "class_name": "PolyvoreOutfitCompatibilityNet",
        "module": "models.architectures.polyvore_compatibility_model",
        "production_target": "ai-service/checkpoints/polyvore_outfit_compatibility_net.pt",
        "description": "Pairwise outfit compatibility MLP scorer on 512-d garment embeddings"
    }
}


def get_registered_model_names() -> List[str]:
    """Returns list of registered model keys."""
    return list(REGISTERED_MODELS.keys())
