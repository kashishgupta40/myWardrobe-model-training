"""
Kya Pehnu? — DeepFashionVisionNet Architecture.
Matches Stage 2 neural network from myWardrobe/run_master_training_pipeline.py:
ResNet-18 backbone + 512-d L2-normalized embedding layer + Category/Subtype/Color heads.
"""

try:
    import torch
    import torch.nn as nn
    from torchvision import models
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = object
    models = None
    HAS_TORCH = False

from models.architectures.clothing_v5_model import V5_MAIN_CATEGORIES, V5_SUBTYPES, V5_COLORS


class DeepFashionVisionNet(nn.Module if HAS_TORCH else object):
    """Extracts 512-d L2-normalized vision embeddings and predicts Category, Subtype, and Color."""

    def __init__(
        self,
        num_categories: int = len(V5_MAIN_CATEGORIES),
        num_subtypes: int = len(V5_SUBTYPES),
        num_colors: int = len(V5_COLORS),
        pretrained: bool = True,
    ):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to instantiate DeepFashionVisionNet.")
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.embedding_layer = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
        )

        self.cat_head = nn.Linear(512, num_categories)
        self.subtype_head = nn.Linear(512, num_subtypes)
        self.color_head = nn.Linear(512, num_colors)

    def extract_embedding(self, x):
        features = self.backbone(x)
        embeddings = self.embedding_layer(features)
        return nn.functional.normalize(embeddings, p=2, dim=1)

    def forward(self, x):
        norm_embed = self.extract_embedding(x)
        cat_out = self.cat_head(norm_embed)
        sub_out = self.subtype_head(norm_embed)
        color_out = self.color_head(norm_embed)
        return cat_out, sub_out, color_out, norm_embed
