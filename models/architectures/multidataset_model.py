"""
Multi-Dataset Unified Fashion Classifier Architecture.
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

MULTI_CATEGORIES = ["Tops", "Bottoms", "Dresses", "Sarees", "Ethnic Wear", "Outerwear", "Footwear", "Jewellery", "Bags", "Accessories"]
ETHNIC_SUBTYPES = ["Saree", "Kurti", "Lehenga", "Dupatta", "Anarkali"]


class MultiDatasetFashionNet(nn.Module if HAS_TORCH else object):
    """Deep PyTorch Multi-Task Neural Network trained on real verified dataset."""

    def __init__(self, num_categories: int = len(MULTI_CATEGORIES), num_ethnic: int = len(ETHNIC_SUBTYPES), pretrained: bool = True):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to instantiate MultiDatasetFashionNet.")
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-1])

        self.category_head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_categories)
        )

        self.ethnic_head = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Linear(256, num_ethnic)
        )

    def forward(self, x):
        feat = torch.flatten(self.features(x), 1)
        cat_out = self.category_head(feat)
        ethnic_out = self.ethnic_head(feat)
        return cat_out, ethnic_out
