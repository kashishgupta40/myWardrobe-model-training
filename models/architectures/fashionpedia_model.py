"""
Fashionpedia Multi-Task ResNet-50 Network.
License: Creative Commons Attribution 4.0 International (CC BY 4.0).
"""

import os
from typing import Dict, Any, Optional
from PIL import Image

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = object
    models = None
    transforms = None
    HAS_TORCH = False

CATEGORY_CLASSES = ["Tops", "Bottoms", "Dresses", "Sarees", "Ethnic Wear", "Outerwear", "Footwear", "Jewellery", "Bags", "Accessories"]
SLEEVE_CLASSES = ["Sleeveless", "Short Sleeve", "Half Sleeve", "Three-Quarter Sleeve", "Full Sleeve"]
NECKLINE_CLASSES = ["V-Neck", "Round Neck", "Collared", "Off-Shoulder", "Boat Neck", "High Neck"]

class FashionpediaMultiTaskNet(nn.Module if HAS_TORCH else object):
    """Deep Multi-Task Neural Network for Fashionpedia Category & Attribute Classification."""

    def __init__(self, num_categories: int = len(CATEGORY_CLASSES)):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to instantiate FashionpediaMultiTaskNet.")
        super(FashionpediaMultiTaskNet, self).__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.features = nn.Sequential(*list(backbone.children())[:-1])

        self.category_head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_categories)
        )

        self.sleeve_head = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Linear(256, len(SLEEVE_CLASSES))
        )

        self.neckline_head = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Linear(256, len(NECKLINE_CLASSES))
        )

    def forward(self, x):
        feat = self.features(x)
        feat = torch.flatten(feat, 1)
        cat_out = self.category_head(feat)
        sleeve_out = self.sleeve_head(feat)
        neck_out = self.neckline_head(feat)
        return cat_out, sleeve_out, neck_out
