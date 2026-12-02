"""
IndoFashion ResNet-50 Neural Network Architecture.
"""

import torch
import torch.nn as nn
from torchvision import models

INDO_CLASSES = [
    'saree', 'women_kurta', 'kurta_men', 'lehenga', 'leggings_and_salwars',
    'dupattas', 'sherwanis', 'nehru_jackets', 'dhoti_pants', 'palazzos',
    'blouse', 'gowns', 'petticoats', 'mojaris_women', 'mojaris_men'
]

class IndoFashionResNet(nn.Module):
    """ResNet-50 Neural Classifier fine-tuned for 15 Indian Ethnic Garment Categories."""

    def __init__(self, num_classes: int = len(INDO_CLASSES)):
        super(IndoFashionResNet, self).__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        feat = torch.flatten(self.features(x), 1)
        out = self.classifier(feat)
        return out
