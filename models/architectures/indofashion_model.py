"""
IndoFashion ResNet-50 Neural Network Architecture.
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

INDO_CLASSES = [
    'saree', 'women_kurta', 'kurta_men', 'lehenga', 'leggings_and_salwars',
    'dupattas', 'sherwanis', 'nehru_jackets', 'dhoti_pants', 'palazzos',
    'blouse', 'gowns', 'petticoats', 'mojaris_women', 'mojaris_men'
]


class IndoFashionResNet(nn.Module if HAS_TORCH else object):
    """ResNet-50 Neural Classifier fine-tuned for 15 Indian Ethnic Garment Categories."""

    def __init__(self, num_classes: int = len(INDO_CLASSES), pretrained: bool = True):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to instantiate IndoFashionResNet.")
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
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
