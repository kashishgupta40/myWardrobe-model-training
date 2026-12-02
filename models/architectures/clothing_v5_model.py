"""
Kya Pehnu? — V5 Multi-Task Clothing Recognition Architectures.
Matches production inference definitions in myWardrobe/ai-service/fashion_ai/orchestration/fashion_pipeline.py:
  - MobileNetV3ClothingNet (Primary production architecture for clothing_v5_model.pt)
  - ResNet18ClothingNet (Alternative lightweight backbone)
  - EfficientNetB0ClothingNet (Alternative lightweight backbone)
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

V5_MAIN_CATEGORIES = ["UPPER_BODY", "LOWER_BODY", "ONE_PIECE", "TRADITIONAL_INDIAN", "ACCESSORIES"]

V5_SUBTYPES = [
    "t_shirt", "shirt", "top", "crop_top", "hoodie", "jacket", "sweater",
    "jeans", "trousers", "shorts", "skirt",
    "dress",
    "kurti", "kurta", "saree", "lehenga", "salwar_suit", "anarkali_suit", "sherwani", "ethnic_dress", "dupatta",
    "shoes", "handbag", "necklace", "earrings", "bracelet", "ring", "watch", "glasses", "other_accessories"
]

V5_COLORS = ["black", "blue", "red", "pink", "yellow", "green", "white", "navy", "purple", "maroon"]


class MobileNetV3ClothingNet(nn.Module if HAS_TORCH else object):
    """Primary production V5 classifier (5 main categories, 30 subtypes, 10 colors, 512-d embedding)."""

    def __init__(
        self,
        num_mains: int = len(V5_MAIN_CATEGORIES),
        num_subtypes: int = len(V5_SUBTYPES),
        num_colors: int = len(V5_COLORS),
        pretrained: bool = True,
    ):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to instantiate MobileNetV3ClothingNet.")
        super().__init__()
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        self.backbone = models.mobilenet_v3_large(weights=weights)
        in_feats = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Identity()

        self.shared_head = nn.Sequential(
            nn.Linear(in_feats, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.main_head = nn.Linear(512, num_mains)
        self.subtype_head = nn.Linear(512, num_subtypes)
        self.color_head = nn.Linear(512, num_colors)

    def forward(self, x):
        feats = self.backbone(x)
        embed = self.shared_head(feats)
        main_out = self.main_head(embed)
        sub_out = self.subtype_head(embed)
        color_out = self.color_head(embed)
        return main_out, sub_out, color_out, embed


class ResNet18ClothingNet(nn.Module if HAS_TORCH else object):
    """ResNet-18 alternative V5 classifier."""

    def __init__(
        self,
        num_mains: int = len(V5_MAIN_CATEGORIES),
        num_subtypes: int = len(V5_SUBTYPES),
        num_colors: int = len(V5_COLORS),
        pretrained: bool = True,
    ):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to instantiate ResNet18ClothingNet.")
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.shared_head = nn.Sequential(
            nn.Linear(in_feats, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.main_head = nn.Linear(512, num_mains)
        self.subtype_head = nn.Linear(512, num_subtypes)
        self.color_head = nn.Linear(512, num_colors)

    def forward(self, x):
        feats = self.backbone(x)
        embed = self.shared_head(feats)
        main_out = self.main_head(embed)
        sub_out = self.subtype_head(embed)
        color_out = self.color_head(embed)
        return main_out, sub_out, color_out, embed


class EfficientNetB0ClothingNet(nn.Module if HAS_TORCH else object):
    """EfficientNet-B0 alternative V5 classifier."""

    def __init__(
        self,
        num_mains: int = len(V5_MAIN_CATEGORIES),
        num_subtypes: int = len(V5_SUBTYPES),
        num_colors: int = len(V5_COLORS),
        pretrained: bool = True,
    ):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to instantiate EfficientNetB0ClothingNet.")
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)
        in_feats = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        self.shared_head = nn.Sequential(
            nn.Linear(in_feats, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.main_head = nn.Linear(512, num_mains)
        self.subtype_head = nn.Linear(512, num_subtypes)
        self.color_head = nn.Linear(512, num_colors)

    def forward(self, x):
        feats = self.backbone(x)
        embed = self.shared_head(feats)
        main_out = self.main_head(embed)
        sub_out = self.subtype_head(embed)
        color_out = self.color_head(embed)
        return main_out, sub_out, color_out, embed


def build_v5_model(backbone: str = "mobilenet_v3_large", pretrained: bool = True):
    name = (backbone or "mobilenet_v3_large").lower().strip()
    if name in ["mobilenet", "mobilenet_v3", "mobilenet_v3_large", "mobilenetv3"]:
        return MobileNetV3ClothingNet(pretrained=pretrained)
    if name in ["resnet18", "resnet_18", "resnet-18"]:
        return ResNet18ClothingNet(pretrained=pretrained)
    if name in ["efficientnet_b0", "efficientnet-b0", "efficientnetb0"]:
        return EfficientNetB0ClothingNet(pretrained=pretrained)
    raise ValueError(f"Unsupported V5 backbone '{backbone}'. Choose from: mobilenet_v3_large, resnet18, efficientnet_b0")
