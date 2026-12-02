"""
Kya Pehnu? — PolyvoreOutfitCompatibilityNet Architecture.
Matches Stage 4 pairwise outfit compatibility scorer from myWardrobe/run_master_training_pipeline.py.
Takes two 512-d garment embeddings (item1_embed, item2_embed), computes [mult, abs_diff] (1024-d),
and outputs a compatibility probability in [0, 1].
"""

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = object
    HAS_TORCH = False


class PolyvoreOutfitCompatibilityNet(nn.Module if HAS_TORCH else object):
    """Pairwise Outfit Compatibility Neural Ranker (1024-d MLP -> Sigmoid)."""

    def __init__(self, feature_dim: int = 1024):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to instantiate PolyvoreOutfitCompatibilityNet.")
        super().__init__()
        self.feature_dim = feature_dim
        self.scorer = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, item1_embed, item2_embed):
        mult = item1_embed * item2_embed
        diff = torch.abs(item1_embed - item2_embed)
        pair_feat = torch.cat([mult, diff], dim=1)
        return self.scorer(pair_feat)
