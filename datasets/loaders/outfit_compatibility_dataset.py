"""
Kya Pehnu? — Pairwise Outfit Compatibility Dataset Loader.
Loads Polyvore-style outfit compatibility pairs from JSON/CSV manifests:
  datasets/manifests/outfit_compatibility_pairs.json
Each pair provides item1/item2 image paths (or precomputed 512-d embeddings) and binary label (1=compatible, 0=incompatible).
"""

import os
import json
import random
import logging
from typing import Dict, List, Any, Optional
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
    HAS_TORCH = True
except ImportError:
    torch = None
    Dataset = object
    HAS_TORCH = False

logger = logging.getLogger("OutfitCompatibilityDataset")


class OutfitCompatibilityDataset(Dataset):
    """Dataset of garment pairs with binary compatibility labels."""

    def __init__(
        self,
        manifest_path: str,
        repo_root: Optional[str] = None,
        split: str = "train",
        transform=None,
        max_samples: Optional[int] = None,
        seed: int = 42,
        allow_mock: bool = False,
    ):
        self.repo_root = repo_root or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        self.manifest_path = manifest_path
        self.split = split
        self.transform = transform
        self.max_samples = max_samples
        self.seed = seed
        self.allow_mock = allow_mock
        self.is_mock = False
        self.pairs: List[Dict[str, Any]] = []
        self.total_available = 0

        self._load_pairs()

    def _load_pairs(self):
        raw_pairs: List[Dict[str, Any]] = []
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for rec in data.get("pairs", []):
                if rec.get("split", "train").strip().lower() != self.split:
                    continue
                p1 = os.path.normpath(os.path.join(self.repo_root, rec.get("item1_path", "")))
                p2 = os.path.normpath(os.path.join(self.repo_root, rec.get("item2_path", "")))
                if not (os.path.exists(p1) and os.path.exists(p2)):
                    continue
                raw_pairs.append({
                    "item1_path": p1,
                    "item2_path": p2,
                    "label": float(rec.get("label", 0.0)),
                })

        if not raw_pairs:
            if not self.allow_mock:
                raise FileNotFoundError(
                    f"[REAL DATASET REQUIRED] Outfit compatibility manifest at '{self.manifest_path}' not found or has 0 valid '{self.split}' pairs. "
                    f"Generate pairs via scripts/prepare/build_compatibility_pairs.py or pass --allow-mock for smoke tests."
                )
            raw_pairs = self._init_mock_pairs()

        self.total_available = len(raw_pairs)
        rng = random.Random(self.seed)
        if self.max_samples and self.max_samples < len(raw_pairs):
            rng.shuffle(raw_pairs)
            self.pairs = raw_pairs[:self.max_samples]
        else:
            self.pairs = list(raw_pairs)
            if self.split == "train":
                rng.shuffle(self.pairs)

    def _init_mock_pairs(self) -> List[Dict[str, Any]]:
        self.is_mock = True
        logger.warning("[MOCK DATASET ACTIVE] OutfitCompatibilityDataset operating with MOCK synthetic pairs.")
        return [
            {"item1_path": f"mock_a_{i}.jpg", "item2_path": f"mock_b_{i}.jpg", "label": float(i % 2)}
            for i in range(64)
        ]

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_image(self, path: str):
        if os.path.exists(path):
            try:
                img = Image.open(path).convert("RGB")
            except Exception:
                img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        else:
            img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        if self.transform:
            img = self.transform(img)
        return img

    def __getitem__(self, idx: int):
        pair = self.pairs[idx]
        return {
            "image1": self._load_image(pair["item1_path"]),
            "image2": self._load_image(pair["item2_path"]),
            "label": pair["label"],
        }
