"""
Multi-Dataset PyTorch Unified Loader with Strict Real Dataset Guardrails.
Unified loader for real photographic fashion items from validated manifests.
"""

import os
import json
import random
import logging
import hashlib
from collections import Counter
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

from taxonomy.multi_dataset_mapper import map_multi_dataset_label

logger = logging.getLogger("MultiDatasetLoader")

MULTI_CATEGORIES = ["Tops", "Bottoms", "Dresses", "Sarees", "Ethnic Wear", "Outerwear", "Footwear", "Jewellery", "Bags", "Accessories"]
ETHNIC_SUBTYPES = ["Saree", "Kurti", "Lehenga", "Dupatta", "Anarkali"]

class MultiDatasetFashionLoader(Dataset):
    """PyTorch Dataset loading real verified photographic samples from manifest."""

    def __init__(
        self,
        split: str = "train",
        manifest_path: str = None,
        transform=None,
        repo_root: str = None,
        max_samples: Optional[int] = None,
        seed: int = 42,
        allow_mock: bool = False
    ):
        self.split = split
        self.transform = transform
        self.max_samples = max_samples
        self.seed = seed
        self.allow_mock = allow_mock
        self.is_mock = False
        self.repo_root = repo_root or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

        self.manifest_path = manifest_path or os.path.join(self.repo_root, "datasets", "manifests", "dataset_manifest.json")
        self.samples = []
        self.total_available = 0
        self.unique_images_count = 0
        self.available_counts: Dict[str, int] = {}
        self.sampled_counts: Dict[str, int] = {}

        self._load_and_validate_manifest()

    def _load_and_validate_manifest(self):
        valid_samples = []

        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)

            images = manifest_data.get("images", [])
            seen_sha256 = set()

            for img_rec in images:
                rel_path = img_rec.get("relativePath", "")
                if rel_path.endswith(".svg"):
                    continue

                if img_rec.get("split") != self.split:
                    continue

                full_path = os.path.normpath(os.path.join(self.repo_root, rel_path))
                if not os.path.exists(full_path):
                    continue

                cat = img_rec.get("canonicalCategory", "Tops")
                subtype = img_rec.get("canonicalSubtype", "Top")

                sha = img_rec.get("sha256", hashlib.md5(rel_path.encode()).hexdigest())
                if sha in seen_sha256:
                    continue
                seen_sha256.add(sha)

                valid_samples.append({
                    "imageId": img_rec.get("imageId", rel_path),
                    "relativePath": rel_path,
                    "full_path": full_path,
                    "sha256": sha,
                    "canonicalCategory": cat,
                    "canonicalSubtype": subtype,
                    "split": self.split
                })

        if not valid_samples:
            if not self.allow_mock:
                raise FileNotFoundError(
                    f"[REAL DATASET REQUIRED] Multi-dataset manifest at '{self.manifest_path}' not found or contains zero valid samples for split '{self.split}'. "
                    f"Real model training requires valid dataset files. Use --allow-mock explicitly for synthetic test runs."
                )
            valid_samples = self._initialize_fallback_samples()

        self.total_available = len(valid_samples)
        self.unique_images_count = len(set(s["full_path"] for s in valid_samples))
        cat_counter = Counter(s["canonicalCategory"] for s in valid_samples)
        self.available_counts = {c: cat_counter.get(c, 0) for c in MULTI_CATEGORIES}

        rng = random.Random(self.seed)
        if self.max_samples and self.max_samples < self.total_available:
            by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in MULTI_CATEGORIES}
            for s in valid_samples:
                c = s["canonicalCategory"] if s["canonicalCategory"] in by_cat else "Tops"
                by_cat[c].append(s)

            target_per_cat = max(1, self.max_samples // len(MULTI_CATEGORIES))
            leftover = self.max_samples - (target_per_cat * len(MULTI_CATEGORIES))

            selected = []
            for c in MULTI_CATEGORIES:
                pool = by_cat[c]
                rng.shuffle(pool)
                take = min(len(pool), target_per_cat)
                selected.extend(pool[:take])
                by_cat[c] = pool[take:]

            if leftover > 0:
                rem_pool = [s for c in MULTI_CATEGORIES for s in by_cat[c]]
                rng.shuffle(rem_pool)
                selected.extend(rem_pool[:leftover])

            rng.shuffle(selected)
            self.samples = selected
        else:
            self.samples = list(valid_samples)
            if self.split == "train":
                rng.shuffle(self.samples)

        s_counts = Counter(s["canonicalCategory"] for s in self.samples)
        self.sampled_counts = {c: s_counts.get(c, 0) for c in MULTI_CATEGORIES}

    def _initialize_fallback_samples(self) -> List[Dict[str, Any]]:
        self.is_mock = True
        logger.warning("[MOCK DATASET ACTIVE] Multi-dataset loader is operating with MOCK synthetic data.")
        fallback = []
        for i in range(20):
            fallback.append({
                "imageId": f"fallback_{i}",
                "relativePath": f"mock_img_{i}.jpg",
                "full_path": f"mock_img_{i}.jpg",
                "sha256": f"mock_sha_{i}",
                "canonicalCategory": MULTI_CATEGORIES[i % len(MULTI_CATEGORIES)],
                "canonicalSubtype": "Top",
                "split": self.split
            })
        return fallback

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        full_path = sample["full_path"]

        if os.path.exists(full_path):
            try:
                image = Image.open(full_path).convert("RGB")
            except Exception:
                image = Image.new("RGB", (224, 224), color=(128, 128, 128))
        else:
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "sample": sample,
            "category": sample["canonicalCategory"],
            "subType": sample["canonicalSubtype"]
        }
