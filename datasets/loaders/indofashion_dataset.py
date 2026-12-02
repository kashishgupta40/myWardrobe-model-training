"""
IndoFashion PyTorch Dataset Loader with Stratified Sampling & Strict Real Dataset Guardrails.
"""

import os
import json
import random
import logging
from collections import Counter
from typing import Dict, List, Tuple, Optional, Any
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
    HAS_TORCH = True
except ImportError:
    torch = None
    Dataset = object
    HAS_TORCH = False

logger = logging.getLogger("IndoFashionDataset")

INDO_CLASSES = [
    'saree', 'women_kurta', 'kurta_men', 'lehenga', 'leggings_and_salwars',
    'dupattas', 'sherwanis', 'nehru_jackets', 'dhoti_pants', 'palazzos',
    'blouse', 'gowns', 'petticoats', 'mojaris_women', 'mojaris_men'
]
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(INDO_CLASSES)}
IDX_TO_CLASS = {idx: cls for idx, cls in enumerate(INDO_CLASSES)}

class IndoFashionDataset(Dataset):
    """PyTorch Dataset loading IndoFashion images with stratified balanced sampling."""

    def __init__(self, json_path: str, base_dir: str, transform=None, max_samples: Optional[int] = None, seed: int = 42, is_train: bool = True, allow_mock: bool = False):
        self.base_dir = base_dir
        self.transform = transform
        self.allow_mock = allow_mock
        self.is_mock = False
        self.samples: List[Tuple[str, int]] = []
        self.available_counts: Dict[str, int] = {}
        self.sampled_counts: Dict[str, int] = {}
        self.total_available = 0
        self.unique_images_count = 0

        if not os.path.exists(json_path):
            if not self.allow_mock:
                raise FileNotFoundError(
                    f"[REAL DATASET REQUIRED] IndoFashion JSON file not found at '{json_path}'. "
                    f"Real model training requires valid dataset files. Use --allow-mock explicitly for synthetic test runs."
                )
            self._init_mock_samples()
            return

        by_class: Dict[str, List[str]] = {cls: [] for cls in INDO_CLASSES}

        with open(json_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    rel_img = record.get("image_path", "")
                    raw_label = record.get("class_label", "")
                    if raw_label in CLASS_TO_IDX:
                        full_path = os.path.normpath(os.path.join(self.base_dir, rel_img))
                        if os.path.exists(full_path):
                            by_class[raw_label].append(full_path)
                except Exception:
                    continue

        self.available_counts = {cls: len(paths) for cls, paths in by_class.items()}
        self.total_available = sum(self.available_counts.values())

        all_unique_paths = set()
        for paths in by_class.values():
            all_unique_paths.update(paths)
        self.unique_images_count = len(all_unique_paths)

        if self.total_available == 0:
            if not self.allow_mock:
                raise FileNotFoundError(
                    f"[REAL DATASET REQUIRED] IndoFashion dataset file '{json_path}' contained 0 valid image references. "
                    f"Real model training requires valid dataset files. Use --allow-mock explicitly for synthetic test runs."
                )
            self._init_mock_samples()
            return

        rng = random.Random(seed)
        selected_samples: List[Tuple[str, int]] = []

        if max_samples and max_samples < self.total_available:
            target_per_class = max(1, max_samples // len(INDO_CLASSES))
            leftover_budget = max_samples - (target_per_class * len(INDO_CLASSES))

            for cls in INDO_CLASSES:
                paths = by_class[cls]
                rng.shuffle(paths)
                take = min(len(paths), target_per_class)
                for p in paths[:take]:
                    selected_samples.append((p, CLASS_TO_IDX[cls]))
                by_class[cls] = paths[take:]

            if leftover_budget > 0:
                remaining_pool = []
                for cls in INDO_CLASSES:
                    for p in by_class[cls]:
                        remaining_pool.append((p, CLASS_TO_IDX[cls]))
                rng.shuffle(remaining_pool)
                selected_samples.extend(remaining_pool[:leftover_budget])
        else:
            for cls in INDO_CLASSES:
                paths = by_class[cls]
                if is_train:
                    rng.shuffle(paths)
                for p in paths:
                    selected_samples.append((p, CLASS_TO_IDX[cls]))

        if is_train:
            rng.shuffle(selected_samples)

        self.samples = selected_samples
        counts = Counter(IDX_TO_CLASS[idx] for _, idx in self.samples)
        self.sampled_counts = {cls: counts.get(cls, 0) for cls in INDO_CLASSES}

    def _init_mock_samples(self):
        self.is_mock = True
        logger.warning("[MOCK DATASET ACTIVE] IndoFashion dataset is operating with MOCK synthetic data.")
        for idx in range(30):
            self.samples.append(("mock_path", idx % len(INDO_CLASSES)))
        self.available_counts = {cls: 2 for cls in INDO_CLASSES}
        self.sampled_counts = {cls: 2 for cls in INDO_CLASSES}
        self.total_available = 30
        self.unique_images_count = 30

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Any, int]:
        img_path, label_idx = self.samples[idx]

        if img_path == "mock_path" or not os.path.exists(img_path):
            img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        else:
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception:
                img = Image.new("RGB", (224, 224), color=(128, 128, 128))

        if self.transform:
            img = self.transform(img)

        return img, label_idx
