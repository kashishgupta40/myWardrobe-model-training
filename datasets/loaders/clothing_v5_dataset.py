"""
Kya Pehnu? — V5 Clothing Dataset Loader (5 Main Categories, 30 Subtypes, 10 Colors).
Supports CSV manifests (`datasets/manifests/clothing_v5_manifest.csv`) with columns:
  relative_path, main_category, subtype, primary_color, split
or JSON manifests (`datasets/manifests/clothing_v5_manifest.json`).
Enforces strict real-dataset guardrails unless allow_mock=True.
"""

import os
import csv
import json
import random
import logging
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

from models.architectures.clothing_v5_model import V5_MAIN_CATEGORIES, V5_SUBTYPES, V5_COLORS

logger = logging.getLogger("ClothingV5Dataset")

MAIN_TO_ID = {m: i for i, m in enumerate(V5_MAIN_CATEGORIES)}
SUBTYPE_TO_ID = {s: i for i, s in enumerate(V5_SUBTYPES)}
COLOR_TO_ID = {c: i for i, c in enumerate(V5_COLORS)}


class ClothingV5Dataset(Dataset):
    """PyTorch Dataset for V5 30-subtype + 5-main + 10-color multi-task classification."""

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
        self.records: List[Dict[str, Any]] = []
        self.total_available = 0
        self.unique_images_count = 0
        self.sampled_counts: Dict[str, int] = {}

        self._load_manifest()

    def _load_manifest(self):
        raw_records: List[Dict[str, Any]] = []

        if os.path.exists(self.manifest_path):
            if self.manifest_path.endswith(".csv"):
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if row.get("split", "train").strip().lower() != self.split:
                            continue
                        rel_path = row.get("relative_path", "").strip()
                        if not rel_path or rel_path.endswith(".svg"):
                            continue
                        full_path = os.path.normpath(os.path.join(self.repo_root, rel_path))
                        if not os.path.exists(full_path):
                            continue
                        subtype = row.get("subtype", "").strip().lower()
                        main_cat = row.get("main_category", "").strip().upper()
                        color = row.get("primary_color", "black").strip().lower()
                        if subtype not in SUBTYPE_TO_ID or main_cat not in MAIN_TO_ID:
                            continue
                        raw_records.append({
                            "full_path": full_path,
                            "relative_path": rel_path,
                            "main_category": main_cat,
                            "subtype": subtype,
                            "primary_color": color if color in COLOR_TO_ID else "black",
                        })
            elif self.manifest_path.endswith(".json"):
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for rec in data.get("images", []):
                    if rec.get("split", "train").strip().lower() != self.split:
                        continue
                    rel_path = rec.get("relative_path") or rec.get("relativePath") or ""
                    if not rel_path or rel_path.endswith(".svg"):
                        continue
                    full_path = os.path.normpath(os.path.join(self.repo_root, rel_path))
                    if not os.path.exists(full_path):
                        continue
                    subtype = (rec.get("subtype") or rec.get("canonicalSubtype") or "").strip().lower()
                    main_cat = (rec.get("main_category") or rec.get("mainCategory") or "").strip().upper()
                    color = (rec.get("primary_color") or rec.get("color") or "black").strip().lower()
                    if subtype not in SUBTYPE_TO_ID or main_cat not in MAIN_TO_ID:
                        continue
                    raw_records.append({
                        "full_path": full_path,
                        "relative_path": rel_path,
                        "main_category": main_cat,
                        "subtype": subtype,
                        "primary_color": color if color in COLOR_TO_ID else "black",
                    })

        if not raw_records:
            if not self.allow_mock:
                raise FileNotFoundError(
                    f"[REAL DATASET REQUIRED] ClothingV5 manifest at '{self.manifest_path}' not found or has 0 valid '{self.split}' samples. "
                    f"Run scripts/prepare/build_clothing_v5_dataset.py first, or pass --allow-mock for smoke tests."
                )
            raw_records = self._init_mock_records()

        self.total_available = len(raw_records)
        self.unique_images_count = len(set(r["full_path"] for r in raw_records))

        rng = random.Random(self.seed)
        if self.max_samples and self.max_samples < self.total_available:
            by_sub: Dict[str, List[Dict[str, Any]]] = {s: [] for s in V5_SUBTYPES}
            for r in raw_records:
                by_sub[r["subtype"]].append(r)
            per_sub = max(1, self.max_samples // len(V5_SUBTYPES))
            selected = []
            for s in V5_SUBTYPES:
                pool = by_sub[s]
                rng.shuffle(pool)
                take = min(len(pool), per_sub)
                selected.extend(pool[:take])
                by_sub[s] = pool[take:]
            leftover = self.max_samples - len(selected)
            if leftover > 0:
                rem = [r for s in V5_SUBTYPES for r in by_sub[s]]
                rng.shuffle(rem)
                selected.extend(rem[:leftover])
            rng.shuffle(selected)
            self.records = selected
        else:
            self.records = list(raw_records)
            if self.split == "train":
                rng.shuffle(self.records)

        counts = Counter(r["subtype"] for r in self.records)
        self.sampled_counts = {s: counts.get(s, 0) for s in V5_SUBTYPES}

    def _init_mock_records(self) -> List[Dict[str, Any]]:
        self.is_mock = True
        logger.warning("[MOCK DATASET ACTIVE] ClothingV5Dataset operating with MOCK synthetic data.")
        from models.architectures.clothing_v5_model import V5_MAIN_CATEGORIES
        sub_to_main = {}
        mapping_path = os.path.join(self.repo_root, "taxonomy", "clothing_v5_mapping.json")
        if os.path.exists(mapping_path):
            with open(mapping_path, "r", encoding="utf-8") as f:
                sub_to_main = json.load(f).get("subtype_to_main", {})
        records = []
        for i in range(60):
            sub = V5_SUBTYPES[i % len(V5_SUBTYPES)]
            main_cat = sub_to_main.get(sub, V5_MAIN_CATEGORIES[0])
            color = V5_COLORS[i % len(V5_COLORS)]
            records.append({
                "full_path": f"mock_v5_{i}.jpg",
                "relative_path": f"mock_v5_{i}.jpg",
                "main_category": main_cat,
                "subtype": sub,
                "primary_color": color,
            })
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        fpath = rec["full_path"]
        if os.path.exists(fpath):
            try:
                image = Image.open(fpath).convert("RGB")
            except Exception:
                image = Image.new("RGB", (224, 224), color=(128, 128, 128))
        else:
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "main_idx": MAIN_TO_ID[rec["main_category"]],
            "sub_idx": SUBTYPE_TO_ID[rec["subtype"]],
            "color_idx": COLOR_TO_ID[rec["primary_color"]],
            "subtype": rec["subtype"],
            "main_category": rec["main_category"],
        }
