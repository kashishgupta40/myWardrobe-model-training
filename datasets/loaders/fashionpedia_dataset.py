"""
Fashionpedia PyTorch Dataset Loader with Bounding-Box Cropping, Attribute Labels,
Stratified Sampling, and Strict Real Dataset Guardrails.
License: Creative Commons Attribution 4.0 International (CC BY 4.0).
"""

import os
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

from taxonomy.fashionpedia_mapper import map_fashionpedia_annotation, map_fashionpedia_attribute

logger = logging.getLogger("FashionpediaDataset")

CATEGORY_CLASSES = ["Tops", "Bottoms", "Dresses", "Sarees", "Ethnic Wear", "Outerwear", "Footwear", "Jewellery", "Bags", "Accessories"]
SLEEVE_CLASSES = ["Sleeveless", "Short Sleeve", "Half Sleeve", "Three-Quarter Sleeve", "Full Sleeve"]
NECKLINE_CLASSES = ["V-Neck", "Round Neck", "Collared", "Off-Shoulder", "Boat Neck", "High Neck"]

SLEEVE_TO_IDX = {s: i for i, s in enumerate(SLEEVE_CLASSES)}
NECKLINE_TO_IDX = {n: i for i, n in enumerate(NECKLINE_CLASSES)}


class FashionpediaDataset(Dataset):
    """PyTorch Dataset loader for Fashionpedia image and annotation files with bbox cropping and stratified sampling."""

    def __init__(
        self,
        annotation_path: str,
        image_dir: str,
        split: str = "train",
        transform=None,
        max_samples: Optional[int] = None,
        seed: int = 42,
        allow_mock: bool = False,
        explicit_split_file: bool = False,
    ):
        self.annotation_path = self._resolve_annotation_path(annotation_path)
        self.image_dir = image_dir
        self.split = split
        self.transform = transform
        self.max_samples = max_samples
        self.seed = seed
        self.allow_mock = allow_mock
        self.explicit_split_file = explicit_split_file or ("val" in os.path.basename(self.annotation_path).lower() and split == "val")
        self.is_mock = False

        self.categories = {}
        self.attributes = {}
        self.samples = []
        self.total_available = 0
        self.unique_images_count = 0
        self.available_counts: Dict[str, int] = {}
        self.sampled_counts: Dict[str, int] = {}

        self._load_annotations()

    @staticmethod
    def _resolve_annotation_path(path: str) -> str:
        """Supports both instances_attributes_train.json and instances_attributes_train2020.json."""
        if os.path.exists(path):
            return path
        base, ext = os.path.splitext(path)
        alt = f"{base}2020{ext}"
        if os.path.exists(alt):
            return alt
        alt2 = path.replace("2020.json", ".json")
        if os.path.exists(alt2):
            return alt2
        return path

    def _resolve_image_path(self, file_name: str) -> str:
        if os.path.isabs(file_name) and os.path.exists(file_name):
            return file_name
        candidates = [
            os.path.join(self.image_dir, file_name),
            os.path.join(self.image_dir, self.split, file_name),
            os.path.join(self.image_dir, "train", file_name),
            os.path.join(self.image_dir, "val", file_name),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return candidates[0]

    def _load_annotations(self):
        raw_samples = []

        if os.path.exists(self.annotation_path):
            try:
                with open(self.annotation_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                self.categories = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
                self.attributes = {attr["id"]: attr["name"] for attr in data.get("attributes", [])}

                images_dict = {img["id"]: img for img in data.get("images", [])}
                img_to_anns = {}
                for ann in data.get("annotations", []):
                    img_id = ann["image_id"]
                    img_to_anns.setdefault(img_id, []).append(ann)

                all_img_ids = sorted(list(images_dict.keys()))
                if self.explicit_split_file:
                    split_ids = all_img_ids
                else:
                    num_imgs = len(all_img_ids)
                    train_end = int(0.8 * num_imgs)
                    val_end = int(0.9 * num_imgs)
                    if self.split == "train":
                        split_ids = all_img_ids[:train_end]
                    elif self.split == "val":
                        split_ids = all_img_ids[train_end:val_end]
                    else:
                        split_ids = all_img_ids[val_end:]

                for img_id in split_ids:
                    img_info = images_dict[img_id]
                    anns = img_to_anns.get(img_id, [])
                    for ann in anns:
                        cat_name = self.categories.get(ann.get("category_id"), "unknown")
                        canonical_mapping = map_fashionpedia_annotation(cat_name)
                        if canonical_mapping.get("category") == "UNKNOWN":
                            continue

                        attr_ids = ann.get("attribute_ids", [])
                        mapped_attrs = {}
                        for aid in attr_ids:
                            aname = self.attributes.get(aid, "")
                            mapped_attrs.update(map_fashionpedia_attribute(aname))

                        sleeve_idx = SLEEVE_TO_IDX.get(mapped_attrs.get("sleeveType", ""), -1)
                        neck_idx = NECKLINE_TO_IDX.get(mapped_attrs.get("neckline", ""), -1)

                        raw_samples.append({
                            "annotation_id": ann["id"],
                            "image_id": img_id,
                            "file_name": img_info.get("file_name", f"{img_id}.jpg"),
                            "bbox": ann.get("bbox", None),
                            "canonical_category": canonical_mapping.get("category", "Tops"),
                            "canonical_subType": canonical_mapping.get("subType", "Top"),
                            "canonical_mainCategory": canonical_mapping.get("mainCategory", "UPPER_BODY"),
                            "attributes": mapped_attrs,
                            "sleeve_idx": sleeve_idx,
                            "neckline_idx": neck_idx,
                        })

            except Exception as e:
                logger.error(f"Error loading Fashionpedia annotations: {e}")
                if not self.allow_mock:
                    raise FileNotFoundError(
                        f"[REAL DATASET REQUIRED] Fashionpedia annotation file at '{self.annotation_path}' is invalid: {e}. "
                        f"Pass --allow-mock for mock testing."
                    )
                raw_samples = self._initialize_mock_samples()
        else:
            if not self.allow_mock:
                raise FileNotFoundError(
                    f"[REAL DATASET REQUIRED] Fashionpedia annotation file not found at '{self.annotation_path}'. "
                    f"Real model training requires valid dataset annotations. Use --allow-mock explicitly for synthetic test runs."
                )
            raw_samples = self._initialize_mock_samples()

        self.total_available = len(raw_samples)
        unique_imgs = set(s.get("file_name") for s in raw_samples)
        self.unique_images_count = len(unique_imgs)

        cat_counter = Counter(s.get("canonical_category", "Tops") for s in raw_samples)
        self.available_counts = {c: cat_counter.get(c, 0) for c in CATEGORY_CLASSES}

        rng = random.Random(self.seed)
        if self.max_samples and self.max_samples < self.total_available:
            by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CATEGORY_CLASSES}
            for s in raw_samples:
                cat = s.get("canonical_category", "Tops")
                if cat in by_cat:
                    by_cat[cat].append(s)
                else:
                    by_cat["Tops"].append(s)

            target_per_cat = max(1, self.max_samples // len(CATEGORY_CLASSES))
            leftover = self.max_samples - (target_per_cat * len(CATEGORY_CLASSES))

            selected = []
            for c in CATEGORY_CLASSES:
                pool = by_cat[c]
                rng.shuffle(pool)
                take = min(len(pool), target_per_cat)
                selected.extend(pool[:take])
                by_cat[c] = pool[take:]

            if leftover > 0:
                rem_pool = [s for c in CATEGORY_CLASSES for s in by_cat[c]]
                rng.shuffle(rem_pool)
                selected.extend(rem_pool[:leftover])

            rng.shuffle(selected)
            self.samples = selected
        else:
            self.samples = list(raw_samples)
            if self.split == "train":
                rng.shuffle(self.samples)

        s_counts = Counter(s.get("canonical_category", "Tops") for s in self.samples)
        self.sampled_counts = {c: s_counts.get(c, 0) for c in CATEGORY_CLASSES}

    def _initialize_mock_samples(self) -> List[Dict[str, Any]]:
        self.is_mock = True
        logger.warning("[MOCK DATASET ACTIVE] Fashionpedia dataset is operating with MOCK synthetic data.")
        mock_cats = [
            "shirt, blouse", "top, t-shirt, sweatshirt", "pants", "skirt", "dress",
            "saree, sari", "jacket", "sweater", "coat", "bag, wallet", "shoe"
        ]
        samples = []
        for i in range(1, 101):
            fp_cat = mock_cats[i % len(mock_cats)]
            canonical_mapping = map_fashionpedia_annotation(fp_cat)
            slv_idx = i % len(SLEEVE_CLASSES)
            nck_idx = i % len(NECKLINE_CLASSES)
            samples.append({
                "annotation_id": i,
                "image_id": i,
                "file_name": f"mock_fashionpedia_{i}.jpg",
                "bbox": [10, 10, 200, 300],
                "canonical_category": canonical_mapping.get("category", "Tops"),
                "canonical_subType": canonical_mapping.get("subType", "Top"),
                "canonical_mainCategory": canonical_mapping.get("mainCategory", "UPPER_BODY"),
                "attributes": {"sleeveType": SLEEVE_CLASSES[slv_idx], "neckline": NECKLINE_CLASSES[nck_idx]},
                "sleeve_idx": slv_idx,
                "neckline_idx": nck_idx,
            })
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _crop_bbox(image: Image.Image, bbox: Optional[List[float]]) -> Image.Image:
        if not bbox or len(bbox) != 4:
            return image
        w_img, h_img = image.size
        x, y, bw, bh = bbox
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(w_img, int(x + bw))
        y2 = min(h_img, int(y + bh))
        if x2 - x1 >= 16 and y2 - y1 >= 16:
            return image.crop((x1, y1, x2, y2))
        return image

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        img_path = self._resolve_image_path(sample["file_name"])

        if os.path.exists(img_path):
            try:
                image = Image.open(img_path).convert("RGB")
                image = self._crop_bbox(image, sample.get("bbox"))
            except Exception:
                image = Image.new("RGB", (224, 224), color=(128, 128, 128))
        else:
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "sample": sample,
            "category": sample["canonical_category"],
            "subType": sample["canonical_subType"],
            "sleeve_idx": sample.get("sleeve_idx", -1),
            "neckline_idx": sample.get("neckline_idx", -1),
        }
