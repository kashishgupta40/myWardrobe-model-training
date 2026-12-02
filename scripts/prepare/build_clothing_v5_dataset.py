"""
Build Unified ClothingV5 Dataset Manifest (5 Main Categories, 30 Subtypes, 10 Colors).

Sources supported:
  1. Fashionpedia COCO annotations (`datasets/raw/fashionpedia/`) - Commercial CC BY 4.0
  2. Custom labeled folders (`datasets/raw/custom_clothing/<subtype>/*.jpg|png|webp`)
  3. Optional IndoFashion (`datasets/raw/indofashion/`) ONLY with `--include-indofashion-research`
     (Non-commercial research/eval restriction per docs/DATASET_ACCESS_POLICY.md)

Outputs:
  - Cropped images in `datasets/raw/clothing_v5_crops/{train,val,test}/{subtype}/`
  - Manifest CSV at `datasets/manifests/clothing_v5_manifest.csv`
"""

import os
import sys
import csv
import json
import math
import random
import hashlib
import argparse
from typing import Dict, List, Tuple, Optional
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from models.architectures.clothing_v5_model import V5_COLORS

FP_TO_V5_SUBTYPE = {
    "shirt, blouse": "shirt",
    "top, t-shirt, sweatshirt": "t_shirt",
    "sweater": "sweater",
    "cardigan": "sweater",
    "jacket": "jacket",
    "vest": "top",
    "pants": "trousers",
    "shorts": "shorts",
    "skirt": "skirt",
    "coat": "jacket",
    "dress": "dress",
    "jumpsuit": "dress",
    "hoodie": "hoodie",
    "shoe": "shoes",
    "bag, wallet": "handbag",
    "glasses": "glasses",
    "watch": "watch",
    "hat": "other_accessories",
    "belt": "other_accessories",
    "scarf": "other_accessories",
    "tie": "other_accessories",
    "glove": "other_accessories",
    "saree, sari": "saree",
    "kurta, kurti": "kurti",
    "lehenga": "lehenga",
}

INDO_TO_V5_SUBTYPE = {
    "saree": "saree",
    "women_kurta": "kurti",
    "kurta_men": "kurta",
    "lehenga": "lehenga",
    "leggings_and_salwars": "salwar_suit",
    "dupattas": "dupatta",
    "sherwanis": "sherwani",
    "nehru_jackets": "jacket",
    "dhoti_pants": "trousers",
    "palazzos": "trousers",
    "blouse": "top",
    "gowns": "ethnic_dress",
    "petticoats": "skirt",
    "mojaris_women": "shoes",
    "mojaris_men": "shoes",
}

COLOR_PALETTE_RGB = {
    "black": (25, 25, 28),
    "blue": (55, 110, 200),
    "red": (195, 45, 45),
    "pink": (225, 130, 165),
    "yellow": (225, 195, 55),
    "green": (55, 145, 75),
    "white": (235, 235, 235),
    "navy": (28, 45, 90),
    "purple": (130, 65, 165),
    "maroon": (115, 25, 40),
}


def estimate_v5_color(img: Image.Image) -> str:
    """Fast center-weighted dominant color estimator mapped to the 10 V5 colors."""
    small = img.convert("RGB").resize((32, 32))
    # Focus on center 16x16 crop to reduce background bias
    center = small.crop((8, 8, 24, 24))
    pixels = list(center.getdata())
    r = sum(p[0] for p in pixels) / len(pixels)
    g = sum(p[1] for p in pixels) / len(pixels)
    b = sum(p[2] for p in pixels) / len(pixels)

    best_color = "black"
    best_dist = float("inf")
    for cname, (cr, cg, cb) in COLOR_PALETTE_RGB.items():
        d = math.sqrt((r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2)
        if d < best_dist:
            best_dist = d
            best_color = cname
    return best_color if best_color in V5_COLORS else "black"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_subtype_to_main(repo_root: str) -> Dict[str, str]:
    mapping_path = os.path.join(repo_root, "taxonomy", "clothing_v5_mapping.json")
    with open(mapping_path, "r", encoding="utf-8") as f:
        return json.load(f)["subtype_to_main"]


def resolve_fp_file(base_dir: str, split_name: str) -> Optional[str]:
    for fname in [f"instances_attributes_{split_name}2020.json", f"instances_attributes_{split_name}.json"]:
        p = os.path.join(base_dir, "annotations", fname)
        if os.path.exists(p):
            return p
    return None


def resolve_image_path(image_dir: str, split: str, file_name: str) -> Optional[str]:
    candidates = [
        os.path.join(image_dir, split, file_name),
        os.path.join(image_dir, file_name),
        os.path.join(image_dir, "train", file_name),
        os.path.join(image_dir, "val", file_name),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def build_clothing_v5_dataset(
    repo_root: str,
    out_manifest: str,
    max_per_source: Optional[int] = None,
    include_indofashion_research: bool = False,
    seed: int = 42,
) -> Dict[str, int]:
    rng = random.Random(seed)
    sub_to_main = load_subtype_to_main(repo_root)
    crops_root = os.path.join(repo_root, "datasets", "raw", "clothing_v5_crops")
    seen_hashes = set()
    rows: List[Dict[str, str]] = []

    def add_crop_record(crop_img: Image.Image, subtype: str, split: str, source: str, idx_tag: str):
        if subtype not in sub_to_main:
            return
        from io import BytesIO
        buf = BytesIO()
        crop_img.convert("RGB").save(buf, format="JPEG", quality=92)
        raw_bytes = buf.getvalue()
        h = sha256_bytes(raw_bytes)
        if h in seen_hashes:
            return
        seen_hashes.add(h)

        out_dir = os.path.join(crops_root, split, subtype)
        os.makedirs(out_dir, exist_ok=True)
        fname = f"{source}_{idx_tag}_{h[:10]}.jpg"
        out_abs = os.path.join(out_dir, fname)
        with open(out_abs, "wb") as f:
            f.write(raw_bytes)

        rel_path = os.path.relpath(out_abs, repo_root).replace("\\", "/")
        color = estimate_v5_color(crop_img)
        rows.append({
            "relative_path": rel_path,
            "main_category": sub_to_main[subtype],
            "subtype": subtype,
            "primary_color": color,
            "split": split,
            "source": source,
            "sha256": h,
        })

    # 1. Fashionpedia (CC BY 4.0)
    fp_root = os.path.join(repo_root, "datasets", "raw", "fashionpedia")
    fp_img_dir = os.path.join(fp_root, "images")
    for fp_split, target_split in [("train", "train"), ("val", "val")]:
        ann_path = resolve_fp_file(fp_root, fp_split)
        if not ann_path:
            continue
        with open(ann_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cats = {c["id"]: c["name"].strip().lower() for c in data.get("categories", [])}
        imgs = {im["id"]: im for im in data.get("images", [])}
        anns = list(data.get("annotations", []))
        if max_per_source and len(anns) > max_per_source:
            rng.shuffle(anns)
            anns = anns[:max_per_source]

        for ann in anns:
            cname = cats.get(ann.get("category_id"), "")
            subtype = FP_TO_V5_SUBTYPE.get(cname)
            if not subtype:
                continue
            im_info = imgs.get(ann["image_id"])
            if not im_info:
                continue
            im_path = resolve_image_path(fp_img_dir, fp_split, im_info.get("file_name", ""))
            if not im_path:
                continue
            try:
                img = Image.open(im_path).convert("RGB")
                bbox = ann.get("bbox")
                if bbox and len(bbox) == 4:
                    x, y, bw, bh = bbox
                    x1, y1 = max(0, int(x)), max(0, int(y))
                    x2, y2 = min(img.width, int(x + bw)), min(img.height, int(y + bh))
                    if x2 - x1 < 24 or y2 - y1 < 24:
                        continue
                    img = img.crop((x1, y1, x2, y2))
                # Carve 10% deterministic test split from val image_id if desired, else keep val
                assigned_split = target_split
                if fp_split == "val" and (int(ann["image_id"]) % 5 == 0):
                    assigned_split = "test"
                add_crop_record(img, subtype, assigned_split, "fashionpedia", str(ann["id"]))
            except Exception:
                continue

    # 2. Custom labeled folders (datasets/raw/custom_clothing/<subtype>/*)
    custom_root = os.path.join(repo_root, "datasets", "raw", "custom_clothing")
    if os.path.exists(custom_root):
        for subtype_dir in sorted(os.listdir(custom_root)):
            subtype = subtype_dir.strip().lower()
            full_sub_dir = os.path.join(custom_root, subtype_dir)
            if subtype not in sub_to_main or not os.path.isdir(full_sub_dir):
                continue
            files = sorted([f for f in os.listdir(full_sub_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))])
            rng.shuffle(files)
            for idx, fname in enumerate(files):
                r = idx / max(len(files), 1)
                split = "train" if r < 0.8 else ("val" if r < 0.9 else "test")
                try:
                    img = Image.open(os.path.join(full_sub_dir, fname)).convert("RGB")
                    add_crop_record(img, subtype, split, "custom", str(idx))
                except Exception:
                    continue

    # 3. Optional IndoFashion (Non-Commercial Research Mode Only)
    if include_indofashion_research:
        print("[WARNING] --include-indofashion-research active: resulting weights are NON-COMMERCIAL research/eval only!")
        indo_root = os.path.join(repo_root, "datasets", "raw", "indofashion")
        for json_name, split in [("train_data.json", "train"), ("val_data.json", "val")]:
            jpath = os.path.join(indo_root, json_name)
            if not os.path.exists(jpath):
                continue
            with open(jpath, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if max_per_source and len(lines) > max_per_source:
                rng.shuffle(lines)
                lines = lines[:max_per_source]
            for idx, ln in enumerate(lines):
                try:
                    rec = json.loads(ln)
                    subtype = INDO_TO_V5_SUBTYPE.get(rec.get("class_label", ""))
                    if not subtype:
                        continue
                    im_path = os.path.normpath(os.path.join(indo_root, rec.get("image_path", "")))
                    if not os.path.exists(im_path):
                        continue
                    img = Image.open(im_path).convert("RGB")
                    add_crop_record(img, subtype, split, "indofashion", str(idx))
                except Exception:
                    continue

    os.makedirs(os.path.dirname(os.path.abspath(out_manifest)), exist_ok=True)
    with open(out_manifest, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["relative_path", "main_category", "subtype", "primary_color", "split", "source", "sha256"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {"total": len(rows)}
    for sp in ["train", "val", "test"]:
        summary[sp] = sum(1 for r in rows if r["split"] == sp)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build ClothingV5 CSV Manifest from local raw datasets")
    parser.add_argument("--out", type=str, default=None, help="Output CSV path (default: datasets/manifests/clothing_v5_manifest.csv)")
    parser.add_argument("--max-per-source", type=int, default=None, help="Cap annotations processed per source split")
    parser.add_argument("--include-indofashion-research", action="store_true", help="Include IndoFashion (non-commercial research only)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out_csv = args.out or os.path.join(repo_root, "datasets", "manifests", "clothing_v5_manifest.csv")
    stats = build_clothing_v5_dataset(
        repo_root=repo_root,
        out_manifest=out_csv,
        max_per_source=args.max_per_source,
        include_indofashion_research=args.include_indofashion_research,
        seed=args.seed,
    )
    print(json.dumps({"manifest": out_csv, "counts": stats}, indent=2))
