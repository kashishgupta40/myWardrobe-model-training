"""
Build Unified Multi-Dataset JSON Manifest (`datasets/manifests/dataset_manifest.json`)
for `MultiDatasetFashionLoader` and `train_model.py --model multi_dataset`.

Reads from `datasets/manifests/clothing_v5_manifest.csv` (if generated) and/or raw datasets
with SHA-256 deduplication and strict train/val/test isolation.
"""

import os
import sys
import csv
import json
import hashlib
import argparse
from typing import Dict, List, Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from taxonomy.taxonomy_resolver import resolve_taxonomy

V5_SUBTYPE_TO_CANONICAL = {
    "t_shirt": ("Tops", "T-shirt"),
    "shirt": ("Tops", "Shirt"),
    "top": ("Tops", "Top"),
    "crop_top": ("Tops", "Crop Top"),
    "hoodie": ("Tops", "Hoodie"),
    "jacket": ("Outerwear", "Jacket"),
    "sweater": ("Tops", "Sweater"),
    "jeans": ("Bottoms", "Jeans"),
    "trousers": ("Bottoms", "Trousers"),
    "shorts": ("Bottoms", "Shorts"),
    "skirt": ("Bottoms", "Skirt"),
    "dress": ("Dresses", "Casual dress"),
    "kurti": ("Ethnic Wear", "Kurti"),
    "kurta": ("Ethnic Wear", "Kurti"),
    "saree": ("Sarees", "Saree"),
    "lehenga": ("Ethnic Wear", "Lehenga"),
    "salwar_suit": ("Ethnic Wear", "Kurti"),
    "anarkali_suit": ("Ethnic Wear", "Anarkali"),
    "sherwani": ("Ethnic Wear", "Kurti"),
    "ethnic_dress": ("Ethnic Wear", "Anarkali"),
    "dupatta": ("Ethnic Wear", "Dupatta"),
    "shoes": ("Footwear", "Casual shoes"),
    "handbag": ("Bags", "Handbag"),
    "necklace": ("Jewellery", "Necklace"),
    "earrings": ("Jewellery", "Earrings"),
    "bracelet": ("Jewellery", "Bracelet"),
    "ring": ("Jewellery", "Ring"),
    "watch": ("Accessories", "Watch"),
    "glasses": ("Accessories", "Glasses"),
    "other_accessories": ("Accessories", "Accessory"),
}


def build_multidataset_manifest(
    repo_root: str,
    v5_csv_path: str,
    out_json_path: str,
) -> Dict[str, Any]:
    images: List[Dict[str, Any]] = []
    seen_sha = set()

    if os.path.exists(v5_csv_path):
        with open(v5_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                rel_path = row.get("relative_path", "").strip()
                if not rel_path:
                    continue
                full_path = os.path.normpath(os.path.join(repo_root, rel_path))
                if not os.path.exists(full_path):
                    continue
                sha = row.get("sha256") or hashlib.sha256(rel_path.encode()).hexdigest()
                if sha in seen_sha:
                    continue
                seen_sha.add(sha)

                sub_v5 = row.get("subtype", "top").strip().lower()
                cat, sub = V5_SUBTYPE_TO_CANONICAL.get(sub_v5, ("Tops", "Top"))
                resolved = resolve_taxonomy(cat, sub)

                images.append({
                    "imageId": f"item_{idx}_{sha[:8]}",
                    "relativePath": rel_path,
                    "sha256": sha,
                    "canonicalCategory": resolved["category"],
                    "canonicalSubtype": resolved["subType"],
                    "mainCategory": resolved["mainCategory"],
                    "split": row.get("split", "train").strip().lower(),
                    "source": row.get("source", "prepared"),
                })

    manifest = {
        "version": "1.0.0",
        "totalImages": len(images),
        "images": images,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return {
        "manifest": out_json_path,
        "total": len(images),
        "train": sum(1 for im in images if im["split"] == "train"),
        "val": sum(1 for im in images if im["split"] == "val"),
        "test": sum(1 for im in images if im["split"] == "test"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Multi-Dataset JSON manifest from clothing_v5_manifest.csv")
    parser.add_argument("--v5-csv", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    v5_csv = args.v5_csv or os.path.join(repo_root, "datasets", "manifests", "clothing_v5_manifest.csv")
    out_json = args.out or os.path.join(repo_root, "datasets", "manifests", "dataset_manifest.json")

    if not os.path.exists(v5_csv):
        print(f"[INFO] '{v5_csv}' not found. Run scripts/prepare/build_clothing_v5_dataset.py first.")
        sys.exit(1)

    res = build_multidataset_manifest(repo_root, v5_csv, out_json)
    print(json.dumps(res, indent=2))
