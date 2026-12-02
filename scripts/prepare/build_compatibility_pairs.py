"""
Build Pairwise Outfit Compatibility Manifest (`datasets/manifests/outfit_compatibility_pairs.json`)
for `PolyvoreOutfitCompatibilityNet` (`train_model.py --model polyvore_compatibility`).

Strictly pairs items WITHIN the same split (`train` with `train`, `val` with `val`, `test` with `test`)
to prevent train/validation data leakage.
"""

import os
import sys
import csv
import json
import random
import argparse
from typing import Dict, List, Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

COMPATIBLE_CATEGORY_PAIRS = {
    frozenset(["UPPER_BODY", "LOWER_BODY"]),
    frozenset(["UPPER_BODY", "ACCESSORIES"]),
    frozenset(["LOWER_BODY", "ACCESSORIES"]),
    frozenset(["ONE_PIECE", "ACCESSORIES"]),
    frozenset(["TRADITIONAL_INDIAN", "ACCESSORIES"]),
    frozenset(["TRADITIONAL_INDIAN", "LOWER_BODY"]),
}


def is_compatible_pair(cat1: str, cat2: str) -> float:
    if cat1 == cat2:
        return 0.0
    if frozenset([cat1, cat2]) in COMPATIBLE_CATEGORY_PAIRS:
        return 1.0
    return 0.0


def build_compatibility_pairs(
    repo_root: str,
    v5_csv_path: str,
    out_json_path: str,
    max_pairs_per_split: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    by_split: Dict[str, List[Dict[str, str]]] = {"train": [], "val": [], "test": []}

    with open(v5_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row.get("split", "train").strip().lower()
            rel = row.get("relative_path", "").strip()
            if sp in by_split and rel and os.path.exists(os.path.join(repo_root, rel)):
                by_split[sp].append({
                    "relative_path": rel,
                    "main_category": row.get("main_category", "UPPER_BODY").strip().upper(),
                })

    pairs: List[Dict[str, Any]] = []
    split_stats = {}

    for sp, items in by_split.items():
        if len(items) < 2:
            split_stats[sp] = 0
            continue
        pos_pairs = []
        neg_pairs = []
        attempts = 0
        target_half = max_pairs_per_split // 2
        max_attempts = max_pairs_per_split * 10

        while (len(pos_pairs) < target_half or len(neg_pairs) < target_half) and attempts < max_attempts:
            attempts += 1
            a, b = rng.sample(items, 2)
            label = is_compatible_pair(a["main_category"], b["main_category"])
            rec = {
                "item1_path": a["relative_path"],
                "item2_path": b["relative_path"],
                "label": label,
                "split": sp,
            }
            if label == 1.0 and len(pos_pairs) < target_half:
                pos_pairs.append(rec)
            elif label == 0.0 and len(neg_pairs) < target_half:
                neg_pairs.append(rec)

        combined = pos_pairs + neg_pairs
        rng.shuffle(combined)
        pairs.extend(combined)
        split_stats[sp] = len(combined)

    output = {
        "version": "1.0.0",
        "totalPairs": len(pairs),
        "pairs": pairs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return {"manifest": out_json_path, "totalPairs": len(pairs), "splits": split_stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build outfit compatibility pairs JSON manifest")
    parser.add_argument("--v5-csv", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--max-pairs-per-split", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    v5_csv = args.v5_csv or os.path.join(repo_root, "datasets", "manifests", "clothing_v5_manifest.csv")
    out_json = args.out or os.path.join(repo_root, "datasets", "manifests", "outfit_compatibility_pairs.json")

    if not os.path.exists(v5_csv):
        print(f"[INFO] '{v5_csv}' not found. Run scripts/prepare/build_clothing_v5_dataset.py first.")
        sys.exit(1)

    res = build_compatibility_pairs(repo_root, v5_csv, out_json, args.max_pairs_per_split, args.seed)
    print(json.dumps(res, indent=2))
