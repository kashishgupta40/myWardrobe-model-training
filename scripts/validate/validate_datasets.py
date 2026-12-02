"""
Comprehensive Dataset Readiness & Licensing Validator.
Audits Fashionpedia, IndoFashion, ClothingV5 manifest, Multi-Dataset manifest,
and Outfit Compatibility pair manifest for file existence, integrity, and licensing permissions.
"""

import os
import csv
import json
import time
from typing import Dict, Any, Optional


def _resolve_existing(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def time_stamp_str() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def audit_dataset_readiness(repo_root: Optional[str] = None) -> Dict[str, Any]:
    if repo_root is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    report: Dict[str, Any] = {
        "timestamp": time_stamp_str(),
        "datasets": {},
        "preparedManifests": {},
    }

    # 1. Fashionpedia (supports both 2020.json and non-2020 filenames)
    f_root = os.path.join(repo_root, "datasets", "raw", "fashionpedia")
    f_train_ann = _resolve_existing([
        os.path.join(f_root, "annotations", "instances_attributes_train2020.json"),
        os.path.join(f_root, "annotations", "instances_attributes_train.json"),
    ])
    f_val_ann = _resolve_existing([
        os.path.join(f_root, "annotations", "instances_attributes_val2020.json"),
        os.path.join(f_root, "annotations", "instances_attributes_val.json"),
    ])
    f_images = os.path.join(f_root, "images")

    f_status = "DATASET_UNAVAILABLE"
    if f_train_ann and os.path.exists(f_images):
        f_status = "DATASET_AVAILABLE_AND_VALIDATED" if f_val_ann else "DATASET_PARTIALLY_AVAILABLE"
    elif f_train_ann or f_val_ann or (os.path.exists(f_images) and len(os.listdir(f_images)) > 0):
        f_status = "DATASET_PARTIALLY_AVAILABLE"

    report["datasets"]["Fashionpedia"] = {
        "status": f_status,
        "details": {
            "source": "Fashionpedia COCO Fine-Grained Fashion Ontology",
            "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "commercialTrainingAllowed": True,
            "trainAnnotationFound": bool(f_train_ann),
            "valAnnotationFound": bool(f_val_ann),
            "imageDirFound": os.path.exists(f_images),
        },
    }

    # 2. IndoFashion
    i_root = os.path.join(repo_root, "datasets", "raw", "indofashion")
    i_train_json = os.path.join(i_root, "train_data.json")
    i_val_json = os.path.join(i_root, "val_data.json")

    i_status = "DATASET_UNAVAILABLE"
    if os.path.exists(i_train_json):
        i_status = "DATASET_AVAILABLE_RESEARCH_ONLY" if os.path.exists(i_val_json) else "DATASET_PARTIALLY_AVAILABLE"

    report["datasets"]["IndoFashion"] = {
        "status": i_status,
        "details": {
            "source": "IndoFashion (15 Indian Ethnic Garment Categories)",
            "license": "Academic / Non-Commercial Research License",
            "commercialTrainingAllowed": False,
            "licenseNote": "Research/evaluation only. Do NOT bundle into commercial production weights without separate clearance.",
            "trainDataFound": os.path.exists(i_train_json),
            "valDataFound": os.path.exists(i_val_json),
        },
    }

    # 3. Prepared Manifests in datasets/manifests/
    manifests_dir = os.path.join(repo_root, "datasets", "manifests")

    v5_csv = os.path.join(manifests_dir, "clothing_v5_manifest.csv")
    v5_info: Dict[str, Any] = {"ready": False, "path": "datasets/manifests/clothing_v5_manifest.csv", "rows": 0}
    if os.path.exists(v5_csv):
        with open(v5_csv, "r", encoding="utf-8") as f:
            row_count = sum(1 for _ in csv.DictReader(f))
        v5_info["rows"] = row_count
        v5_info["ready"] = row_count > 0
    report["preparedManifests"]["clothing_v5"] = v5_info

    md_json = os.path.join(manifests_dir, "dataset_manifest.json")
    md_info: Dict[str, Any] = {"ready": False, "path": "datasets/manifests/dataset_manifest.json", "images": 0}
    if os.path.exists(md_json):
        try:
            with open(md_json, "r", encoding="utf-8") as f:
                md_count = len(json.load(f).get("images", []))
            md_info["images"] = md_count
            md_info["ready"] = md_count > 0
        except Exception:
            pass
    report["preparedManifests"]["multi_dataset"] = md_info

    pairs_json = os.path.join(manifests_dir, "outfit_compatibility_pairs.json")
    pairs_info: Dict[str, Any] = {"ready": False, "path": "datasets/manifests/outfit_compatibility_pairs.json", "pairs": 0}
    if os.path.exists(pairs_json):
        try:
            with open(pairs_json, "r", encoding="utf-8") as f:
                p_count = len(json.load(f).get("pairs", []))
            pairs_info["pairs"] = p_count
            pairs_info["ready"] = p_count > 0
        except Exception:
            pass
    report["preparedManifests"]["outfit_compatibility"] = pairs_info

    return report


if __name__ == "__main__":
    rep = audit_dataset_readiness()
    print("=== Dataset Readiness Audit ===")
    print(json.dumps(rep, indent=2))
