# Dataset Access & Licensing Policy

This document governs dataset acquisition, manifest preparation, licensing compliance, and privacy rules for `myWardrobe-model-training`.

---

## 📦 Supported Datasets & License Status

| Dataset Name | License / Rights | Commercial Production Allowed? | Acquisition Method |
| :--- | :--- | :--- | :--- |
| **Fashionpedia** | Creative Commons Attribution 4.0 (CC BY 4.0) | **Yes** (with Attribution) | Official Fashionpedia / COCO annotations & images |
| **Custom Labeled Clothing** | Contributor-owned / Consented Public Domain | **Yes** (if cleared) | Place folders at `datasets/raw/custom_clothing/<subtype>/*.jpg` |
| **IndoFashion** | Academic & Non-Commercial Research License | **No** (Research / Eval Only) | Download via official IndoFashion paper release |
| **Kya Pehnu Private Photos** | Proprietary User-Consented | N/A (Never shared externally) | Excluded from this repo — never committed or shared |

---

## 🚫 Data Safety & Non-Redistribution Rules

1. **NO Raw Images or Private Manifests in Git**: `datasets/raw/*` and `datasets/manifests/*` are git-ignored. Never force-add raw images or private links.
2. **IndoFashion Commercial Isolation**: Do NOT pass `--include-indofashion-research` when building manifests for commercial production checkpoints (`clothing_v5`, `deep_fashion_vision`, `polyvore_compatibility`, `multi_dataset`) unless separately cleared by the owner.
3. **Zero Private User Data**: Never upload private wardrobe photos or Google Drive links into this repo.

---

## 📥 Step-by-Step Dataset Setup & Preparation

### 1. Fashionpedia Dataset (Required for Commercial Production Models)
Download from the official Fashionpedia release:
- Annotations (`instances_attributes_train2020.json` and `instances_attributes_val2020.json`, or non-2020 filenames) into:
  `datasets/raw/fashionpedia/annotations/`
- Images into:
  `datasets/raw/fashionpedia/images/train/` and `datasets/raw/fashionpedia/images/val/`

### 2. Custom Labeled Garment Folders (Recommended for Indian Wear & Accessories)
To strengthen coverage across all 30 subtypes in `taxonomy/clothing_v5_mapping.json` (e.g., `kurti`, `saree`, `lehenga`, `anarkali_suit`, `salwar_suit`, `sherwani`, `dupatta`, `earrings`, `necklace`), place commercially cleared images under:
`datasets/raw/custom_clothing/<subtype_name>/<image>.jpg`

### 3. IndoFashion Dataset (Optional — Non-Commercial Research Benchmark Only)
- Place `train_data.json`, `val_data.json`, and its image folders under `datasets/raw/indofashion/`.

### 4. Validate Raw Datasets & Generate Training Manifests
```bash
# 1. Audit available raw datasets
python scripts/validate/validate_datasets.py

# 2. Build ClothingV5 crops & CSV manifest (used by clothing_v5 & deep_fashion_vision)
python scripts/prepare/build_clothing_v5_dataset.py

# 3. Build Multi-Dataset JSON manifest (used by multi_dataset)
python scripts/prepare/build_multidataset_manifest.py

# 4. Build leak-free Pairwise Compatibility JSON manifest (used by polyvore_compatibility)
python scripts/prepare/build_compatibility_pairs.py

# 5. Confirm all prepared manifests show ready=true
python scripts/validate/validate_datasets.py
```
