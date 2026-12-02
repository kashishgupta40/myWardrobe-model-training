# Dataset Access & Licensing Policy

This document governs dataset acquisition, redistribution compliance, and privacy rules for `myWardrobe-model-training`.

---

## 📦 Supported Datasets & License Status

| Dataset Name | License / Rights | Commercial Use | Acquisition Method |
| :--- | :--- | :--- | :--- |
| **Fashionpedia** | Creative Commons Attribution 4.0 International (CC BY 4.0) | Permitted with Attribution | Download via COCO API / official repository |
| **IndoFashion** | Academic & Non-Commercial Research License | Academic / Internal Benchmark Only | Download via official paper source |
| **Kya Pehnu Real Photographic Dataset** | Proprietary & User-Consented (Anonymized) | Permitted for Kya Pehnu Application | Provided directly via signed dataset manifest |

---

## 🚫 Data Safety & Non-Redistribution Rules

1. **NO Raw Images in Git**: Dataset images MUST NOT be committed directly to Git history. Store dataset files locally under `datasets/raw/`.
2. **License Compliance**: IndoFashion images are reserved for internal non-commercial model research and benchmarking. Production deployment uses models trained on commercially cleared or proprietary datasets.
3. **Zero Private User Data Leakage**: Raw user-uploaded wardrobe photos are never exposed to external contributors. Only anonymized, open-source, or synthetic datasets are shared for external model training.

---

## 📥 Dataset Setup Instructions

### 1. Fashionpedia Dataset
- Download annotation JSON files (`instances_attributes_train2020.json`, `instances_attributes_val2020.json`) from the official Fashionpedia repository.
- Place image directories in:
  `datasets/raw/fashionpedia/images/train/`
  `datasets/raw/fashionpedia/images/val/`
- Verify annotation files in:
  `datasets/raw/fashionpedia/annotations/`

### 2. IndoFashion Dataset
- Download `train_data.json`, `val_data.json`, and image files from IndoFashion release.
- Place in:
  `datasets/raw/indofashion/`

### 3. Dataset Integrity Verification
Run the dataset validation script:
```bash
python scripts/validate/validate_datasets.py
```
This script checks SHA-256 hashes, file paths, image corruptions, and class balance.
