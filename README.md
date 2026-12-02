# Kya Pehnu? — AI Model Training & Fine-Tuning Repository

Welcome to `myWardrobe-model-training`, the standalone training, dataset preparation, benchmarking, and packaging repository for **Kya Pehnu? (myWardrobe)** computer vision and outfit compatibility models.

---

## 🎯 What You Will Train Here

This repo covers all **6 trainable neural networks** used in **Kya Pehnu?**:

| Model Key (`--model`) | Architecture | Purpose | Production Target in `myWardrobe` |
| :--- | :--- | :--- | :--- |
| **`clothing_v5`** *(Primary)* | `MobileNetV3ClothingNet` (or `resnet18`, `efficientnet_b0`) | 5 main categories, 30 garment subtypes, 10 colors, 512-d embedding | `ai-service/models/clothing_v5_model.pt` |
| **`fashionpedia`** | `FashionpediaMultiTaskNet` (ResNet-50) | 10 categories + sleeve type (5) + neckline (6) | `ai-service/fashion_ai/models/fashionpedia_checkpoint.pt` |
| **`deep_fashion_vision`** | `DeepFashionVisionNet` (ResNet-18) | 512-d L2-normalized wardrobe embeddings + classifier | `ai-service/checkpoints/deep_fashion_vision_net.pt` |
| **`polyvore_compatibility`** | `PolyvoreOutfitCompatibilityNet` (MLP) | Pairwise outfit compatibility scorer (`[0, 1]`) | `ai-service/checkpoints/polyvore_outfit_compatibility_net.pt` |
| **`multi_dataset`** | `MultiDatasetFashionNet` (ResNet-50) | 10 canonical categories + 5 ethnic subtypes | `ai-service/fashion_ai/models/multi_dataset_checkpoint.pt` |
| **`indofashion`** | `IndoFashionResNet` (ResNet-50) | 15 Indian ethnic classes *(Non-Commercial Research Only)* | Research / Evaluation Benchmark Only |

> **Note:** Garment instance segmentation (`mattmdjaga/segformer_b2_clothes`) is loaded from Hugging Face at inference time and does not require training here. Tabular occasion/ranking heuristics live in the main repo.

---

## 🚀 Quick Start (Contributor End-to-End Flow)

### 1. Clone (with Git LFS) & Set Up Environment
```bash
git lfs install
git clone https://github.com/kashishgupta40/myWardrobe-model-training.git
cd myWardrobe-model-training

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install CPU (dev/testing) or GPU CUDA 12.1 dependencies:
pip install -r requirements/requirements-cpu.txt
# OR for NVIDIA GPU:
pip install -r requirements/requirements-gpu.txt
```

### 2. Verify Environment & Tests
```bash
python scripts/setup/check_environment.py
python tests/run_tests.py
```

### 3. Download Datasets & Build Prepared Manifests
See [`docs/DATASET_ACCESS_POLICY.md`](docs/DATASET_ACCESS_POLICY.md) for where to place Fashionpedia / custom / IndoFashion data in `datasets/raw/`, then run:
```bash
# Audit raw datasets
python scripts/validate/validate_datasets.py

# Prepare ClothingV5 crops + CSV manifest (Fashionpedia + custom_clothing/)
python scripts/prepare/build_clothing_v5_dataset.py

# Build Multi-Dataset JSON manifest & Pairwise Compatibility pairs
python scripts/prepare/build_multidataset_manifest.py
python scripts/prepare/build_compatibility_pairs.py
```

### 4. Train All Models
```bash
# 1. Primary V5 classifier (highest priority for production)
python scripts/train/train_model.py --model clothing_v5 --config configs/production_baselines/clothing_v5_baseline.yaml

# 2. Fashionpedia multi-task attribute model
python scripts/train/train_model.py --model fashionpedia --config configs/production_baselines/fashionpedia_baseline.yaml

# 3. DeepFashionVisionNet 512-d embedding extractor
python scripts/train/train_model.py --model deep_fashion_vision --config configs/production_baselines/deep_fashion_vision_baseline.yaml

# 4. Polyvore outfit compatibility ranker (using your trained DeepFashionVisionNet checkpoint)
python scripts/train/train_model.py --model polyvore_compatibility --config configs/production_baselines/polyvore_compatibility_baseline.yaml --embedding-checkpoint checkpoints/deep_fashion_vision_checkpoint_latest_best.pt

# 5. Multi-Dataset unified classifier
python scripts/train/train_model.py --model multi_dataset --config configs/production_baselines/multidataset_baseline.yaml

# 6. IndoFashion 15-class ethnic model (non-commercial research/eval benchmark ONLY)
python scripts/train/train_model.py --model indofashion --config configs/production_baselines/indofashion_baseline.yaml
```

### 5. Evaluate & Package Submission (via Git LFS)
```bash
# Evaluate candidate checkpoint
python scripts/evaluate/evaluate_candidate.py --checkpoint checkpoints/clothing_v5_checkpoint_latest_best.pt --manifest datasets/manifests/clothing_v5_manifest.csv --split val

# Package JSON manifest + copy .pt weights into submissions/ (tracked by Git LFS)
python scripts/package/package_submission.py \
  --checkpoint checkpoints/clothing_v5_checkpoint_latest_best.pt \
  --out submissions/clothing_v5_v1.json \
  --contributor your_github_handle \
  --dataset-used "Fashionpedia-CC-BY-4.0" \
  --copy-to-submissions
```

Commit `submissions/<name>.pt` + `submissions/<name>.json` and open a Pull Request to `main`.

---

## 📚 Documentation Directory

- [`docs/CONTRIBUTOR_GUIDE.md`](docs/CONTRIBUTOR_GUIDE.md) — Step-by-step contributor workflow and rules.
- [`docs/DATASET_ACCESS_POLICY.md`](docs/DATASET_ACCESS_POLICY.md) — Dataset download paths, manifest builders, and commercial license rules.
- [`docs/MODEL_CATALOG.md`](docs/MODEL_CATALOG.md) — Detailed architecture specs, heads, loss weights, and production mappings.
- [`docs/MODEL_SUBMISSION_GUIDE.md`](docs/MODEL_SUBMISSION_GUIDE.md) — How to submit trained `.pt` weights via Git LFS and JSON manifests.
- [`docs/MODEL_EVALUATION_POLICY.md`](docs/MODEL_EVALUATION_POLICY.md) — Acceptance thresholds and evaluation methodology.
- [`docs/TRAINING_SETUP.md`](docs/TRAINING_SETUP.md) — Windows/Linux CPU & CUDA setup guide.
- [`docs/TRAINING_RESUME_GUIDE.md`](docs/TRAINING_RESUME_GUIDE.md) — Resumable training & RNG persistence.
- [`docs/MODEL_APPROVAL_GUIDE.md`](docs/MODEL_APPROVAL_GUIDE.md) — Owner verification and promotion steps into `myWardrobe`.
- [`docs/SECURITY_POLICY.md`](docs/SECURITY_POLICY.md) — Privacy and zero-credential rules.
