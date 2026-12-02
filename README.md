# Kya Pehnu? — AI Model Training & Fine-Tuning Repository

Welcome to `myWardrobe-model-training`, the standalone model training, evaluation, and fine-tuning environment for **Kya Pehnu? (myWardrobe)** vision models.

This repository provides an isolated, reproducible workspace for dataset preparation, neural network training (Fashionpedia, IndoFashion, Multi-Dataset classifiers), model benchmarking, and candidate checkpoint packaging.

---

## 🔒 Security & Scope Boundaries

This repository is **strictly isolated** from the main Kya Pehnu? production repository:
- **NO Production Secrets**: Zero API keys, JWT secrets, database credentials, or Neon PostgreSQL URLs.
- **NO Main Application Code**: Flutter frontend and Spring Boot backend source codes are excluded.
- **NO Direct Production Access**: Contributor checkpoints cannot alter or deploy directly to production without explicit owner review and validation.

---

## 🚀 Quick Start Guide

### 1. Environment Setup
```bash
# 1. Clone this repository
git clone https://github.com/kashishgupta40/myWardrobe-model-training.git
cd myWardrobe-model-training

# 2. Create virtual environment
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# Linux/macOS:
source .venv/bin/activate

# 3. Install dependencies
# For CPU / Development:
pip install -r requirements/requirements-cpu.txt

# For PyTorch CUDA GPU acceleration:
pip install -r requirements/requirements-gpu.txt
```

### 2. Verify Setup
```bash
python scripts/setup/check_environment.py
```

### 3. Run Unit & Regression Tests
```bash
python tests/run_tests.py
```

### 4. Train a Model
```bash
# Train Fashionpedia baseline model:
python scripts/train/train_model.py --model fashionpedia --config configs/production_baselines/fashionpedia_baseline.yaml

# Train IndoFashion ethnic classifier:
python scripts/train/train_model.py --model indofashion --config configs/production_baselines/indofashion_baseline.yaml

# Train Multi-Dataset unified model:
python scripts/train/train_model.py --model multi_dataset --config configs/production_baselines/multidataset_baseline.yaml
```

### 5. Evaluate a Checkpoint
```bash
python scripts/evaluate/evaluate_candidate.py --checkpoint checkpoints/candidate.pt
```

### 6. Package Model Submission
```bash
python scripts/package/package_submission.py --checkpoint checkpoints/candidate.pt --out submissions/submission_v1.0.json
```

---

## 📚 Documentation Directory

- [`CONTRIBUTOR_GUIDE.md`](./CONTRIBUTOR_GUIDE.md) — Workflow guide for external AI model contributors.
- [`DATASET_ACCESS_POLICY.md`](./DATASET_ACCESS_POLICY.md) — Approved dataset usage, rights, and setup instructions.
- [`MODEL_CATALOG.md`](./MODEL_CATALOG.md) — Catalog of current production baselines and supported model architectures.
- [`MODEL_SUBMISSION_GUIDE.md`](./MODEL_SUBMISSION_GUIDE.md) — Guidelines for submitting candidate checkpoints and reports.
- [`MODEL_EVALUATION_POLICY.md`](./MODEL_EVALUATION_POLICY.md) — Benchmarking methodology, held-out evaluation sets, and metric thresholds.
- [`TRAINING_SETUP.md`](./TRAINING_SETUP.md) — Hardware, CUDA, and PyTorch setup guide for Windows & Linux.
- [`TRAINING_RESUME_GUIDE.md`](./TRAINING_RESUME_GUIDE.md) — Resumable training, RNG state restoration, and atomic checkpoints.
- [`MODEL_APPROVAL_GUIDE.md`](./MODEL_APPROVAL_GUIDE.md) — Verification pipeline before promotion to production.
- [`SECURITY_POLICY.md`](./SECURITY_POLICY.md) — Data isolation, privacy, and zero-production-access policies.

---

## 📄 License & Attribution

- **Fashionpedia Dataset**: Creative Commons Attribution 4.0 International (CC BY 4.0).
- **IndoFashion Dataset**: Non-commercial research and evaluation license.
- **Kya Pehnu? Source Code**: Proprietary & Confidential. All rights reserved by the repository owner.
