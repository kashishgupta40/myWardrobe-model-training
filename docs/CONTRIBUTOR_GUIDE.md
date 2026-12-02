# Contributor Guide — Kya Pehnu? AI Model Training

Welcome to the Kya Pehnu? AI model contributor program. Your goal is to train, validate, and submit improved PyTorch checkpoints (`.pt`) + submission manifests (`.json`) for all 6 models used across the Kya Pehnu? AI service.

---

## 🛠️ Contributor Workflow

```mermaid
graph TD
    A[Clone Repo & Install Git LFS] --> B[Verify Env & Run Unit Tests]
    B --> C[Place Raw Datasets in datasets/raw/]
    C --> D[Run scripts/prepare/* Builders]
    D --> E[Train All 6 Models with train_model.py]
    E --> F[Evaluate Best Checkpoints]
    F --> G[Package & Copy Weights to submissions/]
    G --> H[Push Branch with Git LFS & Open PR]
    H --> I[CI Check + Owner Review & Promotion]
```

---

## 📋 Mandatory Rules for Contributors

1. **Isolation**: Work only within `myWardrobe-model-training`. Never commit `.env` files, API keys, database URLs, or private user photos.
2. **Real Data Only for Submissions**: Training scripts support `--allow-mock` strictly for CI/smoke testing. Checkpoints trained on mock data are rejected by `package_submission.py` and CI.
3. **Commercial License Hygiene**:
   - Models intended for commercial production (`clothing_v5`, `fashionpedia`, `deep_fashion_vision`, `polyvore_compatibility`, `multi_dataset`) MUST ONLY be trained on commercially permitted data (**Fashionpedia CC BY 4.0**, consented custom datasets, or owner-provided manifests).
   - Keep **IndoFashion** (`indofashion`) isolated to research/eval benchmarking unless explicitly cleared.
4. **Reproducibility**: Always use `--seed 42` (or document any custom seed) and train until convergence using `--config configs/production_baselines/<model>_baseline.yaml`.
5. **Submit via `submissions/` + Git LFS**: Always use `package_submission.py --copy-to-submissions` so weights are tracked by Git LFS under `submissions/` and match the SHA-256 checksum in your JSON manifest.

---

## 🚀 Exact Contributor Commands

### Step 1: Prepare Datasets
1. Download Fashionpedia into `datasets/raw/fashionpedia/` (see `docs/DATASET_ACCESS_POLICY.md`).
2. Optionally add custom labeled folders under `datasets/raw/custom_clothing/<v5_subtype>/*.jpg` (see `taxonomy/clothing_v5_mapping.json` for exact 30 subtype names).
3. Run the preparation pipeline:
```bash
python scripts/validate/validate_datasets.py
python scripts/prepare/build_clothing_v5_dataset.py
python scripts/prepare/build_multidataset_manifest.py
python scripts/prepare/build_compatibility_pairs.py
```

### Step 2: Create a Feature Branch
```bash
git checkout -b feat/trained-models-v1
```

### Step 3: Train & Resume (If Interrupted)
```bash
# Train primary V5 production model
python scripts/train/train_model.py --model clothing_v5 --config configs/production_baselines/clothing_v5_baseline.yaml

# If interrupted, resume seamlessly:
python scripts/train/train_model.py --model clothing_v5 --config configs/production_baselines/clothing_v5_baseline.yaml --resume checkpoints/clothing_v5_checkpoint_latest.pt
```
Repeat for `fashionpedia`, `deep_fashion_vision`, `polyvore_compatibility`, `multi_dataset`, and (for research eval) `indofashion`.

> **Tip for `polyvore_compatibility`:** Pass `--embedding-checkpoint checkpoints/deep_fashion_vision_checkpoint_latest_best.pt` so pair compatibility trains on top of your trained `DeepFashionVisionNet` embeddings.

### Step 4: Evaluate Each Best Checkpoint
```bash
python scripts/evaluate/evaluate_candidate.py --checkpoint checkpoints/clothing_v5_checkpoint_latest_best.pt --manifest datasets/manifests/clothing_v5_manifest.csv --split val
```

### Step 5: Package & Push via Git LFS
```bash
python scripts/package/package_submission.py \
  --checkpoint checkpoints/clothing_v5_checkpoint_latest_best.pt \
  --out submissions/clothing_v5_v1.json \
  --contributor YOUR_GITHUB_USERNAME \
  --dataset-used "Fashionpedia-CC-BY-4.0" \
  --copy-to-submissions

git add submissions/clothing_v5_v1.json submissions/clothing_v5_v1.pt
git commit -m "feat: add trained clothing_v5 candidate submission"
git push -u origin feat/trained-models-v1
```
Then open a Pull Request against `main`.
