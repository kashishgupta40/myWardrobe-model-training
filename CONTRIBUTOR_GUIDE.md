# Contributor Guide — Kya Pehnu? AI Model Training

Welcome to the Kya Pehnu? AI model contributor program. As an AI model contributor, your goal is to train, fine-tune, and optimize computer vision models to improve garment classification, ethnic subtype detection, attribute prediction, and outfit reasoning.

---

## 🛠️ Contributor Workflow

```mermaid
graph TD
    A[Clone Training Repo] --> B[Set up Virtual Environment]
    B --> C[Obtain Approved Datasets]
    C --> D[Train / Fine-tune Model]
    D --> E[Evaluate against Baseline]
    E --> F[Package Submission Artifact]
    F --> G[Submit Pull Request with Checkpoint Manifest]
    G --> H[Owner Validation & Baseline Audit]
    H --> I[Approved for Production]
```

---

## 📋 Rules for External Contributors

1. **Isolation**: You have write access ONLY to `myWardrobe-model-training`. You do NOT have access to the main application repository, production database, or deployment credentials.
2. **Reproducibility**: All training runs MUST set seed `42` (or a documented seed) and generate a resumable checkpoint (`.pt`).
3. **Evaluation Threshold**: Any submitted model MUST meet or exceed baseline accuracy and F1 metrics on the held-out evaluation set without increasing latency beyond 300ms.
4. **No Direct Overwrite**: Never overwrite production checkpoint names or manifest files. Always create a candidate submission under `submissions/`.
5. **No Data Exposure**: Do not commit raw private photos, unapproved external datasets, or sensitive credentials.

---

## 🚀 Step-by-Step Instructions

1. **Fork/Branch**: Create a feature branch for your experiment:
   ```bash
   git checkout -b feature/improved-indofashion-resnet
   ```
2. **Configure Dataset**: Ensure dataset files are placed in `datasets/raw/` or configured via dataset config YAML.
3. **Train**: Run training using the provided training scripts:
   ```bash
   python scripts/train/train_model.py --model indofashion --epochs 10 --batch-size 32
   ```
4. **Evaluate**: Benchmark your trained candidate checkpoint:
   ```bash
   python scripts/evaluate/evaluate_candidate.py --checkpoint checkpoints/indofashion_candidate.pt
   ```
5. **Package**: Generate the standardized submission manifest:
   ```bash
   python scripts/package/package_submission.py --checkpoint checkpoints/indofashion_candidate.pt --out submissions/candidate_indofashion_v1.json
   ```
6. **Submit PR**: Open a Pull Request on GitHub containing your code changes, training logs, evaluation metrics, and SHA-256 checkpoint manifest.

---

## ❓ Getting Support
If you need dataset access or clarification on evaluation benchmarks, open an issue in this repository or contact the repository owner.
