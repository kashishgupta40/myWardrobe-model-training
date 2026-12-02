# Candidate Model Submission Guide

This guide describes how contributors must package, verify, and upload trained model checkpoints and evaluation reports via Git LFS Pull Requests.

---

## 📦 Required Submission Artifacts (Per Trained Model)

Place both files inside `submissions/` using a clear versioned name (for example `submissions/clothing_v5_v1.pt` and `submissions/clothing_v5_v1.json`):

1. **PyTorch Checkpoint File (`submissions/<name>.pt`, tracked via Git LFS)**:
   - Produced automatically by `scripts/train/train_model.py` (`*_best.pt`) and copied by `package_submission.py --copy-to-submissions`.
   - Must NOT be marked `is_mock_checkpoint=True`.

2. **Submission Manifest (`submissions/<name>.json`)**:
   - Generated automatically by `package_submission.py`, containing `modelKey`, `productionTarget`, `checkpointSha256`, `metrics`, `trainingConfig`, and `reproductionCommand`.

---

## 🚀 Automated Packaging Command

```bash
python scripts/package/package_submission.py \
  --checkpoint checkpoints/clothing_v5_checkpoint_latest_best.pt \
  --out submissions/clothing_v5_v1.json \
  --contributor YOUR_GITHUB_HANDLE \
  --dataset-used "Fashionpedia-CC-BY-4.0" \
  --copy-to-submissions
```

Repeat for each model you trained, e.g.:
- `submissions/clothing_v5_v1.json` + `submissions/clothing_v5_v1.pt`
- `submissions/fashionpedia_v1.json` + `submissions/fashionpedia_v1.pt`
- `submissions/deep_fashion_vision_v1.json` + `submissions/deep_fashion_vision_v1.pt`
- `submissions/polyvore_compatibility_v1.json` + `submissions/polyvore_compatibility_v1.pt`
- `submissions/multi_dataset_v1.json` + `submissions/multi_dataset_v1.pt`

> **Git LFS Check:** Make sure `git lfs install` was run before `git add`. Check `.gitattributes` tracks `*.pt`, `*.pth`, `*.onnx`. Confirm with `git lfs ls-files` before pushing.

---

## 🛑 Automated CI Rejection Criteria

Pull Requests will fail GitHub Actions CI if:
- `isMockCheckpoint` is `true`
- Required manifest keys (`submissionId`, `modelKey`, `checkpointSha256`, `isMockCheckpoint`) are missing
- SHA-256 of `submissions/<name>.pt` does not match `checkpointSha256`
- Unit tests (`python tests/run_tests.py`) fail
