# Candidate Model Submission Guide

This guide describes how external contributors must format, document, and submit candidate model checkpoints and evaluation reports for owner review.

---

## 📦 Required Submission Package

A valid model submission consists of:

1. **PyTorch Checkpoint File (`.pt`)**:
   - Must contain model state dict, optimizer state dict, epoch, step, training history, class-to-index mapping, and RNG states.
   - Example filename: `candidate_indofashion_resnet50_v1.pt`

2. **SHA-256 Hash Manifest**:
   - Cryptographic SHA-256 hash computed over the checkpoint file.

3. **Submission JSON Report (`submissions/submission_name.json`)**:
   - Machine-readable metadata describing training configuration, evaluation metrics, confusion matrix, and reproduction steps.

---

## 📄 Submission JSON Schema

```json
{
  "submissionId": "candidate_20261025_001",
  "contributor": "github_username",
  "timestamp": "2026-10-25T12:00:00Z",
  "modelName": "Improved IndoFashion ResNet-50",
  "architecture": "IndoFashionResNet-ResNet50",
  "datasetUsed": "IndoFashion-v1.0",
  "checkpointSha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "trainingConfig": {
    "epochs": 10,
    "batchSize": 32,
    "learningRate": 0.0001,
    "optimizer": "Adam",
    "seed": 42
  },
  "metrics": {
    "top1Accuracy": 90.2,
    "macroF1": 0.8810,
    "majorityClassRate": 12.5,
    "perClassPrecision": {},
    "perClassRecall": {},
    "confusionMatrix": {}
  },
  "reproductionCommand": "python scripts/train/train_model.py --model indofashion --epochs 10 --batch-size 32 --seed 42"
}
```

---

## 🚀 Submission Packaging Tool

Contributors can generate the submission package automatically using:
```bash
python scripts/package/package_submission.py --checkpoint checkpoints/candidate.pt --out submissions/my_candidate_submission.json
```

---

## 🛑 Automated Rejection Criteria

Submissions will be automatically rejected if:
- Checkpoint file SHA-256 checksum mismatch.
- Class-to-index mapping incompatible with production taxonomy.
- Missing RNG state or incomplete training history.
- Performance regressions on held-out test datasets.
- Inference latency exceeds 300ms on standard CPU reference test.
