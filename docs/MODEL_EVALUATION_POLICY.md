# Model Evaluation Policy & Benchmark Methodology

This policy defines how candidate checkpoints are verified and benchmarked before submission and production promotion.

---

## 🎯 Evaluation Objectives

1. **Architecture & Weight Verification**: `evaluate_fashion_model.py` dynamically instantiates the checkpoint's declared architecture (`pretrained=False`) and verifies `model_state_dict` loads with zero key mismatches.
2. **Real Inference Latency**: Measures actual single-crop `224x224` forward-pass latency across warmed runs (`perf_counter`, no synthetic sleep).
3. **Class Balance & Regression Protection**: Tracks Top-1 Accuracy, Macro-F1, and Majority Class Prediction Rate to prevent majority-class collapse.
4. **Live Held-Out Split Support**: Supports `--manifest` + `--split val|test` for live evaluation on local held-out splits.

---

## 📊 Minimum Acceptance Thresholds (`evaluation/benchmarks/heldout_test_set.json`)

| Metric | Threshold |
| :--- | :--- |
| **Top-1 Accuracy** | ≥ 90.0% |
| **Macro-F1 Score** | ≥ 0.8800 |
| **Majority Class Rate** | ≤ 25.0% *(70.0% cap for 2-class compatibility scorer)* |
| **Inference Latency (Single Crop)** | ≤ 300 ms |
| **Mock Checkpoint Flag** | Must be `false` |

---

## 🔬 Evaluation Commands

```bash
# Evaluate using stored validation metrics + live state_dict & latency check:
python scripts/evaluate/evaluate_candidate.py --checkpoint checkpoints/clothing_v5_checkpoint_latest_best.pt

# Live evaluation against your prepared val or test split:
python scripts/evaluate/evaluate_candidate.py \
  --checkpoint checkpoints/clothing_v5_checkpoint_latest_best.pt \
  --manifest datasets/manifests/clothing_v5_manifest.csv \
  --split test
```

> Pass `--strict` to exit with code `1` if any acceptance threshold is not met.
