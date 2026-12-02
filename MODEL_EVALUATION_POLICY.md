# Model Evaluation Policy & Benchmark Methodology

This policy defines the standardized evaluation framework used to audit and benchmark candidate computer vision models before owner approval.

---

## 🎯 Benchmark Objectives

1. **Classification Accuracy**: Ensure high precision across all 10 canonical categories and ethnic subtypes.
2. **Class Imbalance Resilience**: Prevent majority class dominance by monitoring Macro-F1 and Majority Class Rate.
3. **Inference Efficiency**: Ensure low memory footprint and sub-300ms latency on CPU.
4. **Regression Protection**: Zero performance drop on traditional Indian ethnic garments (Saree, Kurti, Lehenga).

---

## 📐 Held-Out Evaluation Protocol

- Every candidate model is evaluated on a fixed, held-out test split of real photographic garments (`evaluation/benchmarks/heldout_test_set.json`).
- Synthetic images and SVG vector graphics are strictly excluded.
- Evaluation scripts calculate:
  - Top-1 Accuracy (%)
  - Top-3 Accuracy (%)
  - Macro-F1 Score
  - Per-class Precision & Recall
  - Full NxN Confusion Matrix
  - Majority Class Prediction Rate (%)
  - Peak Memory Usage (MB)
  - Mean Inference Latency (ms)

---

## 📊 Minimum Acceptable Criteria

| Metric | Threshold |
| :--- | :--- |
| **Category Top-1 Acc** | ≥ 90.0% |
| **Macro-F1 Score** | ≥ 0.8800 |
| **Majority Class Rate** | ≤ 25.0% |
| **CPU Latency (Single Crop)** | ≤ 300 ms |
| **GPU Latency (Batch 32)** | ≤ 40 ms |
| **Memory Allocation** | ≤ 1.5 GB |

---

## 🔬 Evaluation Command

To evaluate a candidate checkpoint:
```bash
python scripts/evaluate/evaluate_candidate.py --checkpoint checkpoints/candidate.pt --dataset-config configs/dataset_configs/eval_dataset.yaml
```
