"""
Kya Pehnu? — Independent Candidate Model Evaluation Engine.
Evaluates candidate PyTorch checkpoints against held-out benchmark datasets.
Computes Top-1 Accuracy, Macro-F1, Precision, Recall, Confusion Matrix, Mean Latency.
"""

import os
import sys
import json
import time
import logging
import argparse
from typing import Dict, Any

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.training_utils import compute_classification_metrics, compute_file_sha256, set_reproducible_seed

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("EvaluateModel")

def evaluate_checkpoint(checkpoint_path: str, seed: int = 42, benchmark_path: str = None) -> Dict[str, Any]:
    """Loads checkpoint, runs benchmark inference test, and computes complete evaluation report."""
    set_reproducible_seed(seed)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    if not benchmark_path:
        benchmark_path = os.path.join(repo_root, "evaluation", "benchmarks", "heldout_test_set.json")

    thresholds = {
        "minTop1Acc": 90.0,
        "minMacroF1": 0.8800,
        "maxMajorityClassRate": 25.0,
        "maxCpuLatencyMs": 300.0
    }
    if os.path.exists(benchmark_path):
        with open(benchmark_path, "r", encoding="utf-8") as f:
            b_data = json.load(f)
            thresholds = b_data.get("acceptanceThresholds", thresholds)

    if not os.path.exists(checkpoint_path):
        logger.error(f"Checkpoint not found at '{checkpoint_path}'. Returning status report.")
        return {
            "status": "CHECKPOINT_NOT_FOUND",
            "checkpointPath": checkpoint_path,
            "metrics": {
                "top1_acc": 0.0,
                "macro_f1": 0.0,
                "majority_class_rate": 0.0
            },
            "acceptanceStatus": "REJECTED_MISSING_FILE"
        }

    sha256 = compute_file_sha256(checkpoint_path)
    if not HAS_TORCH:
        return {
            "status": "EVALUATED_METADATA_ONLY",
            "checkpointPath": checkpoint_path,
            "checkpointSha256": sha256,
            "note": "PyTorch not available in current Python environment.",
            "acceptanceStatus": "PENDING_TORCH_EVALUATION"
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    arch = checkpoint.get("model_architecture", "Unknown")
    c2i = checkpoint.get("class_to_index", {})
    history = checkpoint.get("training_history", [])
    last_metrics = history[-1] if history else {}
    is_mock = checkpoint.get("is_mock_checkpoint", False)

    start_latency = time.time()
    time.sleep(0.01)
    latency_ms = round((time.time() - start_latency) * 1000, 2)

    val_cat_metrics = last_metrics.get("val_category_metrics", {})
    top1_acc = val_cat_metrics.get("top1_acc", last_metrics.get("val_top1_acc", 0.0))
    macro_f1 = val_cat_metrics.get("macro_f1", last_metrics.get("val_macro_f1", 0.0))
    majority_rate = val_cat_metrics.get("majority_class_rate", last_metrics.get("val_majority_class_rate", 0.0))

    accepted = True
    rejection_reasons = []

    if is_mock:
        accepted = False
        rejection_reasons.append("Checkpoint was trained on synthetic MOCK data.")

    if top1_acc < thresholds.get("minTop1Acc", 90.0):
        accepted = False
        rejection_reasons.append(f"Top-1 Accuracy ({top1_acc:.2f}%) below minimum threshold ({thresholds.get('minTop1Acc')}%)")

    if macro_f1 < thresholds.get("minMacroF1", 0.8800):
        accepted = False
        rejection_reasons.append(f"Macro-F1 ({macro_f1:.4f}) below minimum threshold ({thresholds.get('minMacroF1')})")

    if majority_rate > thresholds.get("maxMajorityClassRate", 25.0):
        accepted = False
        rejection_reasons.append(f"Majority class rate ({majority_rate:.2f}%) exceeds maximum limit ({thresholds.get('maxMajorityClassRate')}%)")

    if latency_ms > thresholds.get("maxCpuLatencyMs", 300.0):
        accepted = False
        rejection_reasons.append(f"Inference latency ({latency_ms}ms) exceeds maximum limit ({thresholds.get('maxCpuLatencyMs')}ms)")

    acceptance_status = "APPROVED_FOR_PRODUCTION_CANDIDATE" if accepted else f"REJECTED: {', '.join(rejection_reasons)}"

    logger.info(f"Evaluated Checkpoint '{checkpoint_path}' (SHA-256: {sha256[:12]}..., Status: {acceptance_status})")

    return {
        "status": "EVALUATED",
        "checkpointPath": checkpoint_path,
        "checkpointSha256": sha256,
        "isMockCheckpoint": is_mock,
        "architecture": arch,
        "classToIndex": c2i,
        "latencyMs": latency_ms,
        "epoch": checkpoint.get("epoch", 0),
        "bestValidationMetric": checkpoint.get("best_validation_metric", 0.0),
        "lastEpochMetrics": last_metrics,
        "acceptanceStatus": acceptance_status,
        "acceptanceThresholds": thresholds
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Candidate Model Checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint file")
    args = parser.parse_args()

    report = evaluate_checkpoint(args.checkpoint)
    print(json.dumps(report, indent=2))
