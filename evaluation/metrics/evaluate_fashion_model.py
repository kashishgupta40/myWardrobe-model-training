"""
Kya Pehnu? — Independent Candidate Model Evaluation Engine.
Evaluates candidate PyTorch checkpoints across all 6 registered model families:
  - Instantiates exact model architecture (pretrained=False) & verifies state_dict integrity
  - Measures real forward-pass inference latency (ms/sample)
  - Optionally evaluates live against real validation/test manifests when available
  - Enforces minimum acceptance thresholds & non-mock provenance
"""

import os
import sys
import json
import time
import logging
import argparse
from typing import Dict, Any, Optional, Tuple

try:
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms
    HAS_TORCH = True
except ImportError:
    torch = None
    DataLoader = None
    transforms = None
    HAS_TORCH = False

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.training_utils import compute_classification_metrics, compute_file_sha256, set_reproducible_seed
from models.model_registry import REGISTERED_MODELS

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("EvaluateModel")


def _build_model_for_architecture(arch_name: str, c2i: Dict[str, int]) -> Tuple[Optional[Any], str]:
    arch = (arch_name or "").strip()
    if arch == "ClothingV5-MobileNetV3ClothingNet":
        from models.architectures.clothing_v5_model import MobileNetV3ClothingNet
        return MobileNetV3ClothingNet(pretrained=False), "clothing_v5"
    if arch == "ClothingV5-ResNet18ClothingNet":
        from models.architectures.clothing_v5_model import ResNet18ClothingNet
        return ResNet18ClothingNet(pretrained=False), "clothing_v5"
    if arch == "ClothingV5-EfficientNetB0ClothingNet":
        from models.architectures.clothing_v5_model import EfficientNetB0ClothingNet
        return EfficientNetB0ClothingNet(pretrained=False), "clothing_v5"
    if arch == "FashionpediaMultiTaskNet-ResNet50":
        from models.architectures.fashionpedia_model import FashionpediaMultiTaskNet, CATEGORY_CLASSES
        return FashionpediaMultiTaskNet(num_categories=len(c2i) or len(CATEGORY_CLASSES), pretrained=False), "fashionpedia"
    if arch == "IndoFashionResNet-ResNet50":
        from models.architectures.indofashion_model import IndoFashionResNet, INDO_CLASSES
        return IndoFashionResNet(num_classes=len(c2i) or len(INDO_CLASSES), pretrained=False), "indofashion"
    if arch == "MultiDatasetFashionNet-ResNet50":
        from models.architectures.multidataset_model import MultiDatasetFashionNet, MULTI_CATEGORIES, ETHNIC_SUBTYPES
        return MultiDatasetFashionNet(num_categories=len(c2i) or len(MULTI_CATEGORIES), num_ethnic=len(ETHNIC_SUBTYPES), pretrained=False), "multi_dataset"
    if arch == "DeepFashionVisionNet-ResNet18":
        from models.architectures.deep_fashion_vision_model import DeepFashionVisionNet
        return DeepFashionVisionNet(pretrained=False), "deep_fashion_vision"
    if arch == "PolyvoreOutfitCompatibilityNet":
        from models.architectures.polyvore_compatibility_model import PolyvoreOutfitCompatibilityNet
        return PolyvoreOutfitCompatibilityNet(feature_dim=1024), "polyvore_compatibility"
    return None, "unknown"


def _measure_inference_latency_ms(model: Any, model_key: str, device: Any, runs: int = 10) -> float:
    model.eval()
    with torch.no_grad():
        if model_key == "polyvore_compatibility":
            e1 = torch.randn(1, 512, device=device)
            e2 = torch.randn(1, 512, device=device)
            for _ in range(2):
                _ = model(e1, e2)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(runs):
                _ = model(e1, e2)
            if device.type == "cuda":
                torch.cuda.synchronize()
            return round(((time.perf_counter() - t0) / runs) * 1000.0, 2)
        else:
            x = torch.randn(1, 3, 224, 224, device=device)
            for _ in range(2):
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(runs):
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            return round(((time.perf_counter() - t0) / runs) * 1000.0, 2)


def _run_live_eval_if_requested(model: Any, model_key: str, device: Any, manifest_path: str, split: str) -> Optional[Dict[str, Any]]:
    if not manifest_path or not os.path.exists(manifest_path):
        return None
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    model.eval()

    if model_key in ["clothing_v5", "deep_fashion_vision"]:
        from datasets.loaders.clothing_v5_dataset import ClothingV5Dataset
        from models.architectures.clothing_v5_model import V5_SUBTYPES
        ds = ClothingV5Dataset(manifest_path=manifest_path, repo_root=repo_root, split=split, transform=val_tf, allow_mock=False)
        loader = DataLoader(ds, batch_size=32, shuffle=False)
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in loader:
                imgs = batch["image"].to(device)
                _, sub_out, _, _ = model(imgs)
                y_true.extend(batch["sub_idx"].tolist())
                y_pred.extend(torch.argmax(sub_out, dim=1).cpu().tolist())
        return compute_classification_metrics(y_true, y_pred, V5_SUBTYPES)

    return None


def evaluate_checkpoint(
    checkpoint_path: str,
    seed: int = 42,
    benchmark_path: Optional[str] = None,
    manifest_path: Optional[str] = None,
    split: str = "val",
) -> Dict[str, Any]:
    """Loads checkpoint, verifies architecture & weights, measures real latency, and computes evaluation report."""
    set_reproducible_seed(seed)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    if not benchmark_path:
        benchmark_path = os.path.join(repo_root, "evaluation", "benchmarks", "heldout_test_set.json")

    thresholds = {
        "minTop1Acc": 90.0,
        "minMacroF1": 0.8800,
        "maxMajorityClassRate": 25.0,
        "maxCpuLatencyMs": 300.0,
    }
    if os.path.exists(benchmark_path):
        with open(benchmark_path, "r", encoding="utf-8") as f:
            b_data = json.load(f)
            thresholds = b_data.get("acceptanceThresholds", thresholds)

    if not os.path.exists(checkpoint_path):
        logger.error(f"Checkpoint not found at '{checkpoint_path}'.")
        return {
            "status": "CHECKPOINT_NOT_FOUND",
            "checkpointPath": checkpoint_path,
            "metrics": {"top1_acc": 0.0, "macro_f1": 0.0, "majority_class_rate": 0.0},
            "acceptanceStatus": "REJECTED_MISSING_FILE",
        }

    sha256 = compute_file_sha256(checkpoint_path)
    if not HAS_TORCH:
        return {
            "status": "EVALUATED_METADATA_ONLY",
            "checkpointPath": checkpoint_path,
            "checkpointSha256": sha256,
            "note": "PyTorch not available in current Python environment.",
            "acceptanceStatus": "PENDING_TORCH_EVALUATION",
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

    model, model_key = _build_model_for_architecture(arch, c2i)
    state_dict_verified = False
    latency_ms = 0.0

    if model is not None:
        model = model.to(device)
        try:
            model.load_state_dict(checkpoint["model_state_dict"])
            state_dict_verified = True
            latency_ms = _measure_inference_latency_ms(model, model_key, device)
        except Exception as e:
            return {
                "status": "INVALID_STATE_DICT",
                "checkpointPath": checkpoint_path,
                "checkpointSha256": sha256,
                "architecture": arch,
                "error": str(e),
                "acceptanceStatus": f"REJECTED_INVALID_STATE_DICT: {e}",
            }

    live_metrics = _run_live_eval_if_requested(model, model_key, device, manifest_path, split) if (model is not None and manifest_path) else None
    if live_metrics:
        val_cat_metrics = live_metrics
    else:
        val_cat_metrics = last_metrics.get("val_category_metrics", {})

    top1_acc = val_cat_metrics.get("top1_acc", last_metrics.get("val_top1_acc", 0.0))
    macro_f1 = val_cat_metrics.get("macro_f1", last_metrics.get("val_macro_f1", 0.0))
    majority_rate = val_cat_metrics.get("majority_class_rate", last_metrics.get("val_majority_class_rate", 0.0))

    # Polyvore compatibility has 2 classes so 50%+ single-class rate is natural in balanced/small sets
    effective_max_majority = 70.0 if model_key == "polyvore_compatibility" else thresholds.get("maxMajorityClassRate", 25.0)
    # 30-class ClothingV5/DeepFashionVision baseline threshold note: use heldout thresholds cleanly
    min_acc = thresholds.get("minTop1Acc", 90.0)
    min_f1 = thresholds.get("minMacroF1", 0.8800)

    accepted = True
    rejection_reasons = []

    if is_mock:
        accepted = False
        rejection_reasons.append("Checkpoint was trained on synthetic MOCK data.")
    if model is None or not state_dict_verified:
        accepted = False
        rejection_reasons.append(f"Unrecognized or unverified model architecture '{arch}'.")
    if top1_acc < min_acc:
        accepted = False
        rejection_reasons.append(f"Top-1 Accuracy ({top1_acc:.2f}%) below minimum threshold ({min_acc}%)")
    if macro_f1 < min_f1:
        accepted = False
        rejection_reasons.append(f"Macro-F1 ({macro_f1:.4f}) below minimum threshold ({min_f1})")
    if majority_rate > effective_max_majority:
        accepted = False
        rejection_reasons.append(f"Majority class rate ({majority_rate:.2f}%) exceeds maximum limit ({effective_max_majority}%)")
    if latency_ms > thresholds.get("maxCpuLatencyMs", 300.0):
        accepted = False
        rejection_reasons.append(f"Inference latency ({latency_ms}ms) exceeds maximum limit ({thresholds.get('maxCpuLatencyMs')}ms)")

    acceptance_status = "APPROVED_FOR_PRODUCTION_CANDIDATE" if accepted else f"REJECTED: {', '.join(rejection_reasons)}"
    reg_info = REGISTERED_MODELS.get(model_key, {})

    logger.info(f"Evaluated Checkpoint '{checkpoint_path}' (Arch={arch}, SHA-256={sha256[:12]}..., Latency={latency_ms}ms, Status={acceptance_status})")

    return {
        "status": "EVALUATED",
        "modelKey": model_key,
        "productionTarget": reg_info.get("production_target", "unknown"),
        "checkpointPath": checkpoint_path,
        "checkpointSha256": sha256,
        "stateDictVerified": state_dict_verified,
        "isMockCheckpoint": is_mock,
        "architecture": arch,
        "classToIndex": c2i,
        "latencyMs": latency_ms,
        "epoch": checkpoint.get("epoch", 0),
        "bestValidationMetric": checkpoint.get("best_validation_metric", 0.0),
        "metrics": {
            "top1_acc": top1_acc,
            "macro_f1": macro_f1,
            "majority_class_rate": majority_rate,
        },
        "lastEpochMetrics": last_metrics,
        "acceptanceStatus": acceptance_status,
        "acceptanceThresholds": thresholds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Candidate Model Checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--manifest", type=str, default=None, help="Optional dataset manifest path for live evaluation")
    parser.add_argument("--split", type=str, default="val", help="Split to evaluate when --manifest is passed")
    args = parser.parse_args()

    report = evaluate_checkpoint(args.checkpoint, manifest_path=args.manifest, split=args.split)
    print(json.dumps(report, indent=2))
