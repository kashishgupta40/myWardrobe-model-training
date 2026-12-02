"""
Candidate Submission Packaging Utility with Mock Checkpoint Guardrails.
Generates standardized candidate submission JSON manifest containing SHA-256 hash,
modelKey, productionTarget, evaluation metrics, and reproduction command.
Optionally copies the `.pt` checkpoint into `submissions/` for Git LFS PR delivery.
"""

import os
import sys
import json
import time
import shutil
import argparse
from typing import Dict, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.training_utils import compute_file_sha256, load_resumable_checkpoint
from models.model_registry import REGISTERED_MODELS

ARCH_TO_MODEL_KEY = {
    "ClothingV5-MobileNetV3ClothingNet": "clothing_v5",
    "ClothingV5-ResNet18ClothingNet": "clothing_v5",
    "ClothingV5-EfficientNetB0ClothingNet": "clothing_v5",
    "FashionpediaMultiTaskNet-ResNet50": "fashionpedia",
    "IndoFashionResNet-ResNet50": "indofashion",
    "MultiDatasetFashionNet-ResNet50": "multi_dataset",
    "DeepFashionVisionNet-ResNet18": "deep_fashion_vision",
    "PolyvoreOutfitCompatibilityNet": "polyvore_compatibility",
}


def package_submission(
    checkpoint_path: str,
    out_json: str,
    contributor: str = "contributor",
    dataset_used: str = "",
    copy_to_submissions: bool = False,
    allow_mock: bool = False,
) -> Dict:
    """Packages candidate checkpoint into submission JSON (and optionally copies weights into submissions/)."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at '{checkpoint_path}'")

    resumed = load_resumable_checkpoint(checkpoint_path, model=None)
    is_mock = resumed.get("is_mock_checkpoint", False)
    if is_mock and not allow_mock:
        raise ValueError(
            f"[REJECTED FOR PRODUCTION] Checkpoint at '{checkpoint_path}' was trained on MOCK synthetic data! "
            f"Mock-generated checkpoints cannot be submitted as production candidate models. Pass --allow-mock explicitly if testing submission mechanics."
        )

    final_ckpt_path = checkpoint_path
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if copy_to_submissions:
        sub_dir = os.path.join(repo_root, "submissions")
        os.makedirs(sub_dir, exist_ok=True)
        base_pt = os.path.splitext(os.path.basename(out_json))[0] + ".pt"
        dest_pt = os.path.join(sub_dir, base_pt)
        if os.path.abspath(checkpoint_path) != os.path.abspath(dest_pt):
            shutil.copy2(checkpoint_path, dest_pt)
        final_ckpt_path = os.path.relpath(dest_pt, repo_root).replace("\\", "/")

    sha256 = compute_file_sha256(os.path.join(repo_root, final_ckpt_path) if not os.path.isabs(final_ckpt_path) else final_ckpt_path)
    arch = resumed.get("model_architecture", "Unknown")
    model_key = ARCH_TO_MODEL_KEY.get(arch, "unknown")
    reg_info = REGISTERED_MODELS.get(model_key, {})

    history = resumed.get("training_history", [])
    last_hist = history[-1] if history else {}
    val_cat = last_hist.get("val_category_metrics", {})
    top1_acc = val_cat.get("top1_acc", last_hist.get("val_top1_acc", 0.0))
    macro_f1 = val_cat.get("macro_f1", last_hist.get("val_macro_f1", 0.0))
    maj_rate = val_cat.get("majority_class_rate", last_hist.get("val_majority_class_rate", 0.0))

    t_cfg = resumed.get("training_config", {})
    seed = resumed.get("random_seed", 42)
    epochs = t_cfg.get("epochs", resumed.get("epoch", 10))
    bs = t_cfg.get("batch_size", 32)
    repro_cmd = f"python scripts/train/train_model.py --model {model_key} --epochs {epochs} --batch-size {bs} --seed {seed}"

    submission = {
        "submissionId": f"candidate_{model_key}_{int(time.time())}",
        "contributor": contributor,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "modelKey": model_key,
        "modelName": reg_info.get("description", arch),
        "architecture": arch,
        "productionTarget": reg_info.get("production_target", "unknown"),
        "datasetUsed": dataset_used or resumed.get("dataset_manifest_version", "unknown"),
        "checkpointPath": final_ckpt_path,
        "checkpointSha256": sha256,
        "isMockCheckpoint": is_mock,
        "trainingConfig": t_cfg,
        "randomSeed": seed,
        "epoch": resumed.get("epoch", 0),
        "bestValidationMetric": resumed.get("best_validation_metric", 0.0),
        "metrics": {
            "top1Accuracy": top1_acc,
            "macroF1": macro_f1,
            "majorityClassRate": maj_rate,
        },
        "reproductionCommand": repro_cmd,
        "lastHistory": last_hist,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(submission, f, indent=2)

    print(f"[PACKAGE] Generated submission manifest '{out_json}' (Model: {model_key}, SHA-256: {sha256[:12]}..., Weights: {final_ckpt_path}, Mock: {is_mock})")
    return submission


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package Candidate Checkpoint for Submission")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to candidate .pt checkpoint")
    parser.add_argument("--out", type=str, default="submissions/candidate_submission.json", help="Output JSON path")
    parser.add_argument("--contributor", type=str, default="contributor", help="Contributor handle")
    parser.add_argument("--dataset-used", type=str, default="", help="Name/version of dataset used")
    parser.add_argument("--copy-to-submissions", action="store_true", help="Copy checkpoint .pt into submissions/ for Git LFS PR upload")
    parser.add_argument("--allow-mock", action="store_true", help="Allow packaging mock checkpoints for testing")
    args = parser.parse_args()

    package_submission(
        args.checkpoint,
        args.out,
        contributor=args.contributor,
        dataset_used=args.dataset_used,
        copy_to_submissions=args.copy_to_submissions,
        allow_mock=args.allow_mock,
    )
