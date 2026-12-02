"""
Candidate Submission Packaging Utility.
Generates standardized candidate submission JSON manifest containing SHA-256 hash, metrics, and training configuration.
"""

import os
import sys
import json
import time
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.training_utils import compute_file_sha256, load_resumable_checkpoint
from models.architectures.indofashion_model import IndoFashionResNet

def package_submission(checkpoint_path: str, out_json: str, contributor: str = "contributor") -> Dict:
    """Packages candidate checkpoint into submission JSON."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at '{checkpoint_path}'")

    sha256 = compute_file_sha256(checkpoint_path)
    model = IndoFashionResNet()
    resumed = load_resumable_checkpoint(checkpoint_path, model)

    submission = {
        "submissionId": f"candidate_{int(time.time())}",
        "contributor": contributor,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "modelName": resumed.get("model_architecture", "Candidate Vision Model"),
        "architecture": resumed.get("model_architecture", "ResNet50"),
        "checkpointPath": checkpoint_path,
        "checkpointSha256": sha256,
        "trainingConfig": resumed.get("training_config", {}),
        "randomSeed": resumed.get("random_seed", 42),
        "epoch": resumed.get("epoch", 0),
        "bestValidationMetric": resumed.get("best_validation_metric", 0.0),
        "lastHistory": resumed.get("training_history", [])[-1] if resumed.get("training_history") else {}
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(submission, f, indent=2)

    print(f"[PACKAGE] Generated submission manifest '{out_json}' (SHA-256: {sha256[:12]}...)")
    return submission

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package Candidate Checkpoint for Submission")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to candidate .pt checkpoint")
    parser.add_argument("--out", type=str, default="submissions/candidate_submission.json", help="Output JSON path")
    parser.add_argument("--contributor", type=str, default="contributor", help="Contributor handle")
    args = parser.parse_args()

    package_submission(args.checkpoint, args.out, args.contributor)
