"""
CLI for Evaluating Candidate Model Checkpoints.
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from evaluation.metrics.evaluate_fashion_model import evaluate_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Evaluate Candidate Checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--manifest", type=str, default=None, help="Optional manifest CSV/JSON path for live evaluation")
    parser.add_argument("--split", type=str, default="val", help="Dataset split (val or test)")
    parser.add_argument("--seed", type=int, default=42, help="Evaluation seed")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if candidate is rejected")
    args = parser.parse_args()

    report = evaluate_checkpoint(
        args.checkpoint,
        seed=args.seed,
        manifest_path=args.manifest,
        split=args.split,
    )
    print(json.dumps(report, indent=2))

    if args.strict and report.get("acceptanceStatus") != "APPROVED_FOR_PRODUCTION_CANDIDATE":
        sys.exit(1)


if __name__ == "__main__":
    main()
