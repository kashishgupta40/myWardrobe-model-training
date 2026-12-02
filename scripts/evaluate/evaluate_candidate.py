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
    args = parser.parse_args()

    report = evaluate_checkpoint(args.checkpoint)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
