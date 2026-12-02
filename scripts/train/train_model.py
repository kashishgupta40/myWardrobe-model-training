"""
Unified Training Entrypoint CLI for myWardrobe-model-training.
Supports training Fashionpedia, IndoFashion, and Multi-Dataset classifiers with YAML config files.
"""

import os
import sys
import argparse
import yaml
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from training.classification.train_fashionpedia import run_fashionpedia_training
from training.classification.train_indofashion import run_indofashion_training
from training.classification.train_multi_dataset_classifier import run_multi_dataset_training

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("TrainCLI")

def main():
    parser = argparse.ArgumentParser(description="Train / Fine-tune Kya Pehnu AI Models")
    parser.add_argument("--model", type=str, choices=["fashionpedia", "indofashion", "multi_dataset"], default="indofashion", help="Model family to train")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML configuration file")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--samples", type=int, default=300, help="Max training samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--allow-mock", action="store_true", help="Allow synthetic mock dataset fallback for test runs")
    args = parser.parse_args()

    epochs = args.epochs
    batch_size = args.batch_size
    samples = args.samples
    seed = args.seed

    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            t_cfg = cfg.get("training", {})
            d_cfg = cfg.get("dataset", {})
            epochs = t_cfg.get("epochs", epochs)
            batch_size = t_cfg.get("batch_size", batch_size)
            seed = t_cfg.get("seed", seed)
            samples = d_cfg.get("max_samples", samples)

    logger.info(f"Starting training run: Model='{args.model}', Epochs={epochs}, BatchSize={batch_size}, Samples={samples}, Seed={seed}, AllowMock={args.allow_mock}")

    if args.model == "fashionpedia":
        manifest = run_fashionpedia_training(epochs=epochs, batch_size=batch_size, max_samples=samples, seed=seed, out_dir=args.out_dir, resume_path=args.resume, allow_mock=args.allow_mock)
    elif args.model == "indofashion":
        manifest = run_indofashion_training(epochs=epochs, batch_size=batch_size, max_samples=samples, seed=seed, out_dir=args.out_dir, resume_path=args.resume, allow_mock=args.allow_mock)
    elif args.model == "multi_dataset":
        manifest = run_multi_dataset_training(epochs=epochs, batch_size=batch_size, max_samples=samples, seed=seed, out_dir=args.out_dir, resume_path=args.resume, allow_mock=args.allow_mock)

    logger.info("Training finished successfully!")
    logger.info(f"Checkpoint SHA-256: {manifest.get('checkpointSha256')}")
    if manifest.get("isMockData"):
        logger.warning("[NOTICE] This checkpoint was generated using MOCK synthetic data and CANNOT be packaged as a production candidate submission!")

if __name__ == "__main__":
    main()
