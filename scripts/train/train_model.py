"""
Unified Training Entrypoint CLI for myWardrobe-model-training.
Supports all 6 model families:
  - clothing_v5            (MobileNetV3ClothingNet / ResNet18ClothingNet / EfficientNetB0ClothingNet)
  - fashionpedia           (FashionpediaMultiTaskNet)
  - indofashion            (IndoFashionResNet - non-commercial research/eval)
  - multi_dataset          (MultiDatasetFashionNet)
  - deep_fashion_vision    (DeepFashionVisionNet 512-d L2 embedding + classifier)
  - polyvore_compatibility (PolyvoreOutfitCompatibilityNet pairwise scorer)
"""

import os
import sys
import yaml
import logging
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from models.model_registry import get_registered_model_names
from training.classification.train_clothing_v5 import run_clothing_v5_training
from training.classification.train_fashionpedia import run_fashionpedia_training
from training.classification.train_indofashion import run_indofashion_training
from training.classification.train_multi_dataset_classifier import run_multi_dataset_training
from training.classification.train_deep_fashion_vision import run_deep_fashion_vision_training
from training.compatibility.train_polyvore_compatibility import run_polyvore_compatibility_training

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("TrainCLI")


def main():
    parser = argparse.ArgumentParser(description="Train / Fine-tune Kya Pehnu? AI Models")
    parser.add_argument(
        "--model",
        type=str,
        choices=get_registered_model_names(),
        default="clothing_v5",
        help="Model family to train",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML configuration file")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--samples", type=int, default=None, help="Max training samples (None = full dataset)")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--backbone", type=str, default=None, help="Backbone override (for clothing_v5: mobilenet_v3_large, resnet18, efficientnet_b0)")
    parser.add_argument("--manifest", type=str, default=None, help="Dataset manifest path override")
    parser.add_argument("--embedding-checkpoint", type=str, default=None, help="Pretrained DeepFashionVisionNet checkpoint for polyvore_compatibility")
    parser.add_argument("--num-workers", type=int, default=None, help="PyTorch DataLoader worker processes")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--allow-mock", action="store_true", help="Allow synthetic mock dataset fallback for smoke test runs")
    args = parser.parse_args()

    cfg = {}
    if args.config:
        if not os.path.exists(args.config):
            raise FileNotFoundError(f"Config file not found: '{args.config}'")
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    m_cfg = cfg.get("model", {})
    t_cfg = cfg.get("training", {})
    d_cfg = cfg.get("dataset", {})

    epochs = args.epochs if args.epochs is not None else int(t_cfg.get("epochs", 10))
    batch_size = args.batch_size if args.batch_size is not None else int(t_cfg.get("batch_size", 32))
    samples = args.samples if args.samples is not None else d_cfg.get("max_samples", None)
    seed = args.seed if args.seed is not None else int(t_cfg.get("seed", 42))
    lr = args.lr if args.lr is not None else float(t_cfg.get("learning_rate", 1e-3 if args.model in ["clothing_v5", "deep_fashion_vision", "polyvore_compatibility"] else 1e-4))
    num_workers = args.num_workers if args.num_workers is not None else int(t_cfg.get("num_workers", 0))
    backbone = args.backbone or m_cfg.get("backbone", "mobilenet_v3_large")
    loss_weights = t_cfg.get("loss_weights")
    manifest_path = args.manifest
    if not manifest_path and d_cfg.get("manifest_path"):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        candidate = d_cfg["manifest_path"]
        manifest_path = candidate if os.path.isabs(candidate) else os.path.join(repo_root, candidate)

    logger.info(
        f"Starting training run: Model='{args.model}', Epochs={epochs}, BatchSize={batch_size}, "
        f"LR={lr}, Samples={samples}, Seed={seed}, AllowMock={args.allow_mock}"
    )

    if args.model == "clothing_v5":
        manifest = run_clothing_v5_training(
            epochs=epochs,
            batch_size=batch_size,
            max_samples=samples,
            lr=lr,
            backbone=backbone,
            loss_weights=loss_weights,
            seed=seed,
            num_workers=num_workers,
            manifest_path=manifest_path,
            out_dir=args.out_dir,
            resume_path=args.resume,
            allow_mock=args.allow_mock,
        )
    elif args.model == "fashionpedia":
        manifest = run_fashionpedia_training(
            epochs=epochs,
            batch_size=batch_size,
            max_samples=samples,
            lr=lr,
            loss_weights=loss_weights,
            seed=seed,
            num_workers=num_workers,
            out_dir=args.out_dir,
            resume_path=args.resume,
            allow_mock=args.allow_mock,
        )
    elif args.model == "indofashion":
        manifest = run_indofashion_training(
            epochs=epochs,
            batch_size=batch_size,
            max_samples=samples,
            lr=lr,
            seed=seed,
            num_workers=num_workers,
            out_dir=args.out_dir,
            resume_path=args.resume,
            allow_mock=args.allow_mock,
        )
    elif args.model == "multi_dataset":
        manifest = run_multi_dataset_training(
            epochs=epochs,
            batch_size=batch_size,
            max_samples=samples,
            lr=lr,
            loss_weights=loss_weights,
            seed=seed,
            num_workers=num_workers,
            out_dir=args.out_dir,
            resume_path=args.resume,
            allow_mock=args.allow_mock,
        )
    elif args.model == "deep_fashion_vision":
        manifest = run_deep_fashion_vision_training(
            epochs=epochs,
            batch_size=batch_size,
            max_samples=samples,
            lr=lr,
            seed=seed,
            num_workers=num_workers,
            manifest_path=manifest_path,
            out_dir=args.out_dir,
            resume_path=args.resume,
            allow_mock=args.allow_mock,
        )
    elif args.model == "polyvore_compatibility":
        manifest = run_polyvore_compatibility_training(
            epochs=epochs,
            batch_size=batch_size,
            max_samples=samples,
            lr=lr,
            embedding_checkpoint=args.embedding_checkpoint,
            manifest_path=manifest_path,
            seed=seed,
            num_workers=num_workers,
            out_dir=args.out_dir,
            resume_path=args.resume,
            allow_mock=args.allow_mock,
        )
    else:
        raise ValueError(f"Unknown model key: {args.model}")

    logger.info("Training finished successfully!")
    logger.info(f"Latest Checkpoint: {manifest.get('checkpointPath')}")
    logger.info(f"Best Checkpoint:   {manifest.get('bestCheckpointPath')}")
    logger.info(f"Checkpoint SHA256: {manifest.get('checkpointSha256')}")
    if manifest.get("isMockData"):
        logger.warning("[NOTICE] This checkpoint was generated using MOCK synthetic data and CANNOT be packaged as a production candidate submission!")


if __name__ == "__main__":
    main()
