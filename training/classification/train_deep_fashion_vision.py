"""
Kya Pehnu? — DeepFashionVisionNet Training Script.
Trains ResNet-18 512-d L2 Embedding & Multi-Head Classifier (Category, Subtype, Color)
matching myWardrobe/run_master_training_pipeline.py.
"""

import os
import sys
import json
import time
import logging
import argparse
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from models.architectures.deep_fashion_vision_model import DeepFashionVisionNet
from models.architectures.clothing_v5_model import V5_MAIN_CATEGORIES, V5_SUBTYPES, V5_COLORS
from datasets.loaders.clothing_v5_dataset import ClothingV5Dataset, SUBTYPE_TO_ID
from utils.training_utils import (
    set_reproducible_seed,
    create_reproducible_generator,
    seed_worker,
    compute_classification_metrics,
    save_resumable_checkpoint,
    load_resumable_checkpoint,
    start_memory_tracking,
    get_peak_memory_mb,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("TrainDeepFashionVision")


def run_deep_fashion_vision_training(
    epochs: int = 10,
    batch_size: int = 32,
    max_samples: Optional[int] = None,
    lr: float = 1e-3,
    seed: int = 42,
    num_workers: int = 0,
    manifest_path: Optional[str] = None,
    out_dir: Optional[str] = None,
    resume_path: Optional[str] = None,
    allow_mock: bool = False,
) -> Dict[str, Any]:
    start_time = time.time()
    start_memory_tracking()
    set_reproducible_seed(seed)
    dl_generator = create_reproducible_generator(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"DeepFashionVisionNet Training Device: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(base_dir, "..", ".."))

    if not out_dir:
        out_dir = os.path.join(repo_root, "checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    if not manifest_path:
        csv_manifest = os.path.join(repo_root, "datasets", "manifests", "clothing_v5_manifest.csv")
        json_manifest = os.path.join(repo_root, "datasets", "manifests", "clothing_v5_manifest.json")
        manifest_path = csv_manifest if os.path.exists(csv_manifest) else json_manifest

    checkpoint_latest_path = os.path.join(out_dir, "deep_fashion_vision_checkpoint_latest.pt")
    report_manifest_path = os.path.join(out_dir, "deep_fashion_vision_manifest.json")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = ClothingV5Dataset(
        manifest_path=manifest_path,
        repo_root=repo_root,
        split="train",
        transform=train_transform,
        max_samples=max_samples,
        seed=seed,
        allow_mock=allow_mock,
    )
    val_dataset = ClothingV5Dataset(
        manifest_path=manifest_path,
        repo_root=repo_root,
        split="val",
        transform=val_transform,
        max_samples=min(max_samples, 2000) if max_samples else None,
        seed=seed,
        allow_mock=allow_mock,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=dl_generator,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        generator=dl_generator,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )

    model = DeepFashionVisionNet(
        num_categories=len(V5_MAIN_CATEGORIES),
        num_subtypes=len(V5_SUBTYPES),
        num_colors=len(V5_COLORS),
        pretrained=True,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    start_epoch = 1
    global_step = 0
    best_val_f1 = 0.0
    history = []
    sha256 = ""

    if resume_path and os.path.exists(resume_path):
        resumed = load_resumable_checkpoint(
            checkpoint_path=resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            expected_class_to_index=SUBTYPE_TO_ID,
            device=device,
            dataloader_generator=dl_generator,
        )
        start_epoch = resumed["epoch"] + 1
        global_step = resumed["global_step"]
        best_val_f1 = resumed["best_validation_metric"]
        history = resumed["training_history"]

    training_config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "max_samples": max_samples,
        "learning_rate": lr,
        "optimizer": "AdamW",
        "loss_function": "CE(cat) + CE(subtype) + CE(color)",
    }
    preprocessing_config = {
        "image_size": [224, 224],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }

    for epoch in range(start_epoch, epochs + 1):
        epoch_start_time = time.time()
        model.train()
        running_loss = 0.0
        sub_train_targets, sub_train_preds = [], []

        for batch in train_loader:
            global_step += 1
            imgs = batch["image"].to(device)
            mains = batch["main_idx"].to(device, dtype=torch.long)
            subs = batch["sub_idx"].to(device, dtype=torch.long)
            cols = batch["color_idx"].to(device, dtype=torch.long)

            optimizer.zero_grad()
            c_out, s_out, col_out, _ = model(imgs)
            loss = criterion(c_out, mains) + criterion(s_out, subs) + criterion(col_out, cols)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            sub_train_targets.extend(subs.cpu().tolist())
            sub_train_preds.extend(torch.argmax(s_out, dim=1).cpu().tolist())

        scheduler.step()
        epoch_train_loss = running_loss / max(len(train_dataset), 1)
        train_sub_metrics = compute_classification_metrics(sub_train_targets, sub_train_preds, V5_SUBTYPES)

        model.eval()
        val_loss = 0.0
        val_sub_targets, val_sub_preds = [], []

        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                mains = batch["main_idx"].to(device, dtype=torch.long)
                subs = batch["sub_idx"].to(device, dtype=torch.long)
                cols = batch["color_idx"].to(device, dtype=torch.long)

                c_out, s_out, col_out, _ = model(imgs)
                loss = criterion(c_out, mains) + criterion(s_out, subs) + criterion(col_out, cols)
                val_loss += loss.item() * imgs.size(0)
                val_sub_targets.extend(subs.cpu().tolist())
                val_sub_preds.extend(torch.argmax(s_out, dim=1).cpu().tolist())

        epoch_val_loss = val_loss / max(len(val_dataset), 1)
        val_sub_metrics = compute_classification_metrics(val_sub_targets, val_sub_preds, V5_SUBTYPES)
        epoch_duration = round(time.time() - epoch_start_time, 2)

        epoch_summary = {
            "epoch": epoch,
            "global_step": global_step,
            "epoch_duration_seconds": epoch_duration,
            "train_loss": round(epoch_train_loss, 4),
            "train_sub_top1_acc": train_sub_metrics["top1_acc"],
            "val_loss": round(epoch_val_loss, 4),
            "val_category_metrics": val_sub_metrics,
        }
        history.append(epoch_summary)

        logger.info(
            f"Epoch {epoch}/{epochs} ({epoch_duration}s) | "
            f"Train Loss: {epoch_train_loss:.4f}, SubAcc: {train_sub_metrics['top1_acc']:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f}, SubAcc: {val_sub_metrics['top1_acc']:.2f}%, F1: {val_sub_metrics['macro_f1']:.4f}"
        )

        is_best = val_sub_metrics["macro_f1"] >= best_val_f1
        if is_best:
            best_val_f1 = val_sub_metrics["macro_f1"]

        sha256 = save_resumable_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            best_validation_metric=best_val_f1,
            training_history=history,
            class_to_index=SUBTYPE_TO_ID,
            model_architecture="DeepFashionVisionNet-ResNet18",
            training_config=training_config,
            random_seed=seed,
            dataset_manifest_version="DeepFashionVision-v1.0",
            preprocessing_config=preprocessing_config,
            checkpoint_path=checkpoint_latest_path,
            is_best=is_best,
            dataloader_generator=dl_generator,
            is_mock_checkpoint=train_dataset.is_mock,
        )

    total_duration = round(time.time() - start_time, 2)
    peak_ram = get_peak_memory_mb()

    manifest = {
        "modelName": "DeepFashionVisionNet Embedding & Classifier",
        "architecture": "DeepFashionVisionNet-ResNet18",
        "checkpointPath": checkpoint_latest_path,
        "bestCheckpointPath": checkpoint_latest_path.replace(".pt", "_best.pt"),
        "checkpointSha256": sha256,
        "isMockData": train_dataset.is_mock,
        "productionTarget": "ai-service/checkpoints/deep_fashion_vision_net.pt",
        "executionTimeSeconds": total_duration,
        "peakRamMb": peak_ram,
        "finalMetrics": history[-1] if history else {},
    }

    with open(report_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DeepFashionVisionNet Model")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--allow-mock", action="store_true", help="Allow synthetic mock dataset fallback")
    args = parser.parse_args()

    run_deep_fashion_vision_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_samples=args.samples,
        lr=args.lr,
        manifest_path=args.manifest,
        seed=args.seed,
        resume_path=args.resume,
        allow_mock=args.allow_mock,
    )
