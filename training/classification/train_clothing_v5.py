"""
Kya Pehnu? — V5 Production Clothing Classifier Training Script.
Trains MobileNetV3ClothingNet (default, matches ai-service/models/clothing_v5_model.pt),
ResNet18ClothingNet, or EfficientNetB0ClothingNet on 5 main categories, 30 subtypes, and 10 colors.
Supports FP16 AMP on CUDA, CosineAnnealingLR, and atomic resumable checkpointing.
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

from models.architectures.clothing_v5_model import (
    V5_MAIN_CATEGORIES,
    V5_SUBTYPES,
    V5_COLORS,
    build_v5_model,
)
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
logger = logging.getLogger("TrainClothingV5")


def run_clothing_v5_training(
    epochs: int = 15,
    batch_size: int = 32,
    max_samples: Optional[int] = None,
    lr: float = 1e-3,
    backbone: str = "mobilenet_v3_large",
    loss_weights: Optional[Dict[str, float]] = None,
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

    loss_weights = loss_weights or {"main": 1.0, "subtype": 2.0, "color": 0.5}
    w_main = float(loss_weights.get("main", 1.0))
    w_sub = float(loss_weights.get("subtype", 2.0))
    w_col = float(loss_weights.get("color", 0.5))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    logger.info(f"ClothingV5 Training Device: {device} | Backbone: {backbone}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(base_dir, "..", ".."))

    if not out_dir:
        out_dir = os.path.join(repo_root, "checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    if not manifest_path:
        csv_manifest = os.path.join(repo_root, "datasets", "manifests", "clothing_v5_manifest.csv")
        json_manifest = os.path.join(repo_root, "datasets", "manifests", "clothing_v5_manifest.json")
        manifest_path = csv_manifest if os.path.exists(csv_manifest) else json_manifest

    checkpoint_latest_path = os.path.join(out_dir, "clothing_v5_checkpoint_latest.pt")
    report_manifest_path = os.path.join(out_dir, "clothing_v5_model_manifest.json")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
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

    model = build_v5_model(backbone=backbone, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda) if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=use_cuda)

    arch_label = f"ClothingV5-{model.__class__.__name__}"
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
        "backbone": backbone,
        "loss_weights": {"main": w_main, "subtype": w_sub, "color": w_col},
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
            with torch.amp.autocast("cuda", enabled=use_cuda) if hasattr(torch.amp, "autocast") else torch.cuda.amp.autocast(enabled=use_cuda):
                main_out, sub_out, color_out, _ = model(imgs)
                loss = (
                    w_main * criterion(main_out, mains)
                    + w_sub * criterion(sub_out, subs)
                    + w_col * criterion(color_out, cols)
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * imgs.size(0)
            preds = torch.argmax(sub_out, dim=1)
            sub_train_targets.extend(subs.cpu().tolist())
            sub_train_preds.extend(preds.cpu().tolist())

        scheduler.step()
        epoch_train_loss = running_loss / max(len(train_dataset), 1)
        train_sub_metrics = compute_classification_metrics(sub_train_targets, sub_train_preds, V5_SUBTYPES)

        model.eval()
        val_loss = 0.0
        val_sub_targets, val_sub_preds = [], []
        val_main_targets, val_main_preds = [], []

        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                mains = batch["main_idx"].to(device, dtype=torch.long)
                subs = batch["sub_idx"].to(device, dtype=torch.long)
                cols = batch["color_idx"].to(device, dtype=torch.long)

                main_out, sub_out, color_out, _ = model(imgs)
                loss = (
                    w_main * criterion(main_out, mains)
                    + w_sub * criterion(sub_out, subs)
                    + w_col * criterion(color_out, cols)
                )
                val_loss += loss.item() * imgs.size(0)

                val_sub_targets.extend(subs.cpu().tolist())
                val_sub_preds.extend(torch.argmax(sub_out, dim=1).cpu().tolist())
                val_main_targets.extend(mains.cpu().tolist())
                val_main_preds.extend(torch.argmax(main_out, dim=1).cpu().tolist())

        epoch_val_loss = val_loss / max(len(val_dataset), 1)
        val_sub_metrics = compute_classification_metrics(val_sub_targets, val_sub_preds, V5_SUBTYPES)
        val_main_metrics = compute_classification_metrics(val_main_targets, val_main_preds, V5_MAIN_CATEGORIES)
        epoch_duration = round(time.time() - epoch_start_time, 2)

        epoch_summary = {
            "epoch": epoch,
            "global_step": global_step,
            "epoch_duration_seconds": epoch_duration,
            "train_loss": round(epoch_train_loss, 4),
            "train_sub_top1_acc": train_sub_metrics["top1_acc"],
            "train_sub_macro_f1": train_sub_metrics["macro_f1"],
            "val_loss": round(epoch_val_loss, 4),
            "val_category_metrics": val_sub_metrics,
            "val_main_metrics": val_main_metrics,
        }
        history.append(epoch_summary)

        logger.info(
            f"Epoch {epoch}/{epochs} ({epoch_duration}s) | "
            f"Train Loss: {epoch_train_loss:.4f}, SubAcc: {train_sub_metrics['top1_acc']:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f}, SubAcc: {val_sub_metrics['top1_acc']:.2f}%, F1: {val_sub_metrics['macro_f1']:.4f} | "
            f"MainAcc: {val_main_metrics['top1_acc']:.2f}%"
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
            model_architecture=arch_label,
            training_config=training_config,
            random_seed=seed,
            dataset_manifest_version="ClothingV5-1.0",
            preprocessing_config=preprocessing_config,
            checkpoint_path=checkpoint_latest_path,
            is_best=is_best,
            dataloader_generator=dl_generator,
            is_mock_checkpoint=train_dataset.is_mock,
        )

    total_duration = round(time.time() - start_time, 2)
    peak_ram = get_peak_memory_mb()

    manifest = {
        "modelName": "Kya Pehnu V5 Production Clothing Classifier",
        "architecture": arch_label,
        "checkpointPath": checkpoint_latest_path,
        "bestCheckpointPath": checkpoint_latest_path.replace(".pt", "_best.pt"),
        "checkpointSha256": sha256,
        "isMockData": train_dataset.is_mock,
        "productionTarget": "ai-service/models/clothing_v5_model.pt",
        "mainCategories": V5_MAIN_CATEGORIES,
        "subtypes": V5_SUBTYPES,
        "colors": V5_COLORS,
        "executionTimeSeconds": total_duration,
        "peakRamMb": peak_ram,
        "finalMetrics": history[-1] if history else {},
    }

    with open(report_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ClothingV5 Model")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone", type=str, default="mobilenet_v3_large", choices=["mobilenet_v3_large", "resnet18", "efficientnet_b0"])
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--allow-mock", action="store_true", help="Allow synthetic mock dataset fallback")
    args = parser.parse_args()

    run_clothing_v5_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_samples=args.samples,
        lr=args.lr,
        backbone=args.backbone,
        manifest_path=args.manifest,
        seed=args.seed,
        resume_path=args.resume,
        allow_mock=args.allow_mock,
    )
