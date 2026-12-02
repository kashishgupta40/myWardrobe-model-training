"""
Kya Pehnu? — Fashionpedia Multi-Task Model Training Script.
Trains and fine-tunes PyTorch FashionpediaMultiTaskNet (Category, Sleeve, Neckline heads)
using real bounding-box crops and attribute supervision (with ignore_index=-1 for missing attributes).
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

from models.architectures.fashionpedia_model import FashionpediaMultiTaskNet, CATEGORY_CLASSES, SLEEVE_CLASSES, NECKLINE_CLASSES
from datasets.loaders.fashionpedia_dataset import FashionpediaDataset
from utils.training_utils import (
    set_reproducible_seed,
    create_reproducible_generator,
    seed_worker,
    compute_classification_metrics,
    save_resumable_checkpoint,
    load_resumable_checkpoint,
    start_memory_tracking,
    get_peak_memory_mb
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("TrainFashionpedia")

CLASS_TO_IDX = {c: i for i, c in enumerate(CATEGORY_CLASSES)}


def run_fashionpedia_training(
    epochs: int = 5,
    batch_size: int = 32,
    max_samples: int = 300,
    lr: float = 1e-4,
    loss_weights: Optional[Dict[str, float]] = None,
    seed: int = 42,
    num_workers: int = 0,
    out_dir: Optional[str] = None,
    resume_path: Optional[str] = None,
    allow_mock: bool = False,
) -> Dict[str, Any]:
    start_time = time.time()
    start_memory_tracking()
    set_reproducible_seed(seed)
    dl_generator = create_reproducible_generator(seed)

    loss_weights = loss_weights or {"category": 1.0, "sleeve": 0.5, "neckline": 0.5}
    w_cat = float(loss_weights.get("category", 1.0))
    w_slv = float(loss_weights.get("sleeve", 0.5))
    w_nck = float(loss_weights.get("neckline", 0.5))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Fashionpedia Training Device: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(base_dir, "..", ".."))

    if not out_dir:
        out_dir = os.path.join(repo_root, "checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    checkpoint_latest_path = os.path.join(out_dir, "fashionpedia_checkpoint_latest.pt")
    manifest_path = os.path.join(out_dir, "fashionpedia_model_manifest.json")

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

    train_ann_path = os.path.join(repo_root, "datasets", "raw", "fashionpedia", "annotations", "instances_attributes_train.json")
    val_ann_path = os.path.join(repo_root, "datasets", "raw", "fashionpedia", "annotations", "instances_attributes_val.json")
    image_dir = os.path.join(repo_root, "datasets", "raw", "fashionpedia", "images")

    train_dataset = FashionpediaDataset(
        annotation_path=train_ann_path,
        image_dir=image_dir,
        split="train",
        transform=train_transform,
        max_samples=max_samples,
        seed=seed,
        allow_mock=allow_mock,
    )

    val_max = min(max_samples, 1000) if max_samples else None
    val_dataset = FashionpediaDataset(
        annotation_path=val_ann_path,
        image_dir=image_dir,
        split="val",
        transform=val_transform,
        max_samples=val_max,
        seed=seed,
        allow_mock=allow_mock,
    )

    logger.info("=== FASHIONPEDIA PRE-TRAINING DATASET REPORT ===")
    logger.info(f"Total Available Train Records: {train_dataset.total_available}")
    logger.info(f"Total Unique Physical Images: {train_dataset.unique_images_count}")
    logger.info(f"Number of Categories: {len(CATEGORY_CLASSES)}")
    logger.info(f"Is Mock Dataset: {train_dataset.is_mock}")
    logger.info(f"Batch Size: {batch_size}")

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

    model = FashionpediaMultiTaskNet(num_categories=len(CATEGORY_CLASSES), pretrained=True).to(device)
    cat_criterion = nn.CrossEntropyLoss()
    attr_criterion = nn.CrossEntropyLoss(ignore_index=-1)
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
            expected_class_to_index=CLASS_TO_IDX,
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
        "loss_weights": {"category": w_cat, "sleeve": w_slv, "neckline": w_nck},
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
        cat_train_targets, cat_train_preds = [], []

        for batch in train_loader:
            global_step += 1
            imgs = batch["image"].to(device)
            cats = batch["category"]

            cat_targets = torch.tensor([CLASS_TO_IDX.get(c, 0) for c in cats], dtype=torch.long).to(device)
            slv_targets = batch["sleeve_idx"].to(device, dtype=torch.long) if torch.is_tensor(batch["sleeve_idx"]) else torch.tensor(batch["sleeve_idx"], dtype=torch.long).to(device)
            nck_targets = batch["neckline_idx"].to(device, dtype=torch.long) if torch.is_tensor(batch["neckline_idx"]) else torch.tensor(batch["neckline_idx"], dtype=torch.long).to(device)

            optimizer.zero_grad()
            cat_out, slv_out, nck_out = model(imgs)

            l_cat = cat_criterion(cat_out, cat_targets)
            loss = w_cat * l_cat
            if (slv_targets >= 0).any():
                loss = loss + w_slv * attr_criterion(slv_out, slv_targets)
            if (nck_targets >= 0).any():
                loss = loss + w_nck * attr_criterion(nck_out, nck_targets)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = torch.argmax(cat_out, dim=1)
            cat_train_targets.extend(cat_targets.cpu().tolist())
            cat_train_preds.extend(preds.cpu().tolist())

        scheduler.step()
        epoch_train_loss = running_loss / max(len(train_dataset), 1)
        train_cat_metrics = compute_classification_metrics(cat_train_targets, cat_train_preds, CATEGORY_CLASSES)

        model.eval()
        val_loss = 0.0
        val_cat_targets, val_cat_preds = [], []
        val_slv_targets, val_slv_preds = [], []
        val_nck_targets, val_nck_preds = [], []

        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                cats = batch["category"]
                cat_targets = torch.tensor([CLASS_TO_IDX.get(c, 0) for c in cats], dtype=torch.long).to(device)
                slv_targets = batch["sleeve_idx"].to(device, dtype=torch.long) if torch.is_tensor(batch["sleeve_idx"]) else torch.tensor(batch["sleeve_idx"], dtype=torch.long).to(device)
                nck_targets = batch["neckline_idx"].to(device, dtype=torch.long) if torch.is_tensor(batch["neckline_idx"]) else torch.tensor(batch["neckline_idx"], dtype=torch.long).to(device)

                cat_out, slv_out, nck_out = model(imgs)
                loss = cat_criterion(cat_out, cat_targets)
                val_loss += loss.item() * imgs.size(0)

                val_cat_targets.extend(cat_targets.cpu().tolist())
                val_cat_preds.extend(torch.argmax(cat_out, dim=1).cpu().tolist())

                slv_mask = slv_targets >= 0
                if slv_mask.any():
                    val_slv_targets.extend(slv_targets[slv_mask].cpu().tolist())
                    val_slv_preds.extend(torch.argmax(slv_out[slv_mask], dim=1).cpu().tolist())

                nck_mask = nck_targets >= 0
                if nck_mask.any():
                    val_nck_targets.extend(nck_targets[nck_mask].cpu().tolist())
                    val_nck_preds.extend(torch.argmax(nck_out[nck_mask], dim=1).cpu().tolist())

        epoch_val_loss = val_loss / max(len(val_dataset), 1)
        val_cat_metrics = compute_classification_metrics(val_cat_targets, val_cat_preds, CATEGORY_CLASSES)
        val_slv_metrics = compute_classification_metrics(val_slv_targets, val_slv_preds, SLEEVE_CLASSES) if val_slv_targets else {}
        val_nck_metrics = compute_classification_metrics(val_nck_targets, val_nck_preds, NECKLINE_CLASSES) if val_nck_targets else {}
        epoch_duration = round(time.time() - epoch_start_time, 2)

        epoch_summary = {
            "epoch": epoch,
            "global_step": global_step,
            "epoch_duration_seconds": epoch_duration,
            "train_loss": round(epoch_train_loss, 4),
            "train_cat_top1_acc": train_cat_metrics["top1_acc"],
            "train_cat_macro_f1": train_cat_metrics["macro_f1"],
            "val_loss": round(epoch_val_loss, 4),
            "val_category_metrics": val_cat_metrics,
            "val_sleeve_metrics": val_slv_metrics,
            "val_neckline_metrics": val_nck_metrics,
        }
        history.append(epoch_summary)

        logger.info(
            f"Epoch {epoch}/{epochs} ({epoch_duration}s) | "
            f"Train Loss: {epoch_train_loss:.4f}, Cat Acc: {train_cat_metrics['top1_acc']:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f}, Cat Acc: {val_cat_metrics['top1_acc']:.2f}%, F1: {val_cat_metrics['macro_f1']:.4f}"
        )

        is_best = val_cat_metrics["macro_f1"] >= best_val_f1
        if is_best:
            best_val_f1 = val_cat_metrics["macro_f1"]

        sha256 = save_resumable_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            best_validation_metric=best_val_f1,
            training_history=history,
            class_to_index=CLASS_TO_IDX,
            model_architecture="FashionpediaMultiTaskNet-ResNet50",
            training_config=training_config,
            random_seed=seed,
            dataset_manifest_version="Fashionpedia-v2.0",
            preprocessing_config=preprocessing_config,
            checkpoint_path=checkpoint_latest_path,
            is_best=is_best,
            dataloader_generator=dl_generator,
            is_mock_checkpoint=train_dataset.is_mock,
        )

    total_duration = round(time.time() - start_time, 2)
    peak_ram = get_peak_memory_mb()

    manifest = {
        "modelName": "Kya Pehnu Fashionpedia Vision Model",
        "architecture": "FashionpediaMultiTaskNet-ResNet50",
        "checkpointPath": checkpoint_latest_path,
        "bestCheckpointPath": checkpoint_latest_path.replace(".pt", "_best.pt"),
        "checkpointSha256": sha256,
        "isMockData": train_dataset.is_mock,
        "dataset": "Fashionpedia COCO Fine-Grained Fashion Ontology (CC BY 4.0)",
        "availableTrainSamples": train_dataset.total_available,
        "uniquePhysicalImages": train_dataset.unique_images_count,
        "sampledTrainSamples": len(train_dataset),
        "validationSamples": len(val_dataset),
        "executionTimeSeconds": total_duration,
        "peakRamMb": peak_ram,
        "finalMetrics": history[-1] if history else {},
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fashionpedia Model")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--allow-mock", action="store_true", help="Allow synthetic mock dataset fallback")
    args = parser.parse_args()

    run_fashionpedia_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_samples=args.samples,
        lr=args.lr,
        seed=args.seed,
        resume_path=args.resume,
        allow_mock=args.allow_mock,
    )
