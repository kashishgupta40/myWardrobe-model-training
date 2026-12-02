"""
Kya Pehnu? — PolyvoreOutfitCompatibilityNet Training Script.
Trains the pairwise outfit compatibility MLP (1024-d -> 256 -> 64 -> 1 Sigmoid)
using 512-d garment embeddings extracted by DeepFashionVisionNet (or MobileNetV3ClothingNet).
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

from models.architectures.polyvore_compatibility_model import PolyvoreOutfitCompatibilityNet
from models.architectures.deep_fashion_vision_model import DeepFashionVisionNet
from datasets.loaders.outfit_compatibility_dataset import OutfitCompatibilityDataset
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
logger = logging.getLogger("TrainPolyvoreCompatibility")

COMPAT_CLASS_TO_IDX = {"incompatible": 0, "compatible": 1}


def run_polyvore_compatibility_training(
    epochs: int = 10,
    batch_size: int = 32,
    max_samples: Optional[int] = None,
    lr: float = 1e-3,
    embedding_checkpoint: Optional[str] = None,
    manifest_path: Optional[str] = None,
    seed: int = 42,
    num_workers: int = 0,
    out_dir: Optional[str] = None,
    resume_path: Optional[str] = None,
    allow_mock: bool = False,
    pretrained: bool = True,
) -> Dict[str, Any]:
    start_time = time.time()
    start_memory_tracking()
    set_reproducible_seed(seed)
    dl_generator = create_reproducible_generator(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"PolyvoreCompatibility Training Device: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(base_dir, "..", ".."))

    if not out_dir:
        out_dir = os.path.join(repo_root, "checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    if not manifest_path:
        manifest_path = os.path.join(repo_root, "datasets", "manifests", "outfit_compatibility_pairs.json")

    checkpoint_latest_path = os.path.join(out_dir, "polyvore_compatibility_checkpoint_latest.pt")
    report_manifest_path = os.path.join(out_dir, "polyvore_compatibility_manifest.json")

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = OutfitCompatibilityDataset(
        manifest_path=manifest_path,
        repo_root=repo_root,
        split="train",
        transform=val_transform,
        max_samples=max_samples,
        seed=seed,
        allow_mock=allow_mock,
    )
    val_dataset = OutfitCompatibilityDataset(
        manifest_path=manifest_path,
        repo_root=repo_root,
        split="val",
        transform=val_transform,
        max_samples=min(max_samples, 1000) if max_samples else None,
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

    embedder = DeepFashionVisionNet(pretrained=pretrained).to(device)
    if embedding_checkpoint and os.path.exists(embedding_checkpoint):
        ckpt = torch.load(embedding_checkpoint, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        embedder.load_state_dict(state, strict=False)
        logger.info(f"Loaded embedding weights from '{embedding_checkpoint}'")
    embedder.eval()
    for p in embedder.parameters():
        p.requires_grad = False

    model = PolyvoreOutfitCompatibilityNet(feature_dim=1024).to(device)
    criterion = nn.BCELoss()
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
            expected_class_to_index=COMPAT_CLASS_TO_IDX,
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
        "loss_function": "BCELoss",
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
        train_targets, train_preds = [], []

        for batch in train_loader:
            global_step += 1
            img1 = batch["image1"].to(device)
            img2 = batch["image2"].to(device)
            labels = batch["label"].to(device, dtype=torch.float32).unsqueeze(1)

            with torch.no_grad():
                emb1 = embedder.extract_embedding(img1)
                emb2 = embedder.extract_embedding(img2)

            optimizer.zero_grad()
            scores = model(emb1, emb2)
            loss = criterion(scores, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * img1.size(0)
            preds = (scores >= 0.5).long().squeeze(1)
            train_targets.extend(labels.long().squeeze(1).cpu().tolist())
            train_preds.extend(preds.cpu().tolist())

        scheduler.step()
        epoch_train_loss = running_loss / max(len(train_dataset), 1)
        train_metrics = compute_classification_metrics(train_targets, train_preds, ["incompatible", "compatible"])

        model.eval()
        val_loss = 0.0
        val_targets, val_preds = [], []

        with torch.no_grad():
            for batch in val_loader:
                img1 = batch["image1"].to(device)
                img2 = batch["image2"].to(device)
                labels = batch["label"].to(device, dtype=torch.float32).unsqueeze(1)

                emb1 = embedder.extract_embedding(img1)
                emb2 = embedder.extract_embedding(img2)
                scores = model(emb1, emb2)
                loss = criterion(scores, labels)
                val_loss += loss.item() * img1.size(0)

                preds = (scores >= 0.5).long().squeeze(1)
                val_targets.extend(labels.long().squeeze(1).cpu().tolist())
                val_preds.extend(preds.cpu().tolist())

        epoch_val_loss = val_loss / max(len(val_dataset), 1)
        val_metrics = compute_classification_metrics(val_targets, val_preds, ["incompatible", "compatible"])
        epoch_duration = round(time.time() - epoch_start_time, 2)

        epoch_summary = {
            "epoch": epoch,
            "global_step": global_step,
            "epoch_duration_seconds": epoch_duration,
            "train_loss": round(epoch_train_loss, 4),
            "train_top1_acc": train_metrics["top1_acc"],
            "val_loss": round(epoch_val_loss, 4),
            "val_category_metrics": val_metrics,
        }
        history.append(epoch_summary)

        logger.info(
            f"Epoch {epoch}/{epochs} ({epoch_duration}s) | "
            f"Train Loss: {epoch_train_loss:.4f}, Acc: {train_metrics['top1_acc']:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f}, Acc: {val_metrics['top1_acc']:.2f}%, F1: {val_metrics['macro_f1']:.4f}"
        )

        is_best = val_metrics["macro_f1"] >= best_val_f1
        if is_best:
            best_val_f1 = val_metrics["macro_f1"]

        sha256 = save_resumable_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            best_validation_metric=best_val_f1,
            training_history=history,
            class_to_index=COMPAT_CLASS_TO_IDX,
            model_architecture="PolyvoreOutfitCompatibilityNet",
            training_config=training_config,
            random_seed=seed,
            dataset_manifest_version="OutfitCompatibility-v1.0",
            preprocessing_config=preprocessing_config,
            checkpoint_path=checkpoint_latest_path,
            is_best=is_best,
            dataloader_generator=dl_generator,
            is_mock_checkpoint=train_dataset.is_mock,
        )

    total_duration = round(time.time() - start_time, 2)
    peak_ram = get_peak_memory_mb()

    manifest = {
        "modelName": "Polyvore Outfit Compatibility Ranker",
        "architecture": "PolyvoreOutfitCompatibilityNet",
        "checkpointPath": checkpoint_latest_path,
        "bestCheckpointPath": checkpoint_latest_path.replace(".pt", "_best.pt"),
        "checkpointSha256": sha256,
        "isMockData": train_dataset.is_mock,
        "productionTarget": "ai-service/checkpoints/polyvore_outfit_compatibility_net.pt",
        "executionTimeSeconds": total_duration,
        "peakRamMb": peak_ram,
        "finalMetrics": history[-1] if history else {},
    }

    with open(report_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PolyvoreOutfitCompatibilityNet Model")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding-checkpoint", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--allow-mock", action="store_true", help="Allow synthetic mock dataset fallback")
    args = parser.parse_args()

    run_polyvore_compatibility_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_samples=args.samples,
        lr=args.lr,
        embedding_checkpoint=args.embedding_checkpoint,
        manifest_path=args.manifest,
        seed=args.seed,
        resume_path=args.resume,
        allow_mock=args.allow_mock,
    )
