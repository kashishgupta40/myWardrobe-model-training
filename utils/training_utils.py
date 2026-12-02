"""
Kya Pehnu? — Training Utilities & Metric Evaluation Engine.
Provides reproducible dataset sampling, metric calculation (Macro-F1, Top-1, Precision, Recall,
Confusion Matrix, Majority Class Rate), and atomic resumable PyTorch checkpointing.
"""

import os
import json
import random
import time
import hashlib
import logging
import shutil
import tracemalloc
from typing import Dict, List, Tuple, Any, Optional

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

logger = logging.getLogger("TrainingUtils")

def set_reproducible_seed(seed: int = 42):
    """Sets global random seed across Python, NumPy, PyTorch."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if HAS_TORCH and torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    logger.info(f"Set reproducible random seed: {seed}")

def create_reproducible_generator(seed: int = 42):
    """Creates a PyTorch Generator initialized with a specific seed for reproducible DataLoader sampling."""
    if not HAS_TORCH:
        return None
    g = torch.Generator()
    g.manual_seed(seed)
    return g

def seed_worker(worker_id: int):
    """Worker initialization function for PyTorch DataLoader to ensure worker-level RNG reproducibility."""
    _ = worker_id
    if HAS_TORCH and torch is not None:
        worker_seed = torch.initial_seed() % (2**32)
        random.seed(worker_seed)
        try:
            import numpy as np
            np.random.seed(worker_seed)
        except Exception:
            pass

def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    classes: List[str]
) -> Dict[str, Any]:
    """
    Computes comprehensive classification metrics:
    - Top-1 Accuracy (%)
    - Macro-F1
    - Per-class Precision, Recall, F1
    - Confusion Matrix
    - Majority Class Prediction Rate (%)
    """
    num_classes = len(classes)
    total_samples = len(y_true)
    if total_samples == 0:
        return {
            "top1_acc": 0.0,
            "macro_f1": 0.0,
            "majority_class_rate": 0.0,
            "per_class_precision": {c: 0.0 for c in classes},
            "per_class_recall": {c: 0.0 for c in classes},
            "per_class_f1": {c: 0.0 for c in classes},
            "confusion_matrix": {c1: {c2: 0 for c2 in classes} for c1 in classes},
            "per_class_prediction_distribution": {c: 0 for c in classes}
        }

    cm = {c1: {c2: 0 for c2 in classes} for c1 in classes}
    pred_counts = {c: 0 for c in classes}
    true_counts = {c: 0 for c in classes}
    correct = 0

    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            t_name = classes[t]
            p_name = classes[p]
            cm[t_name][p_name] += 1
            pred_counts[p_name] += 1
            true_counts[t_name] += 1
            if t == p:
                correct += 1

    top1_acc = (correct / total_samples) * 100.0

    precision_dict = {}
    recall_dict = {}
    f1_dict = {}
    f1_sum = 0.0

    for idx, c_name in enumerate(classes):
        tp = cm[c_name][c_name]
        fp = pred_counts[c_name] - tp
        fn = true_counts[c_name] - tp

        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precision_dict[c_name] = round(prec, 4)
        recall_dict[c_name] = round(rec, 4)
        f1_dict[c_name] = round(f1, 4)
        f1_sum += f1

    macro_f1 = f1_sum / num_classes if num_classes > 0 else 0.0
    max_pred_count = max(pred_counts.values()) if pred_counts else 0
    majority_class_rate = (max_pred_count / total_samples) * 100.0 if total_samples > 0 else 0.0

    return {
        "top1_acc": round(top1_acc, 2),
        "macro_f1": round(macro_f1, 4),
        "majority_class_rate": round(majority_class_rate, 2),
        "per_class_precision": precision_dict,
        "per_class_recall": recall_dict,
        "per_class_f1": f1_dict,
        "confusion_matrix": cm,
        "per_class_prediction_distribution": pred_counts
    }

def compute_file_sha256(filepath: str) -> str:
    """Calculates SHA-256 checksum of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def save_resumable_checkpoint(
    model: Any,
    optimizer: Any,
    scheduler: Optional[Any],
    epoch: int,
    global_step: int,
    best_validation_metric: float,
    training_history: List[Dict[str, Any]],
    class_to_index: Dict[str, int],
    model_architecture: str,
    training_config: Dict[str, Any],
    random_seed: int,
    dataset_manifest_version: str,
    preprocessing_config: Dict[str, Any],
    checkpoint_path: str,
    is_best: bool = False,
    dataloader_generator: Optional[Any] = None,
    is_mock_checkpoint: bool = False
) -> str:
    """Saves complete resumable PyTorch checkpoint atomically with full RNG state persistence."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to save PyTorch checkpoints.")

    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)

    python_rng_state = random.getstate()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    numpy_rng_state = None
    try:
        import numpy as np
        numpy_rng_state = np.random.get_state()
    except Exception:
        pass

    dl_gen_state = None
    if dataloader_generator is not None:
        try:
            dl_gen_state = dataloader_generator.get_state()
        except Exception as e:
            logger.warning(f"Could not extract DataLoader generator state: {e}")

    checkpoint_data = {
        "model_state_dict": model.state_dict() if hasattr(model, "state_dict") else {},
        "optimizer_state_dict": optimizer.state_dict() if optimizer and hasattr(optimizer, "state_dict") else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler and hasattr(scheduler, "state_dict") else None,
        "epoch": epoch,
        "global_step": global_step,
        "best_validation_metric": best_validation_metric,
        "training_history": training_history,
        "class_to_index": class_to_index,
        "model_architecture": model_architecture,
        "training_config": training_config,
        "random_seed": random_seed,
        "dataset_manifest_version": dataset_manifest_version,
        "preprocessing_config": preprocessing_config,
        "python_rng_state": python_rng_state,
        "torch_rng_state": torch_rng_state,
        "cuda_rng_state": cuda_rng_state,
        "numpy_rng_state": numpy_rng_state,
        "dataloader_generator_state": dl_gen_state,
        "is_mock_checkpoint": is_mock_checkpoint,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }

    tmp_path = checkpoint_path + ".tmp"
    torch.save(checkpoint_data, tmp_path)
    os.replace(tmp_path, checkpoint_path)

    sha256 = compute_file_sha256(checkpoint_path)

    if is_best:
        dir_name = os.path.dirname(checkpoint_path)
        base_name = os.path.basename(checkpoint_path).replace(".pt", "_best.pt")
        best_path = os.path.join(dir_name, base_name)
        tmp_best = best_path + ".tmp"
        shutil.copy2(checkpoint_path, tmp_best)
        os.replace(tmp_best, best_path)

    logger.info(f"Saved atomic resumable checkpoint to '{checkpoint_path}' (SHA-256: {sha256[:12]}..., Mock: {is_mock_checkpoint})")
    return sha256

def load_resumable_checkpoint(
    checkpoint_path: str,
    model: Any,
    optimizer: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    expected_class_to_index: Optional[Dict] = None,
    device: Optional[Any] = None,
    dataloader_generator: Optional[Any] = None
) -> Dict[str, Any]:
    """Loads a resumable PyTorch checkpoint into model and optimizer, verifying compatibility and restoring RNG state."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found at '{checkpoint_path}'")

    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to load PyTorch checkpoints.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Loading resumable checkpoint from '{checkpoint_path}' onto device '{device}'...")
    try:
        checkpoint_data = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint_data = torch.load(checkpoint_path, map_location=device)

    saved_c2i = checkpoint_data.get("class_to_index")
    if expected_class_to_index and saved_c2i:
        if saved_c2i != expected_class_to_index:
            raise ValueError(f"Class mapping mismatch! Saved: {saved_c2i}, Expected: {expected_class_to_index}")

    if hasattr(model, "load_state_dict") and "model_state_dict" in checkpoint_data:
        model.load_state_dict(checkpoint_data["model_state_dict"])

    if optimizer and hasattr(optimizer, "load_state_dict") and checkpoint_data.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint_data["optimizer_state_dict"])

    if scheduler and hasattr(scheduler, "load_state_dict") and checkpoint_data.get("scheduler_state_dict"):
        scheduler.load_state_dict(checkpoint_data["scheduler_state_dict"])

    rng_restored = False
    if "python_rng_state" in checkpoint_data and checkpoint_data["python_rng_state"] is not None:
        try:
            random.setstate(checkpoint_data["python_rng_state"])
            rng_restored = True
        except Exception as e:
            logger.warning(f"Could not restore Python RNG state: {e}")

    if "torch_rng_state" in checkpoint_data and checkpoint_data["torch_rng_state"] is not None:
        try:
            t_rng = checkpoint_data["torch_rng_state"]
            if isinstance(t_rng, torch.Tensor):
                t_rng = t_rng.cpu()
            torch.set_rng_state(t_rng)
            rng_restored = True
        except Exception as e:
            logger.warning(f"Could not restore PyTorch CPU RNG state: {e}")

    if "cuda_rng_state" in checkpoint_data and checkpoint_data["cuda_rng_state"] is not None and torch.cuda.is_available():
        try:
            c_rng = [t.cpu() if isinstance(t, torch.Tensor) else t for t in checkpoint_data["cuda_rng_state"]]
            torch.cuda.set_rng_state_all(c_rng)
            rng_restored = True
        except Exception as e:
            logger.warning(f"Could not restore CUDA RNG state: {e}")

    if "numpy_rng_state" in checkpoint_data and checkpoint_data["numpy_rng_state"] is not None:
        try:
            import numpy as np
            np.random.set_state(checkpoint_data["numpy_rng_state"])
            rng_restored = True
        except Exception as e:
            logger.warning(f"Could not restore NumPy RNG state: {e}")

    dl_gen_state = checkpoint_data.get("dataloader_generator_state")
    if dataloader_generator is not None and dl_gen_state is not None:
        try:
            if isinstance(dl_gen_state, torch.Tensor):
                dl_gen_state = dl_gen_state.cpu()
            dataloader_generator.set_state(dl_gen_state)
            logger.info("Restored DataLoader generator state.")
        except Exception as e:
            logger.warning(f"Could not restore DataLoader generator state: {e}")

    epoch = checkpoint_data.get("epoch", 0)
    global_step = checkpoint_data.get("global_step", 0)
    best_metric = checkpoint_data.get("best_validation_metric", 0.0)
    history = checkpoint_data.get("training_history", [])
    is_mock_checkpoint = checkpoint_data.get("is_mock_checkpoint", False)

    logger.info(f"Successfully restored checkpoint: epoch={epoch}, step={global_step}, best_metric={best_metric:.4f}, rng_restored={rng_restored}, is_mock={is_mock_checkpoint}")
    return {
        "epoch": epoch,
        "global_step": global_step,
        "best_validation_metric": best_metric,
        "training_history": history,
        "class_to_index": saved_c2i,
        "model_architecture": checkpoint_data.get("model_architecture"),
        "training_config": checkpoint_data.get("training_config"),
        "random_seed": checkpoint_data.get("random_seed"),
        "dataset_manifest_version": checkpoint_data.get("dataset_manifest_version"),
        "preprocessing_config": checkpoint_data.get("preprocessing_config"),
        "dataloader_generator_state": dl_gen_state,
        "is_mock_checkpoint": is_mock_checkpoint,
        "rng_restored": rng_restored
    }

def start_memory_tracking():
    """Starts tracemalloc memory tracking."""
    tracemalloc.start()

def get_peak_memory_mb() -> float:
    """Returns peak memory allocated in MB."""
    try:
        current, peak = tracemalloc.get_traced_memory()
        return round(peak / (1024 * 1024), 2)
    except Exception:
        return 0.0
