# Training Resumption & Atomic Checkpoint Guide

This document describes the atomic checkpointing system and multi-library RNG state resumption protocol implemented in `myWardrobe-model-training`.

---

## 🔒 Atomic Checkpoint Design

To prevent corrupted checkpoint files during sudden power loss or training interruption, all checkpoint saving uses an **atomic temporary swap pattern**:

1. Model parameters, optimizer state, scheduler state, training history, and RNG states are serialized to a temporary file (`.pt.tmp`).
2. Once serialization succeeds, the file is atomically renamed (`os.replace`) to the target checkpoint path (`checkpoint_latest.pt`).
3. If the current validation metric achieves a new record, an atomic copy is also written to `checkpoint_best.pt`.
4. SHA-256 checksum is calculated and logged immediately upon completion.

---

## 🎲 Multi-Library RNG State Persistence

To ensure 100% bit-exact reproducible training resumption, checkpoints store state from four random number generators:
1. **Python `random`**: `random.getstate()`
2. **PyTorch CPU `torch`**: `torch.get_rng_state()`
3. **PyTorch CUDA `torch.cuda`**: `torch.cuda.get_rng_state_all()`
4. **NumPy `np.random`**: `np.random.get_state()`
5. **PyTorch DataLoader Generator**: `dataloader_generator.get_state()`

---

## ⏯️ How to Resume Training

To resume training from an existing checkpoint:

```bash
python scripts/train/train_model.py \
  --model indofashion \
  --config configs/production_baselines/indofashion_baseline.yaml \
  --resume checkpoints/indofashion_checkpoint_latest.pt
```

The script will:
- Restore model parameters and optimizer learning rate schedules.
- Restore exact epoch count, global step counter, and best validation metric.
- Restore random number generator states across Python, NumPy, PyTorch, and DataLoader.
- Log confirmation of RNG restoration.
