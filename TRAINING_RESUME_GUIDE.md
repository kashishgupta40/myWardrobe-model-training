# Training Resumption & Atomic Checkpoint Guide

All 6 training pipelines in `myWardrobe-model-training` use atomic checkpoint swapping and full RNG persistence so interrupted training runs resume deterministically.

---

## 🔒 Atomic Checkpointing

1. Every epoch serializes model weights, optimizer state, LR scheduler state, training history, and RNG states to `<name>.pt.tmp`.
2. `os.replace` atomically swaps `<name>.pt.tmp` into `<name>_checkpoint_latest.pt`.
3. When validation Macro-F1 reaches a new high, an atomic copy is written to `<name>_checkpoint_latest_best.pt`.
4. Submit the `*_best.pt` file via `scripts/package/package_submission.py --copy-to-submissions`.

---

## 🎲 Restored States on `--resume`

- Model `state_dict`
- `AdamW` optimizer state & `CosineAnnealingLR` scheduler state
- `epoch`, `global_step`, `best_validation_metric`, and full `training_history`
- Python `random`, NumPy `np.random`, PyTorch CPU, PyTorch CUDA, and `DataLoader` generator states

---

## ⏯️ Resuming Any Model

```bash
# Example: Resume ClothingV5
python scripts/train/train_model.py \
  --model clothing_v5 \
  --config configs/production_baselines/clothing_v5_baseline.yaml \
  --resume checkpoints/clothing_v5_checkpoint_latest.pt

# Example: Resume Fashionpedia
python scripts/train/train_model.py \
  --model fashionpedia \
  --config configs/production_baselines/fashionpedia_baseline.yaml \
  --resume checkpoints/fashionpedia_checkpoint_latest.pt
```
